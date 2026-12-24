"""Gera um banco novo de aeronaves por família (DOE) com o código atual.

Diferenças em relação ao DOE da tese (tabela 4.4):
  * motor: só os ciclos do deck que fecham (34 de 45) e o turboélice PW120
    (índice 45) na família 40-100; o fan é dimensionado pelo T/W exigido;
  * área da asa: dimensionada junto com o MTOW e o fan. É a maior entre a da
    carga alar sorteada (com o MTOW calculado), a que comporta o combustível
    da missão de projeto e a que atende ao pouso. O MTOW estimado pela carga
    paga e pelo alcance só dá o ponto de partida. MDOAIRB_WING_SIZING=0 volta
    à área fixa;
  * enflechamento: no mínimo 10 graus (limite inferior de treino da rede de
    arrasto parasita e induzido);
  * fileiras: número inteiro, compatível com um número plausível de fileiras;
  * torção: -5 a -1 grau (sem torção positiva na ponta);
  * plausibilidade depois do dimensionamento: braço da empenagem vertical de
    pelo menos 30% da fuselagem e asa dentro da faixa da rede (até 200 m2).

Amostragem por hipercubo latino em 10 variáveis contínuas por família,
com semente fixa (reprodutível).

Etapas, a partir de framework/:
  python ../reproducibility/generate_family_doe.py OUT --samples 200 --workers 6
  python ../reproducibility/generate_family_doe.py OUT --samples 200 --pilot 4
  python ../reproducibility/generate_family_doe.py OUT --samples 200 --redo-rejected
  python ../reproducibility/generate_family_doe.py OUT --finalize

Cada amostra vai para OUT/samples/<família>/<id>.pkl (retomável). O --finalize
numera as aeronaves aprovadas em OUT/Family/<família>/all_dictionaries/1..N.pkl,
no formato lido pela otimização de rede, e grava OUT/doe_summary.csv.
"""
import argparse
import copy
import glob
import json
import os
import pickle
import shutil
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SEED = 20261222
PASSENGER_MASS = 110  # [kg], igual a operations['passenger_mass']

# Ciclos do deck que não fecham com o motor corrigido (branch motor-corrigido).
INVIABLE_CYCLES = {0, 11, 14, 17, 18, 22, 26, 31, 33, 36, 41}
TURBOFAN_CYCLES = [i for i in range(45) if i not in INVIABLE_CYCLES]
TURBOPROP_INDEX = 45

FAMILIES = {
    "40_to_100": dict(pax=(40, 100), abreast=(3, 6), aspect_ratio=(7, 12), sweep=(10, 25),
                      range_nm=(950, 1955), turboprop=True),
    "101_to_160": dict(pax=(101, 160), abreast=(4, 6), aspect_ratio=(7, 12), sweep=(15, 25),
                       range_nm=(1300, 3200), turboprop=False),
    "161_to_220": dict(pax=(161, 220), abreast=(4, 6), aspect_ratio=(7, 12), sweep=(20, 35),
                       range_nm=(1500, 3200), turboprop=False),
}
COMMON = dict(taper=(0.25, 0.5), twist=(-5, -1), kink=(32, 45))

# Carga alar de projeto (MTOW/S) [kg/m2] por família. Referências aproximadas:
# ATR 72 ~ 380, CRJ900 ~ 535, E175 ~ 530, E195 ~ 565, A220-300 ~ 625,
# A320 ~ 640, A321neo ~ 790. No piloto, uma asa de 192 m2 para 200 pax
# (carga alar baixa) deslocou a asa até a cauda perder o braço.
WING_LOADING_TURBOFAN = {"40_to_100": (430, 620), "101_to_160": (480, 700), "161_to_220": (540, 800)}
WING_LOADING_TURBOPROP = (330, 430)
TURBOPROP_MAX_RANGE = 1300  # [nm]
TURBOPROP_MAX_PAX = 80
ROWS = (10, 38)  # número plausível de fileiras de assentos

# Plausibilidade das empenagens depois do dimensionamento (área / área da asa).
# Empenagens: não há mais limite de área relativa (antes EV <= 0,27 S, EH <= 0,40 S).
# Com fuselagem curta e asa grande, a cauda sai grande pelo coeficiente de volume,
# e isso é físico: o peso e o arrasto dela já penalizam o projeto. O que se reprova
# é a cauda sem braço: com o CG muito atrás, braço < 30% do comprimento da fuselagem
# (aviões reais: 40 a 45%), a área diverge e o cálculo quebra.
MIN_VERTICAL_TAIL_ARM = 0.30
# Faixa de treino da rede aerodinâmica do Sêcco: 50 a 200 m2.
MAX_WING_AREA = 200.0
# Dimensionamento da asa: a área acompanha o MTOW calculado e é a maior entre a da
# carga alar sorteada, a que comporta o combustível e a que atende ao pouso.
WING_SIZING = os.environ.get("MDOAIRB_WING_SIZING", "1") == "1"
MAX_WING_ITERATIONS = 6
WING_AREA_TOLERANCE = 0.015
FUEL_VOLUME_MARGIN = 1.02


def estimated_mtow(pax, range_nm, turboprop):
    """MTOW aproximado pela fração de carga paga, para converter a carga
    alar sorteada em área: ~0,26 a 1000 nm e ~0,22 a 3000 nm (E175, E195,
    A320); turboélices ~0,30."""
    payload_fraction = 0.30 if turboprop else 0.28 - 0.02*range_nm/1000
    return pax*PASSENGER_MASS/payload_fraction


def latin_hypercube(n, dims, rng):
    strata = np.column_stack([rng.permutation(n) for _ in range(dims)])
    u = (strata + rng.random((n, dims)))/n
    return u


def scale(u, bounds):
    lo, hi = bounds
    return lo + u*(hi - lo)


def sample_family(family, n, seed=SEED):
    """Lista de dicionários com as variáveis de projeto x e os valores sorteados."""
    spec = FAMILIES[family]
    rng = np.random.default_rng(seed + list(FAMILIES).index(family))
    u = latin_hypercube(n, 10, rng)
    samples = []
    for k in range(n):
        pax = int(round(scale(u[k, 0], spec["pax"])))
        range_nm = float(scale(u[k, 1], spec["range_nm"]))
        aspect_ratio = float(scale(u[k, 2], spec["aspect_ratio"]))
        sweep = float(scale(u[k, 3], spec["sweep"]))
        taper = float(scale(u[k, 4], COMMON["taper"]))
        twist = float(scale(u[k, 5], COMMON["twist"]))
        kink = float(scale(u[k, 6], COMMON["kink"]))

        turboprop_ok = spec["turboprop"] and range_nm <= TURBOPROP_MAX_RANGE and pax <= TURBOPROP_MAX_PAX
        engines = TURBOFAN_CYCLES + ([TURBOPROP_INDEX] if turboprop_ok else [])
        engine = int(engines[min(int(u[k, 7]*len(engines)), len(engines) - 1)])
        turboprop = engine == TURBOPROP_INDEX

        loading = WING_LOADING_TURBOPROP if turboprop else WING_LOADING_TURBOFAN[family]
        wing_loading = float(scale(u[k, 8], loading))
        area = estimated_mtow(pax, range_nm, turboprop)/wing_loading

        abreast_options = [a for a in range(spec["abreast"][0], spec["abreast"][1] + 1)
                           if ROWS[0] <= pax/a <= ROWS[1]]
        abreast = abreast_options[min(int(u[k, 9]*len(abreast_options)), len(abreast_options) - 1)]

        x = [area, aspect_ratio*10, taper*100, sweep, twist, kink, pax, abreast, range_nm, engine]
        samples.append(dict(id=k + 1, family=family, x=x, wing_loading_target=wing_loading))
    return samples


def network_data(family):
    """Aeroportos, distâncias e demandas do Caso 3 (iguais em todas as aeronaves)."""
    src = sorted(glob.glob(f"Database/Family/{family}/all_dictionaries/*.pkl"))[0]
    with open(src, "rb") as f:
        info = pickle.load(f)
    return {k: info[k] for k in ("airports", "distances", "demands")}


def plausibility_issues(vehicle):
    issues = list(vehicle.get("doe_issues", []))
    a = vehicle["aircraft"]
    length = vehicle["fuselage"]["length"]
    arm = vehicle["vertical_tail"].get("aerodynamic_center_xposition", np.nan) - a["after_center_of_gravity_xposition"]
    if not np.isfinite(arm) or arm < MIN_VERTICAL_TAIL_ARM*length:
        issues.append(f"braço da EV {arm:.1f} m ({arm/length:.2f} L)")
    area = vehicle["wing"]["area"]
    if area > MAX_WING_AREA and not any("fora da faixa" in i for i in issues):
        issues.append(f"asa de {area:.0f} m2, fora da faixa da rede")
    return issues


def required_wing_area(vehicle, wing_loading_target):
    """Área [m2] que a aeronave dimensionada precisa, e qual critério manda.
    O volume de combustível cresce com S^1,5 (AR e t/c fixos)."""
    a = vehicle["aircraft"]
    area = vehicle["wing"]["area"]
    candidates = {"carga alar": a["maximum_takeoff_weight"]/wing_loading_target}
    fuel, capacity = a.get("mission_fuel_mass"), a.get("total_fuel_capacity")
    if fuel and capacity and capacity > 0:
        candidates["combustível"] = area*(FUEL_VOLUME_MARGIN*1.005*fuel/capacity)**(2/3)
    landing_limit = a.get("landing_wing_loading_limit")
    if landing_limit and a.get("maximum_landing_weight"):
        candidates["pouso"] = 1.01*a["maximum_landing_weight"]/landing_limit
    driver = max(candidates, key=candidates.get)
    return float(candidates[driver]), driver


def size_aircraft(sample):
    from framework.Database.Aircrafts.baseline_aircraft_parameters import initialize_aircraft_parameters
    from framework.Sizing.airplane_sizing_check import airplane_sizing, noise_constraint_active

    x = list(sample["x"])
    history = []
    vehicle = None
    for _ in range(MAX_WING_ITERATIONS if WING_SIZING else 1):
        try:
            status, flags, vehicle = airplane_sizing(initialize_aircraft_parameters(), list(x),
                                                     evaluate_noise=noise_constraint_active())
        except ValueError as e:
            # cauda divergente com a asa nova: reprova com a última aeronave que fechou
            if vehicle is None or "sizing_tail" not in str(e):
                raise
            x[0] = history[-1][0]
            status = 1
            vehicle.setdefault("doe_issues", []).append(f"cauda diverge com asa de {history[-1][2]:.0f} m2")
            break
        if not WING_SIZING:
            break
        area, driver = required_wing_area(vehicle, sample["wing_loading_target"])
        history.append((round(x[0], 2), driver, round(area, 2), int(status)))
        change = (area - x[0])/x[0]
        if abs(change) < WING_AREA_TOLERANCE:
            if status == 0 or change <= 0:
                break
            # reprovada por pouco (combustível ou pouso): força um passo mínimo de crescimento
            area = x[0]*(1 + WING_AREA_TOLERANCE)
        if area > MAX_WING_AREA:
            status = 1
            vehicle.setdefault("doe_issues", []).append(f"asa necessária de {area:.0f} m2, fora da faixa da rede")
            break
        if len(history) == MAX_WING_ITERATIONS:
            # não convergiu: o veículo devolvido é o da última área, x continua coerente com ele
            vehicle["wing_sizing_converged"] = False
            break
        x[0] = area
    vehicle["wing_sizing_history"] = history
    return status, flags, vehicle, x


def evaluate(job):
    from regenerate_family_db import mission_tables

    sample, dst = job
    t0 = time.time()
    record = dict(family=sample["family"], id=sample["id"], x=sample["x"])
    try:
        info = network_data(sample["family"])
        status, flags, vehicle, x = size_aircraft(sample)
        record["x"] = x
        record["wing_sizing"] = vehicle["wing_sizing_history"]
        record["wing_sizing_converged"] = vehicle.get("wing_sizing_converged", True)
        issues = plausibility_issues(vehicle) if status == 0 or vehicle.get("doe_issues") else []
        out = dict(info, x=x, sample_x=sample["x"], sizing_status=status, sizing_flags=flags,
                   plausibility_issues=issues, vehicle=vehicle)
        approved = status == 0 and not issues
        if approved:
            tables, failures = mission_tables(vehicle, info)
            out.update(tables)
            out["mission_failures"] = failures
            record["mission_failures"] = len(failures)
        record.update(status=int(status), flags=[int(f) for f in flags], issues=issues, approved=approved)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst + ".tmp", "wb") as f:
            pickle.dump(out, f)
        os.replace(dst + ".tmp", dst)
    except Exception:
        record.update(error=traceback.format_exc(limit=4), approved=False)
    record["seconds"] = round(time.time() - t0)
    return record


def finalize(out_dir):
    import csv
    rows = []
    for family in FAMILIES:
        dst_dir = os.path.join(out_dir, "Family", family, "all_dictionaries")
        if os.path.isdir(dst_dir):
            shutil.rmtree(dst_dir)
        os.makedirs(dst_dir)
        files = sorted(glob.glob(os.path.join(out_dir, "samples", family, "*.pkl")),
                       key=lambda p: int(os.path.basename(p)[:-4]))
        n = 0
        for path in files:
            with open(path, "rb") as f:
                d = pickle.load(f)
            v = d["vehicle"]
            a = v["aircraft"]
            approved = d["sizing_status"] == 0 and not d["plausibility_issues"]
            if approved:
                n += 1
                shutil.copy(path, os.path.join(dst_dir, f"{n}.pkl"))
            rows.append(dict(family=family, sample=os.path.basename(path)[:-4], index=n if approved else "",
                             approved=approved, flags=d["sizing_flags"], issues=";".join(d["plausibility_issues"]),
                             pax=a["passenger_capacity"], range_nm=v["performance"]["range"],
                             engine=d["x"][9], MTOW=round(a["maximum_takeoff_weight"]),
                             OEW=round(a["operational_empty_weight"]), wing_area=round(v["wing"]["area"], 1),
                             wing_loading=round(a["maximum_takeoff_weight"]/v["wing"]["area"]),
                             thrust_to_weight=round(a.get("thrust_to_weight", float("nan")), 3),
                             fan_diameter=round(float(v["engine"].get("fan_diameter", float("nan"))), 3),
                             vertical_tail=round(v["vertical_tail"]["area"], 1),
                             mission_failures=len(d.get("mission_failures", [])),
                             wing_sized=bool(v.get("wing_sizing_history")),
                             wing_sizing_converged=v.get("wing_sizing_converged", True)
                             if v.get("wing_sizing_history") else ""))
        print(f"{family}: {n} aprovadas de {len(files)}")
    with open(os.path.join(out_dir, "doe_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def saved_as_approved(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["sizing_status"] == 0 and not d["plausibility_issues"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--samples", type=int, default=200, help="amostras por família")
    ap.add_argument("--pilot", type=int, default=0, help="só as N primeiras amostras de cada família")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--redo-rejected", action="store_true",
                    help="refaz as amostras já salvas que foram reprovadas (cópia da versão antiga em samples_reprovadas_antes)")
    args = ap.parse_args()

    if args.finalize:
        finalize(args.out)
        return

    jobs = []
    for family in args.families.split(","):
        samples = sample_family(family, args.samples)
        if args.pilot:
            # piloto espalhado pelo hipercubo: amostras igualmente espaçadas
            step = max(1, len(samples)//args.pilot)
            samples = samples[::step][:args.pilot]
        for s in samples:
            dst = os.path.join(args.out, "samples", family, f"{s['id']}.pkl")
            if not os.path.exists(dst):
                jobs.append((s, dst))
            elif args.redo_rejected and not saved_as_approved(dst):
                backup = os.path.join(args.out, "samples_reprovadas_antes", family, f"{s['id']}.pkl")
                os.makedirs(os.path.dirname(backup), exist_ok=True)
                if not os.path.exists(backup):
                    shutil.copy(dst, backup)
                jobs.append((s, dst))
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(jobs)} aeronaves a avaliar com {args.workers} processos", flush=True)
    with Pool(args.workers) as pool, open(os.path.join(args.out, "log.jsonl"), "a") as log:
        for k, rec in enumerate(pool.imap_unordered(evaluate, jobs), 1):
            log.write(json.dumps(rec) + "\n")
            log.flush()
            state = "ERRO" if "error" in rec else ("aprovada" if rec["approved"] else f"reprovada {rec.get('flags')} {rec.get('issues')}")
            print(f"[{k}/{len(jobs)}] {rec['family']} #{rec['id']} {rec['seconds']} s {state}", flush=True)


if __name__ == "__main__":
    main()
