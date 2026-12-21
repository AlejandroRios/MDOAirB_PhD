"""Regenera o banco de aeronaves da família (Caso 3) com o código atual.

Para cada arquivo Database/Family/<família>/all_dictionaries/<i>.pkl da tese:
  1. recupera as variáveis de projeto x da aeronave gravada (as 9 geométricas
     e o índice do motor no deck, conferido por BPR, FPR e TIT);
  2. redimensiona a aeronave (airplane_sizing) com o código atual;
  3. recalcula as missões de todos os pares com demanda e dentro do alcance;
  4. grava o novo dicionário em OUT/Family/<família>/all_dictionaries/<i>.pkl.

É retomável: arquivos já gerados são pulados. Erros vão para OUT/errors.jsonl.

Uso, a partir de framework/:
  python ../reproducibility/regenerate_family_db.py OUT [--workers N] [--only 40_to_100:57,101_to_160:4]
"""
import argparse
import copy
import glob
import json
import os
import pickle
import sys
import time
import traceback
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FAMILIES = ["40_to_100", "101_to_160", "161_to_220"]
TURBOPROP_INDEX = 45  # x[9] > 44 seleciona o turboélice PW120


def recover_design_variables(vehicle, engine_deck):
    wing, aircraft = vehicle["wing"], vehicle["aircraft"]
    x = [
        wing["area"],
        wing["aspect_ratio"] * 10,
        wing["taper_ratio"] * 100,
        wing["sweep_c_4"],
        wing["twist"],
        wing["semi_span_kink"] * 100,
        aircraft["passenger_capacity"],
        vehicle["fuselage"]["seat_abreast_number"],
        vehicle["performance"]["range"],
    ]
    eng = vehicle["engine"]
    if eng["type"] == 0:
        dist = ((engine_deck["BPR"] - eng["bypass"]).abs()
                + (engine_deck["FPR"] - eng["fan_pressure_ratio"]).abs()
                + (engine_deck["TIT (K)"] - eng["turbine_inlet_temperature"]).abs() / 1000)
        if dist.min() > 1e-6:
            raise ValueError("motor não encontrado no deck")
        x.append(int(dist.idxmin()))
    else:
        x.append(TURBOPROP_INDEX)
    return x


def mission_tables(vehicle, info):
    from framework.Performance.Mission.mission import mission

    airports, distances, demands = info["airports"], info["distances"], info["demands"]
    keys = list(airports)
    names = ["DOC_ik", "DOC_nd", "fuel_mass", "total_mission_flight_time", "mach", "passenger_capacity", "SAR"]
    tables = {n: {a: {b: 0 for b in keys} for a in keys} for n in names}
    failures = []
    for a in keys:
        for b in keys:
            if a == b or demands[a][b]["demand"] <= 0:
                continue
            rng = distances[a][b]
            if rng > vehicle["performance"]["range"]:
                tables["DOC_ik"][a][b] = 1e10
                continue
            d = demands[a][b]
            try:
                fuel, t, doc, mach, pax, sar = mission(
                    copy.deepcopy(vehicle), airports[a], airports[a]["runways"][d["takeoff_runway"]],
                    airports[b], airports[b]["runways"][d["landing_runway"]], rng)
            except Exception as err:
                tables["DOC_ik"][a][b] = 1e10
                failures.append(f"{a}-{b}: {err!r}")
                continue
            tables["DOC_nd"][a][b] = doc
            tables["DOC_ik"][a][b] = int(doc * rng)
            tables["fuel_mass"][a][b] = fuel
            tables["total_mission_flight_time"][a][b] = t
            tables["mach"][a][b] = mach
            tables["passenger_capacity"][a][b] = pax
            tables["SAR"][a][b] = sar
    return tables, failures


def regenerate_one(job):
    import pandas as pd
    from framework.Database.Aircrafts.baseline_aircraft_parameters import initialize_aircraft_parameters
    from framework.Sizing.airplane_sizing_check import airplane_sizing

    src, dst = job
    t0 = time.time()
    try:
        with open(src, "rb") as f:
            info = pickle.load(f)
        deck = pd.read_pickle("Performance/Engine/Deck/engines.pkl")
        x = recover_design_variables(info["vehicle"], deck)
        vehicle = initialize_aircraft_parameters()
        status, flags, vehicle = airplane_sizing(vehicle, x)
        out = {k: info[k] for k in ("airports", "distances", "demands")}
        out.update({"x": x, "sizing_status": status, "sizing_flags": flags, "vehicle": vehicle})
        if status == 0:
            tables, failures = mission_tables(vehicle, info)
            out.update(tables)
        else:
            failures = ["dimensionamento não passou nas verificações"]
        out["mission_failures"] = failures
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst + ".tmp", "wb") as f:
            pickle.dump(out, f)
        os.replace(dst + ".tmp", dst)
        return {"file": dst, "status": int(status), "failures": len(failures), "seconds": round(time.time() - t0)}
    except Exception:
        return {"file": dst, "error": traceback.format_exc(limit=3), "seconds": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", default="", help="lista família:índice separada por vírgulas")
    args = ap.parse_args()

    jobs = []
    wanted = {tuple(s.split(":")) for s in args.only.split(",") if s}
    for fam in FAMILIES:
        for src in sorted(glob.glob(f"Database/Family/{fam}/all_dictionaries/*.pkl")):
            idx = os.path.basename(src)[:-4]
            if wanted and (fam, idx) not in wanted:
                continue
            dst = os.path.join(args.out, "Family", fam, "all_dictionaries", f"{idx}.pkl")
            if not os.path.exists(dst):
                jobs.append((src, dst))
    print(f"{len(jobs)} aeronaves a gerar com {args.workers} processos", flush=True)
    os.makedirs(args.out, exist_ok=True)
    with Pool(args.workers) as pool, open(os.path.join(args.out, "log.jsonl"), "a") as log:
        for k, res in enumerate(pool.imap_unordered(regenerate_one, jobs), 1):
            log.write(json.dumps(res) + "\n")
            log.flush()
            print(f"[{k}/{len(jobs)}] {res.get('file')} {res.get('seconds')} s"
                  + (" ERRO" if "error" in res else f" falhas={res['failures']}"), flush=True)


if __name__ == "__main__":
    main()
