"""Mede o efeito de cada correção num ponto do Caso 3 (lucro x CO2).

Passos:
  1. regen: recalcula, com o código atual da missão, o DOC, o combustível, o
     tempo e o SAR de cada par de aeroportos das 3 aeronaves do indivíduo. A
     geometria e os pesos de cada aeronave continuam os do banco da tese, para
     isolar o efeito da missão.
  2. eval: roda a função objetivo da família (rede + CO2) com esses dados.

Uso, a partir de framework/:
  python ../reproducibility/effect_harness.py regen  OUT 57 4 60
  python ../reproducibility/effect_harness.py eval   OUT 57 4 60
  python ../reproducibility/effect_harness.py stored OUT 57 4 60   # copia os dados da tese, sem recalcular
"""
import copy
import json
import os
import pickle
import shutil
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FAMILIES = ["40_to_100", "101_to_160", "161_to_220"]

_VEHICLE = None
_AIRPORTS = None


def _init(vehicle, airports):
    global _VEHICLE, _AIRPORTS
    _VEHICLE, _AIRPORTS = vehicle, airports


def _run_pair(task):
    from framework.Performance.Mission.mission import mission

    dep, arr, rng, rwy_to, rwy_ld = task
    a_dep, a_arr = _AIRPORTS[dep], _AIRPORTS[arr]
    try:
        out = mission(copy.deepcopy(_VEHICLE), a_dep, a_dep["runways"][rwy_to], a_arr, a_arr["runways"][rwy_ld], rng)
        return dep, arr, out, None
    except Exception as err:  # registra e segue; o par fica com DOC "infinito", como no DOE original
        return dep, arr, None, repr(err)


def regen(info, workers=4):
    info = copy.deepcopy(info)
    tasks = []
    for dep in info["DOC_ik"]:
        for arr in info["DOC_ik"][dep]:
            if 0 < info["DOC_ik"][dep][arr] < 1e9:
                d = info["demands"][dep][arr]
                tasks.append((dep, arr, info["distances"][dep][arr], d["takeoff_runway"], d["landing_runway"]))
    errors = []
    with Pool(workers, initializer=_init, initargs=(info["vehicle"], info["airports"])) as pool:
        for dep, arr, out, err in pool.imap_unordered(_run_pair, tasks):
            if err:
                errors.append((dep, arr, err))
                info["DOC_ik"][dep][arr] = 1e10
                continue
            fuel, t, doc, mach, pax, sar = out
            info["fuel_mass"][dep][arr] = fuel
            info["total_mission_flight_time"][dep][arr] = t
            info["DOC_nd"][dep][arr] = doc
            info["DOC_ik"][dep][arr] = int(doc * info["distances"][dep][arr])
            info["mach"][dep][arr] = mach
            info["passenger_capacity"][dep][arr] = pax
            info["SAR"][dep][arr] = sar
    return info, errors, len(tasks)


def _scratch_root(out_dir):
    """Diretório com links para o Database real, mas com Family próprio."""
    db = os.path.join(out_dir, "Database")
    os.makedirs(db, exist_ok=True)
    # a rede grava Test/optimization_solution01.csv relativo ao diretório atual
    os.makedirs(os.path.join(out_dir, "Test"), exist_ok=True)
    real_db = os.path.join(ROOT, "framework", "Database")
    for name in os.listdir(real_db):
        if name == "Family":
            continue
        link = os.path.join(db, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join(real_db, name), link)
    for fam in FAMILIES:
        os.makedirs(os.path.join(db, "Family", fam, "all_dictionaries"), exist_ok=True)
    return db


def main(argv):
    cmd, out_dir, idx = argv[0], os.path.abspath(argv[1]), [int(i) for i in argv[2:5]]
    db = _scratch_root(out_dir)
    src = os.path.join(ROOT, "framework", "Database", "Family")
    if cmd in ("regen", "stored"):
        report = {}
        for fam, i in zip(FAMILIES, idx):
            with open(os.path.join(src, fam, "all_dictionaries", f"{i}.pkl"), "rb") as f:
                info = pickle.load(f)
            t0 = time.time()
            if cmd == "regen":
                info, errors, n = regen(info)
                report[fam] = {"pairs": n, "errors": errors, "seconds": round(time.time() - t0)}
                print(fam, report[fam], flush=True)
            with open(os.path.join(db, "Family", fam, "all_dictionaries", f"{i}.pkl"), "wb") as f:
                pickle.dump(info, f)
        with open(os.path.join(out_dir, "regen_report.json"), "w") as f:
            json.dump(report, f, indent=1)
    elif cmd == "eval":
        os.chdir(out_dir)
        from framework.Database.Aircrafts.baseline_aircraft_parameters import initialize_aircraft_parameters
        from framework.Optimization.aircraft_family_multiobjective import objective_function

        # a função objetivo lê o JSON de entrada e o schema por caminho relativo
        t0 = time.time()
        profit, co2 = objective_function(initialize_aircraft_parameters(), idx)
        res = {"x": idx, "profit": float(profit), "co2_per_pax_km": float(co2), "seconds": round(time.time() - t0)}
        print("RESULT", json.dumps(res), flush=True)
        with open(os.path.join(out_dir, "eval_result.json"), "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main(sys.argv[1:])
