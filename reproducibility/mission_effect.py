"""Efeito das correções da missão numa amostra de rotas (Caso 3, indivíduo 57-4-60).

Uso (de dentro de framework/ da árvore a medir):
  python ../reproducibility/mission_effect.py SAIDA.json
Para cada uma das 3 aeronaves, escolhe 8 rotas espalhadas em distância e
recalcula combustível, tempo e DOC com o código desta árvore. Os valores
gravados no banco da tese vão junto, para comparação.
"""
import json
import os
import pickle
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FAMILIES = [("40_to_100", 57), ("101_to_160", 4), ("161_to_220", 60)]


def sample_routes(info, n=8):
    pairs = sorted(
        ((info["distances"][a][b], a, b) for a in info["DOC_ik"] for b in info["DOC_ik"][a]
         if 0 < info["DOC_ik"][a][b] < 1e9),
    )
    step = (len(pairs) - 1) / (n - 1)
    return [pairs[round(k * step)] for k in range(n)]


def run(task):
    from framework.Performance.Mission.mission import mission

    fam, idx, dist, a, b = task
    with open(f"Database/Family/{fam}/all_dictionaries/{idx}.pkl", "rb") as f:
        info = pickle.load(f)
    d = info["demands"][a][b]
    ap = info["airports"]
    stored = {"fuel": info["fuel_mass"][a][b], "time": info["total_mission_flight_time"][a][b], "doc": info["DOC_nd"][a][b]}
    try:
        fuel, t, doc, *_ = mission(info["vehicle"], ap[a], ap[a]["runways"][d["takeoff_runway"]], ap[b], ap[b]["runways"][d["landing_runway"]], dist)
        new = {"fuel": fuel, "time": t, "doc": doc}
    except Exception as err:
        new = {"error": repr(err)}
    return {"family": fam, "index": idx, "route": f"{a}-{b}", "distance_nm": dist, "stored": stored, "new": new}


if __name__ == "__main__":
    tasks = []
    for fam, idx in FAMILIES:
        with open(f"Database/Family/{fam}/all_dictionaries/{idx}.pkl", "rb") as f:
            info = pickle.load(f)
        tasks += [(fam, idx, dist, a, b) for dist, a, b in sample_routes(info)]
    with Pool(4) as pool:
        out = pool.map(run, tasks)
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1)
    print("done", len(out))
