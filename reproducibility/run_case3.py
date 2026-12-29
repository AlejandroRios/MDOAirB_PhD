"""Reotimização do Caso 3 (família de 3 aeronaves, lucro x CO2) com um banco novo.

Mesmo NSGA-II da tese (Optimization/main_parallel_pymoo_family_multiobj.py:
pymoo 0.5, população 42, 50 gerações, cruzamento e mutação inteiros com
eta 3, semente 1), com estas diferenças:
  * o banco de aeronaves vem de --db (ex.: ../regen_doe_v1/Family), e os
    limites das variáveis saem do número de aeronaves em cada família;
  * o modelo de receita vem de --revenue (fixed: US$ 120 por passageiro;
    distance: função da distância, ver Economics/revenue.py);
  * cada avaliação vai para OUT/evals.jsonl. Rodar de novo o mesmo comando
    reaproveita as avaliações salvas e, com a mesma semente, refaz o mesmo
    caminho até o ponto em que parou (retomável);
  * avaliações repetidas do mesmo trio não rodam o MILP de novo.

A partir de framework/:
  python ../reproducibility/run_case3.py ../caso3_fixed --db ../regen_doe_v1/Family --revenue fixed --workers 6
  python ../reproducibility/run_case3.py ../caso3_distance --db ../regen_doe_v1/Family --revenue distance --workers 6

Saídas em OUT: evals.jsonl, generations.jsonl (população e frente de cada
geração), pareto.csv e all_evaluations.csv.
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

FAMILIES = ("40_to_100", "101_to_160", "161_to_220")
# Avaliação sem solução viável: lucro 0 e CO2 alto, para ficar fora da frente
INFEASIBLE_CO2 = 1.0


def family_sizes(db):
    sizes = []
    for family in FAMILIES:
        files = glob.glob(os.path.join(db, family, "all_dictionaries", "*.pkl"))
        ids = sorted(int(os.path.basename(p)[:-4]) for p in files)
        if not ids or ids != list(range(1, len(ids) + 1)):
            raise SystemExit(f"{family}: esperava 1..N.pkl em {db}")
        sizes.append(len(ids))
    return sizes


def evaluate(x):
    sys.path.insert(0, "..")
    from framework.Database.Aircrafts.baseline_aircraft_parameters import initialize_aircraft_parameters
    from framework.Optimization.aircraft_family_multiobjective import objective_function

    t0 = time.time()
    record = dict(x=[int(v) for v in x])
    try:
        profit, co2 = objective_function(initialize_aircraft_parameters(), [int(v) for v in x])
        record.update(profit=float(profit), co2=float(co2))
    except Exception as e:  # o objetivo já captura quase tudo; isto é a última rede
        record.update(profit=0.0, co2=float("inf"), error=repr(e)[:300])
    record["seconds"] = round(time.time() - t0, 1)
    return record


def objectives(record):
    co2 = record["co2"]
    if record["profit"] <= 0 or not np.isfinite(co2):
        return [-max(record["profit"], 0.0), INFEASIBLE_CO2]
    return [-record["profit"], co2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--db", required=True, help="pasta Family com <família>/all_dictionaries/1..N.pkl")
    ap.add_argument("--revenue", choices=("fixed", "distance"), required=True)
    ap.add_argument("--pop", type=int, default=42)
    ap.add_argument("--gen", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--milp-time", type=int, default=360, help="tempo máximo do MILP por avaliação [s]")
    args = ap.parse_args()

    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.factory import get_crossover, get_mutation, get_sampling
    from pymoo.operators.mixed_variable_operator import (MixedVariableCrossover, MixedVariableMutation,
                                                         MixedVariableSampling)
    from pymoo.optimize import minimize

    db = os.path.abspath(args.db)
    os.environ["MDOAIRB_FAMILY_DB"] = db
    os.environ["MDOAIRB_REVENUE_MODEL"] = args.revenue
    os.environ["MDOAIRB_MILP_TIME_LIMIT"] = str(args.milp_time)
    sizes = family_sizes(db)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(dict(vars(args), db=db, sizes=sizes), f, indent=1)

    evals_path = os.path.join(args.out, "evals.jsonl")
    cache = {}
    if os.path.exists(evals_path):
        with open(evals_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    cache[tuple(r["x"])] = r
    print(f"famílias com {sizes} aeronaves; {len(cache)} avaliações já salvas; receita {args.revenue}", flush=True)

    pool = Pool(args.workers)
    log = open(evals_path, "a")

    class Case3(Problem):
        def __init__(self):
            super().__init__(n_var=3, n_obj=2, n_constr=0, xl=np.ones(3), xu=np.array(sizes), type_var=int)

        def _evaluate(self, X, out, *a, **k):
            keys = [tuple(int(round(v)) for v in x) for x in X]
            todo = sorted({key for key in keys if key not in cache})
            for r in pool.imap_unordered(evaluate, todo):
                cache[tuple(r["x"])] = r
                log.write(json.dumps(r) + "\n")
                log.flush()
                print(f"  {r['x']} lucro {r['profit']:.0f} CO2 {r['co2']:.3g} ({r['seconds']} s)", flush=True)
            out["F"] = np.array([objectives(cache[key]) for key in keys])

    mask = ["int", "int", "int"]
    algorithm = NSGA2(
        pop_size=args.pop,
        sampling=MixedVariableSampling(mask, {"int": get_sampling("int_random")}),
        crossover=MixedVariableCrossover(mask, {"int": get_crossover("int_sbx", prob=1.0, eta=3.0)}),
        mutation=MixedVariableMutation(mask, {"int": get_mutation("int_pm", eta=3.0)}),
        eliminate_duplicates=True)

    generations = open(os.path.join(args.out, "generations.jsonl"), "w")

    def callback(alg):
        pop, opt = alg.pop, alg.opt
        generations.write(json.dumps(dict(
            gen=alg.n_gen, evals=len(cache),
            pop=[[int(v) for v in x] for x in pop.get("X")],
            front=[dict(x=[int(v) for v in x], profit=-float(fv[0]), co2=float(fv[1]))
                   for x, fv in zip(opt.get("X"), opt.get("F"))])) + "\n")
        generations.flush()
        best = max(-float(fv[0]) for fv in opt.get("F"))
        print(f"geração {alg.n_gen}/{args.gen}: {len(opt)} na frente, maior lucro {best:.0f}, "
              f"{len(cache)} trios avaliados", flush=True)

    res = minimize(Case3(), algorithm, ("n_gen", args.gen), seed=args.seed, callback=callback, verbose=False)
    pool.close()

    import csv
    with open(os.path.join(args.out, "pareto.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["acft_40_to_100", "acft_101_to_160", "acft_161_to_220", "profit_usd", "co2_kg_per_pax_km"])
        for x, fv in sorted(zip(res.X.tolist(), res.F.tolist()), key=lambda t: t[1][0]):
            w.writerow([int(v) for v in x] + [-fv[0], fv[1]])
    with open(os.path.join(args.out, "all_evaluations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["acft_40_to_100", "acft_101_to_160", "acft_161_to_220", "profit_usd", "co2_kg_per_pax_km",
                    "seconds", "error"])
        for r in cache.values():
            w.writerow(r["x"] + [r["profit"], r["co2"], r["seconds"], r.get("error", "")])
    print(f"fim: {len(res.X)} soluções na frente, {len(cache)} trios avaliados", flush=True)


if __name__ == "__main__":
    main()
