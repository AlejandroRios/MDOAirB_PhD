"""
Calcula o ruído das aeronaves aprovadas de um banco pronto, só como informação:
não altera o banco nem reprova aeronave. A partir de framework/:

    python ../reproducibility/ruido/ruido_banco.py OUT --workers 6

OUT é o diretório de generate_family_doe.py, depois do --finalize. O resultado vai
para OUT/ruido.csv, com o mesmo `index` de OUT/Family/<família>/all_dictionaries,
que é o usado pela otimização. `soma_sem_vies` desconta o viés médio do modelo; o
erro que sobra tem desvio de 4,3 EPNdB (VALIDACAO_RUIDO.md). Turboélice fica vazio.
"""
import argparse
import csv
import glob
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from framework.Noise.Noise_Smith.noise_calculation import noise_calculation
from framework.Sizing.airplane_sizing_check import NOISE_MODEL_BIAS, cumulative_noise_limit

FIELDS = ['family', 'index', 'MTOW', 'sobrevoo', 'lateral', 'aproximacao', 'soma_sem_vies',
          'margem_capitulo4', 'margem_capitulo14', 'observacao']


def evaluate(path):
    family = os.path.basename(os.path.dirname(os.path.dirname(path)))
    row = dict(family=family, index=int(os.path.basename(path)[:-4]))
    try:
        with open(path, 'rb') as f:
            vehicle = pickle.load(f)['vehicle']
        mtow = vehicle['aircraft']['maximum_takeoff_weight']
        row['MTOW'] = round(mtow)
        if vehicle['engine']['type'] != 0:
            row['observacao'] = 'turboélice: sem modelo de hélice'
            return row
        levels = np.array(noise_calculation(vehicle), dtype=float)
        if not np.isfinite(levels).all():
            raise ValueError(f'nível não finito: {levels}')
        total = levels.sum() - sum(NOISE_MODEL_BIAS)
        row.update(zip(FIELDS[3:6], levels.round(1)))
        row.update(soma_sem_vies=round(total, 1),
                   margem_capitulo4=round(cumulative_noise_limit(mtow, 4) - total, 1),
                   margem_capitulo14=round(cumulative_noise_limit(mtow, 14) - total, 1))
    except Exception as error:
        row['observacao'] = f'ERRO: {error!r}'
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    args = parser.parse_args()
    paths = glob.glob(os.path.join(args.out, 'Family', '*', 'all_dictionaries', '*.pkl'))
    if not paths:
        sys.exit(f'nenhuma aeronave em {args.out}/Family; rode antes o --finalize')
    with Pool(args.workers) as pool:
        rows = sorted(pool.imap_unordered(evaluate, paths), key=lambda r: (r['family'], r['index']))
    destination = os.path.join(args.out, 'ruido.csv')
    with open(destination + '.tmp', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(destination + '.tmp', destination)
    for family in sorted({r['family'] for r in rows}):
        group = [r for r in rows if r['family'] == family]
        jets = [r for r in group if 'soma_sem_vies' in r]
        errors = sum(r.get('observacao', '').startswith('ERRO') for r in group)
        print(f"{family}: {len(group)} aeronaves, {len(jets)} com ruído, {errors} com erro; dentro do Capítulo 4: "
              f"{sum(r['margem_capitulo4'] >= 0 for r in jets)}, do Capítulo 14: {sum(r['margem_capitulo14'] >= 0 for r in jets)}")


if __name__ == '__main__':
    main()
