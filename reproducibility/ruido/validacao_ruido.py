"""
Compara o modelo de ruído com os níveis certificados pela EASA. A partir de framework/:

    python ../reproducibility/ruido/validacao_ruido.py real       # motores e pesos reais (tabela 1)
    python ../reproducibility/ruido/validacao_ruido.py motores    # motores do banco no E195 (tabela 3)
    python ../reproducibility/ruido/validacao_ruido.py E195       # aeronave dimensionada (tabela 2)

A geometria vem do dimensionamento do próprio MDOAirB, guardado em um pickle no
diretório atual na primeira vez (`ruido_<aeronave>.pkl`).
"""
import copy
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from framework.Database.Aircrafts.baseline_aircraft_parameters import initialize_aircraft_parameters
from framework.Noise.Noise_Smith.noise_calculation import noise_calculation
from framework.Performance.Engine import engine_performance
from framework.Sizing.airplane_sizing_check import NOISE_MODEL_BIAS, airplane_sizing, cumulative_noise_limit

DESIGNS = {'E175': [72.7, 93, 30, 23.5, -3, 38, 78, 4, 2000, 10],
           'E195': [92.5, 89, 30, 23.5, -3, 38, 108, 4, 2300, 10],
           'A320': [122.6, 95, 24, 25, -3, 37, 150, 6, 3000, 10]}
# Empuxo estático [N], razão de diluição, razão de pressão total e diâmetro do fan [m].
# Origem de cada valor em VALIDACAO_RUIDO.md.
ENGINES = {'CF34-8E5': (63.4e3, 5.0, 28.5, 1.17),
           'CF34-10E5': (81.4e3, 5.4, 29.0, 1.346),
           'CFM56-5B4': (120.1e3, 5.7, 27.1, 1.735)}
# Geometria, motor, MTOW e MLW [kg], níveis certificados: sobrevoo, lateral, aproximação [EPNdB]
CERTIFIED = {'E170': ('E175', 'CF34-8E5', 37200, 32800, (84.1, 92.3, 94.9)),
             'E175': ('E175', 'CF34-8E5', 38790, 34000, (84.4, 91.9, 95.0)),
             'E190': ('E195', 'CF34-10E5', 50300, 43000, (85.6, 91.8, 92.4)),
             'E195': ('E195', 'CF34-10E5', 50790, 45000, (86.5, 91.8, 92.8)),
             'A320': ('A320', 'CFM56-5B4', 77000, 64500, (85.3, 92.9, 94.2))}
JET_VELOCITY_RATIO = 0.75  # bypass/núcleo; fixa a divisão de energia que os dados públicos não dão


def sized(name):
    path = f'ruido_{name}.pkl'
    if not os.path.exists(path):
        with open(path + '.tmp', 'wb') as f:
            pickle.dump(airplane_sizing(initialize_aircraft_parameters(), DESIGNS[name])[2], f)
        os.replace(path + '.tmp', path)
    with open(path, 'rb') as f:
        return pickle.load(f)


def static_run(engine):
    engine = dict(engine, fan_rotation_ref=4952, compressor_rotation_ref=14950)
    thrust = float(engine_performance.turbofan(0, 0.0, 1.0, {'engine': engine})[0])
    return thrust, engine['gas_exit_speeds']


def engine_cycle(name):
    """Razão de pressão do fan e TIT que dão o empuxo real com a razão de velocidades escolhida."""
    thrust, bypass, pressure_ratio, diameter = ENGINES[name]
    best = None
    for fan_pressure_ratio in np.arange(1.40, 1.90, 0.01):
        def engine(tit):
            return dict(fan_diameter=diameter, bypass=bypass, fan_pressure_ratio=fan_pressure_ratio,
                        compressor_pressure_ratio=pressure_ratio, turbine_inlet_temperature=tit)
        points = []
        for tit in range(1200, 2100, 20):
            try:
                points.append((tit, static_run(engine(tit))[0] - thrust))
            except Exception:  # ciclo inviável neste ponto
                continue
        bracket = [(a[0], b[0]) for a, b in zip(points, points[1:]) if a[1] <= 0 < b[1]]
        if not bracket:
            continue
        result = engine(brentq(lambda tit: static_run(engine(tit))[0] - thrust, *bracket[0]))
        speeds = static_run(result)[1]
        error = abs(speeds[1]/speeds[0] - JET_VELOCITY_RATIO)
        if best is None or error < best[0]:
            best = error, result
    return best[1]


def noise_with(vehicle, engine):
    vehicle = copy.deepcopy(vehicle)
    vehicle['engine'].update(engine, diameter=engine['fan_diameter']/0.98)
    return np.array(noise_calculation(vehicle), dtype=float)


def real_case(name):
    base, engine, mtow, mlw, _ = CERTIFIED[name]
    vehicle = sized(base)
    vehicle['aircraft'].update(maximum_takeoff_weight=mtow, maximum_landing_weight=mlw)
    return noise_with(vehicle, engine_cycle(engine))


def deck_case(row):
    """Motor do banco com o diâmetro ajustado ao empuxo do E195 real."""
    _, bypass, fan_pressure_ratio, pressure_ratio, tit = row
    engine = dict(fan_diameter=1.0, bypass=bypass, fan_pressure_ratio=fan_pressure_ratio,
                  compressor_pressure_ratio=pressure_ratio, turbine_inlet_temperature=tit)
    try:
        engine['fan_diameter'] = np.sqrt(ENGINES['CF34-10E5'][0]/static_run(engine)[0])
        speeds = static_run(engine)[1]
    except Exception as error:
        return row, None, repr(error)
    vehicle = sized('E195')
    vehicle['aircraft'].update(maximum_takeoff_weight=50790, maximum_landing_weight=45000)
    return row, speeds[:2], noise_with(vehicle, engine)


if __name__ == '__main__':
    mode = sys.argv[1]
    with ProcessPoolExecutor(int(os.environ.get('PROCS', '4'))) as pool:
        if mode == 'real':
            list(pool.map(sized, DESIGNS))
            differences = []
            for name, level in zip(CERTIFIED, pool.map(real_case, CERTIFIED)):
                differences.append(level - CERTIFIED[name][4])
                print(name, 'modelo', level.round(1), 'certificado', CERTIFIED[name][4],
                      'diferença', differences[-1].round(1), 'soma %.1f' % differences[-1].sum())
            differences = np.array(differences)
            print('média', differences.mean(0).round(2), 'desvio', differences.std(0, ddof=1).round(2),
                  'soma %.1f, desvio %.1f' % (differences.sum(1).mean(), differences.sum(1).std(ddof=1)))
        elif mode == 'motores':
            sized('E195')
            deck = pd.read_pickle('Performance/Engine/Deck/engines.pkl').iloc[:45]
            rows = [(i, *map(float, r)) for i, r in enumerate(deck[['BPR', 'FPR', 'OPR', 'TIT (K)']].values)]
            for row, speeds, level in pool.map(deck_case, rows):
                if speeds is None:
                    print('motor', row[0], 'sem resultado', level)
                else:
                    print('motor %d BPR %.1f FPR %.2f V %.0f/%.0f m/s' % (row[0], row[1], row[2], *speeds),
                          level.round(1), 'soma sem viés %.1f' % (level.sum() - sum(NOISE_MODEL_BIAS)))
            print('limites: Capítulo 4 %.1f, Capítulo 14 %.1f' % tuple(cumulative_noise_limit(50790, c) for c in (4, 14)))
        else:
            aircraft = sized(mode)['aircraft']
            print(mode, 'MTOW %.0f' % aircraft['maximum_takeoff_weight'], np.round(aircraft['noise_levels'], 1),
                  'soma sem viés %.1f' % aircraft['noise_cumulative'], 'Capítulo 4 %.1f, Capítulo 14 %.1f' % tuple(
                      cumulative_noise_limit(aircraft['maximum_takeoff_weight'], c) for c in (4, 14)))
