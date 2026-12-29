"""
MDOAirB

Description:
    - Ruído nos três pontos de certificação: sobrevoo, lateral e aproximação

Reference:
    - 14 CFR Part 36 e Anexo 16, volume I, capítulos 3, 4 e 14

| Authors: Alejandro Rios
| Email: aarc.88@gmail.com
| Creation: January 2021
| Language  : Python 3.8 or >
| Aeronautical Institute of Technology - Airbus Brazil

"""
from datetime import datetime

import numpy as np

from framework.Noise.Noise_Smith.approach_profile import approach_profile
from framework.Noise.Noise_Smith.noise_airframe import airframe_geometry
from framework.Noise.Noise_Smith.noise_engine import engine_state, engine_states
from framework.Noise.Noise_Smith.noise_receiver import effective_noise, received_levels
from framework.Noise.Noise_Smith.takeoff_profile import TakeoffPerformance, takeoff_profile
from framework.utilities.logger import get_logger

log = get_logger(__file__.split('.')[0])


def select(path, mask):
    return {k: v[mask] if np.ndim(v) else v for k, v in path.items()}


def noise_calculation(vehicle, airport_departure=None, details=None):
    """
    Description:
        - Calcula o ruído de certificação do avião
    Inputs:
        - vehicle - dictionary containing aircraft parameters
        - airport_departure - não é usado: a certificação é ao nível do mar em
          atmosfera de referência. B-30: a temperatura do aeroporto era lida como
          desvio ISA. Fica na assinatura por compatibilidade.
        - details - dict opcional que recebe trajetórias e níveis por fonte
    Outputs:
        - takeoff_noise - sobrevoo [EPNdB]
        - sideline_noise - lateral [EPNdB]
        - landing_noise - aproximação [EPNdB]
        Turboélice: devolve nan nos três, porque não há modelo de ruído de hélice.
    """
    if vehicle['engine']['type'] != 0:
        log.warning('Noise: no propeller noise model, levels not computed')
        return np.nan, np.nan, np.nan
    start_time = datetime.now()
    noise = vehicle['noise']
    n_engines = vehicle['aircraft']['number_of_engines']
    geometry = airframe_geometry(vehicle)
    design = engine_state(0.0, 0.0, 1.0, vehicle)
    performance = TakeoffPerformance(vehicle)

    def evaluate(path, throttle, flap, microphone, lateral):
        states = engine_states(path['altitude'], path['speed'], throttle, vehicle)
        time, levels = received_levels(path, states, design, geometry, flap, microphone, lateral,
                                       noise['relative_humidity'], n_engines)
        return effective_noise(time, levels), dict(path=path, time=time, levels=levels, states=states)

    # A manete que dá cada fração da tração plena, para a tração reduzida
    throttles = np.linspace(0.5, 1.0, 11)
    fractions = np.array([engine_state(400.0, performance.climb_speed, z, vehicle)['thrust'] for z in throttles])
    fractions = fractions/fractions[-1]

    # ---- Sobrevoo: 6500 m do início da corrida ----
    # O requerente escolhe onde reduzir a tração; fica a posição de menor ruído.
    microphone = noise['takeoff_longitudinal_distance_mic']
    flyover = []
    for cutback in [None] + list(np.arange(microphone - 2500, microphone, 250.0)):
        path = takeoff_profile(performance, microphone + 4000, cutback)
        path = select(path, path['distance'] > microphone - 3500)
        throttle = np.interp(path['thrust']/path['full_thrust'], fractions, throttles)
        flyover.append(evaluate(path, throttle, performance.flap, microphone, 0.0) + (cutback,))
    takeoff_noise, takeoff_detail, cutback = min(flyover, key=lambda r: r[0])

    # ---- Lateral: maior nível a 450 m do eixo, com tração plena ----
    path = takeoff_profile(performance, 10000.0)
    states = engine_states(path['altitude'], path['speed'], np.ones(len(path['time'])), vehicle)
    lateral = noise['sideline_lateral_distance_mic']
    liftoff = path['distance'][np.argmax(path['altitude'] > 0)]

    def sideline(x):
        near = np.abs(path['distance'] - x) < 3000
        time, levels = received_levels(select(path, near), {k: v[near] for k, v in states.items()}, design,
                                       geometry, performance.flap, x, lateral, noise['relative_humidity'],
                                       n_engines)
        return effective_noise(time, levels), dict(time=time, levels=levels, microphone=x)
    coarse = np.arange(liftoff, liftoff + 5000, 500.0)
    best = coarse[np.argmax([sideline(x)[0] for x in coarse])]
    sideline_noise, sideline_detail = max((sideline(x) for x in np.arange(best - 400, best + 401, 100.0)),
                                          key=lambda r: r[0])

    # ---- Aproximação: 2000 m antes da cabeceira ----
    path = approach_profile(vehicle)
    landing_noise, landing_detail = evaluate(path, path['throttle'], vehicle['wing']['flap_deflection_landing'],
                                             -noise['landing_longitudinal_distance_mic'], 0.0)

    if details is not None:
        details.update(flyover=takeoff_detail, sideline=sideline_detail, approach=landing_detail,
                       cutback_distance=cutback, performance=performance, design=design)
    log.info('Noise [EPNdB]: flyover {:.1f}, lateral {:.1f}, approach {:.1f} ({})'.format(
        takeoff_noise, sideline_noise, landing_noise, datetime.now() - start_time))
    return takeoff_noise, sideline_noise, landing_noise
