"""
MDOAirB

Description:
    - Trajetória de aproximação usada no cálculo de ruído

Reference:
    - 14 CFR Part 36, B36.7(c) (Anexo 16, volume I, 3.6.3): 3 graus, VREF + 10 kt

| Authors: Alejandro Rios
| Email: aarc.88@gmail.com
| Creation: January 2021
| Language  : Python 3.8 or >
| Aeronautical Institute of Technology - Airbus Brazil

"""
import numpy as np
from scipy.optimize import brentq

from framework.Noise.Noise_Smith.noise_engine import ambient, engine_state
from framework.Noise.Noise_Smith.takeoff_profile import GRAVITY, KT_TO_MS, drag_coefficient

VREF_TO_STALL = 1.23        # CS-25.125
THRESHOLD_HEIGHT = 15.24    # 50 ft [m]


def approach_profile(vehicle, start=6000.0, dt=0.5):
    """
    Description:
        - Aproximação estabilizada com flap de pouso e trem baixado. B-73: o CL
          estava sem a gravidade (0,23 em vez de ~1,6), a tração exigida saía do
          tamanho da de decolagem e nem era usada no ruído.
    Inputs:
        - vehicle - dictionary containing aircraft parameters
        - start - distância inicial até a cabeceira [m]
    Outputs:
        - dict de vetores: time, distance (até a cabeceira, negativa antes dela), altitude,
          speed, gamma [rad], throttle, gear_down
    """
    aircraft, wing = vehicle['aircraft'], vehicle['wing']
    gamma = np.radians(vehicle['noise']['landing_gamma'])
    weight = aircraft['maximum_landing_weight']*GRAVITY
    _, _, rho, _, c = ambient(120.0)
    speed = VREF_TO_STALL*np.sqrt(2*weight/(rho*wing['area']*aircraft['CL_maximum_landing'])) + 10*KT_TO_MS
    q = 0.5*rho*speed**2*wing['area']
    CD = drag_coefficient(vehicle, weight*np.cos(gamma)/q, speed/c, 120.0, wing['flap_deflection_landing'], True)
    thrust = (q*CD + weight*np.sin(gamma))/aircraft['number_of_engines']

    def error(throttle):
        return engine_state(120.0, speed, throttle, vehicle)['thrust'] - thrust
    low, high = 0.45, 1.0
    if error(low) >= 0:
        throttle = low
    elif error(high) <= 0:
        throttle = high
    else:
        throttle = brentq(error, low, high, xtol=1e-4)

    distance = np.arange(-start, 0, speed*np.cos(gamma)*dt)
    n = len(distance)
    return dict(time=np.arange(n)*dt, distance=distance,
                altitude=THRESHOLD_HEIGHT + distance*np.tan(gamma), speed=np.full(n, speed),
                gamma=np.full(n, gamma), throttle=np.full(n, throttle), gear_down=np.ones(n),
                thrust=np.full(n, thrust), CD=CD, CL=weight*np.cos(gamma)/q)
