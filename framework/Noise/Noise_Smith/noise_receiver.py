"""
MDOAirB

Description:
    - Propaga o ruído da trajetória até um microfone e calcula o EPNL

Reference:
    - Absorção: SAE ARP 866A
    - Atenuação lateral: SAE AIR 5662, usada nos modelos de ruído de aeroporto

| Authors: Alejandro Rios
| Email: aarc.88@gmail.com
| Creation: January 2021
| Language  : Python 3.8 or >
| Aeronautical Institute of Technology - Airbus Brazil

"""
import numpy as np

from framework.Noise.Noise_Smith.atmospheric_attenuation import atmospheric_attenuation
from framework.Noise.Noise_Smith.noise_airframe import noise_airframe
from framework.Noise.Noise_Smith.noise_engine import FREQUENCIES, ambient, noise_engine
from framework.Noise.Noise_Smith.noise_levels import calculate_EPNdB, calculate_PNLT

MICROPHONE_HEIGHT = 1.2     # [m]
# As fontes são de campo livre. O microfone a 1,2 m do chão também recebe a onda
# refletida; somada em energia, ela dobra a intensidade.
GROUND_REFLECTION = 3.0     # [dB]
AMBIENT_TEMPERATURE = 298.15    # [K], atmosfera de referência da certificação: ISA + 10


def lateral_attenuation(lateral, elevation):
    """Atenuação lateral [dB]: lateral em metros, elevação em graus."""
    ground = np.where(lateral <= 914, 11.83*(1 - np.exp(-0.00274*lateral)), 10.86)
    refraction = np.where(elevation <= 50, 1.137 - 0.0229*elevation + 9.72*np.exp(-0.142*elevation), 0)
    return ground*refraction/10.86


def received_levels(path, states, design, geometry, flap_deflection, microphone, lateral, humidity, n_engines):
    """
    Description:
        - SPL de cada fonte no microfone, já com todos os motores
    Outputs:
        - time - instante de chegada do som [s]
        - levels - dict de SPL [dB], tempo x frequência
    """
    # vetor avião -> microfone e direção de voo; o ângulo de emissão sai do
    # produto escalar. B-73: na decolagem o ângulo estava invertido (frente e trás).
    dx = microphone - path['distance']
    dz = MICROPHONE_HEIGHT - path['altitude']
    R = np.maximum(np.sqrt(dx**2 + dz**2 + lateral**2), 1.0)
    cos_theta = (dx*np.cos(path['gamma']) + dz*np.sin(path['gamma']))/R
    theta = np.degrees(np.arccos(np.clip(cos_theta, -1, 1)))
    phi = np.degrees(np.arctan2(lateral, np.maximum(-dz, 1e-3)))
    elevation = np.degrees(np.arcsin(np.clip(-dz/R, 0, 1)))

    levels = {name: spl + 10*np.log10(n_engines)
              for name, spl in noise_engine(states, design, theta).items()}
    levels.update(noise_airframe(geometry, path['altitude'], path['speed'], theta, phi,
                                 flap_deflection, path['gear_down']))
    absorption = atmospheric_attenuation(AMBIENT_TEMPERATURE, {'relative_humidity': humidity}, 100.0,
                                         FREQUENCIES)[1]
    loss = 20*np.log10(R)[:, None] + absorption*R[:, None]/100 - GROUND_REFLECTION
    if lateral > 0:
        loss = loss + lateral_attenuation(lateral, elevation)[:, None]
    return path['time'] + R/ambient(0)[4], {k: v - loss for k, v in levels.items()}


def effective_noise(time, levels):
    """EPNL [EPNdB] da soma das fontes."""
    total = 10*np.log10(sum(10**(0.1*v) for v in levels.values()))
    return calculate_EPNdB(time, calculate_PNLT(np.maximum(total, 0)))
