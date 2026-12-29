"""
MDOAirB

Description:
    - Converte histórias de SPL em PNL, PNLT e EPNL

Reference:
    - 14 CFR Part 36, Apêndice A (equivale ao Anexo 16, volume I, apêndice 2)

| Authors: Alejandro Rios
| Email: aarc.88@gmail.com
| Creation: January 2021
| Language  : Python 3.8 or >
| Aeronautical Institute of Technology - Airbus Brazil

"""
import numpy as np

# Tabela A36-3
SPLa = np.array([91.00, 85.90, 87.30, 79.90, 79.80, 76.00, 74.00, 74.90, 94.60, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, 44.30, 50.70])
SPLb = np.array([64.00, 60.00, 56.00, 53.00, 51.00, 48.00, 46.00, 44.00, 42.00, 40.00, 40.00, 40.00, 40.00, 40.00, 38.00, 34.00, 32.00, 30.00, 29.00, 29.00, 30.00, 31.00, 37.00, 41.00])
SPLc = np.array([52.00, 51.00, 49.00, 47.00, 46.00, 45.00, 43.00, 42.00, 41.00, 40.00, 40.00, 40.00, 40.00, 40.00, 38.00, 34.00, 32.00, 30.00, 29.00, 29.00, 30.00, 31.00, 34.00, 37.00])
SPLd = np.array([49.00, 44.00, 39.00, 34.00, 30.00, 27.00, 24.00, 21.00, 18.00, 16.00, 16.00, 16.00, 16.00, 16.00, 15.00, 12.00, 09.00, 05.00, 04.00, 05.00, 06.00, 10.00, 17.00, 21.00])
SPLe = np.array([55.00, 51.00, 46.00, 42.00, 39.00, 36.00, 33.00, 30.00, 27.00, 25.00, 25.00, 25.00, 25.00, 25.00, 23.00, 21.00, 18.00, 15.00, 14.00, 14.00, 15.00, 17.00, 23.00, 29.00])
Mb = np.array([0.043478, 0.040570, 0.036831, 0.036831, 0.035336, 0.033333, 0.033333, 0.032051, 0.030675, 0.030103, 0.030103, 0.030103, 0.030103, 0.030103, 0.030103, 0.029960, 0.029960, 0.029960, 0.029960, 0.029960, 0.029960, 0.029960, 0.042285, 0.042285])
Mc = np.array([0.030103, 0.030103, 0.030103, 0.030103, 0.030103, 0.030103, 0.030103, 0.030103, 0.030103, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.029960, 0.029960])
Md = np.array([0.079520, 0.068160, 0.068160, 0.059640, 0.053103, 0.053103, 0.053103, 0.053103, 0.053103, 0.053103, 0.053103, 0.053103, 0.053103, 0.053103, 0.059640, 0.053103, 0.053103, 0.047712, 0.047712, 0.053103, 0.053103, 0.068160, 0.079520, 0.059640])
Me = np.array([0.058098, 0.058098, 0.052288, 0.047534, 0.043573, 0.043573, 0.040221, 0.037349, 0.034859, 0.034859, 0.034859, 0.034859, 0.034859, 0.034859, 0.034859, 0.040221, 0.037349, 0.034859, 0.034859, 0.034859, 0.034859, 0.037349, 0.037349, 0.043573])


def calculate_NOY(SPL):
    """Ruidosidade percebida [noy] de cada banda; SPL é tempo x 24 bandas."""
    SPL = np.asarray(SPL, dtype=float)
    return np.select(
        [SPL >= SPLa, SPL >= SPLb, SPL >= SPLe, SPL >= SPLd],
        [10**(Mc*(SPL - SPLc)), 10**(Mb*(SPL - SPLb)), 0.3*10**(Me*(SPL - SPLe)), 0.1*10**(Md*(SPL - SPLd))], 0.0)


def calculate_PNL(NOY):
    """
    Perceived noise level [PNdB]. B-73: sem nenhuma banda audível dava log(0),
    que virava -inf no EPNL; o piso é zero.
    """
    largest = NOY.max(axis=1)
    total = largest + 0.15*(NOY.sum(axis=1) - largest)
    return np.maximum(40 + 10/np.log10(2)*np.log10(np.maximum(total, 1e-10)), 0.0)


def tone_correction(SPL):
    """
    Correção de tom de um espectro [dB], passos 1 a 10 do A36.4.3.
    Índices: banda 0 = 50 Hz; o procedimento começa em 80 Hz (banda 2).
    B-73: a banda de 10 kHz ficava fora dos passos 1, 5 e 8.
    """
    SPL = np.asarray(SPL, dtype=float)
    slope = np.zeros(24)
    slope[3:] = np.diff(SPL[2:])
    encircled = np.zeros(24, dtype=bool)
    for i in range(4, 24):
        if abs(slope[i] - slope[i-1]) > 5:
            if slope[i] > 0 and slope[i] > slope[i-1]:
                encircled[i] = True
            elif slope[i] <= 0 and slope[i-1] > 0:
                encircled[i-1] = True
    adjusted = SPL.copy()
    for i in np.flatnonzero(encircled):
        adjusted[i] = 0.5*(SPL[i-1] + SPL[i+1]) if i < 23 else SPL[22] + slope[22]
    new_slope = np.zeros(25)
    new_slope[3:24] = np.diff(adjusted[2:])
    new_slope[2], new_slope[24] = new_slope[3], new_slope[23]
    average = (new_slope[2:23] + new_slope[3:24] + new_slope[4:25])/3
    background = SPL[2] + np.concatenate([[0], np.cumsum(average)])
    F = SPL[2:] - background
    middle = (np.arange(2, 24) >= 10) & (np.arange(2, 24) <= 20)     # 500 a 5000 Hz
    factor = np.where(F < 1.5, 0, np.where(F < 3, F/3 - 0.5, np.minimum(F/6, 10/3)))
    return float(np.max(np.where(middle, 2*factor, factor)))


def calculate_PNLT(SPL):
    """PNL com correção de tom [PNdB] em cada instante."""
    return calculate_PNL(calculate_NOY(SPL)) + np.array([tone_correction(s) for s in SPL])


def calculate_EPNdB(time, PNLT, dt=0.5):
    """
    Description:
        - Effective perceived noise level [EPNdB]
    Inputs:
        - time - instante em que o som chega ao microfone [s]
        - PNLT - [PNdB]
    B-73: dt = 0,5 s era assumido, mas a trajetória tinha passo variável; a
    história é reamostrada antes de integrar.
    """
    grid = np.arange(time[0], time[-1], dt)
    PNLT = np.interp(grid, time, PNLT)
    peak = int(np.argmax(PNLT))
    above = PNLT >= PNLT[peak] - 10
    first, last = np.flatnonzero(above)[[0, -1]]
    return float(10*np.log10(np.sum(dt*10**(PNLT[first:last+1]/10))/10))
