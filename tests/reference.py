"""Implementações de referência, independentes do framework, usadas pelos testes.

Fontes: ISA (ICAO Doc 7488), relações isentrópicas de escoamento compressível
(gamma = 1,4) e definição do fator de aceleração (Blake, "Jet Transport
Performance Methods"): AF = (V/g) dV/dh ao longo do perfil de velocidade.
"""
import numpy as np

G0 = 9.80665
R = 287.05287
GAMMA = 1.4
T0, P0, RHO0 = 288.15, 101325.0, 1.225
L = -0.0065
FT = 0.3048
KT = 0.514444
A0 = np.sqrt(GAMMA * R * T0)  # m/s


def isa(h_ft, delta_isa=0.0):
    """Temperatura [K], pressão [Pa] e densidade [kg/m3] na altitude-pressão h."""
    h = h_ft * FT
    if h <= 11000.0:
        t_std = T0 + L * h
        p = P0 * (t_std / T0) ** (-G0 / (L * R))
    else:
        t_std = 216.65
        p11 = P0 * (216.65 / T0) ** (-G0 / (L * R))
        p = p11 * np.exp(-G0 * (h - 11000.0) / (R * t_std))
    t = t_std + delta_isa
    return t, p, p / (R * t)


def sutherland(t):
    """Viscosidade dinâmica do ar [Pa s] (mu0 = 1,7894e-5 a 288,15 K, S = 110,4 K)."""
    return 1.7894e-5 * (t / 288.15) ** 1.5 * (288.15 + 110.4) / (t + 110.4)


def tas_from_mach(mach, h_ft, delta_isa=0.0):
    t, _, _ = isa(h_ft, delta_isa)
    return mach * np.sqrt(GAMMA * R * t)  # m/s


def mach_from_cas(cas_ms, h_ft, delta_isa=0.0):
    _, p, _ = isa(h_ft, delta_isa)
    qc = P0 * ((1 + 0.2 * (cas_ms / A0) ** 2) ** 3.5 - 1)
    return np.sqrt(5 * ((qc / p + 1) ** (1 / 3.5) - 1))


def tas_from_cas(cas_ms, h_ft, delta_isa=0.0):
    return tas_from_mach(mach_from_cas(cas_ms, h_ft, delta_isa), h_ft, delta_isa)


def acceleration_factor(h_ft, delta_isa, schedule, value, dh_ft=10.0):
    """AF = (V/g) dV/dh por diferença central, com velocidade constante em CAS ou Mach.

    Assume temperatura com desvio constante (dT/dh igual à da ISA) e h em
    altitude-pressão; dh geométrico = dh_pressão * T / T_std.
    """
    f = (lambda hh: tas_from_mach(value, hh, delta_isa)) if schedule == "mach" \
        else (lambda hh: tas_from_cas(value * KT, hh, delta_isa))
    t, _, _ = isa(h_ft, delta_isa)
    t_std = t - delta_isa
    dv = f(h_ft + dh_ft) - f(h_ft - dh_ft)
    dh_geo = 2 * dh_ft * FT * t / t_std
    return f(h_ft) / G0 * dv / dh_geo
