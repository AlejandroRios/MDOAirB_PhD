"""Missão: subida, cruzeiro (Breguet) e consistência da missão completa.

Usa uma aeronave já dimensionada do banco de famílias (101 a 160 assentos,
indivíduo 1), para não depender do laço de dimensionamento.
"""
import pickle

import numpy as np
import pytest

import reference as ref
from framework.Database.Airports.airports_database import AIRPORTS_DATABASE
from framework.Performance.Analysis.climb_integration import climb_integration
from framework.Performance.Analysis.cruise_performance import breguet_simple, cruise_performance_simple
from framework.Performance.Mission import mission as mission_module


@pytest.fixture(scope="module")
def vehicle():
    with open("Database/Family/101_to_160/all_dictionaries/1.pkl", "rb") as f:
        return pickle.load(f)["vehicle"]


def _airport(code):
    ap = AIRPORTS_DATABASE[code]
    return ap, list(ap["runways"].values())[0]


def test_breguet_simple_matches_analytic():
    ld, tsfc, w0, rng, mach, h = 17.0, 0.6, 60000.0, 500.0, 0.78, 35000
    fuel, time_min = breguet_simple(h, 0, mach, ld, tsfc, rng, w0)
    v_kt = ref.tas_from_mach(mach, h) / ref.KT
    expected = w0 * (1 - np.exp(-rng * tsfc / (ld * v_kt)))
    assert fuel == pytest.approx(expected, rel=2e-3)
    assert time_min == pytest.approx(rng / v_kt * 60, rel=2e-3)


@pytest.mark.xfail(reason="B-39: o integrador passa do alvo de cada bloco (até 2.400 ft no 1º bloco, 1.000 ft no topo)")
def test_climb_reaches_target_altitude(vehicle):
    mtow = vehicle["aircraft"]["maximum_takeoff_weight"]
    dist_ft, time_min, fuel, h_final = climb_integration(mtow, 0.78, 290, 0, 35000, 1500, vehicle)
    assert h_final == pytest.approx(35000, abs=100)
    assert dist_ft > 0 and time_min > 0
    assert 0 < fuel < 0.05 * mtow


@pytest.mark.xfail(reason="B-05: a massa não é atualizada entre os passos do cruzeiro")
def test_cruise_is_additive_in_distance(vehicle):
    """Voar 800 nm de uma vez deve gastar o mesmo que voar 400 nm duas vezes em sequência."""
    m0 = 0.95 * vehicle["aircraft"]["maximum_takeoff_weight"]
    _, m_full = cruise_performance_simple(35000, 0, 0.78, m0, 800, vehicle)
    _, m_half = cruise_performance_simple(35000, 0, 0.78, m0, 400, vehicle)
    _, m_two_halves = cruise_performance_simple(35000, 0, 0.78, m_half, 400, vehicle)
    assert m0 - m_full == pytest.approx(m0 - m_two_halves, rel=2e-3)


@pytest.fixture(scope="module")
def mission_run(vehicle):
    """Roda FRA -> CDG (400 nm) registrando as chamadas de subida."""
    calls = []
    real = mission_module.climb_integration

    def spy(mass, mach, cas, dt, h_final, h_initial, veh):
        calls.append(h_initial)
        return real(mass, mach, cas, dt, h_final, h_initial, veh)

    mp = pytest.MonkeyPatch()
    mp.setattr(mission_module, "climb_integration", spy)
    try:
        dep, rwy_dep = _airport("FRA")
        arr, rwy_arr = _airport("CDG")
        out = mission_module.mission(vehicle, dep, rwy_dep, arr, rwy_arr, 400)
    finally:
        mp.undo()
    return out, calls, dep


def test_mission_outputs_are_physical(mission_run):
    (fuel, time_min, doc, mach, pax, sar), _, _ = mission_run
    assert 0 < fuel < 10000
    assert 30 < time_min < 300
    assert 0.5 < mach < 0.9
    assert pax > 0


@pytest.mark.xfail(reason="B-04: initial_altitude += 1500 dentro dos laços; a subida começa cada vez mais alto")
def test_climb_always_starts_at_airport_elevation_plus_1500(mission_run):
    _, calls, dep = mission_run
    assert len(calls) >= 2
    assert all(h == pytest.approx(dep["elevation"] + 1500) for h in calls), calls


@pytest.mark.xfail(reason="B-24: o SAR é documentado em nm/kg, mas calculado como kg/nm")
def test_sar_units_nm_per_kg(mission_run):
    (fuel, *_rest, sar), _, _ = mission_run
    assert sar == pytest.approx(400 / fuel, rel=1e-6)
