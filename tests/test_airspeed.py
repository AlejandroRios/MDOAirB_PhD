"""Conversões entre CAS, TAS e Mach."""
import pytest

import reference as ref
from framework.Attributes.Airspeed import airspeed as asp

KT = ref.KT


def test_cas_equals_tas_at_sea_level():
    assert asp.V_cas_to_V_tas(250, 0, 0) == pytest.approx(250, rel=1e-4)


@pytest.mark.parametrize("h_ft,dt", [(0, 0), (20000, 0), (35000, 0), (25000, 15)])
def test_mach_to_tas(h_ft, dt):
    assert asp.mach_to_V_tas(0.78, h_ft, dt) * KT == pytest.approx(ref.tas_from_mach(0.78, h_ft, dt), rel=1e-3)


@pytest.mark.parametrize("h_ft,dt", [(10000, 0), (30000, 0), (30000, 15)])
def test_cas_to_tas(h_ft, dt):
    assert asp.V_cas_to_V_tas(290, h_ft, dt) * KT == pytest.approx(ref.tas_from_cas(290 * KT, h_ft, dt), rel=2e-3)


@pytest.mark.parametrize("h_ft", [10000, 30000])
def test_cas_to_mach(h_ft):
    assert asp.V_cas_to_mach(290, h_ft, 0) == pytest.approx(ref.mach_from_cas(290 * KT, h_ft), rel=2e-3)


@pytest.mark.parametrize("h_ft", [5000, 30000, 39000])
def test_roundtrips(h_ft):
    tas = asp.V_cas_to_V_tas(280, h_ft, 0)
    assert asp.V_tas_to_V_cas(tas, h_ft, 0) == pytest.approx(280, rel=1e-4)
    m = asp.V_cas_to_mach(280, h_ft, 0)
    assert asp.mach_to_V_cas(m, h_ft, 0) == pytest.approx(280, rel=1e-4)
    assert asp.V_tas_to_mach(tas, h_ft, 0) == pytest.approx(m, rel=1e-4)


def test_crossover_altitude_290kt_M078():
    h = asp.crossover_altitude(0.78, 290, 0)
    # referência: menor h (passo de 100 ft) em que a CAS de 290 kt atinge M 0,78
    h_ref = next(hh for hh in range(0, 45000, 100) if ref.mach_from_cas(290 * KT, hh) >= 0.78)
    assert h == pytest.approx(h_ref, abs=100)
    assert 30500 < h < 31500
