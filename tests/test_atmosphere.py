"""Atmosfera padrão (ISA) e viscosidade."""
import pytest

import reference as ref
from framework.Attributes.Atmosphere.atmosphere_ISA_deviation import atmosphere_ISA_deviation


@pytest.mark.parametrize("h_ft", [0, 5000, 20000, 30000, 36089.24, 41000])
def test_isa_temperature_pressure_density(h_ft):
    _, _, _, T, P, rho, _, _ = atmosphere_ISA_deviation(h_ft, 0)
    T_ref, P_ref, rho_ref = ref.isa(h_ft)
    assert T == pytest.approx(T_ref, rel=1e-4)
    assert P == pytest.approx(P_ref, rel=2e-3)
    assert rho == pytest.approx(rho_ref, rel=2e-3)


def test_isa_deviation_changes_temperature_not_pressure():
    _, _, _, T0, P0, rho0, _, _ = atmosphere_ISA_deviation(10000, 0)
    _, _, _, T15, P15, rho15, _, _ = atmosphere_ISA_deviation(10000, 15)
    assert T15 - T0 == pytest.approx(15, abs=1e-6)
    assert P15 == pytest.approx(P0)
    assert rho15 < rho0


def test_speed_of_sound_sea_level():
    *_, a = atmosphere_ISA_deviation(0, 0)
    assert a == pytest.approx(661.48, rel=1e-4)  # kt


@pytest.mark.parametrize("h_ft", [
    0,  # perto da referência o erro do B-31 é pequeno (cerca de 1%)
    pytest.param(36089.24, marks=pytest.mark.xfail(reason="B-31: lei de Sutherland com a razão (T+C)/(T0+C) invertida")),
])
def test_sutherland_viscosity(h_ft):
    *_, T, _, _, mu, _ = atmosphere_ISA_deviation(h_ft, 0)
    assert mu == pytest.approx(ref.sutherland(T), rel=0.01)
