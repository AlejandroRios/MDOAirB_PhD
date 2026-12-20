"""Fator de aceleração (energia cinética) na subida e na descida.

A referência é a definição AF = (V/g) dV/dh calculada numericamente ao longo do
perfil de velocidade (CAS constante ou Mach constante).
"""
import numpy as np
import pytest

import reference as ref
from framework.Attributes.Airspeed.airspeed import V_cas_to_mach
from framework.Performance.Analysis import climb_to_altitude as cta

CASES = [(10000, 0), (25000, 0), (30000, 0), (25000, 15)]


def test_af_above_tropopause_constant_cas():
    m = V_cas_to_mach(250, 40000, 0)
    af_cas, af_mach = cta.acceleration_factor_calculation(40000, 0, m)
    assert af_cas == pytest.approx(ref.acceleration_factor(40000, 0, "cas", 250), rel=0.01)
    assert af_mach == 0


@pytest.mark.xfail(reason="B-37: usa T_ISA/T_nível_do_mar no lugar de T_padrão/T (erro de até 21% em Mach constante)")
@pytest.mark.parametrize("h_ft,dt", CASES)
def test_af_constant_mach(h_ft, dt):
    _, af_mach = cta.acceleration_factor_calculation(h_ft, dt, 0.78)
    assert af_mach == pytest.approx(ref.acceleration_factor(h_ft, dt, "mach", 0.78), rel=0.01)


@pytest.mark.xfail(reason="B-37: usa T_ISA/T_nível_do_mar no lugar de T_padrão/T (erro de 2 a 6% em CAS constante)")
@pytest.mark.parametrize("h_ft,dt", CASES)
def test_af_constant_cas(h_ft, dt):
    m = V_cas_to_mach(290, h_ft, dt)
    af_cas, _ = cta.acceleration_factor_calculation(h_ft, dt, m)
    assert af_cas == pytest.approx(ref.acceleration_factor(h_ft, dt, "cas", 290), rel=0.01)


@pytest.mark.xfail(reason="B-03: 'if mach > 0' sempre escolhe o fator de CAS, mesmo em subida a Mach constante")
def test_climb_at_constant_mach_uses_mach_factor(monkeypatch):
    from framework.Database.Aircrafts.baseline_aircraft_parameters import initialize_aircraft_parameters

    vehicle = initialize_aircraft_parameters()
    monkeypatch.setattr(cta, "aerodynamic_coefficients_ANN", lambda *a, **k: (0.025, None))
    h, mach, mass, t_w = 33000, 0.78, 60000, 0.30
    _, _, gamma = cta.rate_of_climb_calculation(t_w, h, 0, mach, mass, vehicle)

    # mesmo cálculo de L/D que a função faz, mas com o fator de Mach constante
    wing, aircraft = vehicle["wing"], vehicle["aircraft"]
    _, _, rho = ref.isa(h)
    v = ref.tas_from_mach(mach, h)
    cl = 2 * mass * ref.G0 / (rho * v ** 2 * wing["area"])
    cd = 0.025 + wing["friction_coefficient"] * (aircraft["wetted_area"] - wing["wetted_area"]) / wing["area"]
    af = ref.acceleration_factor(h, 0, "mach", mach)
    gamma_ref = np.arcsin((t_w - cd / cl) / (1 + af))
    assert gamma == pytest.approx(gamma_ref, rel=0.01)
