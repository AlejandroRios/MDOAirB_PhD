"""Física do turbofan e comparação com motores reais."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

from framework.Performance.Engine import engine_performance as ep

LBF, LB, G = 4.44822, 0.45359237, 9.80665

# empuxo de decolagem [lbf], BPR, OPR, vazão [lb/s], empuxo de cruzeiro [lbf],
# TSFC de cruzeiro [lb/lbf/h], altitude [ft], Mach.
# Fonte: https://www.fzt.haw-hamburg.de/pers/Scholz/links/Data_for_some_Civil_Gas_Turbine_Engines.html
REAL_ENGINES = {
    "CF6-50C2": (52500, 4.31, 30.4, 1476, 11555, 0.630, 35000, 0.80),
    "CF6-80C2": (52500, 5.31, 27.4, 1650, 12000, 0.576, 35000, 0.80),
    "JT9D-59A": (53000, 4.90, 24.5, 1639, 11950, 0.646, 35000, 0.85),
    "PW2037": (38250, 6.00, 27.6, 1210, 6500, 0.582, 35000, 0.85),
    "CFM56-3C": (23500, 6.00, 22.6, 655, 5540, 0.648, 35000, 0.80),
    "CFM56-5C": (31200, 6.60, 31.5, 1027, 6600, 0.545, 35000, 0.80),
    "RB211-524B": (50000, 4.50, 28.4, 1513, 11000, 0.643, 35000, 0.85),
    "RB211-535E": (40100, 4.30, 25.8, 1151, 8495, 0.607, 35000, 0.80),
    "RB211-882": (84700, 6.01, 39.0, 2640, 16200, 0.557, 35000, 0.83),
    "V2528-D5": (28000, 4.70, 30.5, 825, 5773, 0.574, 35000, 0.80),
    "JT8D-15A": (15500, 1.04, 16.6, 327, 4920, 0.779, 30000, 0.80),
}


def run(d, bpr, fpr, opr, tit, h=0, mach=0.0, throttle=1.0):
    engine = dict(fan_diameter=d, bypass=bpr, fan_pressure_ratio=fpr,
                  compressor_pressure_ratio=opr, turbine_inlet_temperature=tit,
                  fan_rotation_ref=4952, compressor_rotation_ref=14950)
    force, fuel, _ = ep.turbofan(h, mach, throttle, {"engine": engine})
    return float(force), float(fuel), engine


GENERIC = (1.7, 5.5, 1.65, 28.0, 1500.0)


def test_cruise_tsfc_of_real_engines():
    """BPR, OPR, empuxo e vazão são os reais; a TIT sai do empuxo de decolagem.

    A FPR não está na fonte: 1,65 para BPR alto e 2,0 para BPR baixo.
    """
    errors = {}
    for name, (thrust, bpr, opr, flow, cruise_thrust, tsfc, h, mach) in REAL_ENGINES.items():
        fpr = 1.65 if bpr > 3 else 2.0
        target = thrust*LBF/(flow*LB)

        def excess(tit):
            force, _, engine = run(1.0, bpr, fpr, opr, tit)
            return force/(engine["fuel_flows"][0]*(1 + bpr)) - target
        lower = next(t for t in range(1000, 1600, 10) if _closes(bpr, fpr, opr, t))
        tit = brentq(excess, lower, 2300)
        d = np.sqrt(thrust*LBF/run(1.0, bpr, fpr, opr, tit)[0])
        cycle = (d, bpr, fpr, opr, tit)
        throttle = brentq(lambda z: run(*cycle, h, mach, z)[0] - cruise_thrust*LBF, 0.5, 1.2)
        force, fuel, _ = run(*cycle, h, mach, throttle)
        errors[name] = fuel/force*G/tsfc - 1
    values = np.array(list(errors.values()))
    assert np.abs(values).max() < 0.12, errors
    assert abs(values.mean()) < 0.06, errors


def _closes(*cycle):
    try:
        run(1.0, *cycle)
        return True
    except ep.InfeasibleEngineCycle:
        return False


def test_thrust_and_fuel_scale_with_fan_area():
    f1, w1, _ = run(1.0, *GENERIC[1:])
    f2, w2, _ = run(2.0, *GENERIC[1:])
    assert f2/f1 == pytest.approx(4)
    assert w2/w1 == pytest.approx(4)


def test_nozzle_choked_and_unchoked():
    # abaixo do bloqueio: expansão completa, sem empuxo de pressão
    v, thrust = ep.convergent_nozzle(1.5e5, 300.0, 1.4, 1e5, 1.0)
    assert thrust == pytest.approx(v)
    assert v == pytest.approx(np.sqrt(7*ep.R_AIR*300*(1 - 1.5**(-1/3.5))))
    # bloqueado: saída sônica e empuxo entre o sônico e o de expansão completa
    v, thrust = ep.convergent_nozzle(3e5, 300.0, 1.4, 1e5, 1.0)
    assert v == pytest.approx(np.sqrt(1.4*ep.R_AIR*300/1.2))
    ideal = np.sqrt(7*ep.R_AIR*300*(1 - 3.0**(-1/3.5)))
    assert v < thrust < ideal
    assert ep.convergent_nozzle(0.9e5, 300.0, 1.4, 1e5, 1.0) == (0.0, 0.0)


def test_nozzle_flow_function_choked_value():
    assert ep.nozzle_flow_function(5.0, 1.4)*np.sqrt(ep.R_AIR) == pytest.approx(0.6847, abs=1e-4)


def test_infeasible_cycle_is_rejected():
    # motor 41 do deck (aeronaves 57 e 18 da tese)
    with pytest.raises(ep.InfeasibleEngineCycle):
        run(1.31, 5.958, 1.880, 24.483, 1317.358)


def test_low_pressure_shaft_energy_balance():
    _, _, e = run(*GENERIC, 35000, 0.78, 0.9)
    T = e["total_temperatures"]
    cp_fan = ep.FAIR(item=1, f=0, T=288.15)[4]
    cp_turbine = ep.FAIR(item=1, f=0, T=T[5])[4]
    assert (1 + GENERIC[1])*cp_fan*(T[7] - T[2]) == pytest.approx(cp_turbine*(T[5] - T[8]), rel=1e-3)


@pytest.fixture(scope="module")
def deck():
    df = pd.read_pickle("Performance/Engine/Deck/engines.pkl").iloc[:45]
    return [tuple(r) for r in df[["BPR", "FPR", "OPR", "TIT (K)"]].values]


def test_deck_is_physical_over_the_envelope(deck):
    choked = ep.nozzle_flow_function(np.inf, 1.4)
    feasible = [c for c in deck if _closes(*c)]
    assert len(feasible) == 34
    for cycle in feasible:
        for h, mach in [(0, 0.0), (0, 0.3), (10000, 0.4), (25000, 0.7), (35000, 0.8), (41000, 0.8)]:
            previous = np.inf
            for throttle in (1.0, 0.9, 0.8, 0.7, 0.6, 0.4):
                force, fuel, e = run(1.5, *cycle, h, mach, throttle)
                where = (cycle, h, mach, throttle)
                assert np.isfinite([force, fuel]).all() and fuel > 0, where
                assert force <= previous + 1e-6, where
                previous = force
                T, P = e["total_temperatures"], e["total_pressures"]
                flow = e["fuel_flows"][0]*(1 + cycle[0])
                area = np.pi*1.5**2/4
                assert flow*np.sqrt(T[2])/(area*P[2]*choked) <= 1.0, where
                u0 = mach*np.sqrt(1.4*ep.R_AIR*T[0]/(1 + 0.2*mach**2))
                assert force*u0 < 0.45*fuel/3600*43.26e6, where


def test_idle_fuel_is_never_zero():
    takeoff = run(*GENERIC)[1]
    assert run(*GENERIC, 0, 0.0, 0.3)[1] == pytest.approx(0.1*takeoff, rel=0.05)


def test_center_of_gravity_counts_both_engines():
    """Somar dm em cada motor tem de deslocar o CG como duas massas dm.

    W*(cg' - cg) = dm*(n*x_motor - 2*cg'): dois valores de dm dão W e n.
    """
    import copy
    import glob
    import pickle

    from framework.Weights.center_of_gravity_position import center_of_gravity
    path = sorted(glob.glob("Database/Family/101_to_160/all_dictionaries/*.pkl"))[0]
    with open(path, "rb") as f:
        saved = pickle.load(f)["vehicle"]

    def cg(dm):
        vehicle = copy.deepcopy(saved)
        vehicle["engine"]["weight"] += dm
        vehicle["aircraft"]["power_plant_weight"] += 2*dm
        vehicle = center_of_gravity(vehicle)
        return (float(vehicle["aircraft"]["after_center_of_gravity_xposition"]),
                float(vehicle["engine"]["center_of_gravity_xposition"]))
    cg0, x_engine = cg(0.0)
    masses = (300.0, 600.0)
    shifted = [cg(dm)[0] for dm in masses]
    A = [[c - cg0, -dm*x_engine] for c, dm in zip(shifted, masses)]
    b = [-2*dm*c for c, dm in zip(shifted, masses)]
    _, engines = np.linalg.solve(A, b)
    assert engines == pytest.approx(2, rel=1e-3)
