"""Otimização da rede em instâncias pequenas com solução conhecida."""
import pytest

from framework.Database.Aircrafts.baseline_aircraft_parameters import initialize_aircraft_parameters
from framework.Network.network_optimization import network_optimization


def _instance(keys, od, capacity):
    v = initialize_aircraft_parameters()
    v["aircraft"]["passenger_capacity"] = capacity
    v["operations"]["reference_load_factor"] = 1.0
    dem = {i: {j: {"demand": 0} for j in keys} for i in keys}
    for (a, b), d in od.items():
        dem[a][b]["demand"] = d
    dist = {i: {j: (0 if i == j else 300) for j in keys} for i in keys}
    doc = {i: {j: (0.0 if i == j else 10000.0) for j in keys} for i in keys}
    return v, dist, dem, doc


def _symmetric(od):
    out = dict(od)
    out.update({(b, a): d for (a, b), d in od.items()})
    return out


def _flows(capsys):
    """Lê os fluxos que o PuLP imprime (flow_k), na ordem dos arcos do modelo."""
    flows = {}
    for line in capsys.readouterr().out.splitlines():
        if line.startswith("flow_"):
            k, val = line.split("=")
            flows[int(k.strip()[5:])] = float(val)
    return flows


def test_symmetric_triangle_serves_every_od(capsys):
    keys = ["A", "B", "C"]
    od = _symmetric({("A", "B"): 100, ("B", "C"): 100, ("A", "C"): 1})
    v, dist, dem, doc = _instance(keys, od, 100)
    network_optimization(0, keys, dist, dem, doc, v)
    f = _flows(capsys)
    # arcos: (A,B) (A,C) (B,C) e depois (B,A) (C,A) (C,B)
    assert [f[0], f[1], f[2]] == [100, 1, 100]


def test_passengers_reach_their_own_destination(capsys):
    keys = ["A", "B", "C", "D"]
    od = _symmetric({("A", "D"): 100, ("B", "C"): 100, ("A", "C"): 1, ("B", "D"): 1})
    v, dist, dem, doc = _instance(keys, od, 110)
    network_optimization(0, keys, dist, dem, doc, v)
    f = _flows(capsys)
    # arcos: (A,B)=0 (A,C)=1 (A,D)=2 (B,C)=3 (B,D)=4 (C,D)=5
    assert f[2] >= 100, "os 100 passageiros A->D não foram transportados para D"
    assert f[3] >= 100, "os 100 passageiros B->C não foram transportados para C"


def test_asymmetric_demand_is_feasible(capsys):
    keys = ["A", "B", "C"]
    od = {("A", "B"): 100, ("B", "C"): 80, ("C", "A"): 60, ("B", "A"): 90}
    v, dist, dem, doc = _instance(keys, od, 100)
    network_optimization(0, keys, dist, dem, doc, v)
    f = _flows(capsys)
    # arcos: (A,B) (A,C) (B,C) e depois (B,A) (C,A) (C,B)
    assert [f[0], f[1], f[2], f[3], f[4], f[5]] == [100, 0, 80, 90, 60, 0]


def test_airplanes_ik_matches_solution(capsys):
    keys = ["A", "B", "C", "D"]
    od = _symmetric({("A", "D"): 100, ("B", "C"): 100, ("A", "C"): 60, ("B", "D"): 60})
    # cargas acima de 50%, para não cair na regra de ocupação mínima (B-42)
    v, dist, dem, doc = _instance(keys, od, 110)
    *_, airplanes_ik = network_optimization(0, keys, dist, dem, doc, v)
    f = _flows(capsys)
    upper = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("B", "D"), ("C", "D")]
    for k, pair in enumerate(upper):
        assert (airplanes_ik[pair] > 0) == (f[k] > 0), pair


def test_infeasible_network_raises_clear_error():
    """Antes o código chamava exit() e encerrava o processo inteiro."""
    from framework.utilities.errors import NetworkOptimizationError

    keys = ["A", "B", "C"]
    # 2.000 passageiros num arco com no máximo 10 voos de 100 lugares
    od = _symmetric({("A", "B"): 2000, ("B", "C"): 80})
    v, dist, dem, doc = _instance(keys, od, 100)
    with pytest.raises(NetworkOptimizationError):
        network_optimization(0, keys, dist, dem, doc, v)


def test_ticket_price_models():
    from framework.Economics.revenue import ticket_price

    ops = {"average_ticket_price": 120}
    assert ticket_price(500, dict(ops, revenue_model="fixed")) == 120
    far = ticket_price(1000, dict(ops, revenue_model="distance"))
    near = ticket_price(300, dict(ops, revenue_model="distance"))
    assert near < far
    # calibração padrão: US$ 120 na distância média ponderada do Caso 3 (1.164 km)
    assert ticket_price(1164.44 / 1.852, dict(ops, revenue_model="distance")) == pytest.approx(120, rel=1e-3)
