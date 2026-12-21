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


@pytest.mark.xfail(reason="B-01: conservação de fluxo de uma só mercadoria; o MILP troca destinos (A->D vira A->C)")
def test_passengers_reach_their_own_destination(capsys):
    keys = ["A", "B", "C", "D"]
    od = _symmetric({("A", "D"): 100, ("B", "C"): 100, ("A", "C"): 1, ("B", "D"): 1})
    v, dist, dem, doc = _instance(keys, od, 110)
    network_optimization(0, keys, dist, dem, doc, v)
    f = _flows(capsys)
    # arcos: (A,B)=0 (A,C)=1 (A,D)=2 (B,C)=3 (B,D)=4 (C,D)=5
    assert f[2] >= 100, "os 100 passageiros A->D não foram transportados para D"
    assert f[3] >= 100, "os 100 passageiros B->C não foram transportados para C"


@pytest.mark.xfail(reason="B-01: com demanda assimétrica o balanço de nós fica inviável")
def test_asymmetric_demand_is_feasible():
    keys = ["A", "B", "C"]
    od = {("A", "B"): 100, ("B", "C"): 80, ("C", "A"): 60, ("B", "A"): 90}
    v, dist, dem, doc = _instance(keys, od, 100)
    network_optimization(0, keys, dist, dem, doc, v)


@pytest.mark.xfail(reason="B-38: airplanes_ik associa os aviões aos pares de aeroportos errados")
def test_airplanes_ik_matches_solution(capsys):
    keys = ["A", "B", "C", "D"]
    od = _symmetric({("A", "D"): 100, ("B", "C"): 100, ("A", "C"): 1, ("B", "D"): 1})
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
    od = {("A", "B"): 100, ("B", "C"): 80, ("C", "A"): 60, ("B", "A"): 90}
    v, dist, dem, doc = _instance(keys, od, 100)
    with pytest.raises(NetworkOptimizationError):
        network_optimization(0, keys, dist, dem, doc, v)
