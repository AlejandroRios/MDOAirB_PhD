import pandas as pd

from framework.Economics.network_metrics import align_to_arcs, arc_order


def _route_table(keys):
    # como flatten_dict: ordem de linha, com a diagonal (distância 0)
    rows = {f"{a}_{b}": (0.0 if a == b else 100.0*i + j) for i, a in enumerate(keys) for j, b in enumerate(keys)}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["distances01"])


def test_arc_order_mode0_upper_then_lower():
    assert arc_order(["A", "B", "C"], 0) == ["A_B", "A_C", "B_C", "B_A", "C_A", "C_B"]


def test_arc_order_other_modes_row_order():
    assert arc_order(["A", "B", "C"], 1) == ["A_B", "A_C", "B_A", "B_C", "C_A", "C_B"]


def test_align_to_arcs_matches_milp_order():
    keys = ["A", "B", "C", "D"]
    aligned = align_to_arcs(_route_table(keys), keys, 0)
    expected = [100.0*keys.index(lbl.split("_")[0]) + keys.index(lbl.split("_")[1]) for lbl in arc_order(keys, 0)]
    assert aligned["distances01"].tolist() == expected
