"""Day 2 tests: Ybus checked against the reference solution, independently of the solver.

If the reference voltages are put into our Ybus, S = V * conj(Ybus V) must give the
reference bus injections. Result_Node p/q is net power *consumed* (load + shunt - generation);
our Ybus already contains the shunts, so the reference to compare with is
    generation - load = -(Result_Node - shunt consumption).
"""

from pathlib import Path

import numpy as np
import pytest

from loadflow import load_case
from loadflow.ybus import build_model

CASES = Path(__file__).parent.parent / "cases" / "json"
ALL = ["ieee14", "ieee30", "ieee57", "ieee118", "ieee300"]


def reference_voltages(net, model):
    r = net.reference_results["Result_Node"]
    idx = net.bus_index()
    V = np.zeros(model.n, complex)
    for name, vm, va in zip(r["node"], r["vm_pu"], r["va_degree"]):
        V[idx[name]] = vm * np.exp(1j * np.deg2rad(va))
    return V


@pytest.mark.parametrize("case", ALL)
def test_ybus_reproduces_reference_injections(case):
    net = load_case(CASES / f"{case}.json")
    model = build_model(net)
    V = reference_voltages(net, model)
    S_calc = V * np.conj(model.Ybus @ V) * net.base_mva          # MVA injected into the network

    idx = net.bus_index()
    r = net.reference_results["Result_Node"]
    S_cons = np.zeros(model.n, complex)
    for name, p, q in zip(r["node"], r["p_mw"], r["q_mvar"]):
        S_cons[idx[name]] = p + 1j * q
    rs = net.reference_results["Result_Shunt"]
    for sid, p, q in zip(rs["shunt_id"], rs["p_mw"], rs["q_mvar"]):
        bus = net["Shunt"].set_index("id").at[sid, "node"]
        S_cons[idx[bus]] -= p + 1j * q
    assert np.abs(S_calc + S_cons).max() < 1e-5


def test_ybus_symmetric_without_phase_shift():
    model = build_model(load_case(CASES / "ieee14.json"))
    Y = model.Ybus.toarray()
    assert np.allclose(Y, Y.T)


def test_line_out_of_service_and_island():
    net = load_case(CASES / "ieee14.json")
    # Bus 8 is connected only through the 7-8 transformer: switching it off isolates Bus 8.
    tid = int(net["Transformer"].query("hv_node == 'Bus 7' and lv_node == 'Bus 8' or "
                                       "hv_node == 'Bus 8' and lv_node == 'Bus 7'")["id"].iloc[0])
    net.update_element("Transformer", tid, in_service=False)
    model = build_model(net)
    k = net.bus_index()["Bus 8"]
    assert not model.energized[k]
    assert k not in model.pv and k not in model.pq
    assert any("not connected" in w for w in model.warnings)
