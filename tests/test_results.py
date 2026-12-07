"""Day 4 tests: every Result_* table of every case is reproduced."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loadflow import load_case
from loadflow.solver import run_load_flow

CASES = Path(__file__).parent.parent / "cases" / "json"
ALL = ["ieee14", "ieee30", "ieee57", "ieee118", "ieee300"]
TOL = 1e-4      # MW / MVAR / percent
TOL_KA = 1e-6


@pytest.fixture(scope="module", params=ALL)
def solved(request):
    net = load_case(CASES / f"{request.param}.json")
    return net, run_load_flow(net)


def ref(net, table):
    return pd.DataFrame(net.reference_results[table])


def close(ours, theirs, tol):
    return np.abs(np.asarray(ours, float) - np.asarray(theirs, float)).max() < tol


def test_total_losses(solved):
    net, res = solved
    rl, rt = ref(net, "Result_Line"), ref(net, "Result_Transformer")
    assert abs(res.totals["p_loss_mw"] - (rl.pl_mw.sum() + rt.pl_mw.sum())) < TOL
    assert abs(res.totals["q_loss_mvar"] - (rl.ql_mvar.sum() + rt.ql_mvar.sum())) < TOL
    assert abs(res.totals["p_balance_error_mw"]) < 1e-6


def test_bus_powers(solved):
    net, res = solved
    r = ref(net, "Result_Node").set_index("node").loc[res.bus["name"]]
    assert close(res.bus["p_mw"], r.p_mw, TOL)
    assert close(res.bus["q_mvar"], r.q_mvar, TOL)


def test_line_flows(solved):
    net, res = solved
    r = ref(net, "Result_Line").set_index("line_id").loc[res.line["id"]]
    for col in ["p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar", "pl_mw", "ql_mvar", "loading_percent"]:
        assert close(res.line[col], r[col], TOL), col
    for col in ["i_from_ka", "i_to_ka", "i_ka"]:
        assert close(res.line[col], r[col], TOL_KA), col


def test_transformer_flows(solved):
    net, res = solved
    r = ref(net, "Result_Transformer").set_index("transformer_id").loc[res.transformer["id"]]
    for col in ["p_hv_mw", "q_hv_mvar", "p_lv_mw", "q_lv_mvar", "pl_mw", "ql_mvar", "loading_percent"]:
        assert close(res.transformer[col], r[col], TOL), col
    for col in ["i_hv_ka", "i_lv_ka"]:
        assert close(res.transformer[col], r[col], TOL_KA), col


def test_sources_and_consumers(solved):
    net, res = solved
    r = ref(net, "Result_ExternalGrid")
    assert close(res.external_grid[["p_mw", "q_mvar"]].to_numpy(), r[["p_mw", "q_mvar"]].to_numpy(), TOL)
    r = ref(net, "Result_Generator").set_index("gen_id").loc[res.generator["id"]]
    for col in ["p_mw", "q_mvar", "vm_pu", "va_degree"]:
        assert close(res.generator[col], r[col], TOL), col
    r = ref(net, "Result_Load").set_index("load_id").loc[res.load["id"]]
    assert close(res.load[["p_mw", "q_mvar"]].to_numpy(), r[["p_mw", "q_mvar"]].to_numpy(), TOL)
    r = ref(net, "Result_Shunt").set_index("shunt_id").loc[res.shunt["id"]]
    for col in ["p_mw", "q_mvar", "vm_pu"]:
        assert close(res.shunt[col], r[col], TOL), col


def test_modified_case_still_solves():
    net = load_case(CASES / "ieee30.json")
    base = run_load_flow(net)
    lid = int(net["Line"]["id"].iloc[0])
    net.update_element("Line", lid, in_service=False)
    net["Load"]["p_mw"] *= 1.1   # direct table edit, as a quick what-if
    res = run_load_flow(net)
    assert res.converged
    assert res.line.set_index("id").at[lid, "pl_mw"] == 0
    assert res.totals["p_loss_mw"] > base.totals["p_loss_mw"]
