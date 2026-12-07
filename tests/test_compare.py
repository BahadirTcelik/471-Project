"""Reference check: our results against the Result_* tables stored in the case files."""

from pathlib import Path

import pytest

from loadflow import load_case
from loadflow.compare import compare_with_reference
from loadflow.newton import SolverOptions
from loadflow.solver import run_load_flow

CASES = Path(__file__).parent.parent / "cases" / "json"
ALL = ["ieee14", "ieee30", "ieee57", "ieee118", "ieee300"]


@pytest.mark.parametrize("method", ["Newton-Raphson", "Fast Decoupled (XB)", "Fast Decoupled (BX)"])
@pytest.mark.parametrize("case", ALL)
def test_every_quantity_matches_the_reference(case, method):
    net = load_case(CASES / f"{case}.json")
    c = compare_with_reference(net, run_load_flow(net, SolverOptions(method=method)), case_unmodified=True)
    assert c.usable and c.all_ok, c.summary[~c.summary.ok]
    assert c.n_quantities == 34                   # 2 totals + 32 per-element quantities
    assert c.summary.table.iloc[0] == "Totals" and "P loss" in c.summary.quantity.iloc[0]
    assert set(c.details) == {"Buses", "Lines", "Transformers", "External grid", "Generators", "Loads", "Shunts"}
    assert c.details["Buses"]["match"].all()
    assert "All 34 quantities match" in c.headline()


def test_modified_case_is_not_compared():
    net = load_case(CASES / "ieee14.json")
    net.update_element("Load", int(net["Load"]["id"].iloc[0]), p_mw=30.0)
    c = compare_with_reference(net, run_load_flow(net), case_unmodified=net.reference_results_valid)
    assert not c.usable and "modified" in c.note and c.n_quantities == 0


def test_case_without_reference_results():
    net = load_case(CASES / "ieee14.json")
    net.reference_results = {}
    c = compare_with_reference(net, run_load_flow(net), case_unmodified=True)
    assert not c.usable and "no reference results" in c.note


def test_unconverged_result_is_not_compared():
    net = load_case(CASES / "ieee14.json")
    res = run_load_flow(net, SolverOptions(max_iterations=1))
    assert not res.converged
    assert not compare_with_reference(net, res, case_unmodified=True).usable


def test_q_limits_show_where_the_result_departs_from_the_reference():
    net = load_case(CASES / "ieee30.json")
    res = run_load_flow(net, SolverOptions(enforce_q_limits=True))
    c = compare_with_reference(net, res, case_unmodified=True, q_limits_enforced=True)
    assert c.usable and not c.all_ok and "Q limits" in c.note
    buses = c.details["Buses"].set_index("bus")
    held = res.bus.loc[res.bus.type == "pq (Q limit)", "name"]
    assert not buses.loc[held, "match"].any()                 # every switched bus differs
    assert "differ from the reference" in c.headline()
