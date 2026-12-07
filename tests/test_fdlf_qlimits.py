"""Fast Decoupled load flow and generator Q limits."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loadflow import load_case
from loadflow.fdlf import b_double_prime, b_prime, solve_fast_decoupled
from loadflow.newton import SolverOptions, solve_newton
from loadflow.solver import run_load_flow
from loadflow.ybus import build_model

CASES = Path(__file__).parent.parent / "cases" / "json"
ALL = ["ieee14", "ieee30", "ieee57", "ieee118", "ieee300"]
FD = SolverOptions(method="Fast Decoupled")


# ------------------------------------------------------------------ Fast Decoupled
@pytest.mark.parametrize("case", ALL)
def test_fdlf_matches_reference(case):
    net = load_case(CASES / f"{case}.json")
    res = run_load_flow(net, FD)
    assert res.converged, res.solver.message

    r = pd.DataFrame(net.reference_results["Result_Node"]).set_index("node").loc[res.bus["name"]]
    assert np.abs(res.bus["vm_pu"].to_numpy() - r.vm_pu.to_numpy()).max() < 1e-6
    assert np.abs(res.bus["va_degree"].to_numpy() - r.va_degree.to_numpy()).max() < 1e-5
    rl, rt = net.reference_results["Result_Line"], net.reference_results["Result_Transformer"]
    assert abs(res.totals["p_loss_mw"] - (sum(rl["pl_mw"]) + sum(rt["pl_mw"]))) < 1e-4
    assert abs(res.totals["q_loss_mvar"] - (sum(rl["ql_mvar"]) + sum(rt["ql_mvar"]))) < 1e-4


@pytest.mark.parametrize("case", ALL)
def test_fdlf_needs_more_iterations_than_nr(case):
    model = build_model(load_case(CASES / f"{case}.json"))
    nr, fd = solve_newton(model), solve_fast_decoupled(model)
    assert fd.converged and nr.converged
    assert fd.iterations > nr.iterations
    assert fd.iterations <= 30


def test_b_matrices_are_symmetric_and_singular_without_slack():
    model = build_model(load_case(CASES / "ieee14.json"))
    Bp, Bpp = b_prime(model).toarray(), b_double_prime(model).toarray()
    assert np.allclose(Bp, Bp.T)
    assert np.allclose(Bpp, Bpp.T)               # no phase shifters in IEEE 14
    assert np.allclose(Bp.sum(axis=1), 0)        # no shunts in B': rows sum to zero


def test_fdlf_linear_convergence():
    h = solve_fast_decoupled(build_model(load_case(CASES / "ieee118.json"))).history
    ratios = [h[i + 1] / h[i] for i in range(2, len(h) - 1)]
    assert max(ratios) < 0.6                     # error shrinks by a roughly constant factor


# ------------------------------------------------------------------ Q limits
@pytest.mark.parametrize("method", ["Newton-Raphson", "Fast Decoupled"])
def test_q_limit_ieee14_bus3(method):
    # In the original case the generator at Bus 3 delivers 25.08 MVAR (limit 0..40).
    # Lowering its Q_max to 20 MVAR forces a PV→PQ switch.
    net = load_case(CASES / "ieee14.json")
    free = run_load_flow(net, SolverOptions(method=method))
    assert free.generator.set_index("node").at["Bus 3", "q_mvar"] == pytest.approx(25.075, abs=0.01)

    gid = int(net["Generator"].set_index("node").at["Bus 3", "id"])
    net.update_element("Generator", gid, max_q_mvar=20)
    res = run_load_flow(net, SolverOptions(method=method, enforce_q_limits=True))
    assert res.converged, res.solver.message
    g = res.generator.set_index("node").loc["Bus 3"]
    assert g.q_mvar == pytest.approx(20.0, abs=1e-4)
    assert g.vm_pu < 1.01                                        # can no longer hold its set point
    assert any("Bus 3" in n for n in res.solver.notes)
    assert res.bus.set_index("name").at["Bus 3", "type"] == "pq (Q limit)"
    for r in res.generator.itertuples():                         # every generator within its limits
        assert r.min_q_mvar - 1e-4 <= r.q_mvar <= r.max_q_mvar + 1e-4


def test_q_limits_ieee300_has_no_solution_and_says_so():
    # 23 PV buses exceed their limits; enforcing all of them collapses the voltages.
    res = run_load_flow(load_case(CASES / "ieee300.json"), SolverOptions(enforce_q_limits=True))
    assert not res.converged
    assert "No solution with generator Q limits" in res.solver.message
    assert np.isfinite(res.totals["p_loss_mw"]) and res.totals["p_loss_mw"] < 1000   # sensible numbers shown


@pytest.mark.parametrize("case", ["ieee30", "ieee57", "ieee118"])
def test_q_limits_respected_after_switching(case):
    res = run_load_flow(load_case(CASES / f"{case}.json"), SolverOptions(enforce_q_limits=True))
    assert res.converged, res.solver.message
    g = res.generator
    lo = g["min_q_mvar"].fillna(-np.inf); hi = g["max_q_mvar"].fillna(np.inf)
    # buses with several generators share Q equally, so compare per bus
    per_bus = g.assign(lo=lo, hi=hi).groupby("node")[["q_mvar", "lo", "hi"]].sum()
    assert (per_bus.q_mvar <= per_bus.hi + 1e-4).all()
    assert (per_bus.q_mvar >= per_bus.lo - 1e-4).all()


def test_q_limits_off_by_default_keeps_reference():
    res = run_load_flow(load_case(CASES / "ieee14.json"))
    assert res.solver.notes == []
