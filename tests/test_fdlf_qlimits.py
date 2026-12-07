"""Fast Decoupled load flow and generator Q limits."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loadflow import load_case
from loadflow.fdlf import b_double_prime, b_prime, solve_fast_decoupled
from loadflow.newton import SolverOptions, solve_newton
import loadflow.solver as solver_module
from loadflow.solver import run_load_flow
from loadflow.ybus import build_model

CASES = Path(__file__).parent.parent / "cases" / "json"
ALL = ["ieee14", "ieee30", "ieee57", "ieee118", "ieee300"]
FD_METHODS = ["Fast Decoupled (XB)", "Fast Decoupled (BX)"]


# ------------------------------------------------------------------ Fast Decoupled
@pytest.mark.parametrize("method", FD_METHODS)
@pytest.mark.parametrize("case", ALL)
def test_fdlf_matches_reference(case, method):
    net = load_case(CASES / f"{case}.json")
    res = run_load_flow(net, SolverOptions(method=method))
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


@pytest.mark.parametrize("scheme", ["XB", "BX"])
def test_b_matrices_are_symmetric_and_singular_without_slack(scheme):
    model = build_model(load_case(CASES / "ieee14.json"))
    Bp, Bpp = b_prime(model, scheme).toarray(), b_double_prime(model, scheme).toarray()
    assert np.allclose(Bp, Bp.T)
    assert np.allclose(Bpp, Bpp.T)               # no phase shifters in IEEE 14
    assert np.allclose(Bp.sum(axis=1), 0)        # no shunts in B': rows sum to zero


def test_xb_and_bx_differ_only_in_where_r_is_dropped():
    net = load_case(CASES / "ieee14.json")
    model = build_model(net)
    assert not np.allclose(b_prime(model, "XB").toarray(), b_prime(model, "BX").toarray())
    assert not np.allclose(b_double_prime(model, "XB").toarray(), b_double_prime(model, "BX").toarray())
    # with r = 0 on every branch there is nothing to drop: both schemes give the same matrices
    net["Line"]["r_ohm_per_km"] = 0.0
    net["Transformer"]["vkr_percent"] = 0.0
    m0 = build_model(net)
    assert np.allclose(b_prime(m0, "XB").toarray(), b_prime(m0, "BX").toarray())
    assert np.allclose(b_double_prime(m0, "XB").toarray(), b_double_prime(m0, "BX").toarray())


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


# ------------------------------------------------------------------ Q limits: PQ → PV return
def ieee14_bus2_bus3_limits():
    """Bus 2 needs 43.6 MVAR but may give 36; Bus 3 needs 25.1 MVAR but must give at least 44."""
    net = load_case(CASES / "ieee14.json")
    g = net["Generator"].set_index("node")
    net.update_element("Generator", int(g.at["Bus 2", "id"]), max_q_mvar=36)
    net.update_element("Generator", int(g.at["Bus 3", "id"]), min_q_mvar=44, max_q_mvar=60)
    return net


def assert_q_limit_state_consistent(net, res, v_tol=1e-4):
    """Every generator bus is either PV within its Q limits, or held at a limit with |V| on the
    side of the set point that the limit explains (sagged at Q_max, raised at Q_min)."""
    gin = net["Generator"]
    lo = gin.assign(m=gin.min_q_mvar.fillna(-np.inf)).groupby("node")["m"].sum()
    hi = gin.assign(m=gin.max_q_mvar.fillna(np.inf)).groupby("node")["m"].sum()
    vset = gin.groupby("node")["vm_pu"].first()
    q = res.generator.groupby("node")["q_mvar"].sum()
    bus = res.bus.set_index("name")
    slack = set(net["ExternalGrid"]["node"])
    for name in q.index:
        if name in slack:
            continue
        if bus.at[name, "type"] == "pv":
            assert lo[name] - 1e-4 <= q[name] <= hi[name] + 1e-4, name
            assert bus.at[name, "vm_pu"] == pytest.approx(vset[name], abs=1e-9), name
        else:
            assert bus.at[name, "type"] == "pq (Q limit)", name
            if q[name] == pytest.approx(hi[name], abs=1e-4):
                assert bus.at[name, "vm_pu"] <= vset[name] + v_tol, name
            else:
                assert q[name] == pytest.approx(lo[name], abs=1e-4), name
                assert bus.at[name, "vm_pu"] >= vset[name] - v_tol, name


@pytest.mark.parametrize("method", ["Newton-Raphson", "Fast Decoupled (XB)", "Fast Decoupled (BX)"])
def test_bus_held_at_qmax_returns_to_pv_when_its_voltage_rises(method):
    # Round 1 holds Bus 2 at Q_max = 36 and Bus 3 at Q_min = 44. Bus 3's forced extra Q lifts the
    # voltages: Bus 2 ends ABOVE its 1.045 set point, so it no longer needs Q_max and returns to PV.
    net = ieee14_bus2_bus3_limits()
    res = run_load_flow(net, SolverOptions(method=method, enforce_q_limits=True))
    assert res.converged, res.solver.message
    b, g = res.bus.set_index("name"), res.generator.set_index("node")
    assert b.at["Bus 2", "type"] == "pv"
    assert g.at["Bus 2", "q_mvar"] == pytest.approx(29.24, abs=0.01)        # inside -40 … 36
    assert b.at["Bus 3", "type"] == "pq (Q limit)"
    assert g.at["Bus 3", "q_mvar"] == pytest.approx(44.0, abs=1e-4)
    assert any("Bus 2 switched back PQ→PV" in n for n in res.solver.notes)
    assert "1 switched back to PV" in res.solver.message
    assert_q_limit_state_consistent(net, res)


def test_one_way_switching_leaves_a_contradiction(monkeypatch):
    # The old behaviour (PV→PQ only): Bus 2 stays at Q_max although its voltage is above the set
    # point. A generator at Q_max with |V| > set point should lower its Q: the state contradicts itself.
    monkeypatch.setattr(solver_module, "V_TOL_PU", np.inf)
    res = run_load_flow(ieee14_bus2_bus3_limits(), SolverOptions(enforce_q_limits=True))
    b, g = res.bus.set_index("name"), res.generator.set_index("node")
    assert b.at["Bus 2", "type"] == "pq (Q limit)"
    assert g.at["Bus 2", "q_mvar"] == pytest.approx(36.0, abs=1e-4)
    assert b.at["Bus 2", "vm_pu"] > 1.045 + 1e-3


def test_bus_that_returns_and_hits_its_limit_again_stays_pq():
    net = load_case(CASES / "ieee14.json")
    g = net["Generator"].set_index("node")
    for bus, lo, hi in [("Bus 2", 59.35, 999), ("Bus 3", 37.19, 999), ("Bus 6", -999, 8.99), ("Bus 8", -999, 15.05)]:
        net.update_element("Generator", int(g.at[bus, "id"]), min_q_mvar=lo, max_q_mvar=hi)
    res = run_load_flow(net, SolverOptions(enforce_q_limits=True))
    assert res.converged, res.solver.message
    bus8 = [n for n in res.solver.notes if "Bus 8" in n]
    assert len(bus8) == 3          # to PQ (round 1), back to PV (round 2), to PQ again (round 3): stays
    assert "switched back" in bus8[1] and "switched PV→PQ" in bus8[2]
    assert res.bus.set_index("name").at["Bus 8", "type"] == "pq (Q limit)"
    assert_q_limit_state_consistent(net, res)


@pytest.mark.parametrize("case", ["ieee30", "ieee118"])
def test_q_limit_final_state_is_consistent(case):
    net = load_case(CASES / f"{case}.json")
    res = run_load_flow(net, SolverOptions(enforce_q_limits=True))
    assert res.converged, res.solver.message
    assert_q_limit_state_consistent(net, res)
