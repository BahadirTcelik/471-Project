"""Edge cases found by stress-testing the tool with modified cases.

1. A branch without series reactance (purely resistive line, transformer with vkr = vk):
   FDLF used to stop at once because B' needs 1/x.
2. High R/X branches: the classic XB scheme converges slowly or not at all; BX copes better,
   and a failed FDLF run explains why and points to Newton-Raphson.
3. Limits given the wrong way round (min > max) were not detected.
"""

from pathlib import Path

import numpy as np
import pytest

from loadflow import load_case
from loadflow.fdlf import b_double_prime, b_prime, solve_fast_decoupled
from loadflow.newton import SolverOptions, solve_newton
from loadflow.solver import run_load_flow
from loadflow.ybus import build_model

CASES = Path(__file__).parent.parent / "cases" / "json"
ALL = ["ieee14", "ieee30", "ieee57", "ieee118", "ieee300"]


def ieee14():
    return load_case(CASES / "ieee14.json")


def line_id(net, row):
    return int(net["Line"].at[row, "id"])


# ------------------------------------------------------------ 1. branches without reactance
def test_b_matrices_stay_finite_without_reactance():
    net = ieee14()
    net.update_element("Line", line_id(net, 5), x_ohm_per_km=0.0)
    model = build_model(net)
    for scheme in ("XB", "BX"):
        for B in (b_prime(model, scheme), b_double_prime(model, scheme)):
            assert np.isfinite(B.toarray()).all()


def test_resistive_line_fdlf_reaches_the_nr_solution():
    net = ieee14()
    net.update_element("Line", line_id(net, 5), x_ohm_per_km=0.0)     # Bus 3 – Bus 4, r only
    model = build_model(net)
    nr, fd = solve_newton(model), solve_fast_decoupled(model, scheme="XB")
    assert nr.converged and fd.converged, fd.message
    assert np.nanmax(np.abs(fd.V - nr.V)) < 1e-7


def test_transformer_without_reactance_both_schemes():
    net = ieee14()
    tr = net["Transformer"].iloc[0]
    net.update_element("Transformer", int(tr["id"]), vkr_percent=float(tr["vk_percent"]))
    model = build_model(net)
    nr = solve_newton(model)
    for scheme in ("XB", "BX"):
        fd = solve_fast_decoupled(model, scheme=scheme)
        assert fd.converged, fd.message
        assert np.nanmax(np.abs(fd.V - nr.V)) < 1e-7


def test_fdlf_failure_on_resistive_line_points_to_nr():
    net = ieee14()
    net.update_element("Line", line_id(net, 12), x_ohm_per_km=0.0)    # Bus 10 – Bus 11, r only
    model = build_model(net)
    fd = solve_fast_decoupled(model, scheme="XB")
    assert not fd.converged
    assert "no reactance" in fd.message and "Newton-Raphson" in fd.message
    assert solve_newton(model).converged                             # NR does solve it


# ------------------------------------------------------------ 2. high R/X: XB vs BX
def test_high_rx_line_bx_converges_where_xb_does_not():
    net = ieee14()
    r = float(net["Line"].at[5, "r_ohm_per_km"])
    net.update_element("Line", line_id(net, 5), r_ohm_per_km=10 * r)   # R/X ≈ 3.9
    nr = run_load_flow(net, SolverOptions(method="Newton-Raphson"))
    xb = run_load_flow(net, SolverOptions(method="Fast Decoupled (XB)"))
    bx = run_load_flow(net, SolverOptions(method="Fast Decoupled (BX)"))
    assert nr.converged and bx.converged and not xb.converged
    msg = xb.solver.message
    assert "R/X = 3.92" in msg and "BX" in msg and "Newton-Raphson" in msg
    assert np.abs(bx.bus["vm_pu"] - nr.bus["vm_pu"]).max() < 1e-7
    # XB is only slow here, not wrong: given more iterations it reaches the same answer
    xb_long = run_load_flow(net, SolverOptions(method="Fast Decoupled (XB)", max_iterations=200))
    assert xb_long.converged
    assert np.abs(xb_long.bus["vm_pu"] - nr.bus["vm_pu"]).max() < 1e-7


@pytest.mark.parametrize("case", ["ieee30", "ieee118"])
def test_bx_handles_every_line_with_triple_resistance(case):
    net = load_case(CASES / f"{case}.json")
    net["Line"]["r_ohm_per_km"] *= 3
    assert run_load_flow(net, SolverOptions(method="Fast Decoupled (BX)")).converged
    assert not run_load_flow(net, SolverOptions(method="Fast Decoupled (XB)")).converged


def test_old_method_name_is_the_xb_scheme():
    net = ieee14()
    old = run_load_flow(net, SolverOptions(method="Fast Decoupled"))
    xb = run_load_flow(net, SolverOptions(method="Fast Decoupled (XB)"))
    assert old.converged and old.solver.iterations == xb.solver.iterations


def test_unknown_method_or_scheme_is_rejected():
    with pytest.raises(ValueError, match="Unknown method"):
        run_load_flow(ieee14(), SolverOptions(method="Gauss-Seidel"))
    with pytest.raises(ValueError, match="scheme"):
        solve_fast_decoupled(build_model(ieee14()), scheme="YZ")


# ------------------------------------------------------------ 3. limits the wrong way round
def test_generator_q_limits_wrong_way_round_is_an_error():
    net = ieee14()
    gid = int(net["Generator"].iloc[0]["id"])
    net.update_element("Generator", gid, min_q_mvar=50, max_q_mvar=10)
    errors, _ = net.validate()
    assert any("min_q_mvar (50 MVAR) is greater than max_q_mvar (10 MVAR)" in e for e in errors)
    with pytest.raises(ValueError, match="min_q_mvar"):
        run_load_flow(net, SolverOptions(enforce_q_limits=True))


def test_unused_inverted_limits_only_warn():
    net = ieee14()
    net.update_element("Generator", int(net["Generator"].iloc[0]["id"]), min_p_mw=100, max_p_mw=10)
    net.update_element("ExternalGrid", int(net["ExternalGrid"].iloc[0]["id"]), min_q_mvar=10, max_q_mvar=-10)
    errors, warnings = net.validate()
    assert errors == []
    assert sum("is greater than" in w for w in warnings) == 2
    assert run_load_flow(net).converged


@pytest.mark.parametrize("case", ALL)
def test_provided_cases_have_no_inverted_limits(case):
    errors, warnings = load_case(CASES / f"{case}.json").validate()
    assert not any("is greater than" in m for m in errors + warnings)
