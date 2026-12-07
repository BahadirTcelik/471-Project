"""Day 3 tests: Newton–Raphson against the reference bus voltages of every case."""

from pathlib import Path

import numpy as np
import pytest

from loadflow import load_case
from loadflow.newton import SolverOptions, initial_voltage, jacobian, jacobian_explicit, solve_newton
from loadflow.ybus import build_model

CASES = Path(__file__).parent.parent / "cases" / "json"
ALL = ["ieee14", "ieee30", "ieee57", "ieee118", "ieee300"]


@pytest.mark.parametrize("case", ALL)
def test_voltages_match_reference(case):
    net = load_case(CASES / f"{case}.json")
    model = build_model(net)
    res = solve_newton(model)
    assert res.converged, res.message
    assert res.iterations <= 10

    r = net.reference_results["Result_Node"]
    idx = net.bus_index()
    k = [idx[n] for n in r["node"]]
    vm_err = np.abs(np.abs(res.V[k]) - np.array(r["vm_pu"])).max()
    va_err = np.abs(np.rad2deg(np.angle(res.V[k])) - np.array(r["va_degree"])).max()
    assert vm_err < 1e-6
    assert va_err < 1e-5


def test_quadratic_convergence():
    res = solve_newton(build_model(load_case(CASES / "ieee14.json")))
    h = res.history
    # Near the solution the error is roughly squared at every step.
    assert h[-2] < h[-3] ** 1.5


@pytest.mark.parametrize("case", ["ieee14", "ieee30"])
def test_sparse_jacobian_equals_textbook_formulas(case):
    model = build_model(load_case(CASES / f"{case}.json"))
    V = initial_voltage(model) * (1 + 0.05 * np.random.default_rng(0).standard_normal(model.n))
    pvpq = np.concatenate([model.pv, model.pq])
    assert np.allclose(jacobian(model.Ybus, V, pvpq, model.pq).toarray(),
                       jacobian_explicit(model.Ybus, V, pvpq, model.pq), atol=1e-9)


def test_max_iterations_reported():
    res = solve_newton(build_model(load_case(CASES / "ieee300.json")),
                       SolverOptions(max_iterations=1))
    assert not res.converged
    assert "Did not converge" in res.message


def test_warm_start_converges_immediately():
    model = build_model(load_case(CASES / "ieee57.json"))
    first = solve_newton(model)
    second = solve_newton(model, SolverOptions(flat_start=False), V0=first.V)
    assert second.converged and second.iterations <= 1
