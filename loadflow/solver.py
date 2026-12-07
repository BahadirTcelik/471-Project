"""Single entry point used by the user interface and the tests.

run_load_flow() builds the per-unit model, runs the chosen method and, if asked,
enforces generator reactive power limits with an outer PV→PQ switching loop.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from .fdlf import solve_fast_decoupled
from .network import Network
from .newton import SolverOptions, SolverResult, solve_newton
from .results import LoadFlowResult, compute_results
from .ybus import SystemModel, build_model

METHODS = {
    "Newton-Raphson": solve_newton,
    "Fast Decoupled": solve_fast_decoupled,
}
MAX_Q_LIMIT_ROUNDS = 10
Q_TOL_PU = 1e-6


def run_load_flow(net: Network, options: SolverOptions | None = None,
                  V0: np.ndarray | None = None) -> LoadFlowResult:
    options = options or SolverOptions()
    if options.method not in METHODS:
        raise ValueError(f"Unknown method '{options.method}'")
    model = build_model(net)
    if options.enforce_q_limits:
        model, sol = solve_with_q_limits(model, options, V0)
    else:
        sol = METHODS[options.method](model, options, V0)
    return compute_results(model, sol)


def bus_q_limits(model: SystemModel) -> tuple[np.ndarray, np.ndarray]:
    """Sum of the generator Q limits on every bus, in pu. Missing limit (NaN) = unlimited."""
    net = model.net
    idx = net.bus_index()
    qmin = np.zeros(model.n)
    qmax = np.zeros(model.n)
    for g in net["Generator"].itertuples(index=False):
        k = idx[g.node]
        qmin[k] += g.min_q_mvar if not math.isnan(g.min_q_mvar) else -math.inf
        qmax[k] += g.max_q_mvar if not math.isnan(g.max_q_mvar) else math.inf
    return qmin / net.base_mva, qmax / net.base_mva


def solve_with_q_limits(model: SystemModel, options: SolverOptions,
                        V0: np.ndarray | None = None) -> tuple[SystemModel, SolverResult]:
    """Outer loop around the chosen solver.

    1. Solve with all generator buses as PV.
    2. Compute the reactive generation of every PV bus. Where it is above Q_max (below Q_min),
       the generator cannot hold the voltage: fix its Q at the limit and treat the bus as PQ.
    3. Re-solve, starting from the previous solution, until no PV bus violates a limit.
    Switching is one way (PV→PQ only), which is enough for planning studies like ours.

    Returns the modified model (new PV/PQ sets and specified Q) and the final solution, whose
    history contains the iterations of every round one after the other.

    If a round after a switch does not converge, the reactive power the generators may deliver is
    not enough to hold the voltages (voltage collapse: no load flow solution exists with these
    limits). The last CONVERGED round is then returned, marked as not converged, with an explanation,
    instead of the meaningless numbers of a diverged iteration.
    """
    solve = METHODS[options.method]
    qmin, qmax = bus_q_limits(model)
    model = dataclasses.replace(model, pv=model.pv.copy(), pq=model.pq.copy(), Sspec=model.Sspec.copy(),
                                bus_type=model.bus_type.astype(object))   # object: longer labels fit
    s_base = model.net.base_mva
    history, iterations, elapsed, notes = [], 0, 0.0, []
    V = V0
    opts = options
    last_ok: tuple[SystemModel, SolverResult] | None = None

    for round_no in range(1, MAX_Q_LIMIT_ROUNDS + 1):
        sol = solve(model, opts, V)
        history += sol.history
        iterations += sol.iterations
        elapsed += sol.elapsed_s
        if not sol.converged:
            if last_ok is not None:
                model, good = last_ok
                notes.append(f"Round {round_no}: no solution after the switches above. The generators' "
                             f"reactive limits cannot support the load (voltage collapse). "
                             f"Showing round {round_no - 1}, where Q limits are still violated.")
                return model, dataclasses.replace(
                    good, converged=False, iterations=iterations, history=history, elapsed_s=elapsed,
                    notes=notes,
                    message=f"No solution with generator Q limits enforced (round {round_no} diverged: "
                            f"{sol.message}). Results of round {round_no - 1} shown.")
            break
        last_ok = (dataclasses.replace(model, pv=model.pv.copy(), pq=model.pq.copy(),
                                       Sspec=model.Sspec.copy(), bus_type=model.bus_type.copy()), sol)

        Vz = np.nan_to_num(sol.V)
        S_calc = Vz * np.conj(model.Ybus @ Vz)
        q_gen = S_calc.imag - model.Sspec.imag          # Sspec.imag of a PV bus = -Q_load
        pv = model.pv
        over = pv[q_gen[pv] > qmax[pv] + Q_TOL_PU]
        under = pv[q_gen[pv] < qmin[pv] - Q_TOL_PU]
        if len(over) == 0 and len(under) == 0:
            break

        for k, limit, word in [(k, qmax[k], "Q_max") for k in over] + [(k, qmin[k], "Q_min") for k in under]:
            notes.append(f"Round {round_no}: {model.names[k]} switched PV→PQ, needed "
                         f"{q_gen[k] * s_base:.2f} MVAR, fixed at {word} = {limit * s_base:.2f} MVAR")
            model.Sspec[k] += 1j * limit
            model.bus_type[k] = "pq (Q limit)"
        switched = np.concatenate([over, under])
        model.pv = np.setdiff1d(model.pv, switched)
        model.pq = np.sort(np.concatenate([model.pq, switched]))
        V = sol.V                                        # warm start the next round
        opts = dataclasses.replace(options, flat_start=False)
    else:
        sol = dataclasses.replace(sol, converged=False,
                                  message=f"Q limits not settled after {MAX_Q_LIMIT_ROUNDS} rounds")

    n_sw = len(notes)
    message = sol.message if not sol.converged else (
        f"Converged in {iterations} iterations in total, {round_no} round(s); "
        f"{n_sw} bus(es) switched PV→PQ by Q limits")
    return model, dataclasses.replace(sol, iterations=iterations, history=history,
                                      elapsed_s=elapsed, message=message, notes=notes)
