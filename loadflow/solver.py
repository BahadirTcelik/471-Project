"""Single entry point used by the user interface and the tests.

run_load_flow() builds the per-unit model, runs the chosen method and, if asked,
enforces generator reactive power limits with an outer PV↔PQ switching loop.
"""

from __future__ import annotations

import dataclasses
import math
from functools import partial

import numpy as np

from .fdlf import solve_fast_decoupled
from .network import Network
from .newton import SolverOptions, SolverResult, solve_newton
from .results import LoadFlowResult, compute_results
from .ybus import SystemModel, build_model

METHODS = {
    "Newton-Raphson": solve_newton,
    "Fast Decoupled (XB)": partial(solve_fast_decoupled, scheme="XB"),
    "Fast Decoupled (BX)": partial(solve_fast_decoupled, scheme="BX"),
}
ALIASES = {"Fast Decoupled": "Fast Decoupled (XB)"}      # name used before the BX scheme was added
MAX_Q_LIMIT_ROUNDS = 10
Q_TOL_PU = 1e-6
V_TOL_PU = 1e-4       # |V| beyond the set point by more than this (pu) → back to PV


def run_load_flow(net: Network, options: SolverOptions | None = None,
                  V0: np.ndarray | None = None) -> LoadFlowResult:
    options = options or SolverOptions()
    method = ALIASES.get(options.method, options.method)
    if method not in METHODS:
        raise ValueError(f"Unknown method '{options.method}'")
    options = dataclasses.replace(options, method=method)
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
    """Outer loop around the chosen solver, switching in both directions.

    1. Solve with all generator buses as PV.
    2. PV → PQ: where a PV bus needs more reactive power than Q_max (less than Q_min), its generators
       cannot hold the voltage. Fix Q at that limit and treat the bus as PQ.
    3. PQ → PV: a bus held at a limit is checked again after every round. Held at Q_max, its voltage
       should have sagged below the set point; if |V| has risen ABOVE the set point instead (because
       other buses changed in the meantime), the generator no longer needs Q_max, so the bus goes
       back to PV. Likewise at Q_min with |V| below the set point.
    4. Re-solve from the previous solution until nothing changes.

    To prevent endless back-and-forth, a bus that went back to PV and then hits a limit again
    stays PQ for the rest of the run.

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
    held: dict[int, tuple[float, str]] = {}     # bus → (Q limit it is held at in pu, "Q_max"/"Q_min")
    held_before: set[int] = set()               # buses that already went back to PV once
    locked: set[int] = set()                    # back to PV once and at a limit again: stays PQ

    def snapshot():
        return dataclasses.replace(model, pv=model.pv.copy(), pq=model.pq.copy(),
                                   Sspec=model.Sspec.copy(), bus_type=model.bus_type.copy())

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
        last_ok = (snapshot(), sol)

        Vz = np.nan_to_num(sol.V)
        S_calc = Vz * np.conj(model.Ybus @ Vz)
        q_gen = S_calc.imag - model.Sspec.imag          # Sspec.imag of a PV bus = -Q_load
        vm = np.abs(Vz)

        # PV → PQ: generators that would have to go beyond a limit
        pv = model.pv
        to_pq = [(k, qmax[k], "Q_max") for k in pv[q_gen[pv] > qmax[pv] + Q_TOL_PU]] + \
                [(k, qmin[k], "Q_min") for k in pv[q_gen[pv] < qmin[pv] - Q_TOL_PU]]
        # PQ → PV: held at a limit, but the voltage is on the wrong side of the set point
        to_pv = [k for k, (_, word) in held.items() if k not in locked and
                 ((word == "Q_max" and vm[k] > model.Vset[k] + V_TOL_PU) or
                  (word == "Q_min" and vm[k] < model.Vset[k] - V_TOL_PU))]
        if not to_pq and not to_pv:
            break

        for k, limit, word in to_pq:
            notes.append(f"Round {round_no}: {model.names[k]} switched PV→PQ, needed "
                         f"{q_gen[k] * s_base:.2f} MVAR, fixed at {word} = {limit * s_base:.2f} MVAR")
            model.Sspec[k] += 1j * limit
            model.bus_type[k] = "pq (Q limit)"
            if k in held_before:
                locked.add(k)
            held[k] = (limit, word)
        for k in to_pv:
            limit, word = held.pop(k)
            side = "above" if word == "Q_max" else "below"
            notes.append(f"Round {round_no}: {model.names[k]} switched back PQ→PV, |V| = {vm[k]:.4f} pu is "
                         f"{side} its set point {model.Vset[k]:.4f} pu, so it no longer needs {word}")
            model.Sspec[k] -= 1j * limit
            model.bus_type[k] = "pv"
            held_before.add(k)
        new_pq = np.array([k for k, _, _ in to_pq], dtype=int)
        new_pv = np.array(to_pv, dtype=int)
        model.pv = np.sort(np.concatenate([np.setdiff1d(model.pv, new_pq), new_pv]))
        model.pq = np.sort(np.concatenate([np.setdiff1d(model.pq, new_pv), new_pq]))
        V = sol.V                                        # warm start the next round
        opts = dataclasses.replace(options, flat_start=False)
    else:
        sol = dataclasses.replace(sol, converged=False,
                                  message=f"Q limits not settled after {MAX_Q_LIMIT_ROUNDS} rounds")

    n_held = len(held)
    n_back = sum("switched back PQ→PV" in n for n in notes)
    message = sol.message if not sol.converged else (
        f"Converged in {iterations} iterations in total, {round_no} round(s); "
        f"{n_held} bus(es) held at a Q limit" + (f", {n_back} switched back to PV" if n_back else ""))
    return model, dataclasses.replace(sol, iterations=iterations, history=history,
                                      elapsed_s=elapsed, message=message, notes=notes)
