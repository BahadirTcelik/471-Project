"""Fast Decoupled load flow, XB version (Stott & Alsac).

Starting point is the Newton–Raphson system [[H, N], [M, L]]. In a transmission network
  * r << x, so P depends mainly on θ and Q mainly on |V|  →  N ≈ 0, M ≈ 0  (decoupling)
  * angle differences are small and |V| ≈ 1             →  H ≈ |V| B' |V|, L ≈ |V| B'' |V|
which leaves two small, CONSTANT, real matrices:

    ΔP / |V| = B'  Δθ        (PV + PQ buses)
    ΔQ / |V| = B'' Δ|V|      (PQ buses)

XB version:
  B'  : series reactance only — r = 0, no shunts (line charging, magnetizing, shunt elements),
        tap ratios = 1. It describes how active power "flows over" the reactances.
  B'' : -Im(Ybus) of the full model (r, shunts and tap magnitudes included), phase shift removed.
        Shunts and taps change Q, so they must stay in the Q equation.

B' and B'' are factorized ONCE; every iteration is then two cheap triangular solves.
The method needs more iterations than NR (convergence is linear, not quadratic) but each
iteration is much cheaper: no Jacobian is built and nothing is re-factorized.
The mismatch equations are the exact ones, so it converges to exactly the same solution.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .newton import SolverOptions, SolverResult, initial_voltage, mismatch
from .ybus import SystemModel, transformer_branch


def b_prime(model: SystemModel) -> sp.csr_matrix:
    """B' (XB): 1/x of every branch, no shunts, no taps."""
    br = model.branches
    x = (1.0 / br.ys).imag                 # series reactance of the π-model
    if np.any(x == 0):
        raise ValueError("Fast Decoupled: a branch has zero series reactance")
    b = 1.0 / x
    n = model.n
    rows = np.concatenate([br.f, br.t, br.f, br.t])
    cols = np.concatenate([br.f, br.t, br.t, br.f])
    vals = np.concatenate([b, b, -b, -b])
    return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def b_double_prime(model: SystemModel) -> sp.csr_matrix:
    """B'' (XB): -Im(Ybus) with the full branch model, but phase shift removed (t → |t|)."""
    br = model.branches
    yff, yft, ytf, ytt = transformer_branch(br.ys, br.ysh, np.abs(br.tap))
    n = model.n
    rows = np.concatenate([br.f, br.f, br.t, br.t, np.arange(n)])
    cols = np.concatenate([br.f, br.t, br.f, br.t, np.arange(n)])
    vals = np.concatenate([yff, yft, ytf, ytt, model.y_shunt_bus])
    return -sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr().imag


def solve_fast_decoupled(model: SystemModel, options: SolverOptions | None = None,
                         V0: np.ndarray | None = None) -> SolverResult:
    opt = options or SolverOptions()
    start = time.perf_counter()
    pv, pq = model.pv, model.pq
    pvpq = np.concatenate([pv, pq])

    V = initial_voltage(model)
    if not opt.flat_start and V0 is not None:
        V = np.where(np.isfinite(V0) & model.energized, V0, V)
        fixed = np.concatenate([[model.slack], pv])
        V[fixed] = model.Vset[fixed] * np.exp(1j * np.angle(V[fixed]))
        V[model.slack] = model.Vset[model.slack] * np.exp(1j * model.va_slack_rad)
    Va, Vm = np.angle(V), np.abs(V)

    # Factorize once (this is the whole point of the method)
    try:
        Bp = b_prime(model)[pvpq][:, pvpq].tocsc()
        Bpp = b_double_prime(model)[pq][:, pq].tocsc()
        lu_p = splu(Bp) if len(pvpq) else None
        lu_pp = splu(Bpp) if len(pq) else None
    except (RuntimeError, ValueError) as e:      # singular B' / B''
        V = np.where(model.energized, V, np.nan)
        return SolverResult(False, 0, V, [], time.perf_counter() - start, f"Fast Decoupled: {e}")

    def scaled_mismatch(V):
        return (V * np.conj(model.Ybus @ V) - model.Sspec) / np.where(np.abs(V) > 0, np.abs(V), 1)

    history: list[float] = []
    converged, message = False, ""
    for it in range(opt.max_iterations + 1):
        F = mismatch(model, V, pvpq, pq)            # same measure as Newton-Raphson
        norm = float(np.max(np.abs(F))) if F.size else 0.0
        history.append(norm)
        if not np.isfinite(norm) or norm > 1e10:
            message = f"Diverged at iteration {it} (mismatch {norm:.3g} pu)"
            break
        if norm < opt.tolerance:
            converged = True
            message = f"Converged in {it} iterations (max mismatch {norm:.2e} pu)"
            break
        if it == opt.max_iterations:
            message = f"Did not converge in {opt.max_iterations} iterations (max mismatch {norm:.3g} pu)"
            break

        # P–θ half iteration
        if lu_p is not None:
            dP = scaled_mismatch(V).real[pvpq]
            Va[pvpq] -= lu_p.solve(dP)
            V = Vm * np.exp(1j * Va)
        # Q–|V| half iteration (uses the angles just updated)
        if lu_pp is not None:
            dQ = scaled_mismatch(V).imag[pq]
            Vm[pq] -= lu_pp.solve(dQ)
            V = Vm * np.exp(1j * Va)

    V = np.where(model.energized, V, np.nan)
    return SolverResult(converged=converged, iterations=len(history) - 1, V=V, history=history,
                        elapsed_s=time.perf_counter() - start, message=message)
