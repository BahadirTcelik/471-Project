"""Fast Decoupled load flow (Stott & Alsac), XB and BX versions.

Starting point is the Newton–Raphson system [[H, N], [M, L]]. In a transmission network
  * r << x, so P depends mainly on θ and Q mainly on |V|  →  N ≈ 0, M ≈ 0  (decoupling)
  * angle differences are small and |V| ≈ 1             →  H ≈ |V| B' |V|, L ≈ |V| B'' |V|
which leaves two small, CONSTANT, real matrices:

    ΔP / |V| = B'  Δθ        (PV + PQ buses)
    ΔQ / |V| = B'' Δ|V|      (PQ buses)

In both versions B' has no shunts and tap ratios = 1 (they hardly affect P), while B'' keeps the
shunts and tap magnitudes (they change Q) but not the phase shift. The versions differ only in
where the series resistance r is dropped (van Amerongen, 1989):

    XB:  B' = 1/x  (r dropped)            B'' = full series admittance 1/(r + jx)
    BX:  B' = full 1/(r + jx)              B'' = 1/x  (r dropped)

XB is the classic choice. BX tends to behave better when some branches have a high R/X ratio,
where the assumption r << x is weakest.

B' and B'' are factorized ONCE; every iteration is then two cheap triangular solves.
The method needs more iterations than NR (convergence is linear, not quadratic) but each
iteration is much cheaper: no Jacobian is built and nothing is re-factorized.
The mismatch equations are the exact ones, so it converges to exactly the same solution;
B' and B'' only decide how fast, and whether, it gets there.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .newton import SolverOptions, SolverResult, initial_voltage, mismatch
from .ybus import SystemModel, transformer_branch

SCHEMES = ("XB", "BX")


def decoupling_reactance(z: np.ndarray) -> np.ndarray:
    """Series reactance x used wherever the method needs 1/x.

    A branch with (almost) no reactance — a purely resistive line, or a transformer with
    vkr_percent = vk_percent — has no usable 1/x. Its impedance magnitude |z| is used instead, which
    keeps B' and B'' finite. The mismatches are exact, so this can only change how fast (or whether)
    FDLF converges, never the converged answer. A network with such branches strains the
    decoupling assumption anyway; if FDLF fails there, its message points to Newton-Raphson.
    """
    x = z.imag
    no_x = np.abs(x) <= 1e-6 * np.abs(z)
    return np.where(no_x, np.abs(z), x)


def _assemble(n, f, t, yff, yft, ytf, ytt, diag=None) -> sp.csr_matrix:
    rows, cols, vals = [f, f, t, t], [f, t, f, t], [yff, yft, ytf, ytt]
    if diag is not None:
        rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
    return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n, n)).tocsr()


def b_prime(model: SystemModel, scheme: str = "XB") -> sp.csr_matrix:
    """B': series branches only (no shunts, tap ratios = 1).
    XB: 1/x of every branch.  BX: -Im of the full series admittance 1/(r + jx)."""
    br = model.branches
    ys = 1.0 / (1j * decoupling_reactance(1.0 / br.ys)) if scheme == "XB" else br.ys
    return -_assemble(model.n, br.f, br.t, ys, -ys, -ys, ys).imag


def b_double_prime(model: SystemModel, scheme: str = "XB") -> sp.csr_matrix:
    """B'': -Im(Ybus) with shunts and tap magnitudes, phase shift removed (t → |t|).
    XB: full series admittance 1/(r + jx).  BX: series resistance dropped (1/x)."""
    br = model.branches
    ys = br.ys if scheme == "XB" else 1.0 / (1j * decoupling_reactance(1.0 / br.ys))
    yff, yft, ytf, ytt = transformer_branch(ys, br.ysh, np.abs(br.tap))
    return -_assemble(model.n, br.f, br.t, yff, yft, ytf, ytt, model.y_shunt_bus).imag


def failure_hint(model: SystemModel, scheme: str) -> str:
    """One sentence for the user when FDLF fails: the worst R/X ratio and what to try instead."""
    br = model.branches
    if len(br.ys) == 0:
        return " Try Newton-Raphson."
    z = 1.0 / br.ys
    no_x = np.abs(z.imag) <= 1e-6 * np.abs(z)
    rx = np.where(no_x, np.inf, np.abs(z.real) / np.where(no_x, 1.0, np.abs(z.imag)))
    k = int(np.argmax(rx))
    where = f"{'Line' if br.kind[k] == 'line' else 'Transformer'} {br.elem_id[k]}"
    bx = " or the BX scheme" if scheme == "XB" else ""
    if rx[k] >= 1:
        worst = "no reactance" if np.isinf(rx[k]) else f"R/X = {rx[k]:.2f}"
        return (f" Highest R/X: {where} ({worst}); the FDLF assumption r << x is weak here."
                f" Try Newton-Raphson{bx}.")
    return f" Try Newton-Raphson{bx}."


def solve_fast_decoupled(model: SystemModel, options: SolverOptions | None = None,
                         V0: np.ndarray | None = None, scheme: str = "XB") -> SolverResult:
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown Fast Decoupled scheme '{scheme}', use one of {SCHEMES}")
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
        Bp = b_prime(model, scheme)[pvpq][:, pvpq].tocsc()
        Bpp = b_double_prime(model, scheme)[pq][:, pq].tocsc()
        lu_p = splu(Bp) if len(pvpq) else None
        lu_pp = splu(Bpp) if len(pq) else None
    except (RuntimeError, ValueError) as e:      # singular B' / B''
        V = np.where(model.energized, V, np.nan)
        return SolverResult(False, 0, V, [], time.perf_counter() - start,
                            f"Fast Decoupled ({scheme}): B' or B'' cannot be factorized ({e})."
                            + failure_hint(model, scheme))

    def scaled_mismatch(V):
        return (V * np.conj(model.Ybus @ V) - model.Sspec) / np.where(np.abs(V) > 0, np.abs(V), 1)

    history: list[float] = []
    converged, message = False, ""
    for it in range(opt.max_iterations + 1):
        F = mismatch(model, V, pvpq, pq)            # same measure as Newton-Raphson
        norm = float(np.max(np.abs(F))) if F.size else 0.0
        history.append(norm)
        if not np.isfinite(norm) or norm > 1e10:
            message = f"Diverged at iteration {it} (mismatch {norm:.3g} pu)."
            break
        if norm < opt.tolerance:
            converged = True
            message = f"Converged in {it} iterations (max mismatch {norm:.2e} pu)"
            break
        if it == opt.max_iterations:
            message = f"Did not converge in {opt.max_iterations} iterations (max mismatch {norm:.3g} pu)."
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

    if not converged:
        message += failure_hint(model, scheme)
    V = np.where(model.energized, V, np.nan)
    return SolverResult(converged=converged, iterations=len(history) - 1, V=V, history=history,
                        elapsed_s=time.perf_counter() - start, message=message)
