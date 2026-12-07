"""Newton–Raphson load flow in polar coordinates.

Unknowns            x = [ θ (PV and PQ buses) ; |V| (PQ buses) ]
Mismatch equations  F(x) = [ P_calc - P_spec (PV, PQ) ; Q_calc - Q_spec (PQ) ]
with  S_calc = V · conj(Ybus · V).
Newton step         J Δx = F(x),   x ← x − Δx,   J = ∂F/∂x = [[H, N], [M, L]]

PV buses have no Q equation (Q is free, |V| is fixed); the slack bus has no equation
at all (θ and |V| fixed). Its P and Q are computed after convergence.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from .ybus import SystemModel


@dataclass
class SolverOptions:
    method: str = "Newton-Raphson"
    tolerance: float = 1e-8      # max |mismatch| in pu (1e-8 pu = 1e-6 MW on 100 MVA)
    max_iterations: int = 30
    flat_start: bool = True      # False: start from V0 given to the solver (e.g. the previous solution)
    enforce_q_limits: bool = False   # switch PV buses that exceed generator Q limits to PQ


@dataclass
class SolverResult:
    converged: bool
    iterations: int
    V: np.ndarray                          # complex bus voltages in pu (NaN on de-energized buses)
    history: list[float] = field(default_factory=list)   # max |mismatch| (pu) before each update
    elapsed_s: float = 0.0
    message: str = ""
    notes: list[str] = field(default_factory=list)       # e.g. PV→PQ switches


def initial_voltage(model: SystemModel) -> np.ndarray:
    """Flat start: |V| = 1 at PQ buses, set point at PV and slack buses; all angles = slack angle."""
    Vm = model.Vset.copy()
    Vm[model.pq] = 1.0
    return Vm * np.exp(1j * model.va_slack_rad) * model.energized


def mismatch(model: SystemModel, V: np.ndarray, pvpq, pq) -> np.ndarray:
    S_calc = V * np.conj(model.Ybus @ V)
    dS = S_calc - model.Sspec
    return np.concatenate([dS.real[pvpq], dS.imag[pq]])


def jacobian(Ybus: sp.csr_matrix, V: np.ndarray, pvpq, pq) -> sp.csr_matrix:
    """Sparse Jacobian from the complex derivatives of S = V · conj(Ybus · V).

        ∂S/∂θ   = j·diag(V)·conj(diag(I) − Ybus·diag(V))
        ∂S/∂|V| = diag(V)·conj(Ybus·diag(V/|V|)) + conj(diag(I))·diag(V/|V|)

    H = Re ∂S/∂θ, N = Re ∂S/∂|V|, M = Im ∂S/∂θ, L = Im ∂S/∂|V|. Element by element this is
    identical to the textbook formulas in jacobian_explicit() (checked in the tests);
    this form is just vectorized and sparse, so the 300-bus case is solved in milliseconds.
    """
    n = len(V)
    I = Ybus @ V
    dV = sp.diags(V)
    dI = sp.diags(I)
    Vm = np.abs(V)
    dVn = sp.diags(np.divide(V, Vm, out=np.zeros_like(V), where=Vm > 0))   # 0 on de-energized buses
    dS_dVa = 1j * dV @ np.conj(dI - Ybus @ dV)
    dS_dVm = dV @ np.conj(Ybus @ dVn) + np.conj(dI) @ dVn

    H = dS_dVa[pvpq][:, pvpq].real
    N = dS_dVm[pvpq][:, pq].real
    M = dS_dVa[pq][:, pvpq].imag
    L = dS_dVm[pq][:, pq].imag
    return sp.bmat([[H, N], [M, L]], format="csc")


def jacobian_explicit(Ybus, V, pvpq, pq) -> np.ndarray:
    """Textbook element-by-element Jacobian (dense, slow). Used for teaching and to test jacobian().

    With Y_ik = G_ik + jB_ik and θ_ik = θ_i − θ_k:
      P_i = Σ_k |V_i||V_k| (G_ik cos θ_ik + B_ik sin θ_ik)
      Q_i = Σ_k |V_i||V_k| (G_ik sin θ_ik − B_ik cos θ_ik)
    Off-diagonal (i ≠ k):
      H_ik = ∂P_i/∂θ_k   =  |V_i||V_k| (G_ik sin θ_ik − B_ik cos θ_ik)
      N_ik = ∂P_i/∂|V_k| =  |V_i| (G_ik cos θ_ik + B_ik sin θ_ik)
      M_ik = ∂Q_i/∂θ_k   = −|V_i||V_k| (G_ik cos θ_ik + B_ik sin θ_ik)
      L_ik = ∂Q_i/∂|V_k| =  |V_i| (G_ik sin θ_ik − B_ik cos θ_ik)
    Diagonal:
      H_ii = −Q_i − B_ii|V_i|²      N_ii = P_i/|V_i| + G_ii|V_i|
      M_ii =  P_i − G_ii|V_i|²      L_ii = Q_i/|V_i| − B_ii|V_i|
    """
    Y = Ybus.toarray()
    G, B = Y.real, Y.imag
    Vm, Va = np.abs(V), np.angle(V)
    n = len(V)
    S = V * np.conj(Y @ V)
    P, Q = S.real, S.imag

    dP_dVa = np.zeros((n, n)); dP_dVm = np.zeros((n, n))
    dQ_dVa = np.zeros((n, n)); dQ_dVm = np.zeros((n, n))
    for i in range(n):
        for k in range(n):
            if i == k:
                dP_dVa[i, i] = -Q[i] - B[i, i] * Vm[i] ** 2
                dP_dVm[i, i] = P[i] / Vm[i] + G[i, i] * Vm[i]
                dQ_dVa[i, i] = P[i] - G[i, i] * Vm[i] ** 2
                dQ_dVm[i, i] = Q[i] / Vm[i] - B[i, i] * Vm[i]
            elif Y[i, k] != 0:
                th = Va[i] - Va[k]
                c, s = np.cos(th), np.sin(th)
                dP_dVa[i, k] = Vm[i] * Vm[k] * (G[i, k] * s - B[i, k] * c)
                dP_dVm[i, k] = Vm[i] * (G[i, k] * c + B[i, k] * s)
                dQ_dVa[i, k] = -Vm[i] * Vm[k] * (G[i, k] * c + B[i, k] * s)
                dQ_dVm[i, k] = Vm[i] * (G[i, k] * s - B[i, k] * c)

    return np.block([[dP_dVa[np.ix_(pvpq, pvpq)], dP_dVm[np.ix_(pvpq, pq)]],
                     [dQ_dVa[np.ix_(pq, pvpq)], dQ_dVm[np.ix_(pq, pq)]]])


def solve_newton(model: SystemModel, options: SolverOptions | None = None,
                 V0: np.ndarray | None = None) -> SolverResult:
    opt = options or SolverOptions()
    start = time.perf_counter()

    pv, pq = model.pv, model.pq
    pvpq = np.concatenate([pv, pq])
    npvpq = len(pvpq)

    if opt.flat_start or V0 is None:
        V = initial_voltage(model)
    else:   # warm start: keep the given angles/magnitudes but respect the set points
        V = np.where(np.isfinite(V0) & model.energized, V0, initial_voltage(model))
        fixed = np.concatenate([[model.slack], pv])
        V[fixed] = model.Vset[fixed] * np.exp(1j * np.angle(V[fixed]))
        V[model.slack] = model.Vset[model.slack] * np.exp(1j * model.va_slack_rad)

    Va, Vm = np.angle(V), np.abs(V)
    history: list[float] = []
    converged, message = False, ""

    for it in range(opt.max_iterations + 1):
        F = mismatch(model, V, pvpq, pq)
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

        J = jacobian(model.Ybus, V, pvpq, pq)
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                dx = spsolve(J, F)
            except MatrixRankWarning:
                message = f"Singular Jacobian at iteration {it}"
                break

        Va[pvpq] -= dx[:npvpq]
        Vm[pq] -= dx[npvpq:]
        V = Vm * np.exp(1j * Va)

    V = np.where(model.energized, V, np.nan)
    return SolverResult(converged=converged, iterations=len(history) - 1, V=V, history=history,
                        elapsed_s=time.perf_counter() - start, message=message)
