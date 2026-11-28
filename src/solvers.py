"""Solvers for the Lasso problem  min_x 0.5||Ax - y||_2^2 + lam||x||_1.

    ISTA, FISTA, FISTA-restart, ADMM, PDHG, coordinate descent, OMP,
    SAR-FISTA (safeguarded BB + adaptive restart + lambda-continuation),
    plus support debiasing as a post-processing step for every method.

Shared stopping protocol (design §5.4): stop when the normalized KKT residual
<= kkt_tol, or the relative objective gap vs fstar (if given) <= gap_tol, or
max_iter / time_cap is reached.  History records {iter, time, F, kkt, gap,
churn, supp} every `record_every` iterations plus the final iterate.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import linalg as sla
from scipy.sparse.linalg import LinearOperator as ScipyLinearOperator

from .operators import Operator, DenseOp, MaskedOp, as_operator
from .metrics import kkt_residual, dual_gap, support, churn

__all__ = ["SolveResult", "ista", "fista", "fista_restart", "admm", "pdhg",
           "cd", "omp", "sar_fista", "debias"]


@dataclass
class SolveResult:
    x: np.ndarray
    n_iter: int
    time: float
    F: float
    kkt: float
    gap: float
    stop_reason: str
    hist: dict = field(default_factory=dict)
    extras: dict = field(default_factory=dict)


def _soft(v, th):
    v = np.asarray(v)
    return np.sign(v) * np.maximum(np.abs(v) - th, 0.0)


def _soft_scalar(v, th):
    return float(np.sign(v) * max(abs(v) - th, 0.0))


def _empty_hist():
    return {"iter": [], "time": [], "F": [], "kkt": [], "gap": [], "churn": [], "supp": []}


def _record(A, y, lam, x, hist, it, t0, sup_prev, r=None, stage=None):
    """Compute F / KKT / dual gap / churn at x and append to history."""
    if r is None:
        r = y - A.matvec(x)
    F = 0.5 * float(r @ r) + lam * float(np.abs(x).sum())
    kkt = kkt_residual(A, y, x, lam, r=r)
    gap = dual_gap(A, y, x, lam, r=r)
    sup = support(x)
    hist["iter"].append(int(it))
    hist["time"].append(time.perf_counter() - t0)
    hist["F"].append(F)
    hist["kkt"].append(kkt)
    hist["gap"].append(gap)
    hist["churn"].append(churn(sup_prev, sup))
    hist["supp"].append(int(len(sup)))
    if stage is not None:
        hist.setdefault("stage", []).append(int(stage))
    return F, kkt, gap, sup


def _gap_ok(F, fstar, gap_tol):
    if fstar is None or gap_tol is None:
        return False
    return (F - fstar) / max(1.0, abs(fstar)) <= gap_tol


def _wrap(A, y, lam, x, n_iter, t0, reason, hist):
    r = y - A.matvec(x)
    res = SolveResult(
        x=x, n_iter=int(n_iter), time=time.perf_counter() - t0,
        F=0.5 * float(r @ r) + lam * float(np.abs(x).sum()),
        kkt=kkt_residual(A, y, x, lam, r=r),
        gap=dual_gap(A, y, x, lam, r=r),
        stop_reason=reason, hist=hist)
    return res


# --------------------------------------------------------------------------
# proximal gradient family
# --------------------------------------------------------------------------

def ista(A, y, lam, L, max_iter=20000, kkt_tol=1e-4, fstar=None, gap_tol=None,
         time_cap=300.0, record_every=1, x0=None):
    A = as_operator(A)
    step = 1.0 / L
    x = np.zeros(A.shape[1]) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    t0 = time.perf_counter()
    hist = _empty_hist()
    sup_prev = support(x)
    reason, it = "max_iter", 0
    for it in range(1, int(max_iter) + 1):
        x = _soft(x - step * A.rmatvec(A.matvec(x) - y), step * lam)
        if it % record_every == 0 or it == max_iter:
            F, kkt, gap, sup = _record(A, y, lam, x, hist, it, t0, sup_prev)
            sup_prev = sup
            if kkt <= kkt_tol:
                reason = "kkt"
                break
            if _gap_ok(F, fstar, gap_tol):
                reason = "gap"
                break
        if time.perf_counter() - t0 > time_cap:
            reason = "time_cap"
            break
    return _wrap(A, y, lam, x, it, t0, reason, hist)


def fista(A, y, lam, L, max_iter=5000, kkt_tol=1e-4, fstar=None, gap_tol=None,
          time_cap=300.0, record_every=1, x0=None):
    A = as_operator(A)
    step = 1.0 / L
    x = np.zeros(A.shape[1]) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    x_prev = x.copy()
    t_old = 1.0
    t0 = time.perf_counter()
    hist = _empty_hist()
    sup_prev = support(x)
    reason, it = "max_iter", 0
    for it in range(1, int(max_iter) + 1):
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t_old * t_old)) / 2.0
        beta = (t_old - 1.0) / t_new
        yk = x + beta * (x - x_prev)
        x_new = _soft(yk - step * A.rmatvec(A.matvec(yk) - y), step * lam)
        x_prev, x, t_old = x, x_new, t_new
        if it % record_every == 0 or it == max_iter:
            F, kkt, gap, sup = _record(A, y, lam, x, hist, it, t0, sup_prev)
            sup_prev = sup
            if kkt <= kkt_tol:
                reason = "kkt"
                break
            if _gap_ok(F, fstar, gap_tol):
                reason = "gap"
                break
        if time.perf_counter() - t0 > time_cap:
            reason = "time_cap"
            break
    return _wrap(A, y, lam, x, it, t0, reason, hist)


def fista_restart(A, y, lam, L, max_iter=5000, kkt_tol=1e-4, fstar=None, gap_tol=None,
                  time_cap=300.0, record_every=1, x0=None):
    """FISTA with the O'Donoghue-Candes gradient-scheme restart."""
    A = as_operator(A)
    step = 1.0 / L
    x = np.zeros(A.shape[1]) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    x_prev = x.copy()
    t_old = 1.0
    t0 = time.perf_counter()
    hist = _empty_hist()
    sup_prev = support(x)
    reason, it = "max_iter", 0
    for it in range(1, int(max_iter) + 1):
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t_old * t_old)) / 2.0
        beta = (t_old - 1.0) / t_new
        yk = x + beta * (x - x_prev)
        x_new = _soft(yk - step * A.rmatvec(A.matvec(yk) - y), step * lam)
        if float((yk - x_new) @ (x_new - x)) > 0.0:
            t_old = 1.0
            x_new = _soft(x - step * A.rmatvec(A.matvec(x) - y), step * lam)
        else:
            t_old = t_new
        x_prev, x = x, x_new
        if it % record_every == 0 or it == max_iter:
            F, kkt, gap, sup = _record(A, y, lam, x, hist, it, t0, sup_prev)
            sup_prev = sup
            if kkt <= kkt_tol:
                reason = "kkt"
                break
            if _gap_ok(F, fstar, gap_tol):
                reason = "gap"
                break
        if time.perf_counter() - t0 > time_cap:
            reason = "time_cap"
            break
    return _wrap(A, y, lam, x, it, t0, reason, hist)


# --------------------------------------------------------------------------
# operator splitting / primal-dual
# --------------------------------------------------------------------------

def admm(A, y, lam, rho, max_iter=5000, kkt_tol=1e-4, fstar=None, gap_tol=None,
         time_cap=300.0, record_every=1, x0=None, z0=None, u0=None, chol=None):
    """ADMM on min 0.5||Ax-y||^2 + lam||z||_1 s.t. x = z, with a cached
    Cholesky factorization of A^T A + rho I (dense A only, n <= 4096).

    Pass `chol` (the lower factor of A^T A + rho I) to skip the factorization
    when the same sensing operator is reused across many images."""
    A = as_operator(A)
    if not isinstance(A, DenseOp):
        raise ValueError("ADMM requires a dense A (design §4.2/§4.4)")
    Amat = A.A
    m, n = Amat.shape
    if chol is None:
        G = Amat.T @ Amat + rho * np.eye(n)
        chol = sla.cholesky(G, lower=True)
    Aty = Amat.T @ y
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    z = np.zeros(n) if z0 is None else np.asarray(z0, dtype=np.float64).copy()
    u = np.zeros(n) if u0 is None else np.asarray(u0, dtype=np.float64).copy()
    t0 = time.perf_counter()
    hist = _empty_hist()
    sup_prev = support(x)
    reason, it = "max_iter", 0
    for it in range(1, int(max_iter) + 1):
        x = sla.cho_solve((chol, True), Aty + rho * (z - u))
        z = _soft(x + u, lam / rho)
        u = u + x - z
        if it % record_every == 0 or it == max_iter:
            F, kkt, gap, sup = _record(A, y, lam, x, hist, it, t0, sup_prev)
            sup_prev = sup
            if kkt <= kkt_tol:
                reason = "kkt"
                break
            if _gap_ok(F, fstar, gap_tol):
                reason = "gap"
                break
        if time.perf_counter() - t0 > time_cap:
            reason = "time_cap"
            break
    return _wrap(A, y, lam, x, it, t0, reason, hist)


def pdhg(A, y, lam, L, max_iter=10000, kkt_tol=1e-4, fstar=None, gap_tol=None,
         time_cap=300.0, record_every=1, x0=None):
    """Chambolle-Pock primal-dual for Lasso with tau = sigma = 0.99/sqrt(L)."""
    A = as_operator(A)
    tau = sigma = 0.99 / np.sqrt(L)
    n, m = A.shape[1], A.shape[0]
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    z = np.zeros(m)
    xbar = x.copy()
    t0 = time.perf_counter()
    hist = _empty_hist()
    sup_prev = support(x)
    reason, it = "max_iter", 0
    for it in range(1, int(max_iter) + 1):
        z = (z + sigma * (A.matvec(xbar) - y)) / (1.0 + sigma)
        x_new = _soft(x - tau * A.rmatvec(z), tau * lam)
        xbar = 2.0 * x_new - x
        x = x_new
        if it % record_every == 0 or it == max_iter:
            F, kkt, gap, sup = _record(A, y, lam, x, hist, it, t0, sup_prev)
            sup_prev = sup
            if kkt <= kkt_tol:
                reason = "kkt"
                break
            if _gap_ok(F, fstar, gap_tol):
                reason = "gap"
                break
        if time.perf_counter() - t0 > time_cap:
            reason = "time_cap"
            break
    return _wrap(A, y, lam, x, it, t0, reason, hist)


# --------------------------------------------------------------------------
# coordinate descent / greedy
# --------------------------------------------------------------------------

def cd(A, y, lam, max_sweeps=2000, kkt_tol=1e-4, fstar=None, gap_tol=None,
       time_cap=300.0, record_every=1, x0=None):
    """Cyclic coordinate descent with incremental residual (dense A only).
    One sweep = one pass over all n coordinates = O(mn)."""
    A = as_operator(A)
    if not isinstance(A, DenseOp):
        raise ValueError("CD requires a dense A (design §4.2)")
    Amat = A.A
    m, n = Amat.shape
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    r = y - Amat @ x
    colnorms = np.einsum("ij,ij->j", Amat, Amat)
    t0 = time.perf_counter()
    hist = _empty_hist()
    sup_prev = support(x)
    reason, it = "max_iter", 0
    for it in range(1, int(max_sweeps) + 1):
        for j in range(n):
            c = float(Amat[:, j] @ r)
            u = _soft_scalar(c + colnorms[j] * x[j], lam) / colnorms[j]
            du = u - x[j]
            if du != 0.0:
                r = r - Amat[:, j] * du
                x[j] = u
        if it % record_every == 0 or it == max_sweeps:
            F, kkt, gap, sup = _record(A, y, lam, x, hist, it, t0, sup_prev, r=r)
            sup_prev = sup
            if kkt <= kkt_tol:
                reason = "kkt"
                break
            if _gap_ok(F, fstar, gap_tol):
                reason = "gap"
                break
        if time.perf_counter() - t0 > time_cap:
            reason = "time_cap"
            break
    return _wrap(A, y, lam, x, it, t0, reason, hist)


def omp(A, y, k=None, sigma=None, max_iter=None, time_cap=300.0):
    """Orthogonal matching pursuit (naive, dense A). Stops at oracle k
    (phase transition) or when ||r||_2 <= sigma * sqrt(m) (noise)."""
    A = as_operator(A)
    if not isinstance(A, DenseOp):
        raise ValueError("OMP requires a dense A")
    Amat = A.A
    m, n = Amat.shape
    if max_iter is None:
        max_iter = int(k) if k is not None else min(m, n)
    r = y.copy()
    S = []
    xs = np.zeros(0)
    t0 = time.perf_counter()
    hist = _empty_hist()
    reason, it = "max_iter", 0
    for it in range(1, int(max_iter) + 1):
        c = Amat.T @ r
        ac = np.abs(c)
        ac[S] = -1.0
        j = int(np.argmax(ac))
        S.append(j)
        AS = Amat[:, S]
        xs = np.linalg.lstsq(AS, y, rcond=None)[0]
        r = y - AS @ xs
        if it % max(1, int(max_iter) // 50) == 0 or it == max_iter:  # sparse history
            F = 0.5 * float(r @ r)
            hist["iter"].append(it)
            hist["time"].append(time.perf_counter() - t0)
            hist["F"].append(F)
            hist["kkt"].append(np.nan)
            hist["gap"].append(np.nan)
            hist["churn"].append(np.nan)
            hist["supp"].append(len(S))
        if k is not None and it >= int(k):
            reason = "k_reached"
            break
        if sigma is not None and float(np.linalg.norm(r)) <= sigma * np.sqrt(m):
            reason = "noise_level"
            break
        if time.perf_counter() - t0 > time_cap:
            reason = "time_cap"
            break
    x = np.zeros(n)
    if S:
        x[S] = xs
    # F recorded without the Lasso penalty (OMP solves a different problem);
    # kkt/gap are NaN here and computed in the experiment layer if needed.
    res = SolveResult(
        x=x, n_iter=it, time=time.perf_counter() - t0,
        F=0.5 * float(r @ r), kkt=np.nan, gap=np.nan,
        stop_reason=reason, hist=hist,
        extras={"support": np.asarray(S, dtype=int), "F_ls": 0.5 * float(r @ r)})
    return res


# --------------------------------------------------------------------------
# SAR-FISTA
# --------------------------------------------------------------------------

def sar_fista(A, y, lam_target, L, max_iter=5000, continuation=8,
              bb_clip=(1e-3, 1e3), backtrack_max=20, restart="both",
              kkt_tol=1e-4, fstar=None, gap_tol=None, time_cap=300.0,
              record_every=1, x0=None):
    """SAR-FISTA: safeguarded Barzilai-Borwein steps + gradient/function
    adaptive restart + geometric lambda-continuation (design §4.3).

    BB curvature uses differences on a single sequence of extrapolated points
    (s = y_k - y_{k-1}, z = g_k - g_{k-1}) - amendment A3.  History counts
    TOTAL iterations across continuation stages; wall-clock includes all
    stages (both are part of the algorithm)."""
    A = as_operator(A)
    n = A.shape[1]
    g0 = A.rmatvec(y)
    lam_max = float(np.max(np.abs(g0))) if g0.size else 0.0
    lam_max = max(lam_max, lam_target)
    J = max(1, int(continuation))
    if J == 1:
        path = [lam_target]
    else:
        path = [lam_max * (lam_target / lam_max) ** e for e in np.linspace(1.0, 0.0, J)]
        path[-1] = lam_target
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    alpha = 1.0 / L
    amin = max(bb_clip[0] / L, 1.0 / L)  # theory: alpha <= 1/L guarantees descent
    amax = bb_clip[1] / L
    t0 = time.perf_counter()
    hist = _empty_hist()
    sup_prev = support(x)
    used = 0
    reason = "max_iter"
    stage = 0
    for stage, lam in enumerate(path):
        if stage < J - 1:
            budget = max_iter // J
        else:
            budget = max(1, max_iter - used)  # total never exceeds max_iter
        x, alpha, stage_used, reason, sup_prev = _sar_stage(
            A, y, lam, L, x, alpha, amin, amax, backtrack_max, restart,
            int(budget), kkt_tol, fstar, gap_tol, max(time_cap - (time.perf_counter() - t0), 0.0),
            record_every, hist, t0, used + 1, sup_prev,
            lam_hist=lam_target,  # history evaluated at the TARGET lambda
            stage=stage)
        used += stage_used
        if stage < J - 1 and time.perf_counter() - t0 > time_cap:
            reason = "time_cap"
            break
    return _wrap(A, y, lam_target, x, used, t0, reason, hist)


def _sar_stage(A, y, lam, L, x0, alpha0, amin, amax, backtrack_max, restart,
               max_iter, kkt_tol, fstar, gap_tol, time_budget, record_every,
               hist, t0, it_start, sup_prev, lam_hist=None, stage=None):
    """One continuation stage of SAR-FISTA (see design §4.3.1 pseudocode).

    Optimization and stopping use the stage lambda; history records use
    lam_hist (the target lambda) so convergence curves are comparable across
    methods and stages. A `stage` index is recorded so that analyses can
    isolate the final stage (early stages solve larger lambdas and their
    target-lambda objective is non-monotone by construction)."""
    if lam_hist is None:
        lam_hist = lam
    x = x0.copy()
    x_prev = x0.copy()
    t_old = 1.0
    alpha = float(alpha0)
    yk_prev = None
    g_prev = None
    t_stage = time.perf_counter()
    Fx = None  # objective at current x
    reason, it = "max_iter", 0
    global_it = it_start
    for it in range(1, int(max_iter) + 1):
        global_it = it_start + it - 1
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t_old * t_old)) / 2.0
        beta = (t_old - 1.0) / t_new
        yk = x + beta * (x - x_prev)
        g = A.rmatvec(A.matvec(yk) - y)
        # safeguarded BB step (same-sequence differences, amendment A3).
        # SGB (2014) fallback: if the curvature estimate fails (<s,z> <= 0),
        # reset to alpha_max and let the backtracking line search correct it.
        # (Backtracking only halves, so without this reset alpha would get
        # stuck at alpha_min and the method would crawl.)
        if yk_prev is not None and g_prev is not None:
            s = yk - yk_prev
            z = g - g_prev
            sz = float(s @ z)
            if sz > 0.0:
                alpha = float(np.clip(float(s @ s) / sz, amin, amax))
            else:
                alpha = amax
        # majorization backtracking.  For alpha <= 1/L the majorization
        # condition holds by the descent lemma (soft-thresholding never
        # increases the l1 norm), so stop halving there: near the optimum the
        # condition is decided by machine-precision rounding, and halving
        # further would freeze the step size (observed failure mode).
        F_new = None
        for b in range(int(backtrack_max)):
            x_new = _soft(yk - alpha * g, alpha * lam)
            ok, F_new = _majorization_holds(A, y, lam, yk, g, x_new, alpha)
            if ok or alpha <= 1.0 / L + 1e-15:
                break
            alpha *= 0.5
        # adaptive restart (gradient and/or function scheme)
        do_restart = False
        if restart in ("both", "gradient") and float((yk - x_new) @ (x_new - x)) > 0.0:
            do_restart = True
        if not do_restart and restart in ("both", "function") and F_new is not None \
                and Fx is not None and F_new > Fx:
            do_restart = True
        if do_restart:
            t_old = 1.0
            x_new = _soft(x - alpha * A.rmatvec(A.matvec(x) - y), alpha * lam)
            F_new = None
            yk_prev = None
            g_prev = None
        else:
            t_old = t_new
        x_prev, x = x, x_new
        if F_new is None:
            r = y - A.matvec(x)
            Fx = 0.5 * float(r @ r) + lam * float(np.abs(x).sum())
        else:
            Fx = F_new
        yk_prev, g_prev = yk, g
        if global_it % record_every == 0 or it == max_iter:
            F, kkt, gap, sup = _record(A, y, lam_hist, x, hist, global_it, t0,
                                       sup_prev, stage=stage)
            sup_prev = sup
            kkt_stage = kkt_residual(A, y, x, lam)
            if kkt_stage <= kkt_tol:
                reason = "kkt"
                break
            if _gap_ok(F, fstar, gap_tol):
                reason = "gap"
                break
        if time.perf_counter() - t_stage > time_budget:
            reason = "time_cap"
            break
    return x, alpha, it, reason, sup_prev


def _majorization_holds(A, y, lam, yk, g, x_new, alpha):
    """F(x_new) <= F(yk) + <g, x_new - yk> + ||x_new - yk||^2/(2 alpha)?
    (holds whenever the proximal-gradient step is a descent step; satisfiable
    for alpha <= 1/L, guaranteed by backtracking otherwise)."""
    ry = y - A.matvec(yk)
    Fy = 0.5 * float(ry @ ry) + lam * float(np.abs(yk).sum())
    rn = y - A.matvec(x_new)
    Fn = 0.5 * float(rn @ rn) + lam * float(np.abs(x_new).sum())
    d = x_new - yk
    rhs = Fy + float(g @ d) + float(d @ d) / (2.0 * alpha)
    return Fn <= rhs + 1e-15, Fn


# --------------------------------------------------------------------------
# support debiasing (post-processing shared by all methods)
# --------------------------------------------------------------------------

def debias(A, y, x, tau=1e-4, lsqr_iters=300, lsqr_tol=1e-9):
    """Least-squares refit on the thresholded support S = {j: |x_j| > tau*||x||_inf}.

    - dense A:  lstsq on A[:, S]  (min-norm when |S| > m)
    - operator A (images): LSQR on the masked operator A diag(1_S)
    When |S| > 0.9 m the refit is severely underdetermined and the min-norm
    solution overfits (observed: PSNR collapse on wavelet bases) — skip it.
    Returns (x_debiased, status)."""
    A = as_operator(A)
    sup = support(x, rel=tau)
    xd = np.zeros_like(np.asarray(x, dtype=np.float64))
    if len(sup) == 0:
        return xd, "empty"
    if len(sup) > 0.9 * A.shape[0]:
        return np.asarray(x, dtype=np.float64).copy(), "skipped_large_support"
    if isinstance(A, DenseOp):
        AS = A.A[:, sup]
        xs = np.linalg.lstsq(AS, y, rcond=None)[0]
        xd[sup] = xs
        status = "lstsq_ok" if len(sup) <= A.shape[0] else "lstsq_minnorm"
    else:
        mask = np.zeros(A.shape[1], dtype=bool)
        mask[sup] = True
        B = MaskedOp(A, mask)
        LO = ScipyLinearOperator(shape=B.shape, matvec=B.matvec, rmatvec=B.rmatvec,
                                 dtype=np.float64)
        from scipy.sparse.linalg import lsqr
        v = lsqr(LO, y, x0=x.copy(), atol=lsqr_tol, btol=lsqr_tol,
                 iter_lim=int(lsqr_iters))[0]
        v[~mask] = 0.0  # min-norm solution is supported on the mask
        xd = v
        status = "lsqr"
    return xd, status
