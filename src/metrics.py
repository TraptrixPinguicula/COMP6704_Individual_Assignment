"""Metrics: objective, KKT residual, certified dual gap, support, recovery,
image quality (design §3.5 + amendment B2/C3)."""
from __future__ import annotations

import numpy as np

from .operators import as_operator

__all__ = ["objective", "kkt_residual", "dual_gap", "support", "churn",
           "support_f1", "rel_error", "psnr", "ssim"]


def _linf(x):
    return float(np.max(np.abs(x))) if x.size else 0.0


def objective(A, y, x, lam):
    A = as_operator(A)
    r = y - A.matvec(x)
    return 0.5 * float(r @ r) + lam * float(np.abs(x).sum())


def kkt_residual(A, y, x, lam, r=None, zero_thresh=1e-12):
    """Normalized KKT violation (design §3.3), divided by lam.

    Entries with |x_j| <= zero_thresh * max(||x||_inf, 1) count as inactive.
    """
    A = as_operator(A)
    if r is None:
        r = y - A.matvec(x)
    g = A.rmatvec(r)
    thr = zero_thresh * max(_linf(x), 1.0)
    inactive = np.abs(x) <= thr
    viol = 0.0
    if inactive.any():
        viol = max(viol, _linf(g[inactive]) - lam)
    if (~inactive).any():
        viol = max(viol, float(np.max(np.abs(g[~inactive] - lam * np.sign(x[~inactive])))))
    return viol / lam if lam > 0 else np.inf


def dual_gap(A, y, x, lam, r=None):
    """Certified dual gap (amendment B2): u = r * min(1, lam/||A^T r||_inf)
    is dual-feasible for  max_u -0.5||u||^2 + <u,y>  s.t. ||A^T u||_inf <= lam,
    and gap = F(x) + 0.5||u||^2 - <u,y> >= 0, tight at the optimum."""
    A = as_operator(A)
    if r is None:
        r = y - A.matvec(x)
    g = A.rmatvec(r)
    F = 0.5 * float(r @ r) + lam * float(np.abs(x).sum())
    ginf = _linf(g)
    scale = 1.0 if ginf <= lam else lam / ginf
    u = r * scale
    return F + 0.5 * float(u @ u) - float(u @ y)


def support(x, rel=1e-8):
    """Thresholded support: {j : |x_j| > rel * max(||x||_inf, eps)}."""
    x = np.asarray(x)
    thr = rel * max(_linf(x), np.finfo(np.float64).eps)
    return np.flatnonzero(np.abs(x) > thr)


def churn(s_prev, s_cur):
    """|S_prev Δ S_cur| / max(|S_cur|, 1) (design §3.5)."""
    denom = max(len(s_cur), 1)
    return len(set(np.asarray(s_prev).tolist()) ^ set(np.asarray(s_cur).tolist())) / denom


def support_f1(sup, sup_star):
    s, t = set(np.asarray(sup).tolist()), set(np.asarray(sup_star).tolist())
    tp = len(s & t)
    fp = len(s - t)
    fn = len(t - s)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-300)
    return prec, rec, f1


def rel_error(x, xstar):
    return float(np.linalg.norm(np.asarray(x) - np.asarray(xstar))) / \
        max(float(np.linalg.norm(np.asarray(xstar))), 1e-300)


def psnr(u_hat, u_ref):
    mse = float(np.mean((np.asarray(u_hat) - np.asarray(u_ref)) ** 2))
    return 99.0 if mse <= 1e-300 else 10.0 * np.log10(1.0 / mse)


def ssim(u_hat, u_ref, img_shape):
    from skimage.metrics import structural_similarity
    a = np.asarray(u_hat).reshape(img_shape)
    b = np.asarray(u_ref).reshape(img_shape)
    return float(structural_similarity(a, b, data_range=1.0))
