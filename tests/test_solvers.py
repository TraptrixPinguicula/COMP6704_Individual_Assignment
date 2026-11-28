"""E1 correctness: solvers vs sklearn Lasso, OMP exact recovery, debias,
dual-gap certificate, and the image PSNR canary (Gaussian vs degenerate DCT
mask + DCT basis)."""
import numpy as np
from sklearn.linear_model import Lasso

from src.data import synthetic_instance, gaussian_matrix
from src.operators import (DenseOp, estimate_L, PartialDCTOp, SynthesisDCT2D,
                           CompositeOp, variable_density_mask)
from src.metrics import objective, dual_gap, rel_error, psnr
from src.solvers import ista, fista, fista_restart, admm, pdhg, cd, omp, sar_fista, debias


def _instance(n=128, m=64, k=5, seed=7, lam_frac=1e-3):
    A, y, xstar, sup = synthetic_instance(n, m, k, noise_rel=0.0, seed=seed)
    L = estimate_L(DenseOp(A), n_iter=200, seed=seed)
    lam = lam_frac * float(np.max(np.abs(A.T @ y)))
    return A, y, xstar, sup, L, lam


def _sklearn_ref(A, y, lam):
    m = A.shape[0]
    lasso = Lasso(alpha=lam / m, fit_intercept=False, tol=1e-10, max_iter=500000)
    lasso.fit(A, y)
    return np.asarray(lasso.coef_, dtype=np.float64)


def test_solvers_match_sklearn():
    A, y, xstar, sup, L, lam = _instance()
    xref = _sklearn_ref(A, y, lam)
    Fref = objective(DenseOp(A), y, xref, lam)
    solvers = {
        "ista": ista(A, y, lam, L, max_iter=20000, kkt_tol=1e-12),
        "fista": fista(A, y, lam, L, max_iter=10000, kkt_tol=1e-12),
        "fista_restart": fista_restart(A, y, lam, L, max_iter=10000, kkt_tol=1e-12),
        "sar_fista": sar_fista(A, y, lam, L, max_iter=10000, kkt_tol=1e-12, continuation=8),
        "admm": admm(A, y, lam, rho=1.0 * L, max_iter=10000, kkt_tol=1e-12),
        "pdhg": pdhg(A, y, lam, L, max_iter=50000, kkt_tol=1e-12),
        "cd": cd(A, y, lam, max_sweeps=5000, kkt_tol=1e-12),
    }
    for name, res in solvers.items():
        assert res.kkt < 1e-3, f"{name}: kkt={res.kkt}"
        F = objective(DenseOp(A), y, res.x, lam)
        rel = (F - Fref) / max(1.0, abs(Fref))
        assert rel < 1e-5, f"{name}: F={F} vs ref {Fref} (rel {rel})"


def test_omp_exact_recovery():
    A, y, xstar, sup, L, lam = _instance(n=256, m=128, k=10, seed=11)
    res = omp(A, y, k=10)
    assert rel_error(res.x, xstar) < 1e-8
    assert set(res.extras["support"].tolist()) == set(sup.tolist())


def test_debias_runs():
    A, y, xstar, sup, L, lam = _instance(seed=13)
    res = fista(A, y, lam, L, max_iter=2000)
    xd, status = debias(A, y, res.x)
    assert xd.shape == res.x.shape
    assert status in ("lstsq_ok", "lstsq_minnorm", "lsqr", "empty")


def test_dual_gap_small_at_optimum():
    A, y, xstar, sup, L, lam = _instance(seed=17)
    res = fista(A, y, lam, L, max_iter=20000, kkt_tol=1e-10)
    gap = dual_gap(DenseOp(A), y, res.x, lam)
    assert gap >= -1e-12
    assert gap < 1e-5


def test_image_psnr_canary():
    """Design §3.1 warning: if Phi and Psi share the DCT basis, CS degenerates
    into coefficient masking (~5 dB). Proper Gaussian sensing must clearly win."""
    from skimage import data
    img = data.camera().astype(np.float64) / 255.0
    img = img[224:288, 224:288].ravel()  # textured center region (man + camera)
    rng = np.random.default_rng(0)
    m, N = 1024, 64 * 64
    # proper CS: Gaussian measurements + DCT sparsity basis
    Phi = rng.standard_normal((m, N)) / np.sqrt(m)
    psi = SynthesisDCT2D((64, 64))
    x_true = psi.rmatvec(img)
    A_ok = CompositeOp(DenseOp(Phi), psi)
    y_ok = A_ok.matvec(x_true)
    L_ok = estimate_L(A_ok, n_iter=200, seed=0)
    lam_ok = 1e-2 * float(np.max(np.abs(A_ok.rmatvec(y_ok))))
    res_ok = fista(A_ok, y_ok, lam_ok, L_ok, max_iter=600)
    p_ok = psnr(psi.matvec(res_ok.x), img)
    # degenerate: UNIFORM-random DCT mask + DCT basis (the classic ~5 dB trap;
    # a variable-density mask would keep the low-frequency block and look
    # deceptively good, so it is not used for this canary)
    mask = np.zeros((64, 64), dtype=bool)
    idx = np.random.default_rng(0).choice(64 * 64, size=m, replace=False)
    mask.ravel()[idx] = True
    A_wrong = CompositeOp(PartialDCTOp((64, 64), mask), psi)
    y_w = A_wrong.matvec(x_true)
    L_w = estimate_L(A_wrong, n_iter=200, seed=0)
    lam_w = 1e-2 * float(np.max(np.abs(A_wrong.rmatvec(y_w))))
    res_w = fista(A_wrong, y_w, lam_w, L_w, max_iter=600)
    p_w = psnr(psi.matvec(res_w.x), img)
    assert p_ok > 15.0, f"proper CS PSNR too low: {p_ok}"
    assert p_ok - p_w > 8.0, f"canary failed: proper={p_ok:.2f} dB, wrong={p_w:.2f} dB"
