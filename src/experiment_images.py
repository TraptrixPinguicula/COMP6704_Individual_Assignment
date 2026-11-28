"""E4 — real image reconstruction (Olivetti faces, natural images,
Shepp-Logan phantom).

Sensing setups (design §5.3):
  s1: Gaussian Phi + orthonormal 2D DCT basis   (dense; ADMM/CD ok)
  s2: Gaussian Phi + db4 periodized wavelet     (dense; ADMM/CD ok)
  s3: variable-density partial DCT + wavelet    (operator; no ADMM/CD)

lambda is selected per (sensing, delta) on validation images by mean PSNR
(FISTA, 300 iters, mask seed 0); ADMM rho per (sensing, delta) by mean KKT.
All solvers share the same lambda within a combination (amendment B5).
Fixed budget: 1000 iterations; early stop on KKT <= 1e-4 (time-to-tolerance).
Debiasing (post-processing) is applied to every solver; raw vs debiased PSNR
are both recorded.

Usage:
  python -m src.experiment_images --config configs/design_defaults.json [--smoke]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from src.data import (load_olivetti, olivetti_splits, load_natural_patches,
                      load_shepp_logan, gaussian_matrix)
from src.operators import (DenseOp, PartialDCTOp, SynthesisDCT2D, SynthesisWavelet2D,
                           CompositeOp, MaskedOp, variable_density_mask, estimate_L)
from src.metrics import kkt_residual, dual_gap, psnr, ssim, support
from src.solvers import (fista, fista_restart, sar_fista, admm, pdhg, cd, debias)

ROOT = Path(__file__).resolve().parent.parent

IMG_COLS = [
    "experiment", "solver", "status", "n_iter", "time", "F", "kkt", "gap",
    "PSNR", "SSIM", "PSNR_d", "SSIM_d", "debias_status", "supp_size",
    "stop_reason", "L", "lam", "lam_frac", "sensing", "basis", "size",
    "delta", "mask_seed", "img_idx", "budget", "timestamp",
]

SOLVERS_BY_SENSING = {
    "s1": ["fista", "fista_restart", "sar_fista", "admm", "pdhg", "cd"],
    "s2": ["fista", "fista_restart", "sar_fista", "admm", "pdhg", "cd"],
    "s3": ["fista", "fista_restart", "sar_fista", "pdhg"],
}

# Resume bookkeeping: set of completed (experiment, sensing, delta, size,
# mask_seed, img_idx, solver) keys loaded from the existing CSV, plus the
# selected lam_frac per (experiment, sensing, delta, size); _process_set
# consults both.
RESUME_SEEN = set()
RESUME_LAM = {}
RESUME_ON = False


def _build_sensing(sensing, size, m, mask_seed, level):
    N = size * size
    if sensing in ("s1", "s2"):
        phi = DenseOp(gaussian_matrix(m, N, seed=1000 + mask_seed), name=f"gauss{m}x{N}")
    elif sensing == "s3":
        mask = variable_density_mask((size, size), m, seed=mask_seed)
        phi = PartialDCTOp((size, size), mask)
    else:
        raise ValueError(sensing)
    if sensing == "s1":
        psiT = SynthesisDCT2D((size, size))
        basis = "dct"
    else:
        psiT = SynthesisWavelet2D((size, size), "db4", level)
        basis = "db4"
    return CompositeOp(phi, psiT), psiT, phi, basis


def _materialize_dense(A):
    n = A.shape[1]
    cols = [A.matvec(e) for e in np.eye(n)]
    return np.column_stack(cols)


class ImgSink:
    def __init__(self, cfg, experiment, resume=False):
        global RESUME_SEEN, RESUME_LAM, RESUME_ON
        path = Path(ROOT) / cfg["paths"]["raw"] / experiment
        path.mkdir(parents=True, exist_ok=True)
        self.csv_path = path / "summary.csv"
        self.resume = resume
        if resume and self.csv_path.exists():
            for r in csv.DictReader(open(self.csv_path, encoding="utf-8")):
                key = (r["experiment"], r["sensing"], float(r["delta"]),
                       int(r["size"]), int(r["mask_seed"]), int(r["img_idx"]),
                       r["solver"])
                RESUME_SEEN.add(key)
                RESUME_LAM.setdefault((r["experiment"], r["sensing"],
                                       float(r["delta"]), int(r["size"])),
                                      float(r["lam_frac"]))
            RESUME_ON = True
            print(f"[e4] resume: {len(RESUME_SEEN)} completed rows loaded", flush=True)
        self._f = open(self.csv_path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=IMG_COLS)
        if self.csv_path.stat().st_size == 0:
            self._w.writeheader()

    def add(self, row):
        self._w.writerow(row)
        self._f.flush()

    def close(self):
        self._f.close()


def _run_solver(solver, A, y, lam, L, budget, kkt_tol, time_cap, record_every,
                rho=None, chol=None, max_sweeps=None):
    kw = dict(max_iter=budget, kkt_tol=kkt_tol, time_cap=time_cap,
              record_every=record_every)
    if solver == "fista":
        return fista(A, y, lam, L, **kw)
    if solver == "fista_restart":
        return fista_restart(A, y, lam, L, **kw)
    if solver == "sar_fista":
        return sar_fista(A, y, lam, L, **kw)
    if solver == "admm":
        return admm(A, y, lam, rho=rho, chol=chol, **kw)
    if solver == "pdhg":
        return pdhg(A, y, lam, L, **kw)
    if solver == "cd":
        return cd(A, y, lam, max_sweeps=max_sweeps or budget, kkt_tol=kkt_tol,
                  time_cap=time_cap, record_every=record_every)
    raise ValueError(solver)


def _debias_image(solver, sensing, A_dense, A, y, x, lsqr_iters):
    """Debias on thresholded support. Dense sensing: direct lstsq on
    A_dense[:, S]; operator sensing (s3): LSQR on the masked operator.
    Skipped when |S| > 0.9 m (min-norm overfitting collapses PSNR)."""
    sup = support(x, rel=1e-4)
    if len(sup) == 0:
        return x.copy(), "empty"
    if len(sup) > 0.9 * A.shape[0]:
        return x.copy(), "skipped_large_support"
    xd = np.zeros_like(x)
    if sensing in ("s1", "s2") and A_dense is not None:
        AS = A_dense[:, sup]
        xs = np.linalg.lstsq(AS, y, rcond=None)[0]
        xd[sup] = xs
        status = "lstsq_ok" if len(sup) <= A_dense.shape[0] else "lstsq_minnorm"
    else:
        mask = np.zeros(A.shape[1], dtype=bool)
        mask[sup] = True
        B = MaskedOp(A, mask)
        from scipy.sparse.linalg import LinearOperator as LO, lsqr
        linop = LO(shape=B.shape, matvec=B.matvec, rmatvec=B.rmatvec, dtype=np.float64)
        v = lsqr(linop, y, x0=x.copy(), atol=1e-7, btol=1e-7, iter_lim=lsqr_iters)[0]
        v[~mask] = 0.0  # min-norm solution is supported on the mask
        xd = v
        status = "lsqr"
    return xd, status


def _select_lam_rho(cfg, sensing, A, L, psiT, phi, val_images,
                    budget, kkt_tol, time_cap, A_dense0=None, lam_grid=None,
                    lam_select_iters=300):
    """Select lam_frac (and ADMM rho, for dense sensing) on validation images.
    ADMM needs the materialized dense matrix A_dense0 (mask seed 0)."""
    if lam_grid is None:
        lam_grid = cfg["images"]["olivetti"]["lambda_grid_frac"]
    best_frac = None
    best_psnr = -np.inf
    for frac in lam_grid:
        psnrs = []
        for u in val_images:
            u = u.ravel()
            y = phi.matvec(u)
            lam = frac * float(np.max(np.abs(A.rmatvec(y))))
            res = fista(A, y, lam, L, max_iter=lam_select_iters, kkt_tol=1e-12,
                        time_cap=time_cap, record_every=lam_select_iters + 1)
            u_hat = psiT.matvec(res.x)
            psnrs.append(psnr(u_hat, u))
        mean_p = float(np.mean(psnrs))
        if mean_p > best_psnr:
            best_psnr, best_frac = mean_p, frac
    rho_rel = 1.0
    if sensing in ("s1", "s2") and A_dense0 is not None:
        from scipy import linalg as sla
        best_kk = np.inf
        for r in cfg["images"]["olivetti"]["admm_rho_rel_to_L"]:
            G = A_dense0.T @ A_dense0 + r * L * np.eye(A_dense0.shape[1])
            chol_r = sla.cholesky(G, lower=True)  # one factorization per rho
            kks = []
            for u in val_images[:4]:
                u = u.ravel()
                y = phi.matvec(u)
                lam = best_frac * float(np.max(np.abs(A.rmatvec(y))))
                res = admm(DenseOp(A_dense0), y, lam, rho=r * L, max_iter=300,
                           kkt_tol=1e-12, time_cap=time_cap, record_every=301,
                           chol=chol_r)
                kks.append(res.kkt)
            mean_k = float(np.mean(kks))
            if mean_k < best_kk:
                best_kk, rho_rel = mean_k, r
    return best_frac, rho_rel


def _process_set(cfg, sink, experiment, sensing, size, delta, mask_seeds,
                 test_images, val_images, level, budget, kkt_tol, time_cap,
                 record_every, cd_max_sweeps, debias_lsqr_iters, smoke,
                 solvers=None, cd_test_images=None, lam_grid=None,
                 lam_select_iters=None, lam_val_images=None):
    N = size * size
    m = int(round(delta * N))
    # build with mask seed 0 for lambda/rho selection
    A0, psiT0, phi0, basis = _build_sensing(sensing, size, m, mask_seeds[0], level)
    L = estimate_L(A0, n_iter=150, seed=mask_seeds[0])
    # Materialize dense A + Cholesky ONLY at 64x64 (n=4096) — at 128x128 the
    # dense matrices exceed 2 GB and Cholesky is 4+ TFLOP (design §4.4).
    need_dense = sensing in ("s1", "s2") and size <= 64
    A_dense0 = _materialize_dense(A0) if need_dense else None
    lam_select_iters = lam_select_iters or cfg["images"].get("lam_select_iters", 300)
    val_for_lam = val_images if lam_val_images is None else val_images[:lam_val_images]
    # resume: reuse the previously selected lambda if this combo is complete
    lam_key = (experiment, sensing, delta, size)
    lam_frac, rho_rel = None, None
    if RESUME_ON and lam_key in RESUME_LAM:
        lam_frac, rho_rel = RESUME_LAM[lam_key], 1.0
    if lam_frac is None:
        lam_frac, rho_rel = _select_lam_rho(cfg, sensing, A0, L, psiT0, phi0, val_for_lam,
                                            budget, kkt_tol, time_cap, A_dense0,
                                            lam_grid=lam_grid,
                                            lam_select_iters=lam_select_iters)
    solvers = solvers or SOLVERS_BY_SENSING[sensing]
    # resume support lives on the sink; but _process_set receives only cfg —
    # thread it through a module-level variable instead
    print(f"[e4:{experiment}] sensing={sensing} size={size} delta={delta} "
          f"lam_frac={lam_frac} rho_rel={rho_rel}", flush=True)
    # per mask seed: build A, L, dense A + Cholesky for admm (dense sensing)
    combos = []
    for ms in mask_seeds:
        A, psiT, phi, _ = _build_sensing(sensing, size, m, ms, level)
        Lms = estimate_L(A, n_iter=150, seed=ms)
        A_dense = None
        chol = None
        if need_dense and "admm" in solvers:
            A_dense = _materialize_dense(A)
            G = A_dense.T @ A_dense + rho_rel * Lms * np.eye(N)
            from scipy import linalg as sla
            chol = sla.cholesky(G, lower=True)
        combos.append((ms, A, psiT, phi, Lms, A_dense, chol))
    test_subset = test_images[: (5 if smoke else len(test_images))]
    for img_idx, u in enumerate(test_subset):
        u = u.ravel()
        for ms, A, psiT, phi, Lms, A_dense, chol in combos:
            y = phi.matvec(u)
            lam = lam_frac * float(np.max(np.abs(A.rmatvec(y))))
            for solver in solvers:
                if RESUME_ON and (experiment, sensing, delta, size, ms, img_idx,
                                  solver) in RESUME_SEEN:
                    continue  # already completed in a previous run
                if solver == "cd" and smoke:
                    continue
                if solver == "cd" and cd_test_images is not None and img_idx >= cd_test_images:
                    continue  # CD is Python-loop bound: subset of images only
                t0 = time.perf_counter()
                A_solver = DenseOp(A_dense) if solver in ("admm", "cd") else A
                res = _run_solver(solver, A_solver, y, lam, Lms, budget, kkt_tol,
                                  time_cap, record_every,
                                  rho=rho_rel * Lms, chol=chol,
                                  max_sweeps=cd_max_sweeps)
                u_hat = psiT.matvec(res.x)
                p = psnr(u_hat, u)
                s = ssim(u_hat, u, (size, size))
                xd, dstatus = _debias_image(solver, sensing, A_dense, A, y, res.x,
                                            debias_lsqr_iters)
                p_d = psnr(psiT.matvec(xd), u)
                s_d = ssim(psiT.matvec(xd), u, (size, size))
                row = {
                    "experiment": experiment, "solver": solver,
                    "status": "ok" if np.isfinite(res.F) else "failed",
                    "n_iter": int(res.n_iter), "time": float(time.perf_counter() - t0),
                    "F": float(res.F), "kkt": float(res.kkt), "gap": float(res.gap),
                    "PSNR": p, "SSIM": s, "PSNR_d": p_d, "SSIM_d": s_d,
                    "debias_status": dstatus,
                    "supp_size": int(len(support(res.x, rel=1e-4))),
                    "stop_reason": res.stop_reason, "L": float(Lms), "lam": float(lam),
                    "lam_frac": lam_frac, "sensing": sensing, "basis": basis,
                    "size": size, "delta": delta, "mask_seed": ms,
                    "img_idx": img_idx, "budget": budget,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                sink.add(row)
            print(f"[e4:{experiment}] {sensing} d={delta} img={img_idx} mask={ms} done "
                  f"({len(SOLVERS_BY_SENSING[sensing])} solvers)", flush=True)


def run_e4(cfg, smoke, sections=("olivetti", "natural", "shepp"), resume=False):
    img_cfg = cfg["images"]
    kkt_tol = cfg["stopping"]["kkt_tol"]
    time_cap = cfg["stopping"]["time_cap_sec"]
    record_every = cfg["stopping"].get("record_every_image", 50)
    budget = 200 if smoke else img_cfg.get("budget", 300)
    sink = ImgSink(cfg, "e4", resume=resume)

    # ---------------- Olivetti ----------------
    oc = img_cfg["olivetti"]
    images, targets = load_olivetti(cfg["paths"]["data"])
    val_imgs, test_imgs = olivetti_splits(images, targets,
                                          tuple(oc["val_subjects"]),
                                          tuple(oc["test_subjects"]))
    rates = oc["rates"][:1] if smoke else oc["rates"]
    mask_seeds = oc["mask_seeds"][:1] if smoke else oc["mask_seeds"]
    test_imgs = test_imgs if smoke else test_imgs[:oc.get("test_images", 60)]
    if "olivetti" in sections:
        for sensing in ["s1", "s2", "s3"]:
            for delta in rates:
                _process_set(cfg, sink, "e4", sensing, oc["size"], delta, mask_seeds,
                             test_imgs, val_imgs, oc["level"], budget, kkt_tol, time_cap,
                             record_every, 100 if smoke else 300,
                             50 if smoke else 150, smoke,
                             cd_test_images=5 if smoke else oc.get("cd_test_images", 20))

    # ---------------- natural images ----------------
    nc = img_cfg["natural"]
    patches = load_natural_patches(patch_size=nc["patch_size"],
                                   patches_per_image=nc["patches_per_image"],
                                   seed=cfg["seed"])
    vpi = nc.get("val_patches_per_image", 1)
    ppi = nc["patches_per_image"]
    val_idx = set()
    for img_i in range(len(patches) // ppi):
        for j in range(vpi):
            val_idx.add(img_i * ppi + j)
    val_patches = [patches[i] for i in sorted(val_idx)]
    test_patches = [p for i, p in enumerate(patches) if i not in val_idx]
    natural_solvers = ["fista", "fista_restart", "sar_fista", "pdhg"]
    # dense Gaussian sensing (s2) at 128x128 is memory-bandwidth bound
    # (~28 ms/gemv); keep delta=0.25 only for s2, both deltas for the cheap
    # partial-DCT operator (s3). Documented deviation from design v1.0.
    if "natural" in sections:
        for sensing in ["s2", "s3"]:
            nrates = (nc["dense_rates"] if sensing == "s2" else nc["rates"])
            if smoke:
                nrates = nrates[:1]
            for delta in nrates:
                _process_set(cfg, sink, "e4_nat", sensing, nc["size"], delta, mask_seeds,
                             test_patches[: (4 if smoke else len(test_patches))],
                             val_patches, nc["level"], budget, kkt_tol, time_cap,
                             record_every, 0, 50 if smoke else 150, smoke,
                             solvers=natural_solvers,
                             lam_grid=nc["lambda_grid_frac"],
                             lam_select_iters=img_cfg.get("lam_select_iters", 300),
                             lam_val_images=nc.get("lam_val_patches"))

    # ---------------- Shepp-Logan (s3 demo, amendment B3) ----------------
    if "shepp" in sections:
        sc = img_cfg["shepp_logan"]
        phantom = load_shepp_logan(size=sc["size"])
        for delta in sc["rates"][:1] if smoke else sc["rates"]:
            _process_set(cfg, sink, "e4_shepp", "s3", sc["size"], delta,
                         mask_seeds, [phantom], [phantom], sc["level"],
                         budget, kkt_tol, time_cap, record_every, 0,
                         50 if smoke else 150, smoke,
                         solvers=["fista", "fista_restart", "sar_fista", "pdhg"])
    sink.close()
    print(f"[e4] done -> {sink.csv_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sections", type=str, default="olivetti,natural,shepp",
                    help="comma-separated subset of {olivetti,natural,shepp}")
    ap.add_argument("--resume", action="store_true",
                    help="skip rows already present in the summary CSV")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    for var in cfg.get("threads_env", []):
        os.environ[var] = str(cfg.get("threads", 32))
    t0 = time.perf_counter()
    run_e4(cfg, args.smoke, sections=tuple(args.sections.split(",")),
           resume=args.resume)
    print(f"[e4] total wall-clock {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
