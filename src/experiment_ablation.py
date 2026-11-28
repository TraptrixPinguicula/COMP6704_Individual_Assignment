"""E7 — SAR-FISTA component ablation + support stability (design §6 E7).

Variants:
  A0  FISTA (fixed 1/L step)
  A1  A0 + gradient-scheme restart
  A2  A1 + safeguarded BB steps        (sar_fista with continuation=1)
  A3  A2 + lambda-continuation         (= SAR-FISTA)
  A4  A3 + support debiasing           (post-processing, shared by all)

Synthetic: n=1024, m=512, k=50, 5 seeds, lambda_frac in {1e-4, 1e-5}
(1e-5 near-BP: where continuation should matter most).
Images: Olivetti S2 (Gaussian + db4), delta=0.25, 20 test faces, 3 masks.

Usage:
  python -m src.experiment_ablation --config configs/design_defaults.json [--smoke]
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

from src.data import synthetic_instance, load_olivetti, olivetti_splits, gaussian_matrix
from src.operators import (DenseOp, CompositeOp, SynthesisWavelet2D, estimate_L)
from src.metrics import rel_error, psnr, ssim, support
from src.solvers import fista, fista_restart, sar_fista, debias

ROOT = Path(__file__).resolve().parent.parent

COLS = ["experiment", "variant", "seed", "mask_seed", "img_idx", "lam_frac",
        "n", "m", "k", "n_iter", "time", "F", "kkt", "gap", "E_rel",
        "PSNR", "PSNR_d", "SSIM", "debias_status", "stab_iter", "mean_churn",
        "stop_reason", "timestamp"]


def _stab_iter(hist, tol=1e-3, run=10):
    """First iteration where churn < tol for `run` consecutive records."""
    ch = np.asarray(hist["churn"], dtype=float)
    it = np.asarray(hist["iter"], dtype=int)
    cnt = 0
    for i in range(len(ch)):
        cnt = cnt + 1 if ch[i] < tol else 0
        if cnt >= run:
            return int(it[i])
    return -1


def _mean_churn_tail(hist, tail=10):
    ch = np.asarray(hist["churn"], dtype=float)
    if len(ch) == 0:
        return np.nan
    return float(np.mean(ch[-tail:]))


def _run_variant(variant, A, y, lam, L, budget, kkt_tol, time_cap):
    if variant == "A0_fista":
        return fista(A, y, lam, L, max_iter=budget, kkt_tol=kkt_tol,
                     time_cap=time_cap, record_every=1)
    if variant == "A1_restart":
        return fista_restart(A, y, lam, L, max_iter=budget, kkt_tol=kkt_tol,
                             time_cap=time_cap, record_every=1)
    if variant == "A2_bb_restart":
        return sar_fista(A, y, lam, L, max_iter=budget, continuation=1,
                         kkt_tol=kkt_tol, time_cap=time_cap, record_every=1)
    if variant == "A3_continuation":
        return sar_fista(A, y, lam, L, max_iter=budget, continuation=8,
                         kkt_tol=kkt_tol, time_cap=time_cap, record_every=1)
    raise ValueError(variant)


def _sink(cfg):
    path = Path(ROOT) / cfg["paths"]["raw"] / "e7"
    path.mkdir(parents=True, exist_ok=True)
    f = open(path / "summary.csv", "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLS)
    if (path / "summary.csv").stat().st_size == 0:
        w.writeheader()
    return f, w


def run_synthetic(cfg, smoke, f, w):
    p = cfg["synthetic"]
    n, m, k = (256, 128, 10) if smoke else (p["n"], p["m"], p["k"])
    seeds = [0] if smoke else p["seeds"]
    lam_fracs = [1e-4] if smoke else cfg["ablation"]["lam_fracs"]
    budget = 1000 if smoke else cfg["ablation"]["budget"]
    kkt_tol = cfg["stopping"]["kkt_tol"]
    time_cap = cfg["stopping"]["time_cap_sec"]
    for seed in seeds:
        for lf in lam_fracs:
            A, y, xstar, sup = synthetic_instance(n, m, k, 0.0, seed)
            L = estimate_L(DenseOp(A), n_iter=100, seed=seed)
            lam = lf * float(np.max(np.abs(A.T @ y)))
            base = None
            for variant in ["A0_fista", "A1_restart", "A2_bb_restart", "A3_continuation"]:
                t0 = time.perf_counter()
                res = _run_variant(variant, A, y, lam, L, budget, kkt_tol, time_cap)
                row = {
                    "experiment": "e7_syn", "variant": variant, "seed": seed,
                    "lam_frac": lf, "n": n, "m": m, "k": k,
                    "n_iter": int(res.n_iter), "time": float(time.perf_counter() - t0),
                    "F": float(res.F), "kkt": float(res.kkt), "gap": float(res.gap),
                    "E_rel": rel_error(res.x, xstar),
                    "stab_iter": _stab_iter(res.hist), "mean_churn": _mean_churn_tail(res.hist),
                    "stop_reason": res.stop_reason,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                w.writerow(row)
                f.flush()
                base = res if variant == "A3_continuation" else base
                print(f"[e7] seed={seed} lf={lf} {variant} iter={res.n_iter} "
                      f"t={row['time']:.2f}s kkt={res.kkt:.2e}", flush=True)
            xd, dstatus = debias(A, y, base.x, lsqr_iters=300)
            row = {
                "experiment": "e7_syn", "variant": "A4_debias", "seed": seed,
                "lam_frac": lf, "n": n, "m": m, "k": k,
                "n_iter": int(base.n_iter), "time": 0.0,
                "F": float(base.F), "kkt": float(base.kkt), "gap": float(base.gap),
                "E_rel": rel_error(xd, xstar),
                "stab_iter": -1, "mean_churn": np.nan,
                "debias_status": dstatus, "stop_reason": base.stop_reason,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            w.writerow(row)
            f.flush()


def run_images(cfg, smoke, f, w):
    oc = cfg["images"]["olivetti"]
    images, targets = load_olivetti(cfg["paths"]["data"])
    val_imgs, test_imgs = olivetti_splits(images, targets,
                                          tuple(oc["val_subjects"]),
                                          tuple(oc["test_subjects"]))
    test_imgs = test_imgs[: (5 if smoke else 20)]
    val_imgs = val_imgs[:5]
    size = oc["size"]
    delta = 0.25
    m = int(round(delta * size * size))
    mask_seeds = oc["mask_seeds"][:1] if smoke else oc["mask_seeds"]
    kkt_tol = cfg["stopping"]["kkt_tol"]
    time_cap = cfg["stopping"]["time_cap_sec"]
    budget = 200 if smoke else cfg["images"].get("budget", 300)
    lam_grid = [1e-3, 3e-3, 1e-2, 3e-2] if not smoke else [1e-3, 1e-2]

    for ms in mask_seeds:
        phi = DenseOp(gaussian_matrix(m, size * size, seed=1000 + ms))
        psiT = SynthesisWavelet2D((size, size), "db4", oc["level"])
        A = CompositeOp(phi, psiT)
        L = estimate_L(A, n_iter=150, seed=ms)
        # select lam on val faces (FISTA, 200 iters)
        best_frac, best_p = None, -np.inf
        for frac in lam_grid:
            ps = []
            for u in val_imgs:
                u = u.ravel()
                y = phi.matvec(u)
                lam = frac * float(np.max(np.abs(A.rmatvec(y))))
                res = fista(A, y, lam, L, max_iter=200, kkt_tol=1e-12,
                            time_cap=time_cap, record_every=201)
                ps.append(psnr(psiT.matvec(res.x), u))
            mp = float(np.mean(ps))
            if mp > best_p:
                best_p, best_frac = mp, frac
        print(f"[e7] mask={ms} selected lam_frac={best_frac}", flush=True)
        for img_idx, u in enumerate(test_imgs):
            u = u.ravel()
            y = phi.matvec(u)
            lam = best_frac * float(np.max(np.abs(A.rmatvec(y))))
            base = None
            for variant in ["A0_fista", "A1_restart", "A2_bb_restart", "A3_continuation"]:
                t0 = time.perf_counter()
                res = _run_variant(variant, A, y, lam, L, budget, kkt_tol, time_cap)
                row = {
                    "experiment": "e7_img", "variant": variant, "mask_seed": ms,
                    "img_idx": img_idx, "lam_frac": best_frac, "n": size * size, "m": m,
                    "n_iter": int(res.n_iter), "time": float(time.perf_counter() - t0),
                    "F": float(res.F), "kkt": float(res.kkt), "gap": float(res.gap),
                    "PSNR": psnr(psiT.matvec(res.x), u),
                    "SSIM": ssim(psiT.matvec(res.x), u, (size, size)),
                    "stab_iter": _stab_iter(res.hist), "mean_churn": _mean_churn_tail(res.hist),
                    "stop_reason": res.stop_reason,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                w.writerow(row)
                f.flush()
                base = res if variant == "A3_continuation" else base
            xd, dstatus = debias(A, y, base.x, lsqr_iters=150, lsqr_tol=1e-7)
            row = {
                "experiment": "e7_img", "variant": "A4_debias", "mask_seed": ms,
                "img_idx": img_idx, "lam_frac": best_frac, "n": size * size, "m": m,
                "n_iter": int(base.n_iter), "time": 0.0,
                "F": float(base.F), "kkt": float(base.kkt), "gap": float(base.gap),
                "PSNR": psnr(psiT.matvec(base.x), u),
                "PSNR_d": psnr(psiT.matvec(xd), u),
                "debias_status": dstatus,
                "stab_iter": -1, "mean_churn": np.nan,
                "stop_reason": base.stop_reason,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            w.writerow(row)
            f.flush()
            print(f"[e7] mask={ms} img={img_idx} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    for var in cfg.get("threads_env", []):
        os.environ[var] = str(cfg.get("threads", 32))
    f, w = _sink(cfg)
    t0 = time.perf_counter()
    run_synthetic(cfg, args.smoke, f, w)
    run_images(cfg, args.smoke, f, w)
    f.close()
    print(f"[e7] total wall-clock {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
