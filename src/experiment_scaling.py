"""E6 — computational scaling: per-iteration time, memory, thread scaling
(design §6 E6; psutil RSS instead of tracemalloc — amendment C1).

n in {256, 1024, 4096} with dense Gaussian A (m = 0.25 n);
n = 16384 with the partial-DCT + db4 operator on 128x128 (S3).
Methods: FISTA / SAR-FISTA / PDHG (+ ADMM for dense n <= 4096).
Threads: 1 vs 32 via MKL_NUM_THREADS (amendment C2).

Usage:
  python -m src.experiment_scaling --config configs/design_defaults.json [--smoke]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.data import synthetic_instance, gaussian_matrix
from src.operators import (DenseOp, CompositeOp, PartialDCTOp, SynthesisWavelet2D,
                           variable_density_mask, estimate_L)
from src.solvers import fista, sar_fista, pdhg, admm

ROOT = Path(__file__).resolve().parent.parent

COLS = ["n", "m", "kind", "solver", "threads", "L", "time_per_iter_ms",
       "rss_peak_mb", "n_iter", "time_to_kkt_s", "kkt", "stop_reason", "timestamp"]


def _run_timing(solver, A, y, lam, L, threads, n_iter_timing=50):
    rss0 = _rss()
    t0 = time.perf_counter()
    res = None
    # warm-up: 2 iterations
    kw = dict(max_iter=2, kkt_tol=1e-12, time_cap=600.0, record_every=3)
    try:
        _call(solver, A, y, lam, L, **kw)
    except ValueError:
        return None
    times = []
    for _ in range(3):
        t = time.perf_counter()
        _call(solver, A, y, lam, L, max_iter=n_iter_timing, kkt_tol=1e-12,
              time_cap=600.0, record_every=n_iter_timing + 1)
        times.append(time.perf_counter() - t)
    per_iter = float(np.median(times)) / n_iter_timing * 1000.0
    rss = _rss() - rss0
    # time-to-KKT run
    t = time.perf_counter()
    res = _call(solver, A, y, lam, L, max_iter=50000, kkt_tol=1e-4,
                time_cap=600.0, record_every=1000)
    return per_iter, rss, res, time.perf_counter() - t


def _rss():
    import psutil
    return float(psutil.Process().memory_info().rss) / 1e6


def _call(solver, A, y, lam, L, **kw):
    if solver == "fista":
        return fista(A, y, lam, L, **kw)
    if solver == "sar_fista":
        return sar_fista(A, y, lam, L, **kw)
    if solver == "pdhg":
        return pdhg(A, y, lam, L, **kw)
    if solver == "admm":
        return admm(A, y, lam, rho=1.0 * L, **kw)
    raise ValueError(solver)


def _one(args, f, w):
    cfg, n, kind, threads = args
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    if kind == "dense":
        m = int(round(0.25 * n))
        A_mat, y, xstar, sup = synthetic_instance(n, m, max(2, n // 50), 0.0, seed=0)
        A = DenseOp(A_mat)
    else:  # operator S3, 128x128
        size = 128
        n = size * size
        m = int(round(0.25 * n))
        phi = PartialDCTOp((size, size), variable_density_mask((size, size), m, seed=0))
        psiT = SynthesisWavelet2D((size, size), "db4", 4)
        A = CompositeOp(phi, psiT)
        u = np.random.default_rng(0).standard_normal(n)
        y = phi.matvec(u)
    L = estimate_L(A, n_iter=100, seed=0)
    lam = 1e-3 * float(np.max(np.abs(A.rmatvec(y))))
    solvers = ["fista", "sar_fista", "pdhg"] + (["admm"] if kind == "dense" and n <= 4096 else [])
    for solver in solvers:
        out = _run_timing(solver, A, y, lam, L, threads)
        if out is None:
            continue
        per_iter, rss, res, t2k = out
        row = {"n": n, "m": A.shape[0], "kind": kind, "solver": solver,
               "threads": threads, "L": round(L, 4),
               "time_per_iter_ms": round(per_iter, 4), "rss_peak_mb": round(rss, 1),
               "n_iter": int(res.n_iter), "time_to_kkt_s": round(t2k, 2),
               "kkt": round(float(res.kkt), 8), "stop_reason": res.stop_reason,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
        w.writerow(row)
        f.flush()
        print(f"[e6] n={n} {kind} {solver} threads={threads} "
              f"{per_iter:.3f}ms/iter rss={rss:.0f}MB t2kkt={t2k:.1f}s {res.stop_reason}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    path = Path(ROOT) / cfg["paths"]["raw"] / "e6"
    path.mkdir(parents=True, exist_ok=True)
    f = open(path / "summary.csv", "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLS)
    if (path / "summary.csv").stat().st_size == 0:
        w.writeheader()

    jobs = [(256, "dense", 32), (1024, "dense", 32), (4096, "dense", 32),
            (16384, "operator", 32), (1024, "dense", 1), (4096, "dense", 1)]
    if args.smoke:
        jobs = [(256, "dense", 32), (1024, "dense", 1)]
    t0 = time.perf_counter()
    for n, kind, threads in jobs:
        _one((cfg, n, kind, threads), f, w)
    f.close()
    print(f"[e6] total wall-clock {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
