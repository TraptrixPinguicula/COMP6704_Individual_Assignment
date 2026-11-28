"""Synthetic experiments: E2 (convergence), E3 (phase transition),
E5a (noise stability), E5c (conditioning).

Usage:
  python -m src.experiment_synthetic --config configs/design_defaults.json \
      --exp e2 [--smoke] [--full]

All runs append one row per solver run to results/raw/<exp>/summary.csv;
E2 additionally saves per-iteration histories to results/raw/hist/*.npz.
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

from src.data import synthetic_instance, conditioned_matrix
from src.operators import DenseOp, estimate_L
from src.metrics import kkt_residual, dual_gap, rel_error, support, support_f1
from src.solvers import (ista, fista, fista_restart, admm, pdhg, cd, omp, sar_fista)

ROOT = Path(__file__).resolve().parent.parent

SUMMARY_COLS = [
    "experiment", "solver", "status", "n_iter", "time", "F", "kkt", "gap",
    "E_rel", "prec", "rec", "f1", "supp_size", "stop_reason", "L", "lam",
    "lam_frac", "seed", "n", "m", "k", "delta", "rho", "kappa", "noise_rel",
    "sigma", "alpha", "timestamp",
]

E3_SOLVERS = ["ista", "fista", "fista_restart", "sar_fista", "admm", "pdhg", "cd", "omp"]
E5A_SOLVERS = ["ista", "fista", "sar_fista", "admm", "pdhg", "omp"]


def _solve(solver, A, y, lam, L, max_iter, kkt_tol, time_cap, record_every=1,
           rho_rel=1.0, omp_k=None, omp_sigma=None, fstar=None):
    kw = dict(kkt_tol=kkt_tol, time_cap=time_cap, record_every=record_every)
    if solver == "ista":
        return ista(A, y, lam, L, max_iter=max_iter, **kw)
    if solver == "fista":
        return fista(A, y, lam, L, max_iter=max_iter, **kw)
    if solver == "fista_restart":
        return fista_restart(A, y, lam, L, max_iter=max_iter, **kw)
    if solver == "sar_fista":
        return sar_fista(A, y, lam, L, max_iter=max_iter, **kw)
    if solver == "admm":
        return admm(A, y, lam, rho=rho_rel * L, max_iter=max_iter, **kw)
    if solver == "pdhg":
        return pdhg(A, y, lam, L, max_iter=max_iter, **kw)
    if solver == "cd":
        return cd(A, y, lam, max_sweeps=max_iter, **kw)
    if solver == "omp":
        return omp(A, y, k=omp_k, sigma=omp_sigma, time_cap=time_cap)
    raise ValueError(f"unknown solver {solver}")


def _summarize(experiment, solver, A, y, lam, res, xstar, sup_star, meta):
    x = res.x
    r = y - A @ x
    F = 0.5 * float(r @ r) + lam * float(np.abs(x).sum())
    if np.isfinite(F) and np.isfinite(x).all() and F <= 1e6 * (0.5 * float(y @ y)):
        status = "ok"
        kkt = kkt_residual(DenseOp(A), y, x, lam)
        gap = dual_gap(DenseOp(A), y, x, lam)
        E_rel = rel_error(x, xstar)
        sup_hat = support(x)
        prec, rec, f1 = support_f1(sup_hat, sup_star)
        supp_size = int(len(sup_hat))
    else:
        status, kkt, gap, E_rel, prec, rec, f1 = "failed", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
        supp_size = -1
    return {
        "experiment": experiment, "solver": solver, "status": status,
        "n_iter": int(res.n_iter), "time": float(res.time), "F": F, "kkt": kkt,
        "gap": gap, "E_rel": E_rel, "prec": prec, "rec": rec, "f1": f1,
        "supp_size": supp_size, "stop_reason": res.stop_reason,
        "L": float(meta["L"]), "lam": float(lam), "lam_frac": meta.get("lam_frac"),
        "seed": int(meta["seed"]), "n": int(meta["n"]), "m": int(meta["m"]),
        "k": int(meta["k"]), "delta": meta.get("delta"), "rho": meta.get("rho"),
        "kappa": meta.get("kappa"), "noise_rel": meta.get("noise_rel"),
        "sigma": meta.get("sigma"), "alpha": meta.get("alpha"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


class Sink:
    """CSV appender + history saver."""

    def __init__(self, cfg, experiment, save_hist):
        paths = cfg["paths"]
        self.outdir = Path(ROOT) / paths["raw"] / experiment
        self.histdir = Path(ROOT) / paths["hist"]
        self.outdir.mkdir(parents=True, exist_ok=True)
        if save_hist:
            self.histdir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.outdir / "summary.csv"
        self.new_file = not self.csv_path.exists()
        self.save_hist = save_hist
        self._f = open(self.csv_path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=SUMMARY_COLS)
        if self.new_file:
            self._w.writeheader()

    def add(self, row, res=None, tag=""):
        self._w.writerow(row)
        self._f.flush()
        if self.save_hist and res is not None and res.hist:
            name = f"{row['experiment']}_{row['solver']}_sd{row['seed']}_n{row['n']}_m{row['m']}_k{row['k']}{tag}.npz"
            np.savez(self.histdir / name, **{k: np.asarray(v) for k, v in res.hist.items()})

    def close(self):
        self._f.close()


# --------------------------------------------------------------------------
# E2 — convergence rates and time-to-tolerance
# --------------------------------------------------------------------------

def run_e2(cfg, smoke):
    p = cfg["synthetic"]
    n, m, k = (256, 128, 10) if smoke else (p["n"], p["m"], p["k"])
    seeds = [0] if smoke else p["seeds"]
    lam_frac = p["lambda_frac"]
    kkt_tol = cfg["stopping"]["kkt_tol"]
    time_cap = cfg["stopping"]["time_cap_sec"]
    sink = Sink(cfg, "e2", save_hist=True)
    for seed in seeds:
        A, y, xstar, sup = synthetic_instance(n, m, k, 0.0, seed)
        L = estimate_L(DenseOp(A), n_iter=100, seed=seed)
        lam = lam_frac * float(np.max(np.abs(A.T @ y)))
        meta = {"L": L, "seed": seed, "n": n, "m": m, "k": k, "lam_frac": lam_frac}
        for solver in ["ista", "fista", "fista_restart", "sar_fista", "admm", "pdhg", "cd", "omp"]:
            mi = p["max_iter"][solver]
            if smoke:
                mi = max(mi // 8, 200)
            t0 = time.perf_counter()
            res = _solve(solver, A, y, lam, L, mi, kkt_tol, time_cap,
                         record_every=1, omp_k=k)
            row = _summarize("e2", solver, A, y, lam, res, xstar, sup, meta)
            sink.add(row, res)
            print(f"[e2] seed={seed} {solver:14s} iter={res.n_iter:6d} t={time.perf_counter()-t0:6.2f}s "
                  f"kkt={row['kkt']:.3e} E_rel={row['E_rel']:.3e} {res.stop_reason}", flush=True)
    sink.close()
    print(f"[e2] done -> {sink.csv_path}")


# --------------------------------------------------------------------------
# E3 — phase transition
# --------------------------------------------------------------------------

def run_e3(cfg, smoke):
    pt = cfg["phase_transition"]
    n = int(pt["n"])
    deltas = pt["delta_grid"][::3] if smoke else pt["delta_grid"]
    rhos = pt["rho_grid"][::4] if smoke else pt["rho_grid"]
    seeds = 1 if smoke else int(pt["seeds"])
    lam_frac = pt["lambda_frac"]
    max_iter = int(pt["max_iter"])
    ref_cfg = pt["reference"]
    kkt_tol = cfg["stopping"]["kkt_tol"]
    time_cap = cfg["stopping"]["time_cap_sec"]
    sink = Sink(cfg, "e3", save_hist=False)
    total = len(deltas) * len(rhos) * seeds * (len(E3_SOLVERS) + 1)
    done = 0
    for delta in deltas:
        m = int(round(delta * n))
        for rho in rhos:
            k = max(1, int(round(rho * m)))
            for seed in range(seeds):
                A, y, xstar, sup = synthetic_instance(n, m, k, 0.0, seed)
                L = estimate_L(DenseOp(A), n_iter=100, seed=seed)
                lam = lam_frac * float(np.max(np.abs(A.T @ y)))
                meta = {"L": L, "seed": seed, "n": n, "m": m, "k": k, "delta": delta,
                        "rho": rho, "lam_frac": lam_frac}
                for solver in E3_SOLVERS:
                    res = _solve(solver, A, y, lam, L, max_iter, kkt_tol, time_cap,
                                 record_every=max_iter + 1, omp_k=k)
                    sink.add(_summarize("e3", solver, A, y, lam, res, xstar, sup, meta))
                    done += 1
                # high-budget converged reference: the estimator's own boundary (B1)
                res = _solve(ref_cfg["solver"], A, y, lam, L, int(ref_cfg["max_iter"]),
                             kkt_tol, time_cap, record_every=int(ref_cfg["max_iter"]) + 1)
                sink.add(_summarize("e3", f"{ref_cfg['solver']}_ref", A, y, lam, res, xstar, sup, meta))
                done += 1
                if done % 100 == 0 or done == total:
                    print(f"[e3] {done}/{total}", flush=True)
    sink.close()
    print(f"[e3] done -> {sink.csv_path}")


# --------------------------------------------------------------------------
# E5a — noise stability
# --------------------------------------------------------------------------

def run_e5a(cfg, smoke):
    ns = cfg["noise_stability"]
    n, m, k = (256, 128, 10) if smoke else (ns["n"], ns["m"], ns["k"])
    sigmas = ns["sigma_rel"][:2] if smoke else ns["sigma_rel"]
    seeds = [0] if smoke else ns["seeds"]
    kkt_tol = cfg["stopping"]["kkt_tol"]
    time_cap = cfg["stopping"]["time_cap_sec"]
    mi = {s: (v if not smoke else max(v // 8, 200)) for s, v in cfg["synthetic"]["max_iter"].items()}

    # select alpha (lambda multiplier) on validation seeds, averaged over sigma>0
    alpha = 1.0
    sig_pos = [s for s in sigmas if s > 0]
    if sig_pos:
        best = (None, np.inf)
        for a in ns["alpha_grid"]:
            errs = []
            for vseed in ns["val_seeds"]:
                A, y, xstar, sup = synthetic_instance(n, m, k, 0.0, vseed)
                for s in sig_pos:
                    yv = y.copy()
                    rng = np.random.default_rng(vseed * 1000 + int(s * 1000))
                    yv = y + (s * float(np.linalg.norm(y))) * rng.standard_normal(m)
                    L = estimate_L(DenseOp(A), n_iter=100, seed=vseed)
                    lam = a * (s * float(np.linalg.norm(y))) * np.sqrt(2 * np.log(n))
                    res = fista(A, yv, lam, L, max_iter=mi["fista"], kkt_tol=kkt_tol,
                                time_cap=time_cap, record_every=mi["fista"] + 1)
                    errs.append(rel_error(res.x, xstar))
            mval = float(np.mean(errs))
            if mval < best[1]:
                best = (a, mval)
        alpha = best[0]
        print(f"[e5a] selected alpha={alpha} (val mean E_rel={best[1]:.4f})", flush=True)

    sink = Sink(cfg, "e5a", save_hist=False)
    for seed in seeds:
        for s in sigmas:
            A, y, xstar, sup = synthetic_instance(n, m, k, s, seed)
            L = estimate_L(DenseOp(A), n_iter=100, seed=seed)
            if s > 0:
                sigma = s * float(np.linalg.norm(A @ xstar))
                lam = alpha * sigma * np.sqrt(2 * np.log(n))
                lam_frac_used = None
            else:
                sigma = 0.0
                lam = ns["lambda_frac_zero_noise"] * float(np.max(np.abs(A.T @ y)))
                lam_frac_used = ns["lambda_frac_zero_noise"]
            meta = {"L": L, "seed": seed, "n": n, "m": m, "k": k, "noise_rel": s,
                    "sigma": sigma, "alpha": alpha, "lam_frac": lam_frac_used}
            for solver in E5A_SOLVERS:
                res = _solve(solver, A, y, lam, L, mi[solver], kkt_tol, time_cap,
                             record_every=mi[solver] + 1, omp_sigma=sigma if s > 0 else None)
                sink.add(_summarize("e5a", solver, A, y, lam, res, xstar, sup, meta))
            print(f"[e5a] seed={seed} sigma_rel={s} done", flush=True)
    sink.close()
    print(f"[e5a] done -> {sink.csv_path}")


# --------------------------------------------------------------------------
# E5b — lambda sensitivity (U-shaped curve per method)
# --------------------------------------------------------------------------

def run_e5b(cfg, smoke):
    n, m, k = (256, 128, 10) if smoke else (512, 256, 20)
    seeds = [0] if smoke else [0, 1, 2]
    fracs = [1e-4, 1e-2, 1e-1] if smoke else [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1]
    kkt_tol = cfg["stopping"]["kkt_tol"]
    time_cap = cfg["stopping"]["time_cap_sec"]
    mi = {s: (v if not smoke else max(v // 8, 200)) for s, v in cfg["synthetic"]["max_iter"].items()}
    sink = Sink(cfg, "e5b", save_hist=False)
    for seed in seeds:
        A, y, xstar, sup = synthetic_instance(n, m, k, 0.05, seed)  # mild noise: U-curve visible
        L = estimate_L(DenseOp(A), n_iter=100, seed=seed)
        for frac in fracs:
            lam = frac * float(np.max(np.abs(A.T @ y)))
            meta = {"L": L, "seed": seed, "n": n, "m": m, "k": k, "lam_frac": frac,
                    "noise_rel": 0.05}
            for solver in ["ista", "fista", "sar_fista", "admm", "pdhg"]:
                res = _solve(solver, A, y, lam, L, mi[solver], kkt_tol, time_cap,
                             record_every=mi[solver] + 1)
                sink.add(_summarize("e5b", solver, A, y, lam, res, xstar, sup, meta))
            print(f"[e5b] seed={seed} frac={frac} done", flush=True)
    sink.close()
    print(f"[e5b] done -> {sink.csv_path}")


# --------------------------------------------------------------------------
# E5c — conditioning (spectral condition of A, amendment A1)
# --------------------------------------------------------------------------

def run_e5c(cfg, smoke):
    c = cfg["conditioning"]
    n, m, k = int(c["n"]), int(c["m"]), int(c["k"])
    kappas = c["kappa"][:2] if smoke else c["kappa"]
    seeds = c["seeds"][:1] if smoke else c["seeds"]
    kkt_tol = cfg["stopping"]["kkt_tol"]
    time_cap = cfg["stopping"]["time_cap_sec"]
    sink = Sink(cfg, "e5c", save_hist=False)
    for kappa in kappas:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            A = conditioned_matrix(m, n, kappa, seed)
            sup = rng.choice(n, size=k, replace=False)
            sup.sort()
            xstar = np.zeros(n)
            xstar[sup] = rng.standard_normal(k)
            y = A @ xstar
            L = estimate_L(DenseOp(A), n_iter=100, seed=seed)
            lam = 1e-4 * float(np.max(np.abs(A.T @ y)))
            meta = {"L": L, "seed": seed, "n": n, "m": m, "k": k, "kappa": kappa,
                    "lam_frac": 1e-4}
            for solver in c["solvers"]:
                mi = c["max_iter"][solver]
                # record_every=100 keeps per-iteration KKT checks active
                # (early stopping is the metric here: iter/time to KKT 1e-4)
                res = _solve(solver, A, y, lam, L, mi, kkt_tol, time_cap,
                             record_every=100)
                sink.add(_summarize("e5c", solver, A, y, lam, res, xstar, sup, meta))
            print(f"[e5c] kappa={kappa} seed={seed} done", flush=True)
    sink.close()
    print(f"[e5c] done -> {sink.csv_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--exp", choices=["e2", "e3", "e5a", "e5b", "e5c"], default="e2")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true", help="explicit full run (default when --smoke absent)")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    for var in cfg.get("threads_env", []):
        os.environ[var] = str(cfg.get("threads", 32))

    runners = {"e2": run_e2, "e3": run_e3, "e5a": run_e5a, "e5b": run_e5b, "e5c": run_e5c}
    t0 = time.perf_counter()
    runners[args.exp](cfg, args.smoke)
    print(f"[{args.exp}] total wall-clock {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
