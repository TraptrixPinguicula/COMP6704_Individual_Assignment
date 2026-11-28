"""Generate all report figures (PDF) and tables from results/raw/*.csv.

Figures follow the design's visualization standards (§7.4): Okabe-Ito
colorblind-safe palette, fixed color-per-solver (never rank-dependent), thin
lines, log-log convergence plots, 8-9 pt fonts, vector PDF output.

Usage:
  python -m src.make_figures --config configs/design_defaults.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

# Fixed color/style per solver (Okabe-Ito; validated CVD separation).
SOLVER_STYLE = {
    "ista": ("#000000", ":"),
    "fista": ("#0072B2", "-"),
    "fista_restart": ("#56B4E9", "-."),
    "sar_fista": ("#D55E00", "-"),
    "admm": ("#009E73", "--"),
    "pdhg": ("#CC79A7", "-."),
    "cd": ("#E69F00", "--"),
    "omp": ("#999999", ":"),
    "fista_ref": ("#000000", "-"),
}
SENSING_LABEL = {"s1": "Gaussian + DCT", "s2": "Gaussian + db4",
                 "s3": "partial-DCT + db4"}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "lines.linewidth": 1.1, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def _raw(name):
    return pd.read_csv(ROOT / "results" / "raw" / name / "summary.csv")


def _save(fig, name):
    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print(f"[fig] {name}.pdf")


def _legend(ax, solvers, loc="best", ncol=1, fontsize=6.5):
    handles = []
    for s in solvers:
        c, ls = SOLVER_STYLE[s]
        handles.append(plt.Line2D([], [], color=c, ls=ls, label=s.replace("_", "-")))
    ax.legend(handles=handles, loc=loc, ncol=ncol, fontsize=fontsize,
              frameon=False, handlelength=2.2)


def _ci(x, n_boot=1000, seed=0):
    """95% bootstrap CI of the mean."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = [np.mean(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# --------------------------------------------------------------------------
# Fig 1 — phase transition (E3)
# --------------------------------------------------------------------------

def fig1(cfg, smoke_guard=True):
    df = _raw("e3")
    # last row per (delta, rho, solver, seed): full run overrides smoke rows
    df = df.sort_values("timestamp").drop_duplicates(
        ["delta", "rho", "solver", "seed"], keep="last")
    # Success = E_rel <= 1e-3 (+ KKT <= 1e-4 for convex methods; KKT does not
    # apply to OMP whose LS solution has g=0 on its support, and support F1==1
    # is reported separately: at finite lambda the Lasso keeps tiny spurious
    # entries, so exact support is not the right transition criterion).
    df["success"] = (df["E_rel"] <= 1e-3) & \
        ((df["solver"] == "omp") | (df["kkt"] <= 1e-4))
    solvers = ["ista", "fista", "fista_restart", "sar_fista", "admm", "pdhg",
               "cd", "omp", "fista_ref"]
    deltas = sorted(df["delta"].unique())
    rhos = sorted(df["rho"].unique())
    fig, axes = plt.subplots(3, 3, figsize=(6.3, 6.3), sharex=True, sharey=True)
    # estimator boundary from the converged reference (20k-iteration FISTA)
    ref_sub = df[df["solver"] == "fista_ref"]
    ref_grid = ref_sub.pivot_table(index="rho", columns="delta", values="success",
                                   aggfunc="mean").reindex(index=rhos, columns=deltas)
    for ax, s in zip(axes.ravel(), solvers):
        sub = df[df["solver"] == s]
        if len(sub) == 0:
            ax.set_visible(False)
            continue
        grid = sub.pivot_table(index="rho", columns="delta", values="success",
                               aggfunc="mean")
        grid = grid.reindex(index=rhos, columns=deltas)
        im = ax.imshow(grid.values, origin="lower", aspect="auto",
                       vmin=0, vmax=1, cmap="viridis",
                       extent=[deltas[0], deltas[-1], rhos[0], rhos[-1]])
        # own 50% contour (red) + estimator reference boundary (black dashed)
        ax.contour(grid.columns.values, grid.index.values, grid.values,
                   levels=[0.5], colors="red", linewidths=0.8)
        ax.contour(ref_grid.columns.values, ref_grid.index.values, ref_grid.values,
                   levels=[0.5], colors="black", linewidths=0.8, linestyles="--")
        ax.set_title(s.replace("_", "-"), fontsize=7.5)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\delta = m/n$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\rho = k/m$")
    fig.colorbar(im, ax=axes, shrink=0.8, label="success rate")
    _save(fig, "fig1_phase_transition")


# --------------------------------------------------------------------------
# Fig 2 — convergence (E2)
# --------------------------------------------------------------------------

def _e2_curves():
    histdir = ROOT / "results" / "raw" / "hist"
    # full-run files only (n1024); filename: e2_{solver}_sd{seed}_n{n}_m{m}_k{k}.npz
    files = [f for f in sorted(histdir.glob("e2_*.npz")) if "_n1024_" in f.name]
    solvers = ["ista", "fista", "fista_restart", "sar_fista", "admm", "pdhg", "cd"]
    data = {s: [] for s in solvers}
    for f in files:
        stem = f.stem.split("_")
        solver = "_".join(stem[1:-4])
        seed = int(stem[-4].replace("sd", ""))
        if solver not in data:
            continue
        h = np.load(f)
        data[solver].append((seed, h))
    # fstar per seed = min over all solvers' history F
    seeds = sorted({sd for s in solvers for sd, _ in data[s]})
    fstar = {}
    for sd in seeds:
        fstar[sd] = min(float(h["F"].min())
                        for s in solvers
                        for sd2, h in data[s] if sd2 == sd)
    curves = {}
    for s in solvers:
        grid = np.unique(np.concatenate([h["iter"] for _, h in data[s]]))
        grid = grid.astype(int)
        G = []
        for g in grid:
            vals = []
            for sd, h in data[s]:
                if s == "sar_fista" and "stage" in h.files:
                    # final continuation stage only: early stages solve larger
                    # lambdas and their target-lambda objective is non-monotone
                    st = h["stage"]
                    keep = st == st.max()
                    itk, Fk = h["iter"][keep], h["F"][keep]
                else:
                    itk, Fk = h["iter"], h["F"]
                idx = np.searchsorted(itk, g)
                if idx >= len(itk):
                    continue
                F = float(Fk[idx])
                vals.append(np.log10(max(F - fstar[sd], 1e-16) / max(1.0, abs(fstar[sd]))))
            if vals:
                G.append(np.mean(vals))
        curves[s] = (grid, np.array(G))
    return curves, fstar


def fig2(cfg):
    curves, fstar = _e2_curves()
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.85))
    # (a) gap vs iterations (log-log)
    ax = axes[0]
    for s, (it, G) in curves.items():
        c, ls = SOLVER_STYLE[s]
        ax.plot(it, 10 ** G, color=c, ls=ls)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("iteration"); ax.set_ylabel(r"$(F-F^\star)/F^\star$")
    ax.set_ylim(1e-14, 10)
    # (b) gap vs wall-clock
    ax = axes[1]
    histdir = ROOT / "results" / "raw" / "hist"
    for s in curves:
        c, ls = SOLVER_STYLE[s]
        times, gaps = [], []
        for f in sorted(histdir.glob(f"e2_{s}_sd*.npz")):
            if "_n1024_" not in f.name:
                continue
            h = np.load(f)
            sd = int(f.stem.split("_")[-4].replace("sd", ""))
            F = h["F"]
            gaps.append(np.log10(np.maximum(F - fstar[sd], 1e-16) / max(1.0, abs(fstar[sd]))))
            times.append(h["time"])
        T = np.mean(np.stack([np.interp(np.linspace(0, 1, 200), t / t[-1], g)
                              for t, g in zip(times, gaps)]), axis=0)
        ax.plot(np.linspace(0, 1, 200), 10 ** T, color=c, ls=ls)
    ax.set_xscale("linear")
    ax.set_xlabel("normalized wall-clock"); ax.set_yscale("log")
    ax.set_ylim(1e-14, 10)
    # (c) KKT vs iterations
    ax = axes[2]
    histdir = ROOT / "results" / "raw" / "hist"
    for s in curves:
        c, ls = SOLVER_STYLE[s]
        for f in sorted(histdir.glob(f"e2_{s}_sd*.npz")):
            if "_n1024_" not in f.name:
                continue
            h = np.load(f)
            ax.plot(h["iter"], h["kkt"], color=c, ls=ls, alpha=0.25)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axhline(1e-4, color="gray", lw=0.6, ls=":")
    ax.set_xlabel("iteration"); ax.set_ylabel("KKT residual")
    # (d) support churn
    ax = axes[3]
    for s in curves:
        c, ls = SOLVER_STYLE[s]
        for f in sorted(histdir.glob(f"e2_{s}_sd*.npz")):
            if "_n1024_" not in f.name:
                continue
            h = np.load(f)
            ax.plot(h["iter"], h["churn"], color=c, ls=ls, alpha=0.25)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("iteration"); ax.set_ylabel("support churn")
    _legend(axes[0], list(curves), loc="lower left", ncol=2, fontsize=6)
    fig.tight_layout()
    _save(fig, "fig2_convergence")


def table_time_to_tol(cfg):
    histdir = ROOT / "results" / "raw" / "hist"
    rows = []
    for f in sorted(histdir.glob("e2_*.npz")):
        if "_n1024_" not in f.name:
            continue
        stem = f.stem.split("_")
        solver = "_".join(stem[1:-4])
        seed = int(stem[-4].replace("sd", ""))
        h = np.load(f)
        hit = np.flatnonzero(np.asarray(h["kkt"]) <= 1e-4)
        if len(hit):
            i = int(hit[0])
            rows.append({"solver": solver, "seed": seed, "iter_to_tol": int(h["iter"][i]),
                         "time_to_tol": float(h["time"][i])})
    if not rows:
        return
    t = pd.DataFrame(rows)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    t.groupby("solver")[["iter_to_tol", "time_to_tol"]].agg(["mean", "std"]).round(2) \
        .to_csv(out / "e2_time_to_tol.csv")
    print("[table] e2_time_to_tol.csv")


# --------------------------------------------------------------------------
# Fig 3 — reconstruction panel (E4): re-renders selected reconstructions
# --------------------------------------------------------------------------

def fig3(cfg):
    """One combined reconstruction panel: left = Olivetti face (3 sampling
    rates), right = natural patch (2 rates); rows = original + 4 solvers."""
    from src.data import load_olivetti, olivetti_splits, load_natural_patches
    from src.experiment_images import _build_sensing
    from src.operators import estimate_L
    from src.solvers import fista, fista_restart, sar_fista, pdhg
    from src.metrics import psnr

    e4 = _raw("e4")
    oc = cfg["images"]["olivetti"]
    images, targets = load_olivetti(cfg["paths"]["data"])
    _, test_imgs = olivetti_splits(images, targets, tuple(oc["val_subjects"]),
                                   tuple(oc["test_subjects"]))
    budget = cfg["images"].get("budget", 300)
    kkt_tol = cfg["stopping"]["kkt_tol"]
    solvers = ["fista", "fista_restart", "sar_fista", "pdhg"]

    def render_one(u, sensing, size, delta, ms, s, lam_frac, level):
        m = int(round(delta * size * size))
        A, psiT, phi, _ = _build_sensing(sensing, size, m, ms, level)
        L = estimate_L(A, n_iter=150, seed=ms)
        y = phi.matvec(u.ravel())
        lam = lam_frac * float(np.max(np.abs(A.rmatvec(y))))
        kw = dict(max_iter=budget, kkt_tol=kkt_tol, time_cap=600,
                  record_every=budget + 1)
        if s == "fista":
            r = fista(A, y, lam, L, **kw)
        elif s == "fista_restart":
            r = fista_restart(A, y, lam, L, **kw)
        elif s == "sar_fista":
            r = sar_fista(A, y, lam, L, **kw)
        else:
            r = pdhg(A, y, lam, L, **kw)
        u_hat = psiT.matvec(r.x).reshape(size, size)
        return u_hat, psnr(psiT.matvec(r.x), u.ravel())

    # deltas present in the data
    face = test_imgs[0]
    sub = e4[(e4["experiment"] == "e4") & (e4["sensing"] == "s3") &
             (e4["size"] == 64) & (e4["mask_seed"] == 0)]
    face_lam = sub.groupby("delta")["lam_frac"].first()
    face_deltas = sorted(face_lam.index)
    patches = load_natural_patches(seed=cfg["seed"])
    patch = patches[1]  # astronaut patch
    sub = e4[(e4["experiment"].isin(["e4", "e4_nat"])) & (e4["sensing"] == "s3") &
             (e4["size"] == 128) & (e4["mask_seed"] == 0)]
    nat_lam = sub.groupby("delta")["lam_frac"].first()
    nat_deltas = sorted(nat_lam.index)
    nc = cfg["images"]["natural"]

    ncols = len(face_deltas) + len(nat_deltas)
    fig, axes = plt.subplots(1 + len(solvers), ncols, figsize=(6.3, 5.2),
                             squeeze=False)
    # row 0: originals with column titles
    for j, d in enumerate(face_deltas):
        axes[0, j].imshow(face, cmap="gray", vmin=0, vmax=1)
        axes[0, j].set_title(f"face $\\delta$={d}", fontsize=7)
    for j, d in enumerate(nat_deltas):
        axes[0, len(face_deltas) + j].imshow(patch, cmap="gray", vmin=0, vmax=1)
        axes[0, len(face_deltas) + j].set_title(f"patch $\\delta$={d}", fontsize=7)
    axes[0, 0].set_ylabel("original", fontsize=7)
    # solver rows
    for i, s in enumerate(solvers):
        for j, d in enumerate(face_deltas):
            u_hat, p = render_one(face, "s3", 64, d, 0, s, face_lam[d], oc["level"])
            axes[i + 1, j].imshow(u_hat, cmap="gray", vmin=0, vmax=1)
            axes[i + 1, j].set_title(f"{p:.1f} dB", fontsize=6.5)
        for j, d in enumerate(nat_deltas):
            u_hat, p = render_one(patch, "s3", 128, d, 0, s, nat_lam[d], nc["level"])
            axes[i + 1, len(face_deltas) + j].imshow(u_hat, cmap="gray", vmin=0, vmax=1)
            axes[i + 1, len(face_deltas) + j].set_title(f"{p:.1f} dB", fontsize=6.5)
        axes[i + 1, 0].set_ylabel(s.replace("_", "-"), fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    # light separator between face and natural halves
    if nat_deltas:
        frac = (len(face_deltas) - 0.5) / ncols
        for ax in axes[:, 0]:
            ax.plot([frac, frac], [0, 1], color="lightgray", lw=0.8,
                    transform=ax.transAxes)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    _save(fig, "fig3_reconstruction")


# --------------------------------------------------------------------------
# Fig 4 — image statistics (E4)
# --------------------------------------------------------------------------

def fig4(cfg):
    df = _raw("e4")
    ol = df[df["size"] == 64]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2))
    ax = axes[0]
    for sensing in ["s1", "s2", "s3"]:
        for s, (c, ls) in [("fista", SOLVER_STYLE["fista"]),
                           ("sar_fista", SOLVER_STYLE["sar_fista"]),
                           ("pdhg", SOLVER_STYLE["pdhg"])]:
            sub = ol[(ol["sensing"] == sensing) & (ol["solver"] == s)]
            means, los, his = [], [], []
            for d in sorted(sub["delta"].unique()):
                v = sub[sub["delta"] == d]["PSNR"]
                lo, hi = _ci(v.values)
                means.append(v.mean()); los.append(lo); his.append(hi)
            ax.errorbar(sorted(sub["delta"].unique()), means,
                        yerr=[np.array(means) - np.array(los), np.array(his) - np.array(means)],
                        color=c, ls=ls, label=f"{SENSING_LABEL[sensing]}, {s}", capsize=1.5, lw=1)
    ax.set_xlabel(r"$\delta$"); ax.set_ylabel("PSNR (dB)")
    ax.legend(fontsize=5.5, frameon=False)
    # raw vs debiased
    ax = axes[1]
    deb = ol[ol["debias_status"].isin(["lstsq_ok", "lsqr"])]
    for sensing in ["s1", "s2", "s3"]:
        sub = deb[(deb["sensing"] == sensing)]
        ax.scatter(sub["PSNR"], sub["PSNR_d"], s=6, alpha=0.4,
                   label=SENSING_LABEL[sensing])
    ax.plot([10, 40], [10, 40], color="gray", lw=0.6, ls=":")
    ax.set_xlabel("PSNR raw (dB)"); ax.set_ylabel("PSNR debiased (dB)")
    ax.legend(fontsize=5.5, frameon=False)
    # time-quality: time-to-tol vs PSNR (fista vs sar)
    ax = axes[2]
    for s in ["fista", "sar_fista", "pdhg"]:
        sub = ol[(ol["solver"] == s) & (ol["stop_reason"] == "kkt") & (ol["time"] > 0)]
        if len(sub):
            ax.scatter(sub["time"] * 1000, sub["PSNR"], s=6, alpha=0.4, label=s)
    ax.set_xscale("log")
    ax.set_xlabel("time (ms)"); ax.set_ylabel("PSNR (dB)")
    ax.legend(fontsize=5.5, frameon=False)
    fig.tight_layout()
    _save(fig, "fig4_images")

    # table: PSNR/SSIM/time at delta=0.25
    t = ol[ol["delta"] == 0.25].groupby(["sensing", "solver"]).agg(
        PSNR=("PSNR", "mean"), PSNR_d=("PSNR_d", "mean"),
        SSIM=("SSIM", "mean"), time_ms=("time", lambda x: x.mean() * 1000)) \
        .round(2)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "e4_delta025.csv")
    print("[table] e4_delta025.csv")


# --------------------------------------------------------------------------
# Fig 5 — stability (E5a/E5b/E5c)
# --------------------------------------------------------------------------

def fig5(cfg):
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1))
    # (a) noise
    ax = axes[0]
    df = _raw("e5a")
    for s in ["ista", "fista", "sar_fista", "admm", "pdhg", "omp"]:
        sub = df[df["solver"] == s].groupby("noise_rel")["E_rel"]
        means, los, his = [], [], []
        for ns in sorted(df["noise_rel"].unique()):
            v = sub.get_group(ns)
            lo, hi = _ci(v.values)
            means.append(v.mean()); los.append(lo); his.append(hi)
        c, ls = SOLVER_STYLE[s]
        ax.errorbar(sorted(df["noise_rel"].unique()), means,
                    yerr=[np.array(means) - np.array(los), np.array(his) - np.array(means)],
                    color=c, ls=ls, label=s, capsize=1.5, lw=1)
    ax.set_xlabel(r"$\sigma_{rel}$"); ax.set_ylabel(r"$E_{rel}$")
    ax.set_yscale("log")
    ax.legend(fontsize=5.5, frameon=False, ncol=2)
    # (b) lambda sensitivity
    ax = axes[1]
    df = _raw("e5b")
    for s in ["ista", "fista", "sar_fista", "admm", "pdhg"]:
        sub = df[df["solver"] == s].groupby("lam_frac")["E_rel"]
        c, ls = SOLVER_STYLE[s]
        ax.plot(sorted(df["lam_frac"].unique()), [sub.get_group(x).mean()
                for x in sorted(df["lam_frac"].unique())], color=c, ls=ls)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\lambda/\lambda_{\max}$"); ax.set_ylabel(r"$E_{rel}$")
    # (c) conditioning
    ax = axes[2]
    df = _raw("e5c")
    for s in ["ista", "fista", "fista_restart", "sar_fista", "admm", "pdhg"]:
        sub = df[df["solver"] == s].groupby("kappa")["n_iter"]
        c, ls = SOLVER_STYLE[s]
        ax.plot(sorted(df["kappa"].unique()), [sub.get_group(x).mean()
                for x in sorted(df["kappa"].unique())], color=c, ls=ls, label=s)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\kappa_A$"); ax.set_ylabel("iter to KKT")
    ax.legend(fontsize=5.5, frameon=False, ncol=2)
    fig.tight_layout()
    _save(fig, "fig5_stability")


# --------------------------------------------------------------------------
# Fig 6 — scaling (E6) + ablation (E7)
# --------------------------------------------------------------------------

def fig6(cfg):
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1))
    ax = axes[0]
    df = _raw("e6")
    df32 = df[df["threads"] == 32]
    for s in ["fista", "sar_fista", "pdhg", "admm"]:
        sub = df32[df32["solver"] == s]
        if len(sub):
            c, ls = SOLVER_STYLE[s]
            ax.plot(sub["n"], sub["time_per_iter_ms"], color=c, ls=ls, marker="o",
                    ms=3, label=s)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n"); ax.set_ylabel("ms / iteration")
    ax.legend(fontsize=5.5, frameon=False)
    # thread scaling
    ax = axes[1]
    piv = df.pivot_table(index=["n", "solver"], columns="threads",
                         values="time_per_iter_ms", aggfunc="mean")
    if 1 in piv.columns and 32 in piv.columns:
        ratio = piv[1] / piv[32]
        ax.bar(range(len(ratio)), ratio.values, color="#56B4E9", width=0.6)
        ax.set_xticks(range(len(ratio)))
        ax.set_xticklabels([f"{n},{s}" for n, s in ratio.index], rotation=45, fontsize=5.5)
        ax.axhline(1.0, color="gray", lw=0.6, ls=":")
        ax.set_ylabel("speedup 32 vs 1 thread")
    # ablation bars
    ax = axes[2]
    df = _raw("e7")
    sub = df[df["experiment"] == "e7_syn"]
    for lf, marker in [(1e-4, "o"), (1e-5, "s")]:
        agg = sub[sub["lam_frac"] == lf].groupby("variant")["n_iter"].mean()
        for i, v in enumerate(["A0_fista", "A1_restart", "A2_bb_restart", "A3_continuation"]):
            if v in agg.index:
                ax.bar(i + (0 if lf == 1e-4 else 0.3), agg[v], width=0.28,
                       color=["#0072B2", "#56B4E9", "#E69F00", "#D55E00"][i],
                       label=rf"$\lambda$={lf:.0e}" if i == 0 else None)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["FISTA", "+restart", "+BB", "+cont."], fontsize=6.5)
    ax.set_ylabel("iter to KKT")
    ax.legend(fontsize=5.5, frameon=False)
    fig.tight_layout()
    _save(fig, "fig6_scaling_ablation")

    # table: ablation deltas
    t = _raw("e7")
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    t[t["experiment"] == "e7_syn"].groupby(["lam_frac", "variant"])[["n_iter", "time", "E_rel"]] \
        .mean().round(4).to_csv(out / "e7_ablation_syn.csv")
    t[t["experiment"] == "e7_img"].groupby("variant")[["PSNR", "PSNR_d", "time"]] \
        .mean().round(3).to_csv(out / "e7_ablation_img.csv")
    print("[table] e7_ablation_*.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    for name, fn in [("fig1_phase_transition", fig1), ("fig2_convergence", fig2),
                     ("fig3_panel_face", fig3), ("fig4_images", fig4),
                     ("fig5_stability", fig5), ("fig6_scaling_ablation", fig6)]:
        try:
            fn(cfg)
        except FileNotFoundError as e:
            print(f"[fig] SKIP {name}: {e}")
        except Exception as e:
            print(f"[fig] ERROR {name}: {type(e).__name__}: {e}")
    try:
        table_time_to_tol(cfg)
    except Exception as e:
        print(f"[table] ERROR time_to_tol: {e}")


if __name__ == "__main__":
    sys.exit(main())
