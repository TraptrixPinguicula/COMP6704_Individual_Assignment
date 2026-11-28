# COMP 6704 Individual Assignment — Sparse Recovery Benchmark

**Title:** *Proximal Splitting Algorithms for Sparse Recovery: Convergence, Phase Transitions, and a Restarted FISTA Variant*

This repository holds the experiment design, code, raw results, and report for the
COMP 6704 individual assignment (PolyU, Fall 2026). The individual topic is
deliberately **different from the Group 1 project** (deep-learning optimizer
comparison): here we study **convex sparse recovery / Lasso** with proximal
splitting, primal–dual, coordinate, and greedy methods, plus a proposed
practical accelerator (**SAR-FISTA**: safeguarded Barzilai–Borwein steps +
adaptive restart + λ-continuation).

## Environment (verified on this machine)

| Item | Value |
|---|---|
| OS | Windows 11 Home China 10.0.26200, 64-bit |
| CPU | AMD Ryzen 9 8940HX, 16C / 32T |
| RAM | 32 GB |
| Python | 3.13.5 (Anaconda, `D:\anaconda\python.exe`) |
| Core libs | NumPy 2.1.3 (MKL), SciPy 1.15.3, scikit-learn 1.6.1, scikit-image 0.25.0, PyWavelets 1.8.0, matplotlib 3.10.0, pandas 2.2.3 |

No new dependencies; CPU-only (dense gemv is memory-bandwidth bound at
~38 GB/s, so a GPU would not help the dense-sensing experiments at these sizes).

## Reproduction

```bash
pip install -r requirements.txt

# unit tests (E1 correctness: adjoint, perfect reconstruction, L estimate,
# solvers vs sklearn Lasso, degenerate-sensing canary)
python -m pytest tests -q

# synthetic experiments (E2 convergence, E3 phase transition, E5a noise,
# E5b lambda sensitivity, E5c conditioning); --smoke = <60 s sanity run
python -m src.experiment_synthetic --config configs/design_defaults.json --exp e2 --full
python -m src.experiment_synthetic --config configs/design_defaults.json --exp e3 --full
python -m src.experiment_synthetic --config configs/design_defaults.json --exp e5a --full
python -m src.experiment_synthetic --config configs/design_defaults.json --exp e5b --full
python -m src.experiment_synthetic --config configs/design_defaults.json --exp e5c --full

# image experiments (E4); optional --sections olivetti,natural,shepp
# and --resume (skip rows already present in the summary CSV)
python -m src.experiment_images  --config configs/design_defaults.json
python -m src.experiment_images  --config configs/design_defaults.json --resume

# ablation (E7) and scaling (E6)
python -m src.experiment_ablation  --config configs/design_defaults.json
python -m src.experiment_scaling   --config configs/design_defaults.json

# figures + tables from raw CSVs
python -m src.make_figures --config configs/design_defaults.json
```

Expected runtimes (this machine, 32 MKL threads): E2 ≈ 4 min; E3 ≈ 40 min;
E5a/b/c ≈ 5–10 min each; E4 ≈ 2–3 h (bandwidth-bound dense sensing);
E7 ≈ 20 min; E6 ≈ 10 min.

## Outputs

- `results/raw/<exp>/summary.csv` — one row per solver run (incl. KKT, dual
  gap, E_rel, stop_reason, status); E2 histories in `results/raw/hist/*.npz`.
- `results/figures/*.pdf` — fig1 (phase transitions), fig2 (convergence),
  fig3 (reconstruction panels), fig4 (image statistics), fig5 (stability),
  fig6 (scaling + ablation).
- `results/tables/*.csv` — time-to-tolerance, image PSNR at δ=0.25, ablation.

## Design notes

- Full experiment design: `EXPERIMENT_DESIGN.md` (incl. §0.5 review amendments).
- Report: `report/main.tex` + `report/refs.bib` (NeurIPS 2025 template, compile
  on Overleaf; copy `results/figures/*.pdf` into `report/figures/`).
- All randomness is seed-driven and config-driven; per-run CSV rows record the
  config-relevant fields (no manual numbers anywhere).
- The success criterion of the phase-transition experiment is
  E_rel ≤ 1e-3 (+ KKT ≤ 1e-4 for convex methods; OMP is judged by E_rel only,
  since its LS refit makes the Lasso KKT vacuous). Support F1 is reported
  separately because finite-λ Lasso solutions carry tiny spurious entries.

## Data

- Olivetti Faces (400 × 64×64) — cached at `data/olivetti_py3.pkz` (1.4 MB),
  loaded via `sklearn.datasets.fetch_olivetti_faces`; split **by subject**
  (subjects 0–1 validation, 2–11 test).
- scikit-image bundled images (`camera`, `astronaut`, `brick`, `grass`,
  `shepp_logan_phantom`) — no download.
- Synthetic sparse signals — generated from seeds in the config.

## Scope note

The report states that this work differs from the group project in problem
class (convex sparse recovery vs non-convex network training), algorithms
(ISTA/FISTA/ADMM/PDHG/CD/OMP/SAR-FISTA vs SGD/Adam/Muon/Shampoo/…), data
(synthetic sparse signals, Olivetti faces, natural images vs MNIST and a tiny
Transformer), and metrics (KKT/objective gap/recovery error/PSNR vs training
loss/accuracy).

## License / attribution

Course assignment. Public datasets retain their original licenses; see
`EXPERIMENT_DESIGN.md` §13 for references.
