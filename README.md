# CATS: Counterfactual Advantage-Guided Thompson Sampling for High-Dimensional Feature Selection

Official Python/R implementation and reproducibility suite for the paper:

> **Counterfactual Advantage-Guided Thompson Sampling for High-Dimensional Feature Selection**  
> Yuan Le\* and Xi Lin

---

## Overview

**CATS** (**C**ounterfactual **A**dvantage-guided **T**hompson **S**ampling) is a unified sequential feature selection framework for high-dimensional regression and classification ($p \ge 100$ and $p > n$). It resolves three structural bottlenecks of existing Markov decision process (MDP) and Bayesian bandit selectors:

1. **Closed-Form EBIC-Inspired Hierarchical Orthogonalized Ridge LOOCV Utility (`cats/utility.py`)**: Evaluates linear, orthogonalized additive quadratic, and pairwise interaction bases via exact fixed-design spectral leave-one-out cross-validation with EBIC-inspired complexity penalties (and stratified/uniform working subsample cap `max_n=2000`), eliminating repeated $K$-fold refitting.
2. **Safe Committed Transitions & Bounded Synergy Lookahead (`cats/selectors.py`)**: Prevents noise contamination along sequential trajectories while uncovering pure pairwise interactions (such as zero-main-effect XOR pairs) through bounded speculative lookahead ($W=5$) and backward passenger pruning.
3. **Episodic Counterfactual Leave-One-Out Advantage & Coverage-Gated Dual Early Stopping**: Replaces decaying one-step TD-error signs with an episodic counterfactual LOO advantage $A_{\mathrm{CF}}(f; s_L) = \mathcal{M}(s_L) - \mathcal{M}(s_L \setminus \{f\})$ (order-invariant conditional on $s_L$) that avoids TD reward collapse and strongly suppresses collinear proxy features.

---

## Repository Structure

```text
CATS/
├── cats/                      # Core installable Python package
│   ├── __init__.py            # Public API exports (including load_lsvt_voice_with_groups)
│   ├── selectors.py           # CATSSelector (Algorithm 1)
│   ├── utility.py             # Closed-form Hierarchical Ridge LOOCV-EBIC utility
│   ├── baselines.py           # Competing selectors (RS-Greedy-H, FSTD-H/CV, FUSE-H/CV, TVS-RF, LASSO/L1, RF, R bridges)
│   ├── datasets.py            # Synthetic generators (D1-D7) & real-world dataset loaders
│   ├── metrics.py             # Precision, Recall, F1, FDP, and Hamming Distance utilities
│   └── r/                     # Native R bridges for official TVS-BART, TVS-SSL, DART, and SSLASSO
│       ├── r_baselines.R
│       └── tvs_official.R
├── data/                      # Offline archived high-dimensional real-world benchmarks
│   ├── madelon/               # OpenML 1485 Madelon (n=2600, p=500, binary classification)
│   ├── lsvt_voice/            # UCI 282 / OpenML 1484 LSVT Voice (n=126, p=307, 14-subject IDs in lsvt_subjects.csv)
│   ├── pah/                   # OpenML 424 QSAR PAH (n=80, p=112, p > n regression)
│   └── tecator/               # OpenML 505 Tecator NIR 100-channel spectroscopy (n=240, p=100 regression)
├── benchmarks/                # Paper reproduction and figure generation scripts
│   ├── run_benchmarks.py      # Master CLI runner for all synthetic, ablation, runtime, and real suites
│   ├── run_revision_updates.py # Round-2 revision suite (D7, TD diagnostic, repeated CV, Wilcoxon, speedup CIs)
│   ├── run_round3_updates.py  # Round-3 suite: RS-Greedy-H, TVS-SSL, LOSO-14 LSVT, symmetric tie-breaking, Nadeau-Bengio tests, p=500..2000 scaling
│   └── plot_real_figures.py   # Vector PDF generator for Figure 4.1
├── examples/
│   └── quickstart.py          # Minimal 30-second regression & classification usage demo
├── results/                   # Precomputed CSV summaries (including dim_scaling_summary.csv, real_stat_tests.csv)
├── tests/
│   └── test_cats.py           # Automated 12-test unit and invariant suite
├── pyproject.toml             # PEP 621 package configuration
├── requirements.txt           # Core Python dependencies
├── requirements-lock.txt      # Full pip-freeze package snapshot
├── environment_versions.txt   # Exact pinned software & BLAS versions used for paper tables
└── LICENSE                    # MIT License
```

---

## Installation

### 1. Python Package (Core `CATSSelector` & Python Baselines)

Requires **Python >= 3.9**:

```bash
git clone https://github.com/leyuanheart/CATS.git
cd CATS
pip install -e .
```

### 2. Optional R Dependencies (Only for Reproducing Native R Competitors: `TVS-BART`, `TVS-SSL`, `DART`, `SSLASSO`)

`CATSSelector` itself is **100% pure Python** (NumPy / SciPy / scikit-learn). To run the native R regression baselines (`TVS-BART`, `TVS-SSL`, `DART`, `SSLASSO`) in `benchmarks/run_benchmarks.py` or `benchmarks/run_round3_updates.py`, ensure `Rscript` is on your `PATH` (or set the `RSCRIPT_EXE` environment variable) with R packages `BART` and `SSLASSO` installed:

```r
install.packages(c("BART", "SSLASSO"))
```

---

## Quickstart

```python
from cats import CATSSelector, generate_redundant_friedman_d5

# Generate nonlinear regression data with strongly collinear noise proxies (r ~ 0.90)
X, y, true_support = generate_redundant_friedman_d5(n=300, p=200, seed=42)

selector = CATSSelector(
    n_features=X.shape[1],
    task="regression",   # or "classification" (binary & multi-class)
    n_episodes=300,
    random_state=42,
)
result = selector.fit_predict(X, y)

print("Selected feature indices:", result["selected_features"])
print("Empirical inclusion scores (top 10):", result["theta"][:10].round(3))
```

Run the self-contained demo or test suite:

```bash
python examples/quickstart.py
pytest tests/
```

---

## Reproducing Paper Tables & Figures

All precomputed experimental summaries corresponding to the manuscript tables are archived in `results/`. To re-run individual suites from scratch:

```bash
# Synthetic Benchmarks (R = 50 replications)
python benchmarks/run_benchmarks.py --suite S1 --part all --n_jobs 8   # Table 3.1: Dataset 1 (Regression)
python benchmarks/run_benchmarks.py --suite S2 --part all --n_jobs 8   # Table 3.2: Dataset 2 (Multi-Class)
python benchmarks/run_benchmarks.py --suite S3 --part all --n_jobs 8   # Tables 3.3 & 3.4: Friedman D3, Redundant D5, Pure-XOR D6
python benchmarks/run_benchmarks.py --suite S4 --part all --n_jobs 8   # Tables B.2 & B.3: Binary D4 & Large-Sample Consistency

# Ablation Studies, Sensitivity, Budget Checks & Strictly Single-Threaded Runtimes
python benchmarks/run_benchmarks.py --suite A --part A_es              # Table 3.5: Early-Stopping & Coverage Ablation (single-threaded)
python benchmarks/run_benchmarks.py --suite A --part A_mech            # Table 3.6(a): Decoupled Factorial Mechanism Ablation (single-threaded)
python benchmarks/run_benchmarks.py --suite A --part A_util            # Table 3.6(b): Utility-Estimator Ablation
python benchmarks/run_benchmarks.py --suite A --part A_sens --n_jobs 8 # Table B.4: Utility Hyperparameter Sensitivity
python benchmarks/run_benchmarks.py --suite A --part A_budget --n_jobs 8 # Table B.5: Utility-Matched RL Budget Comparison
python benchmarks/run_benchmarks.py --suite B --single_thread          # Table 3.7 (Synthetic Strictly Single-Threaded Runtimes, R=10)
python benchmarks/run_benchmarks.py --suite B_real --single_thread     # Table 3.7 (Real-Data Strictly Single-Threaded Runtimes)

# Real-World High-Dimensional Outer CV Benchmarks & Vector Figures
python benchmarks/run_benchmarks.py --suite R --n_jobs 5               # Base outer 5-fold CV runner
python benchmarks/run_revision_updates.py                              # Round-2 revision suite: D7 composite proxy, TD diagnostic, repeated outer CV, Wilcoxon tests, and speedup CIs
python benchmarks/run_round3_updates.py                                # Round-3 suite: RS-Greedy-H, TVS-SSL, LOSO-14 LSVT, symmetric tie-breaking, Nadeau-Bengio tests, and p=500..2000 scaling
python benchmarks/plot_real_figures.py                                 # Regenerate Figure 4.1 PDFs directly from results/real_curves.csv
```

---

## License

Released under the [MIT License](LICENSE).
