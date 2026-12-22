"""Master reproducible benchmark suite for CATS.

Suites:
  --suite S1 --part D1_low|D1_high|all          (Main Regression D1, R=50, 8 methods)
  --suite S2 --part D2_low|D2_high|all          (Main Multiclass D2, R=50, 6 methods)
  --suite S3 --part D3_low|D3_high|D5_red|D6_xor|all  (Friedman, Redundant, Pure-XOR, R=50)
  --suite S4 --part D4_low|D4_high|large_sample|all   (Binary D4 R=50 & Large-Sample p=200)
  --suite A  --part A_es|A_mech|A_util|all      (Ablation Studies, R=20, sequential)
  --suite B  --part all                         (Sequential Unloaded Wall-Clock Runtime, R=5)
  --suite R  --part all                         (UCI Real Data + Publication Vector Figures)
  --aggregate                                   (Merge & summarize all saved raw CSVs)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

# Enforce strict single-threaded BLAS/OpenMP BEFORE importing numpy/scipy/sklearn
# for sequential ablation and wall-clock runtime suites.
if any(s in sys.argv for s in ("A", "B", "B_real")) or "--single_thread" in sys.argv:
    for _env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[_env_var] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGS_DIR = RESULTS_DIR / "figures"

sys.path.insert(0, str(REPO_ROOT))

from cats import (  # noqa: E402
    CATSSelector,
    evaluate_selected_set,
    generate_binary_d4,
    generate_friedman_d3,
    generate_liang_d1,
    generate_multiclass_d2,
    generate_pure_xor_d6,
    generate_redundant_friedman_d5,
    load_lsvt_voice,
    load_madelon,
    load_pah,
    load_tecator,
)
from cats.baselines import (  # noqa: E402
    run_fstd_fixed,
    run_fuse,
    run_lasso_or_l1_logistic,
    run_r_bart_sslasso,
    run_random_forest,
    run_tvs_rf,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def summarize_df(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, grp in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_runs"] = len(grp)
        for col in metric_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _eval_one_seed_synth(dataset_name: str, gen_kind: str, n: int, p: int, task: str, seed: int) -> list[dict]:
    gen_map = {
        "D1": generate_liang_d1,
        "D2": generate_multiclass_d2,
        "D3": generate_friedman_d3,
        "D4": generate_binary_d4,
        "D5": generate_redundant_friedman_d5,
        "D6": generate_pure_xor_d6,
    }
    X, y, tru = gen_map[gen_kind](n, p, seed)
    recs = []

    def add_rec(method: str, sel: list[int], elapsed: float):
        ev = evaluate_selected_set(sel, tru, p)
        recs.append(
            {
                "dataset": dataset_name,
                "method": method,
                "seed": seed,
                "Precision": ev["Precision"],
                "Recall": ev["Recall"],
                "F1": ev["F1"],
                "Hamming": ev["Hamming"],
                "FDP": ev["FDP"],
                "n_selected": ev["n_selected"],
                "Time": elapsed,
            }
        )

    # 1. CATS
    r_cats = CATSSelector(n_features=p, task=task, random_state=seed).fit_predict(X, y)
    add_rec("CATS", r_cats["selected_features"], r_cats["time"])

    # 2. FSTD (faithful bug-fixed)
    r_fstd = run_fstd_fixed(X, y, task=task, seed=seed)
    add_rec("FSTD", r_fstd["selected_features"], r_fstd["time"])

    # 3. FUSE (faithful UCT + g-RAVE)
    r_fuse = run_fuse(X, y, task=task, seed=seed)
    add_rec("FUSE", r_fuse["selected_features"], r_fuse["time"])

    # 4. TVS-RF (classification only; regression uses official native TVS-BART)
    if task == "classification":
        r_tvs = run_tvs_rf(X, y, task=task, seed=seed)
        add_rec("TVS-RF", r_tvs["selected_features"], r_tvs["time"])

    # 5. LASSO / L1-Logistic
    r_l1 = run_lasso_or_l1_logistic(X, y, task=task, seed=seed)
    add_rec("LASSO" if task == "regression" else "L1-Logistic", r_l1["selected_features"], r_l1["time"])

    # 6. Random Forest
    r_rf = run_random_forest(X, y, task=task, seed=seed)
    add_rec("RF", r_rf["selected_features"], r_rf["time"])

    # 7, 8, 9. Native R DART, SSLASSO, and official TVS-BART (for regression)
    if task == "regression":
        rr = run_r_bart_sslasso(X, y, methods=("DART", "SSLASSO", "TVS_BART"), seed=seed)
        add_rec("DART", rr["DART"]["selected_features"], rr["DART"]["time"])
        add_rec("SSLASSO", rr["SSLASSO"]["selected_features"], rr["SSLASSO"]["time"])
        add_rec("TVS-BART", rr["TVS_BART"]["selected_features"], rr["TVS_BART"]["time"])

    return recs


def _run_synth_part(part_key: str, dataset_name: str, gen_kind: str, n: int, p: int, task: str, R: int = 50, n_jobs: int = 8):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n[{part_key}] Running {dataset_name} (R={R}, n_jobs={n_jobs})...", flush=True)
    seeds = [2024 + i for i in range(R)]
    nested = Parallel(n_jobs=n_jobs)(
        delayed(_eval_one_seed_synth)(dataset_name, gen_kind, n, p, task, s) for s in seeds
    )
    rows = [rec for sub in nested for rec in sub]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / f"synth_{part_key}_raw.csv", index=False)
    summ = summarize_df(df, ["dataset", "method"], ["Precision", "Recall", "F1", "Hamming", "FDP", "Time"])
    summ.to_csv(RESULTS_DIR / f"synth_{part_key}_summary.csv", index=False)
    print(f"[{part_key}] Done in {time.time() - t0:.1f}s:", flush=True)
    for _, row in summ.iterrows():
        print(
            f"  {row['method']:12s}: P={row['Precision_mean']:.4f}, R={row['Recall_mean']:.4f}, "
            f"F1={row['F1_mean']:.4f}+-{row['F1_std']:.4f}, HD={row['Hamming_mean']:.2f}+-{row['Hamming_std']:.2f}",
            flush=True,
        )


def _eval_one_tvsbart(dataset_name: str, gen_kind: str, n: int, p: int, seed: int) -> dict:
    gen_map = {"D1": generate_liang_d1, "D3": generate_friedman_d3, "D5": generate_redundant_friedman_d5, "D6": generate_pure_xor_d6}
    X, y, tru = gen_map[gen_kind](n, p, seed)
    rr = run_r_bart_sslasso(X, y, methods=("TVS_BART",), seed=seed)
    r = rr["TVS_BART"]
    ev = evaluate_selected_set(r["selected_features"], tru, p)
    return {
        "dataset": dataset_name,
        "method": "TVS-BART",
        "seed": seed,
        "Precision": ev["Precision"],
        "Recall": ev["Recall"],
        "F1": ev["F1"],
        "Hamming": ev["Hamming"],
        "FDP": ev["FDP"],
        "n_selected": ev["n_selected"],
        "Time": r["time"],
    }


def run_suite_s1_tvsbart(n_jobs: int):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for part_key, ds_name, n, p in [
        ("D1_low", "Liang D1 (n=500, p=100)", 500, 100),
        ("D1_high", "Liang D1 (n=200, p=500)", 200, 500),
    ]:
        t0 = time.time()
        print(f"\n[{part_key}] Adding official TVS-BART (R=50, n_jobs={n_jobs})...", flush=True)
        seeds = [2024 + i for i in range(50)]
        rows = Parallel(n_jobs=n_jobs)(
            delayed(_eval_one_tvsbart)(ds_name, "D1", n, p, s) for s in seeds
        )
        new_df = pd.DataFrame(rows)
        raw_path = RESULTS_DIR / f"synth_{part_key}_raw.csv"
        if raw_path.exists():
            old_df = pd.read_csv(raw_path)
            old_df = old_df[old_df["method"] != "TVS-BART"]
            df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            df = new_df
        df.to_csv(raw_path, index=False)
        summ = summarize_df(df, ["dataset", "method"], ["Precision", "Recall", "F1", "Hamming", "FDP", "Time"])
        summ.to_csv(RESULTS_DIR / f"synth_{part_key}_summary.csv", index=False)
        row = summ[summ["method"] == "TVS-BART"].iloc[0]
        print(
            f"[{part_key}] TVS-BART done in {time.time() - t0:.1f}s: "
            f"P={row['Precision_mean']:.4f}, R={row['Recall_mean']:.4f}, "
            f"F1={row['F1_mean']:.4f}+-{row['F1_std']:.4f}, HD={row['Hamming_mean']:.2f}+-{row['Hamming_std']:.2f}",
            flush=True,
        )


def run_suite_s1(part: str, n_jobs: int):
    if part in ("all", "D1_low"):
        _run_synth_part("D1_low", "Liang D1 (n=500, p=100)", "D1", 500, 100, "regression", R=50, n_jobs=n_jobs)
    if part in ("all", "D1_high"):
        _run_synth_part("D1_high", "Liang D1 (n=200, p=500)", "D1", 200, 500, "regression", R=50, n_jobs=n_jobs)


def run_suite_s2(part: str, n_jobs: int):
    if part in ("all", "D2_low"):
        _run_synth_part("D2_low", "Multiclass D2 (n=400, p=100)", "D2", 400, 100, "classification", R=50, n_jobs=n_jobs)
    if part in ("all", "D2_high"):
        _run_synth_part("D2_high", "Multiclass D2 (n=300, p=400)", "D2", 300, 400, "classification", R=50, n_jobs=n_jobs)


def run_suite_s3(part: str, n_jobs: int):
    if part in ("all", "D3_low"):
        _run_synth_part("D3_low", "Friedman D3 (n=500, p=100)", "D3", 500, 100, "regression", R=50, n_jobs=n_jobs)
    if part in ("all", "D3_high"):
        _run_synth_part("D3_high", "Friedman D3 (n=200, p=500)", "D3", 200, 500, "regression", R=50, n_jobs=n_jobs)
    if part in ("all", "D5_red"):
        _run_synth_part("D5_red", "Redundant-Friedman D5 (n=300, p=200)", "D5", 300, 200, "regression", R=50, n_jobs=n_jobs)
    if part in ("all", "D6_xor"):
        _run_synth_part("D6_xor", "Pure-XOR D6 (n=400, p=50)", "D6", 400, 50, "regression", R=50, n_jobs=n_jobs)


def _eval_large_sample_seed(gen_kind: str, n: int, p: int, task: str, seed: int) -> dict:
    gen = generate_liang_d1 if gen_kind == "D1" else generate_multiclass_d2
    X, y, tru = gen(n, p, seed)
    r = CATSSelector(n_features=p, task=task, random_state=seed).fit_predict(X, y)
    ev = evaluate_selected_set(r["selected_features"], tru, p)
    return {
        "dataset": "Dataset 1 (Reg.)" if gen_kind == "D1" else "Dataset 2 (Cls.)",
        "n": n,
        "p": p,
        "seed": seed,
        "Precision": ev["Precision"],
        "Recall": ev["Recall"],
        "F1": ev["F1"],
        "Hamming": ev["Hamming"],
        "Time": r["time"],
    }


def run_suite_s4(part: str, n_jobs: int):
    if part in ("all", "D4_low"):
        _run_synth_part("D4_low", "Binary D4 (n=500, p=100)", "D4", 500, 100, "classification", R=50, n_jobs=n_jobs)
    if part in ("all", "D4_high"):
        _run_synth_part("D4_high", "Binary D4 (n=300, p=500)", "D4", 300, 500, "classification", R=50, n_jobs=n_jobs)
    if part in ("all", "large_sample"):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        print("\n[large_sample] Running CATS scaling with n at p=200 (R=50)...", flush=True)
        jobs = []
        for n in [150, 200, 250, 300, 400]:
            for s in range(50):
                jobs.append(("D1", n, 200, "regression", 2024 + s))
        for n in [150, 200, 250, 300, 400]:
            for s in range(50):
                jobs.append(("D2", n, 200, "classification", 2024 + s))
        rows = Parallel(n_jobs=n_jobs)(
            delayed(_eval_large_sample_seed)(gk, n, p, tk, sd) for gk, n, p, tk, sd in jobs
        )
        df = pd.DataFrame(rows)
        df.to_csv(RESULTS_DIR / "large_sample_raw.csv", index=False)
        summ = summarize_df(df, ["dataset", "n"], ["Precision", "Recall", "F1", "Hamming", "Time"])
        summ.to_csv(RESULTS_DIR / "large_sample_summary.csv", index=False)
        for _, row in summ.iterrows():
            print(
                f"  {row['dataset']:18s} n={int(row['n']):3d}: P={row['Precision_mean']:.4f}, R={row['Recall_mean']:.4f}, "
                f"F1={row['F1_mean']:.4f}+-{row['F1_std']:.4f}, HD={row['Hamming_mean']:.2f}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Suite A: Sequential Comprehensive Ablations (unloaded timings + R=20 accuracy)
# ---------------------------------------------------------------------------

def run_suite_a(part: str, n_jobs: int = 8):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if part in ("all", "A_es"):
        print("\n[Suite A_es] Dual Early Stopping & Coverage Ablation (single-threaded sequential)...", flush=True)
        variants = [
            ("Full CATS", dict(within_episode_patience=None, early_stopping_patience=30, min_coverage_pulls=2)),
            ("No Coverage Gate (m_min=0)", dict(within_episode_patience=None, early_stopping_patience=30, min_coverage_pulls=0)),
            ("Within-Only (P=None)", dict(within_episode_patience=None, early_stopping_patience=None, min_coverage_pulls=2)),
            ("Across-Only (Fixed T_probe=25)", dict(within_episode_patience=-1, max_probes_per_episode=25, early_stopping_patience=30, min_coverage_pulls=2)),
            ("No ES (Fixed T_probe=25, P=None)", dict(within_episode_patience=-1, max_probes_per_episode=25, early_stopping_patience=None, min_coverage_pulls=0)),
        ]
        cfgs = [
            ("Liang D1 (500, 100)", lambda s: generate_liang_d1(500, 100, s), 100, "regression", 150, 15),
            ("Friedman D3 (200, 500)", lambda s: generate_friedman_d3(200, 500, s), 500, "regression", 200, 10),
            ("Multiclass D2 (300, 400)", lambda s: generate_multiclass_d2(300, 400, s), 400, "classification", 200, 10),
        ]
        recs = []
        for ds_name, gen, p, task, K, R in cfgs:
            print(f"\n  Dataset: {ds_name}", flush=True)
            for v_name, kw in variants:
                for i in range(R):
                    seed = 2024 + i
                    X, y, tru = gen(seed)
                    r = CATSSelector(n_features=p, n_episodes=K, task=task, random_state=seed, **kw).fit_predict(X, y)
                    ev = evaluate_selected_set(r["selected_features"], tru, p)
                    recs.append(
                        {
                            "dataset": ds_name, "variant": v_name, "seed": seed,
                            "Precision": ev["Precision"], "Recall": ev["Recall"], "F1": ev["F1"],
                            "Hamming": ev["Hamming"], "Episodes": r["episodes_run"],
                            "UniqueEvals": r["n_unique_evals"], "Time": r["time"],
                            "StopReason": r["stop_reason"],
                        }
                    )
                sub = pd.DataFrame([x for x in recs if x["dataset"] == ds_name and x["variant"] == v_name])
                print(
                    f"    {v_name:34s}: F1={sub['F1'].mean():.4f}+-{sub['F1'].std():.4f}, "
                    f"HD={sub['Hamming'].mean():.2f}, Ep={sub['Episodes'].mean():.1f}, "
                    f"Evals={sub['UniqueEvals'].mean():.0f}, t={sub['Time'].mean():.2f}s",
                    flush=True,
                )
        df = pd.DataFrame(recs)
        df.to_csv(RESULTS_DIR / "ablation_es_raw.csv", index=False)
        summarize_df(
            df, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "Episodes", "UniqueEvals", "Time"]
        ).to_csv(RESULTS_DIR / "ablation_es_summary.csv", index=False)

    if part in ("all", "A_mech"):
        print("\n[Suite A_mech] Decoupled Factorial Mechanism Ablation (Credit x Lookahead x Q-Guidance, R=20)...", flush=True)
        variants = [
            ("Full CATS (CF, W=5, q=0.25)", dict(credit_mode="counterfactual", lookahead_window=5, q_blend=0.25)),
            ("No Q-Guidance (CF, W=5, q=0)", dict(credit_mode="counterfactual", lookahead_window=5, q_blend=0.0)),
            ("Counterfactual (W=1, q=0.25)", dict(credit_mode="counterfactual", lookahead_window=1, q_blend=0.25)),
            ("Immediate (W=5, q=0.25)", dict(credit_mode="immediate", lookahead_window=5, q_blend=0.25)),
            ("Immediate (W=1, q=0.25)", dict(credit_mode="immediate", lookahead_window=1, q_blend=0.25)),
            ("TD-Error (W=5, q=0.25)", dict(credit_mode="td_error", lookahead_window=5, q_blend=0.25)),
            ("TD-Error (W=1, q=0.25)", dict(credit_mode="td_error", lookahead_window=1, q_blend=0.25)),
        ]
        cfgs = [
            ("Liang D1 (200, 500)", lambda s: generate_liang_d1(200, 500, s), 500, "regression", 20),
            ("Redundant-Friedman (300, 200)", lambda s: generate_redundant_friedman_d5(300, 200, s), 200, "regression", 20),
            ("Pure-XOR (400, 50)", lambda s: generate_pure_xor_d6(400, 50, s), 50, "regression", 20),
            ("Multiclass D2 (300, 400)", lambda s: generate_multiclass_d2(300, 400, s), 400, "classification", 20),
        ]
        recs = []
        for ds_name, gen, p, task, R in cfgs:
            print(f"\n  Dataset: {ds_name}", flush=True)
            for v_name, kw in variants:
                for i in range(R):
                    seed = 2024 + i
                    X, y, tru = gen(seed)
                    r = CATSSelector(n_features=p, task=task, random_state=seed, **kw).fit_predict(X, y)
                    ev = evaluate_selected_set(r["selected_features"], tru, p)
                    recs.append(
                        {
                            "dataset": ds_name, "variant": v_name, "seed": seed,
                            "Precision": ev["Precision"], "Recall": ev["Recall"], "F1": ev["F1"],
                            "Hamming": ev["Hamming"], "Episodes": r["episodes_run"],
                            "UniqueEvals": r["n_unique_evals"], "Time": r["time"],
                            "StopReason": r["stop_reason"],
                        }
                    )
                sub = pd.DataFrame([x for x in recs if x["dataset"] == ds_name and x["variant"] == v_name])
                print(
                    f"    {v_name:30s}: P={sub['Precision'].mean():.4f}, R={sub['Recall'].mean():.4f}, "
                    f"F1={sub['F1'].mean():.4f}+-{sub['F1'].std():.4f}, HD={sub['Hamming'].mean():.2f}, "
                    f"Evals={sub['UniqueEvals'].mean():.0f}, t={sub['Time'].mean():.2f}s",
                    flush=True,
                )
        df = pd.DataFrame(recs)
        df.to_csv(RESULTS_DIR / "ablation_mech_raw.csv", index=False)
        summarize_df(
            df, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "Episodes", "UniqueEvals", "Time"]
        ).to_csv(RESULTS_DIR / "ablation_mech_summary.csv", index=False)

    if part in ("all", "A_util"):
        print("\n[Suite A_util] Utility Estimator Ablation (Hierarchical EBIC vs Poly2 vs Linear vs Legacy CV)...", flush=True)
        cfgs = [
            ("Friedman D3 (200, 500)", lambda s: generate_friedman_d3(200, 500, s), 500, "regression",
             [("Hierarchical EBIC", "hierarchical_ebic"), ("Poly2 EBIC", "poly2_ebic"), ("Linear EBIC", "linear_ebic"), ("Legacy Linear CV", "linear_cv")], 15),
            ("Liang D1 (500, 100)", lambda s: generate_liang_d1(500, 100, s), 100, "regression",
             [("Hierarchical EBIC", "hierarchical_ebic"), ("Poly2 EBIC", "poly2_ebic"), ("Linear EBIC", "linear_ebic"), ("Legacy Linear CV", "linear_cv")], 15),
            ("Multiclass D2 (300, 400)", lambda s: generate_multiclass_d2(300, 400, s), 400, "classification",
             [("Hierarchical EBIC", "hierarchical_ebic"), ("Linear EBIC", "linear_ebic"), ("Legacy L1-Logistic CV", "logistic_l1")], 5),
        ]
        recs = []
        for ds_name, gen, p, task, variants, R in cfgs:
            print(f"\n  Dataset: {ds_name}", flush=True)
            for v_name, umode in variants:
                for i in range(R):
                    seed = 2024 + i
                    X, y, tru = gen(seed)
                    r = CATSSelector(n_features=p, task=task, utility_mode=umode, random_state=seed).fit_predict(X, y)
                    ev = evaluate_selected_set(r["selected_features"], tru, p)
                    recs.append(
                        {
                            "dataset": ds_name, "variant": v_name, "seed": seed,
                            "Precision": ev["Precision"], "Recall": ev["Recall"], "F1": ev["F1"],
                            "Hamming": ev["Hamming"], "UniqueEvals": r["n_unique_evals"], "Time": r["time"],
                        }
                    )
                sub = pd.DataFrame([x for x in recs if x["dataset"] == ds_name and x["variant"] == v_name])
                print(
                    f"    {v_name:24s}: P={sub['Precision'].mean():.4f}, R={sub['Recall'].mean():.4f}, "
                    f"F1={sub['F1'].mean():.4f}+-{sub['F1'].std():.4f}, HD={sub['Hamming'].mean():.2f}, t={sub['Time'].mean():.2f}s",
                    flush=True,
                )
        df = pd.DataFrame(recs)
        df.to_csv(RESULTS_DIR / "ablation_util_raw.csv", index=False)
        summarize_df(
            df, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "UniqueEvals", "Time"]
        ).to_csv(RESULTS_DIR / "ablation_util_summary.csv", index=False)

    if part in ("all", "A_sens"):
        print(f"\n[Suite A_sens] Hyperparameter Sensitivity Analysis (R=15, n_jobs={n_jobs})...", flush=True)
        sens_variants = [
            ("Default (g=0.35, nl=0.5, int=0.6, lam=1x)", dict(ebic_gamma=0.35, nl_block_scale=0.5, inter_pen_factor=0.6, lam_scale=1.0)),
            ("ebic_gamma=0.20", dict(ebic_gamma=0.20, nl_block_scale=0.5, inter_pen_factor=0.6, lam_scale=1.0)),
            ("ebic_gamma=0.50", dict(ebic_gamma=0.50, nl_block_scale=0.5, inter_pen_factor=0.6, lam_scale=1.0)),
            ("nl_block_scale=0.25", dict(ebic_gamma=0.35, nl_block_scale=0.25, inter_pen_factor=0.6, lam_scale=1.0)),
            ("nl_block_scale=1.00", dict(ebic_gamma=0.35, nl_block_scale=1.00, inter_pen_factor=0.6, lam_scale=1.0)),
            ("inter_pen_factor=0.40", dict(ebic_gamma=0.35, nl_block_scale=0.5, inter_pen_factor=0.40, lam_scale=1.0)),
            ("inter_pen_factor=0.80", dict(ebic_gamma=0.35, nl_block_scale=0.5, inter_pen_factor=0.80, lam_scale=1.0)),
            ("lam_scale=0.5x", dict(ebic_gamma=0.35, nl_block_scale=0.5, inter_pen_factor=0.6, lam_scale=0.5)),
            ("lam_scale=2.0x", dict(ebic_gamma=0.35, nl_block_scale=0.5, inter_pen_factor=0.6, lam_scale=2.0)),
        ]
        cfgs = [
            ("Liang D1 (200, 500)", "D1", 200, 500, "regression", 15),
            ("Friedman D3 (200, 500)", "D3", 200, 500, "regression", 15),
            ("Multiclass D2 (300, 400)", "D2", 300, 400, "classification", 15),
        ]
        gen_map = {"D1": generate_liang_d1, "D2": generate_multiclass_d2, "D3": generate_friedman_d3}

        def _one_sens(ds_name, gkind, n, p, task, v_name, kw, seed):
            X, y, tru = gen_map[gkind](n, p, seed)
            r = CATSSelector(n_features=p, task=task, random_state=seed, **kw).fit_predict(X, y)
            ev = evaluate_selected_set(r["selected_features"], tru, p)
            return {
                "dataset": ds_name, "variant": v_name, "seed": seed,
                "Precision": ev["Precision"], "Recall": ev["Recall"], "F1": ev["F1"],
                "Hamming": ev["Hamming"], "UniqueEvals": r["n_unique_evals"], "Time": r["time"],
            }

        tasks_list = [
            (ds_name, gkind, n, p, task, v_name, kw, 2024 + i)
            for ds_name, gkind, n, p, task, R in cfgs
            for v_name, kw in sens_variants
            for i in range(R)
        ]
        recs = Parallel(n_jobs=n_jobs)(delayed(_one_sens)(*t) for t in tasks_list)
        df = pd.DataFrame(recs)
        df.to_csv(RESULTS_DIR / "ablation_sens_raw.csv", index=False)
        summ = summarize_df(df, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "UniqueEvals"])
        summ.to_csv(RESULTS_DIR / "ablation_sens_summary.csv", index=False)
        for _, row in summ.iterrows():
            print(
                f"  {row['dataset']:24s} | {row['variant']:42s}: F1={row['F1_mean']:.4f}+-{row['F1_std']:.4f}, HD={row['Hamming_mean']:.2f}",
                flush=True,
            )

    if part in ("all", "A_budget"):
        print(f"\n[Suite A_budget] Utility-Matched Budget Comparison for RL Selectors (R=20, n_jobs={n_jobs})...", flush=True)
        cfgs = [
            ("Liang D1 (200, 500)", "D1", 200, 500, "regression", 20),
            ("Redundant-Friedman (300, 200)", "D5", 300, 200, "regression", 20),
            ("Multiclass D2 (300, 400)", "D2", 300, 400, "classification", 20),
        ]
        gen_map = {"D1": generate_liang_d1, "D2": generate_multiclass_d2, "D5": generate_redundant_friedman_d5}

        def _one_budget(ds_name, gkind, n, p, task, seed):
            X, y, tru = gen_map[gkind](n, p, seed)
            out = []
            for m_name, fn in [
                ("CATS (K=300)", lambda: CATSSelector(n_features=p, n_episodes=300, task=task, random_state=seed).fit_predict(X, y)),
                ("FSTD (K=300)", lambda: run_fstd_fixed(X, y, task=task, n_episodes=300, seed=seed)),
                ("FUSE (K=300)", lambda: run_fuse(X, y, task=task, n_iterations=300, seed=seed)),
                ("FUSE (K=2500, budget-matched)", lambda: run_fuse(X, y, task=task, n_iterations=2500, seed=seed)),
            ]:
                r = fn()
                ev = evaluate_selected_set(r["selected_features"], tru, p)
                out.append(
                    {
                        "dataset": ds_name, "method": m_name, "seed": seed,
                        "Precision": ev["Precision"], "Recall": ev["Recall"], "F1": ev["F1"],
                        "Hamming": ev["Hamming"], "UniqueEvals": r["n_unique_evals"], "Time": r["time"],
                    }
                )
            return out

        nested = Parallel(n_jobs=n_jobs)(
            delayed(_one_budget)(ds_name, gkind, n, p, task, 2024 + i)
            for ds_name, gkind, n, p, task, R in cfgs
            for i in range(R)
        )
        recs = [item for sub in nested for item in sub]
        df = pd.DataFrame(recs)
        df.to_csv(RESULTS_DIR / "ablation_budget_raw.csv", index=False)
        summ = summarize_df(df, ["dataset", "method"], ["Precision", "Recall", "F1", "Hamming", "UniqueEvals", "Time"])
        summ.to_csv(RESULTS_DIR / "ablation_budget_summary.csv", index=False)
        for _, row in summ.iterrows():
            print(
                f"  {row['dataset']:28s} | {row['method']:30s}: F1={row['F1_mean']:.4f}+-{row['F1_std']:.4f}, "
                f"HD={row['Hamming_mean']:.2f}, Evals={row['UniqueEvals_mean']:.0f}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Suite B: Pure Sequential Unloaded Wall-Clock Runtime Comparison
# ---------------------------------------------------------------------------

def run_suite_b():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[Suite B] Strictly Single-Threaded Sequential Wall-Clock Runtime Comparison (R=10)...", flush=True)
    cfgs = [
        ("D1 (n=500, p=100, Reg.)", lambda s: generate_liang_d1(500, 100, s)[:2], "regression", 10),
        ("D1 (n=200, p=500, Reg.)", lambda s: generate_liang_d1(200, 500, s)[:2], "regression", 10),
        ("D2 (n=400, p=100, Cls.)", lambda s: generate_multiclass_d2(400, 100, s)[:2], "classification", 10),
        ("D2 (n=300, p=400, Cls.)", lambda s: generate_multiclass_d2(300, 400, s)[:2], "classification", 10),
        ("D3 (n=200, p=500, Reg.)", lambda s: generate_friedman_d3(200, 500, s)[:2], "regression", 10),
    ]

    recs = []
    for ds_name, get_xy, task, R in cfgs:
        print(f"\n  {ds_name} (R={R})", flush=True)
        for i in range(R):
            seed = 2024 + i
            X, y = get_xy(seed)
            p = X.shape[1]
            n_ep = 300
            r_cats = CATSSelector(n_features=p, n_episodes=n_ep, task=task, random_state=seed).fit_predict(X, y)
            recs.append({"dataset": ds_name, "method": "CATS", "run": i, "Time": r_cats["time"], "UniqueEvals": r_cats["n_unique_evals"]})

            r_fstd = run_fstd_fixed(X, y, task=task, n_episodes=n_ep, seed=seed)
            recs.append({"dataset": ds_name, "method": "FSTD", "run": i, "Time": r_fstd["time"], "UniqueEvals": r_fstd["n_unique_evals"]})

            r_fuse = run_fuse(X, y, task=task, n_iterations=n_ep, seed=seed)
            recs.append({"dataset": ds_name, "method": "FUSE", "run": i, "Time": r_fuse["time"], "UniqueEvals": r_fuse["n_unique_evals"]})

            if task == "classification":
                r_tvs = run_tvs_rf(X, y, task=task, n_iter=n_ep, seed=seed)
                recs.append({"dataset": ds_name, "method": "TVS-RF", "run": i, "Time": r_tvs["time"], "UniqueEvals": np.nan})

            r_l1 = run_lasso_or_l1_logistic(X, y, task=task, seed=seed)
            recs.append({"dataset": ds_name, "method": "LASSO/L1-Log.", "run": i, "Time": r_l1["time"], "UniqueEvals": np.nan})

            r_rf = run_random_forest(X, y, task=task, seed=seed)
            recs.append({"dataset": ds_name, "method": "RF", "run": i, "Time": r_rf["time"], "UniqueEvals": np.nan})

            if task == "regression":
                rr = run_r_bart_sslasso(X, y, methods=("DART", "SSLASSO", "TVS_BART"), seed=seed)
                recs.append({"dataset": ds_name, "method": "DART", "run": i, "Time": rr["DART"]["time"], "UniqueEvals": np.nan})
                recs.append({"dataset": ds_name, "method": "SSLASSO", "run": i, "Time": rr["SSLASSO"]["time"], "UniqueEvals": np.nan})
                recs.append({"dataset": ds_name, "method": "TVS-BART", "run": i, "Time": rr["TVS_BART"]["time"], "UniqueEvals": np.nan})

        sub = pd.DataFrame([r for r in recs if r["dataset"] == ds_name])
        for m_name, grp in sub.groupby("method", sort=False):
            ev_s = f" (Evals={grp['UniqueEvals'].mean():.0f})" if grp["UniqueEvals"].notna().any() else ""
            print(f"    {m_name:14s}: {grp['Time'].mean():.2f} +- {grp['Time'].std(ddof=1):.2f}s{ev_s}", flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(RESULTS_DIR / "runtime_raw.csv", index=False)
    summarize_df(df, ["dataset", "method"], ["Time", "UniqueEvals"]).to_csv(RESULTS_DIR / "runtime_summary.csv", index=False)


def run_suite_b_real():
    """Strictly single-threaded sequential wall-clock runtime on the 4 real-world datasets."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[Suite B_real] Strictly Single-Threaded Sequential Runtime on 4 Real-World Datasets...", flush=True)
    cfgs = [
        ("Madelon (n=2600, p=500, Cls.)", load_madelon(), "classification", 5),
        ("LSVT Voice (n=126, p=307, Cls.)", load_lsvt_voice(), "classification", 10),
        ("PAH (n=80, p=112, Reg.)", load_pah(), "regression", 8),
        ("Tecator (n=240, p=100, Reg.)", load_tecator(), "regression", 8),
    ]
    recs = []
    for ds_name, (X, y), task, R in cfgs:
        p = X.shape[1]
        n_ep = 200 if "Madelon" in ds_name else 300
        print(f"\n  {ds_name} (R={R})", flush=True)
        for i in range(R):
            seed = 2024 + i
            r_cats = CATSSelector(n_features=p, n_episodes=n_ep, task=task, random_state=seed).fit_predict(X, y)
            recs.append({"dataset": ds_name, "method": "CATS", "run": i, "Time": r_cats["time"], "UniqueEvals": r_cats["n_unique_evals"]})

            r_fstd = run_fstd_fixed(X, y, task=task, n_episodes=n_ep, seed=seed)
            recs.append({"dataset": ds_name, "method": "FSTD", "run": i, "Time": r_fstd["time"], "UniqueEvals": r_fstd["n_unique_evals"]})

            r_fuse = run_fuse(X, y, task=task, n_iterations=n_ep, seed=seed)
            recs.append({"dataset": ds_name, "method": "FUSE", "run": i, "Time": r_fuse["time"], "UniqueEvals": r_fuse["n_unique_evals"]})

            if task == "classification":
                r_tvs = run_tvs_rf(X, y, task=task, n_iter=n_ep, seed=seed)
                recs.append({"dataset": ds_name, "method": "TVS-RF", "run": i, "Time": r_tvs["time"], "UniqueEvals": np.nan})

            r_l1 = run_lasso_or_l1_logistic(X, y, task=task, seed=seed)
            recs.append({"dataset": ds_name, "method": "LASSO/L1-Log.", "run": i, "Time": r_l1["time"], "UniqueEvals": np.nan})

            r_rf = run_random_forest(X, y, task=task, seed=seed)
            recs.append({"dataset": ds_name, "method": "RF", "run": i, "Time": r_rf["time"], "UniqueEvals": np.nan})

            if task == "regression":
                rr = run_r_bart_sslasso(X, y, methods=("DART", "SSLASSO", "TVS_BART"), seed=seed)
                recs.append({"dataset": ds_name, "method": "DART", "run": i, "Time": rr["DART"]["time"], "UniqueEvals": np.nan})
                recs.append({"dataset": ds_name, "method": "SSLASSO", "run": i, "Time": rr["SSLASSO"]["time"], "UniqueEvals": np.nan})
                recs.append({"dataset": ds_name, "method": "TVS-BART", "run": i, "Time": rr["TVS_BART"]["time"], "UniqueEvals": np.nan})

        sub = pd.DataFrame([r for r in recs if r["dataset"] == ds_name])
        for m_name, grp in sub.groupby("method", sort=False):
            ev_s = f" (Evals={grp['UniqueEvals'].mean():.0f})" if grp["UniqueEvals"].notna().any() else ""
            print(f"    {m_name:14s}: {grp['Time'].mean():.2f} +- {grp['Time'].std(ddof=1):.2f}s{ev_s}", flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(RESULTS_DIR / "runtime_real_raw.csv", index=False)
    summarize_df(df, ["dataset", "method"], ["Time", "UniqueEvals"]).to_csv(RESULTS_DIR / "runtime_real_summary.csv", index=False)


# ---------------------------------------------------------------------------
# Suite R: Strict Zero-Leakage Outer 5-Fold CV Real-World Benchmarks + PDFs
# ---------------------------------------------------------------------------

def _rank_with_tiebreak(
    scores: np.ndarray,
    rng: np.random.RandomState,
    secondary: np.ndarray | None = None,
) -> tuple[list[int], int]:
    """Deterministic unbiased ranking breaking exact score ties via secondary score then fold RNG."""
    sc = np.asarray(scores, dtype=float)
    p = len(sc)
    tie_noise = rng.permutation(p)
    if secondary is not None:
        sec = np.asarray(secondary, dtype=float)
        order = sorted(range(p), key=lambda i: (-sc[i], -sec[i], tie_noise[i]))
    else:
        order = sorted(range(p), key=lambda i: (-sc[i], tie_noise[i]))
    top30 = sc[order[: min(30, p)]]
    # Count features in top-30 that share a primary score with at least one other feature in the full vector
    n_tied_top30 = int(sum(np.sum(np.isclose(sc, val, atol=1e-12, rtol=0.0)) > 1 for val in top30))
    return order, n_tied_top30


def _eval_one_real_fold(
    ds_name: str,
    X: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    task: str,
    k_grid: list[int],
    methods: list[str],
    fold_idx: int,
):
    """Run all selectors STRICTLY on (X[tr], y[tr]) and evaluate out-of-sample on (X[te], y[te])."""
    seed = 42 + fold_idx * 10
    rng_tie = np.random.RandomState(seed + 777)
    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]
    p = X_tr.shape[1]
    n_ep = 200 if ds_name == "Madelon" else 300

    def _fit_score(Xtr_s, ytr_s, Xte_s, yte_s) -> float:
        if Xtr_s.shape[1] == 0:
            if task == "classification":
                vals, cnts = np.unique(ytr_s, return_counts=True)
                maj = vals[int(np.argmax(cnts))]
                return float(np.mean(yte_s == maj))
            return 0.0
        if task == "classification":
            clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
            clf.fit(Xtr_s, ytr_s)
            return float(accuracy_score(yte_s, clf.predict(Xte_s)))
        else:
            reg = TransformedTargetRegressor(
                regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, gamma="scale")),
                transformer=StandardScaler(),
            )
            reg.fit(Xtr_s, ytr_s)
            return float(r2_score(yte_s, reg.predict(Xte_s)))

    base_score = _fit_score(X_tr, y_tr, X_te, y_te)

    # Inner 3-fold splits strictly inside outer training fold for unbiased k selection
    inner_splitter = (
        StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        if task == "classification"
        else KFold(n_splits=3, shuffle=True, random_state=seed)
    )
    inner_splits = list(inner_splitter.split(X_tr, y_tr))

    # Fit EVERY feature selector strictly inside the training fold (ZERO data leakage)
    rankings: dict[str, list[int]] = {}
    selected_sets: dict[str, list[int]] = {}
    n_nontrivial: dict[str, int] = {}
    n_tied_top30: dict[str, int] = {}

    cats_sel = CATSSelector(n_features=p, n_episodes=n_ep, task=task, random_state=seed)
    res_a = cats_sel.fit_predict(X_tr, y_tr)
    rk_a, cond_a = cats_sel.get_full_ranking()
    top30_cond = cond_a[rk_a[: min(30, p)]]
    tie_a = int(sum(np.sum(np.isclose(cond_a, val, atol=1e-12, rtol=0.0)) > 1 for val in top30_cond))
    rankings["CATS"] = rk_a
    selected_sets["CATS"] = list(res_a["selected_features"])
    n_nontrivial["CATS"] = int(np.sum(res_a["theta"] > 0.5))
    n_tied_top30["CATS"] = tie_a

    res_fstd = run_fstd_fixed(X_tr, y_tr, task=task, n_episodes=n_ep, seed=seed)
    rk_fstd, tie_fstd = _rank_with_tiebreak(res_fstd["scores"], rng_tie)
    rankings["FSTD"] = rk_fstd
    selected_sets["FSTD"] = list(res_fstd["selected_features"])
    n_nontrivial["FSTD"] = int(np.sum(res_fstd["scores"] > 0.0))
    n_tied_top30["FSTD"] = tie_fstd

    res_fuse = run_fuse(X_tr, y_tr, task=task, n_iterations=n_ep, seed=seed)
    rk_fuse, tie_fuse = _rank_with_tiebreak(res_fuse["scores"], rng_tie)
    rankings["FUSE"] = rk_fuse
    selected_sets["FUSE"] = list(res_fuse["selected_features"])
    n_nontrivial["FUSE"] = int(np.sum(res_fuse["scores"] > -1e8))
    n_tied_top30["FUSE"] = tie_fuse

    if task == "classification":
        res_tvs = run_tvs_rf(X_tr, y_tr, task=task, n_iter=n_ep, seed=seed)
        rk_tvs, tie_tvs = _rank_with_tiebreak(res_tvs["scores"], rng_tie)
        rankings["TVS-RF"] = rk_tvs
        selected_sets["TVS-RF"] = list(res_tvs["selected_features"])
        n_nontrivial["TVS-RF"] = int(np.sum(res_tvs["scores"] > 0.5))
        n_tied_top30["TVS-RF"] = tie_tvs

    l1_name = "LASSO" if task == "regression" else "L1-Logistic"
    res_l1 = run_lasso_or_l1_logistic(X_tr, y_tr, task=task, seed=seed)
    rk_l1, tie_l1 = _rank_with_tiebreak(res_l1["scores"], rng_tie)
    rankings[l1_name] = rk_l1
    selected_sets[l1_name] = list(res_l1["selected_features"])
    n_nontrivial[l1_name] = int(np.sum(res_l1["scores"] > 1e-8))
    n_tied_top30[l1_name] = tie_l1

    res_rf = run_random_forest(X_tr, y_tr, task=task, seed=seed)
    rk_rf, tie_rf = _rank_with_tiebreak(res_rf["scores"], rng_tie)
    rankings["RF"] = rk_rf
    selected_sets["RF"] = list(res_rf["selected_features"])
    n_nontrivial["RF"] = int(np.sum(res_rf["scores"] > 1e-8))
    n_tied_top30["RF"] = tie_rf

    if task == "regression":
        rr = run_r_bart_sslasso(X_tr, y_tr, methods=("DART", "SSLASSO", "TVS_BART"), seed=seed)
        for m_key, m_lbl, thr in [("DART", "DART", 1e-8), ("SSLASSO", "SSLASSO", 1e-8), ("TVS_BART", "TVS-BART", 0.5)]:
            rk_r, tie_r = _rank_with_tiebreak(rr[m_key]["scores"], rng_tie)
            rankings[m_lbl] = rk_r
            selected_sets[m_lbl] = list(rr[m_key]["selected_features"])
            n_nontrivial[m_lbl] = int(np.sum(rr[m_key]["scores"] > thr))
            n_tied_top30[m_lbl] = tie_r

    fold_curves: dict[str, np.ndarray] = {}
    auto_perf: dict[str, float] = {}
    inner_perf: dict[str, float] = {}
    inner_k_star: dict[str, int] = {}

    for m in methods:
        rk = rankings[m]
        arr = np.zeros(len(k_grid), dtype=float)
        for ki, k in enumerate(k_grid):
            idx = rk[:k]
            arr[ki] = _fit_score(X_tr[:, idx], y_tr, X_te[:, idx], y_te)
        fold_curves[m] = arr

        # 1. Automatic thresholded subset evaluation (zero k-tuning)
        sel_idx = selected_sets[m]
        auto_perf[m] = _fit_score(X_tr[:, sel_idx], y_tr, X_te[:, sel_idx], y_te)

        # 2. Inner-CV tuned k selection strictly inside X_tr, evaluated once on X_te
        best_in_sc = -1e18
        best_in_k = k_grid[0]
        for k in k_grid:
            idx = rk[:k]
            in_scores = [
                _fit_score(X_tr[itr][:, idx], y_tr[itr], X_tr[iva][:, idx], y_tr[iva])
                for itr, iva in inner_splits
            ]
            mean_in = float(np.mean(in_scores))
            if mean_in > best_in_sc:
                best_in_sc = mean_in
                best_in_k = k
        inner_k_star[m] = int(best_in_k)
        inner_perf[m] = float(arr[k_grid.index(best_in_k)])

    return {
        "fold": fold_idx,
        "base_score": base_score,
        "curves": fold_curves,
        "auto_perf": auto_perf,
        "selected_sets": selected_sets,
        "inner_perf": inner_perf,
        "inner_k_star": inner_k_star,
        "n_nontrivial": n_nontrivial,
        "n_tied_top30": n_tied_top30,
        "rankings_top30": {m: rankings[m][:30] for m in methods},
    }


def _mean_pairwise_jaccard(sets_list: list[list[int]]) -> float:
    n = len(sets_list)
    if n < 2:
        return 1.0
    vals = []
    for i in range(n):
        si = set(sets_list[i])
        for j in range(i + 1, n):
            sj = set(sets_list[j])
            uni = len(si | sj)
            vals.append(1.0 if uni == 0 else len(si & sj) / uni)
    return float(np.mean(vals))


def run_suite_real(n_jobs: int = 5):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[Suite R] Upgraded Strict Zero-Leakage Outer 5-Fold CV Real-World Evaluation...", flush=True)

    datasets = [
        ("Madelon", load_madelon(), "classification", "Madelon.pdf", "Out-of-Sample Accuracy (SVM-RBF)"),
        ("LSVT Voice", load_lsvt_voice(), "classification", "LSVT.pdf", "Out-of-Sample Accuracy (SVM-RBF)"),
        ("PAH", load_pah(), "regression", "PAH.pdf", "Out-of-Sample $R^2$ (SVR-RBF)"),
        ("Tecator", load_tecator(), "regression", "Tecator.pdf", "Out-of-Sample $R^2$ (SVR-RBF)"),
    ]
    n_folds = 5
    max_k = 30
    all_curve_rows = []
    all_best_rows = []
    all_auto_inner_rows = []
    all_fold_rows = []

    for ds_name, (X, y), task, fig_name, ylabel in datasets:
        p = X.shape[1]
        k_grid = list(range(1, min(max_k, p) + 1))
        print(f"\n  Real Dataset: {ds_name} (n={X.shape[0]}, p={p}, {task}, 5-fold outer CV)", flush=True)

        methods = (
            ["CATS", "FSTD", "FUSE", "TVS-BART", "LASSO", "RF", "DART", "SSLASSO"]
            if task == "regression"
            else ["CATS", "FSTD", "FUSE", "TVS-RF", "L1-Logistic", "RF"]
        )
        splitter = (
            StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
            if task == "classification"
            else KFold(n_splits=n_folds, shuffle=True, random_state=42)
        )
        splits = list(splitter.split(X, y))

        fold_outputs = Parallel(n_jobs=min(n_jobs, n_folds))(
            delayed(_eval_one_real_fold)(ds_name, X, y, tr, te, task, k_grid, methods, fi)
            for fi, (tr, te) in enumerate(splits)
        )

        baselines = np.array([fo["base_score"] for fo in fold_outputs], dtype=float)
        curves = {
            m: np.vstack([fo["curves"][m] for fo in fold_outputs]) for m in methods
        }

        base_mean = float(baselines.mean())
        base_std = float(baselines.std(ddof=1))
        print(f"    All-features ({p}) baseline: {base_mean:.4f} +- {base_std:.4f}", flush=True)

        for m in methods:
            means = curves[m].mean(axis=0)
            stds = curves[m].std(axis=0, ddof=1)
            for ki, k in enumerate(k_grid):
                all_curve_rows.append(
                    {
                        "dataset": ds_name, "method": m, "k": k,
                        "mean": float(means[ki]), "std": float(stds[ki]),
                        "baseline": base_mean, "baseline_std": base_std,
                    }
                )
            best_i = int(np.argmax(means))
            all_best_rows.append(
                {
                    "dataset": ds_name,
                    "method": m,
                    "mean_k15": float(means[: min(15, len(means))].mean()),
                    "mean_k30": float(means.mean()),
                    "curve_peak_mean": float(means[best_i]),
                    "curve_peak_std": float(stds[best_i]),
                    "curve_peak_k": int(k_grid[best_i]),
                    "baseline": base_mean,
                    "baseline_std": base_std,
                }
            )

            auto_vals = np.array([fo["auto_perf"][m] for fo in fold_outputs], dtype=float)
            sel_lists = [fo["selected_sets"][m] for fo in fold_outputs]
            auto_ks = np.array([len(s) for s in sel_lists], dtype=float)
            jaccard = _mean_pairwise_jaccard(sel_lists)
            inner_vals = np.array([fo["inner_perf"][m] for fo in fold_outputs], dtype=float)
            inner_ks = np.array([fo["inner_k_star"][m] for fo in fold_outputs], dtype=float)
            nontriv = np.array([fo["n_nontrivial"][m] for fo in fold_outputs], dtype=float)
            tied30 = np.array([fo["n_tied_top30"][m] for fo in fold_outputs], dtype=float)

            all_auto_inner_rows.append(
                {
                    "dataset": ds_name,
                    "method": m,
                    "auto_mean": float(auto_vals.mean()),
                    "auto_std": float(auto_vals.std(ddof=1)),
                    "auto_k_mean": float(auto_ks.mean()),
                    "auto_k_std": float(auto_ks.std(ddof=1)),
                    "jaccard_stability": jaccard,
                    "inner_cv_mean": float(inner_vals.mean()),
                    "inner_cv_std": float(inner_vals.std(ddof=1)),
                    "inner_k_mean": float(inner_ks.mean()),
                    "inner_k_std": float(inner_ks.std(ddof=1)),
                    "n_nontrivial_mean": float(nontriv.mean()),
                    "n_tied_top30_mean": float(tied30.mean()),
                    "baseline": base_mean,
                    "baseline_std": base_std,
                }
            )

            for fo in fold_outputs:
                all_fold_rows.append(
                    {
                        "dataset": ds_name,
                        "method": m,
                        "fold": fo["fold"],
                        "baseline": fo["base_score"],
                        "auto_perf": fo["auto_perf"][m],
                        "auto_k": len(fo["selected_sets"][m]),
                        "auto_selected": ",".join(map(str, fo["selected_sets"][m])),
                        "inner_cv_perf": fo["inner_perf"][m],
                        "inner_k_star": fo["inner_k_star"][m],
                        "n_nontrivial": fo["n_nontrivial"][m],
                        "n_tied_top30": fo["n_tied_top30"][m],
                        "ranking_top30": ",".join(map(str, fo["rankings_top30"][m])),
                        "curve_k1_to_30": ",".join(f"{v:.6f}" for v in fo["curves"][m]),
                    }
                )

            print(
                f"    {m:12s}: Auto={auto_vals.mean():.4f}+-{auto_vals.std(ddof=1):.4f} "
                f"(|S|={auto_ks.mean():.1f}, J={jaccard:.2f}) | "
                f"InnerCV={inner_vals.mean():.4f}+-{inner_vals.std(ddof=1):.4f} (k={inner_ks.mean():.1f}) | "
                f"Peak={means[best_i]:.4f} (k={k_grid[best_i]}) | Ties30={tied30.mean():.1f}",
                flush=True,
            )

        # Publication-grade vector PDF plot (only Madelon outside top; others in natural blank corners)
        leg_mode_map = {
            "Madelon": "outside_top",
            "LSVT Voice": "lower right",
            "PAH": "lower right",
            "Tecator": "lower right",
        }
        leg_mode = leg_mode_map.get(ds_name, "best")
        fig, ax = plt.subplots(figsize=(5.0, 3.85) if leg_mode == "outside_top" else (5.0, 3.55), dpi=300)
        palette = {
            "CATS": ("#D62728", "-", "o", 2.4, 5.0, 10),
            "TVS-BART": ("#17BECF", "-", "D", 1.8, 4.0, 8),
            "FSTD": ("#1F77B4", "--", "s", 1.6, 3.8, 6),
            "FUSE": ("#9467BD", "-.", "^", 1.5, 4.0, 5),
            "TVS-RF": ("#2CA02C", ":", "d", 1.7, 4.2, 7),
            "L1-Logistic": ("#FF7F0E", "--", "v", 1.5, 4.0, 4),
            "LASSO": ("#FF7F0E", "--", "v", 1.5, 4.0, 4),
            "RF": ("#8C564B", "-.", "P", 1.6, 4.2, 6),
            "DART": ("#E377C2", ":", "X", 1.6, 4.2, 4),
            "SSLASSO": ("#7F7F7F", "--", "*", 1.5, 4.5, 4),
        }
        ylim_map = {
            "Madelon": (0.575, 0.885),
            "LSVT Voice": (0.675, 0.925),
            "PAH": (0.18, 0.64),
            "Tecator": (0.02, 0.84),
        }
        all_lbl = f"All Features ($p={p}$)" if leg_mode == "outside_top" else f"All ($p={p}$)"
        ax.axhline(base_mean, color="#222222", linestyle=":", linewidth=1.4, label=all_lbl, zorder=2)
        if ds_name == "Madelon":
            ax.axvline(5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.65, zorder=1)
            ax.text(
                5.4, 0.878, "Intrinsic dim ($k=5$)", fontsize=7.6, color="#333333",
                ha="left", va="top", bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
            )
        for m_idx, m in enumerate(methods):
            col, ls, mk, lw, ms_sz, z = palette[m]
            means = curves[m].mean(axis=0)
            ax.plot(
                k_grid, means, color=col, linestyle=ls, marker=mk,
                markevery=(m_idx % 3, 3),
                markersize=ms_sz, linewidth=lw,
                alpha=0.95 if m == "CATS" else 0.88, label=m, zorder=z,
            )
        ax.set_xlim(0.5, len(k_grid) + 0.5)
        if ds_name in ylim_map:
            ax.set_ylim(*ylim_map[ds_name])
        ax.set_xlabel("Number of Selected Features ($k$)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.2)
        ax.grid(True, linestyle="--", alpha=0.32)
        if leg_mode == "outside_top":
            ax.legend(
                loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=7.3,
                frameon=True, framealpha=0.95, columnspacing=0.9, handlelength=2.1, borderpad=0.35,
            )
            ax.set_title(f"{ds_name} ($n={X.shape[0]}, p={p}$)", fontsize=10.8, fontweight="bold", pad=52)
        else:
            ax.legend(
                loc=leg_mode, ncol=2 if len(methods) <= 6 else 3, fontsize=6.9,
                frameon=True, framealpha=0.92, columnspacing=0.75, handlelength=1.9, borderpad=0.35,
            )
            ax.set_title(f"{ds_name} ($n={X.shape[0]}, p={p}$)", fontsize=10.8, fontweight="bold", pad=8)
        fig.tight_layout()
        fig.savefig(FIGS_DIR / fig_name, format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved figure {FIGS_DIR / fig_name}", flush=True)

    pd.DataFrame(all_curve_rows).to_csv(RESULTS_DIR / "real_curves.csv", index=False)
    pd.DataFrame(all_best_rows).to_csv(RESULTS_DIR / "real_best_summary.csv", index=False)
    pd.DataFrame(all_auto_inner_rows).to_csv(RESULTS_DIR / "real_auto_inner_summary.csv", index=False)
    pd.DataFrame(all_fold_rows).to_csv(RESULTS_DIR / "real_fold_details.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["S1", "S1_tvsbart", "S2", "S3", "S4", "A", "B", "B_real", "R", "all"], required=True)
    parser.add_argument("--part", default="all")
    parser.add_argument("--n_jobs", type=int, default=8)
    parser.add_argument("--single_thread", action="store_true")
    args = parser.parse_args()

    if args.suite in ("S1", "all"):
        run_suite_s1(args.part, args.n_jobs)
    if args.suite == "S1_tvsbart":
        run_suite_s1_tvsbart(args.n_jobs)
    if args.suite in ("S2", "all"):
        run_suite_s2(args.part, args.n_jobs)
    if args.suite in ("S3", "all"):
        run_suite_s3(args.part, args.n_jobs)
    if args.suite in ("S4", "all"):
        run_suite_s4(args.part, args.n_jobs)
    if args.suite in ("A", "all"):
        run_suite_a(args.part, args.n_jobs)
    if args.suite in ("B", "all"):
        run_suite_b()
    if args.suite == "B_real":
        run_suite_b_real()
    if args.suite in ("R", "all"):
        run_suite_real(n_jobs=min(args.n_jobs, 5))


if __name__ == "__main__":
    main()
