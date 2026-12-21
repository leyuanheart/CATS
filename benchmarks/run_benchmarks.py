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
import sys
import time
import warnings
from pathlib import Path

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

warnings.filterwarnings("ignore")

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

def run_suite_a(part: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if part in ("all", "A_es"):
        print("\n[Suite A_es] Dual Early Stopping & Coverage Ablation (R=15)...", flush=True)
        variants = [
            ("Full CATS", dict(within_episode_patience=None, early_stopping_patience=30, min_coverage_pulls=2)),
            ("No Coverage Gate (m_min=0)", dict(within_episode_patience=None, early_stopping_patience=30, min_coverage_pulls=0)),
            ("Within-Only (P=None)", dict(within_episode_patience=None, early_stopping_patience=None, min_coverage_pulls=2)),
            ("Across-Only (H=None)", dict(within_episode_patience=-1, early_stopping_patience=30, min_coverage_pulls=2)),
            ("No ES (H=None, P=None)", dict(within_episode_patience=-1, early_stopping_patience=None, min_coverage_pulls=0)),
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
                        }
                    )
                sub = pd.DataFrame([x for x in recs if x["dataset"] == ds_name and x["variant"] == v_name])
                print(
                    f"    {v_name:28s}: F1={sub['F1'].mean():.4f}+-{sub['F1'].std():.4f}, "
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
        print("\n[Suite A_mech] Mechanism Ablation (Counterfactual/Lookahead vs Immediate vs TD-Error vs No Q-Blend)...", flush=True)
        variants = [
            ("Full CATS", dict(credit_mode="counterfactual", lookahead_window=5, q_blend=0.25)),
            ("No Q-Guidance (q_blend=0)", dict(credit_mode="counterfactual", lookahead_window=5, q_blend=0.0)),
            ("Myopic Immediate (W=1)", dict(credit_mode="immediate", lookahead_window=1, q_blend=0.25)),
            ("Legacy TD-Error Sign", dict(credit_mode="td_error", lookahead_window=1, q_blend=0.25)),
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
                            "Hamming": ev["Hamming"], "Time": r["time"],
                        }
                    )
                sub = pd.DataFrame([x for x in recs if x["dataset"] == ds_name and x["variant"] == v_name])
                print(
                    f"    {v_name:28s}: P={sub['Precision'].mean():.4f}, R={sub['Recall'].mean():.4f}, "
                    f"F1={sub['F1'].mean():.4f}+-{sub['F1'].std():.4f}, HD={sub['Hamming'].mean():.2f}, t={sub['Time'].mean():.2f}s",
                    flush=True,
                )
        df = pd.DataFrame(recs)
        df.to_csv(RESULTS_DIR / "ablation_mech_raw.csv", index=False)
        summarize_df(
            df, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "Time"]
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
                            "Hamming": ev["Hamming"], "Time": r["time"],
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
            df, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "Time"]
        ).to_csv(RESULTS_DIR / "ablation_util_summary.csv", index=False)


# ---------------------------------------------------------------------------
# Suite B: Pure Sequential Unloaded Wall-Clock Runtime Comparison
# ---------------------------------------------------------------------------

def run_suite_b():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[Suite B] Sequential Single-Core Wall-Clock Runtime Comparison...", flush=True)
    cfgs = [
        ("D1 (n=500, p=100, Reg.)", lambda s: generate_liang_d1(500, 100, s)[:2], "regression", 5),
        ("D1 (n=200, p=500, Reg.)", lambda s: generate_liang_d1(200, 500, s)[:2], "regression", 5),
        ("D2 (n=400, p=100, Cls.)", lambda s: generate_multiclass_d2(400, 100, s)[:2], "classification", 5),
        ("D2 (n=300, p=400, Cls.)", lambda s: generate_multiclass_d2(300, 400, s)[:2], "classification", 5),
        ("D3 (n=200, p=500, Reg.)", lambda s: generate_friedman_d3(200, 500, s)[:2], "regression", 5),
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
            recs.append({"dataset": ds_name, "method": "CATS", "run": i, "Time": r_cats["time"]})

            r_fstd = run_fstd_fixed(X, y, task=task, n_episodes=n_ep, seed=seed)
            recs.append({"dataset": ds_name, "method": "FSTD", "run": i, "Time": r_fstd["time"]})

            r_fuse = run_fuse(X, y, task=task, n_iterations=n_ep, seed=seed)
            recs.append({"dataset": ds_name, "method": "FUSE", "run": i, "Time": r_fuse["time"]})

            if task == "classification":
                r_tvs = run_tvs_rf(X, y, task=task, n_iter=n_ep, seed=seed)
                recs.append({"dataset": ds_name, "method": "TVS-RF", "run": i, "Time": r_tvs["time"]})

            r_l1 = run_lasso_or_l1_logistic(X, y, task=task, seed=seed)
            recs.append({"dataset": ds_name, "method": "LASSO/L1-Log.", "run": i, "Time": r_l1["time"]})

            r_rf = run_random_forest(X, y, task=task, seed=seed)
            recs.append({"dataset": ds_name, "method": "RF", "run": i, "Time": r_rf["time"]})

            if task == "regression":
                rr = run_r_bart_sslasso(X, y, methods=("DART", "SSLASSO", "TVS_BART"), seed=seed)
                recs.append({"dataset": ds_name, "method": "DART", "run": i, "Time": rr["DART"]["time"]})
                recs.append({"dataset": ds_name, "method": "SSLASSO", "run": i, "Time": rr["SSLASSO"]["time"]})
                recs.append({"dataset": ds_name, "method": "TVS-BART", "run": i, "Time": rr["TVS_BART"]["time"]})

        sub = pd.DataFrame([r for r in recs if r["dataset"] == ds_name])
        for m_name, grp in sub.groupby("method", sort=False):
            print(f"    {m_name:14s}: {grp['Time'].mean():.2f} +- {grp['Time'].std(ddof=1):.2f}s", flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(RESULTS_DIR / "runtime_raw.csv", index=False)
    summarize_df(df, ["dataset", "method"], ["Time"]).to_csv(RESULTS_DIR / "runtime_summary.csv", index=False)


def run_suite_b_real():
    """Sequential single-core unloaded wall-clock runtime on the 4 real-world datasets."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[Suite B_real] Sequential Single-Core Runtime on 4 Real-World Datasets...", flush=True)
    cfgs = [
        ("Madelon (n=2600, p=500, Cls.)", load_madelon(), "classification", 3),
        ("LSVT Voice (n=126, p=307, Cls.)", load_lsvt_voice(), "classification", 5),
        ("PAH (n=80, p=112, Reg.)", load_pah(), "regression", 5),
        ("Tecator (n=240, p=100, Reg.)", load_tecator(), "regression", 5),
    ]
    recs = []
    for ds_name, (X, y), task, R in cfgs:
        p = X.shape[1]
        n_ep = 200 if "Madelon" in ds_name else 300
        print(f"\n  {ds_name} (R={R})", flush=True)
        for i in range(R):
            seed = 2024 + i
            r_cats = CATSSelector(n_features=p, n_episodes=n_ep, task=task, random_state=seed).fit_predict(X, y)
            recs.append({"dataset": ds_name, "method": "CATS", "run": i, "Time": r_cats["time"]})

            r_fstd = run_fstd_fixed(X, y, task=task, n_episodes=n_ep, seed=seed)
            recs.append({"dataset": ds_name, "method": "FSTD", "run": i, "Time": r_fstd["time"]})

            r_fuse = run_fuse(X, y, task=task, n_iterations=n_ep, seed=seed)
            recs.append({"dataset": ds_name, "method": "FUSE", "run": i, "Time": r_fuse["time"]})

            if task == "classification":
                r_tvs = run_tvs_rf(X, y, task=task, n_iter=n_ep, seed=seed)
                recs.append({"dataset": ds_name, "method": "TVS-RF", "run": i, "Time": r_tvs["time"]})

            r_l1 = run_lasso_or_l1_logistic(X, y, task=task, seed=seed)
            recs.append({"dataset": ds_name, "method": "LASSO/L1-Log.", "run": i, "Time": r_l1["time"]})

            r_rf = run_random_forest(X, y, task=task, seed=seed)
            recs.append({"dataset": ds_name, "method": "RF", "run": i, "Time": r_rf["time"]})

            if task == "regression":
                rr = run_r_bart_sslasso(X, y, methods=("DART", "SSLASSO", "TVS_BART"), seed=seed)
                recs.append({"dataset": ds_name, "method": "DART", "run": i, "Time": rr["DART"]["time"]})
                recs.append({"dataset": ds_name, "method": "SSLASSO", "run": i, "Time": rr["SSLASSO"]["time"]})
                recs.append({"dataset": ds_name, "method": "TVS-BART", "run": i, "Time": rr["TVS_BART"]["time"]})

        sub = pd.DataFrame([r for r in recs if r["dataset"] == ds_name])
        for m_name, grp in sub.groupby("method", sort=False):
            print(f"    {m_name:14s}: {grp['Time'].mean():.2f} +- {grp['Time'].std(ddof=1):.2f}s", flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(RESULTS_DIR / "runtime_real_raw.csv", index=False)
    summarize_df(df, ["dataset", "method"], ["Time"]).to_csv(RESULTS_DIR / "runtime_real_summary.csv", index=False)


# ---------------------------------------------------------------------------
# Suite R: Strict Zero-Leakage Outer 5-Fold CV Real-World Benchmarks + PDFs
# ---------------------------------------------------------------------------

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
    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]
    p = X_tr.shape[1]
    n_ep = 200 if ds_name == "Madelon" else 300

    def _fit_score(Xtr_s, Xte_s) -> float:
        if task == "classification":
            clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
            clf.fit(Xtr_s, y_tr)
            return float(accuracy_score(y_te, clf.predict(Xte_s)))
        else:
            reg = TransformedTargetRegressor(
                regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, gamma="scale")),
                transformer=StandardScaler(),
            )
            reg.fit(Xtr_s, y_tr)
            return float(r2_score(y_te, reg.predict(Xte_s)))

    base_score = _fit_score(X_tr, X_te)

    # Fit EVERY feature selector strictly inside the training fold (ZERO data leakage)
    rankings: dict[str, list[int]] = {}
    res_a = CATSSelector(n_features=p, n_episodes=n_ep, task=task, random_state=seed).fit_predict(X_tr, y_tr)
    rankings["CATS"] = np.argsort(-res_a["theta"]).tolist()
    rankings["FSTD"] = run_fstd_fixed(X_tr, y_tr, task=task, n_episodes=n_ep, seed=seed)["ranking"]
    rankings["FUSE"] = run_fuse(X_tr, y_tr, task=task, n_iterations=n_ep, seed=seed)["ranking"]
    if task == "classification":
        rankings["TVS-RF"] = run_tvs_rf(X_tr, y_tr, task=task, n_iter=n_ep, seed=seed)["ranking"]
    l1_name = "LASSO" if task == "regression" else "L1-Logistic"
    rankings[l1_name] = run_lasso_or_l1_logistic(X_tr, y_tr, task=task, seed=seed)["ranking"]
    rankings["RF"] = run_random_forest(X_tr, y_tr, task=task, seed=seed)["ranking"]

    if task == "regression":
        rr = run_r_bart_sslasso(X_tr, y_tr, methods=("DART", "SSLASSO", "TVS_BART"), seed=seed)
        rankings["DART"] = rr["DART"]["ranking"]
        rankings["SSLASSO"] = rr["SSLASSO"]["ranking"]
        rankings["TVS-BART"] = rr["TVS_BART"]["ranking"]

    fold_curves: dict[str, np.ndarray] = {}
    for m in methods:
        rk = rankings[m]
        arr = np.zeros(len(k_grid), dtype=float)
        for ki, k in enumerate(k_grid):
            idx = rk[:k]
            arr[ki] = _fit_score(X_tr[:, idx], X_te[:, idx])
        fold_curves[m] = arr

    return base_score, fold_curves


def run_suite_real(n_jobs: int = 5):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[Suite R] Strict Zero-Leakage Outer 5-Fold CV Real-World Evaluation...", flush=True)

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

        baselines = np.array([fo[0] for fo in fold_outputs], dtype=float)
        curves = {
            m: np.vstack([fo[1][m] for fo in fold_outputs]) for m in methods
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
                    "best_mean": float(means[best_i]),
                    "best_std": float(stds[best_i]),
                    "optimal_k": int(k_grid[best_i]),
                    "baseline": base_mean,
                    "baseline_std": base_std,
                }
            )
            print(
                f"    {m:12s}: best={means[best_i]:.4f} +- {stds[best_i]:.4f} (k={k_grid[best_i]})",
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["S1", "S1_tvsbart", "S2", "S3", "S4", "A", "B", "B_real", "R", "all"], required=True)
    parser.add_argument("--part", default="all")
    parser.add_argument("--n_jobs", type=int, default=8)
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
        run_suite_a(args.part)
    if args.suite in ("B", "all"):
        run_suite_b()
    if args.suite == "B_real":
        run_suite_b_real()
    if args.suite in ("R", "all"):
        run_suite_real(n_jobs=min(args.n_jobs, 5))


if __name__ == "__main__":
    main()
