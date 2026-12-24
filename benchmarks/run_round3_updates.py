"""Reproducible Round-3 revision suite addressing independent CSDA review comments.

Covers:
  - td_fig    : Unbiased full-support TD-collapse diagnostic figure (mean_true_theta, zero NaNs)
  - synth     : Add RS-Greedy-H (shared-utility control) & native R TVS-SSL across S1-S4 + D7,
                plus FDP summary and Holm-adjusted paired Wilcoxon tests
  - budget    : Refresh FSTD-CV / FUSE-CV (plain CV R^2 without in-sample adj-R^2) and add RS-Greedy-H
  - dim_scale : High-dimensional scaling benchmark at p in {500, 1000, 2000} (accuracy + single-thread time)
  - real      : Upgraded real-data evaluation with:
                  * LSVT Voice 14-fold Leave-One-Subject-Out (LOSO) with subject-grouped inner CV
                  * 100% symmetric tie-breaking across ALL methods + honest Raw Ties@30
                  * RS-Greedy-H (all 4 datasets) & native R TVS-SSL (PAH, Tecator)
                  * Dual downstream learners (RBF-SVM/SVR + Linear L2-Logistic/Ridge)
                  * Nadeau-Bengio (2003) corrected resampled t-tests & Holm-adjusted p-values
  - runtime   : Strictly single-threaded timing for RS-Greedy-H & TVS-SSL across all 9 benchmarks
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cats import (
    CATSSelector,
    evaluate_selected_set,
    generate_binary_d4,
    generate_composite_proxy_d7,
    generate_friedman_d3,
    generate_liang_d1,
    generate_multiclass_d2,
    generate_pure_xor_d6,
    generate_redundant_friedman_d5,
    load_lsvt_voice_with_groups,
    load_madelon,
    load_pah,
    load_tecator,
    run_fstd_fixed,
    run_fuse,
    run_lasso_or_l1_logistic,
    run_r_bart_sslasso,
    run_random_forest,
    run_rs_greedy_h,
    run_tvs_rf,
)

RESULTS_DIR = REPO_ROOT / "results"
FIGS_DIR = RESULTS_DIR / "figures"
PAPER_FIGS_DIR = REPO_ROOT.parent / "figs"


def summarize_df(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, grp in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        rec["n_runs"] = len(grp)
        for m in metric_cols:
            if m in grp.columns:
                rec[f"{m}_mean"] = float(grp[m].mean())
                rec[f"{m}_std"] = float(grp[m].std(ddof=1)) if len(grp) > 1 else 0.0
        rows.append(rec)
    return pd.DataFrame(rows)


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


# ---------------------------------------------------------------------------
# Part A: Unbiased Full-Support TD Diagnostic Figure (zero NaN omission)
# ---------------------------------------------------------------------------

def run_td_fig() -> None:
    print("\n[Part A] Regenerating unbiased TD-collapse diagnostic figure (mean_true_theta, zero NaNs)...", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df_diag = pd.read_csv(RESULTS_DIR / "td_collapse_diag.csv")
    assert df_diag["mean_true_theta"].isna().sum() == 0, "mean_true_theta must have zero NaNs!"

    diag_cfgs = [
        ("Dataset 2 (n=300, p=400, Multi-Class)", "Dataset 2 ($n=300, p=400$, Multi-Class)"),
        ("Composite Proxy D7 (n=300, p=200, Reg.)", "Composite Proxy D7 ($n=300, p=200$, Reg.)"),
    ]
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.45), dpi=300)
    for ax, (ds_key, ds_title) in zip(axes, diag_cfgs):
        sub = df_diag[df_diag["dataset"] == ds_key]
        for credit, lbl, col, ls in [
            ("counterfactual", "CATS (Counterfactual LOO)", "#D62728", "-"),
            ("td_error", "Legacy TD-Error Sign ($W=5$)", "#1F77B4", "--"),
        ]:
            cs = sub[sub["credit_mode"] == credit]
            grp = cs.groupby("episode")["mean_true_theta"]
            eps = grp.mean().index.values
            mu = grp.mean().values
            cnt = grp.count().values
            assert np.all(cnt == 20), f"Expected all 20 runs non-NaN, got min={cnt.min()}"
            se = grp.std(ddof=1).values / np.sqrt(cnt)
            lo = np.clip(mu - 1.96 * se, 0.0, 1.0)
            hi = np.clip(mu + 1.96 * se, 0.0, 1.0)
            ax.plot(eps, mu, color=col, linestyle=ls, linewidth=2.0, label=lbl)
            ax.fill_between(eps, lo, hi, color=col, alpha=0.18)
            print(
                f"  {ds_key} | {credit:14s}: ep1={mu[0]:.3f}, ep50={mu[49]:.3f}, "
                f"ep100={mu[99]:.3f}, ep150={mu[-1]:.3f} (CI [{lo[-1]:.3f}, {hi[-1]:.3f}])",
                flush=True,
            )
        ax.axhline(0.5, color="#444444", linestyle=":", linewidth=1.2, label="Selection threshold (0.5)")
        ax.set_title(ds_title, fontsize=10.2, fontweight="bold")
        ax.set_xlabel("Episode ($k$)", fontsize=9.5)
        ax.set_ylabel(r"Mean Active Score $\frac{1}{|S^*|}\sum_{i\in S^*}\bar{\theta}_i(k)$", fontsize=9.0)
        ax.set_ylim(0.32, 1.03)
        ax.set_xlim(1, 150)
        ax.grid(True, linestyle="--", alpha=0.32)
        ax.legend(
            loc="lower right",
            fontsize=6.9,
            frameon=True,
            framealpha=0.93,
            borderpad=0.3,
            labelspacing=0.25,
            handlelength=1.9,
            handletextpad=0.5,
        )
    fig.tight_layout()
    out_pdf = FIGS_DIR / "td_collapse_diag.pdf"
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    if PAPER_FIGS_DIR.exists():
        shutil.copy2(out_pdf, PAPER_FIGS_DIR / "td_collapse_diag.pdf")
    print(f"  Saved unbiased TD diagnostic figure to {out_pdf}", flush=True)


# ---------------------------------------------------------------------------
# Part B: Add RS-Greedy-H & Official TVS-SSL to S1-S4 + D7 + Wilcoxon/Holm
# ---------------------------------------------------------------------------

def run_synth_add(n_jobs: int = 8) -> None:
    print("\n[Part B] Adding RS-Greedy-H & native R TVS-SSL across S1-S4 (R=50) + D7 (R=50)...", flush=True)
    cfgs: list[tuple[str, str, Callable, int, int, str]] = [
        ("synth_D1_low", "Liang D1 (n=500, p=100)", generate_liang_d1, 500, 100, "regression"),
        ("synth_D1_high", "Liang D1 (n=200, p=500)", generate_liang_d1, 200, 500, "regression"),
        ("synth_D2_low", "Multiclass D2 (n=400, p=100)", generate_multiclass_d2, 400, 100, "classification"),
        ("synth_D2_high", "Multiclass D2 (n=300, p=400)", generate_multiclass_d2, 300, 400, "classification"),
        ("synth_D3_low", "Friedman D3 (n=500, p=100)", generate_friedman_d3, 500, 100, "regression"),
        ("synth_D3_high", "Friedman D3 (n=200, p=500)", generate_friedman_d3, 200, 500, "regression"),
        ("synth_D4_low", "Binary D4 (n=500, p=100)", generate_binary_d4, 500, 100, "classification"),
        ("synth_D4_high", "Binary D4 (n=300, p=500)", generate_binary_d4, 300, 500, "classification"),
        ("synth_D5_red", "Redundant-Friedman D5 (n=300, p=200)", generate_redundant_friedman_d5, 300, 200, "regression"),
        ("synth_D6_xor", "Pure-XOR D6 (n=400, p=50)", generate_pure_xor_d6, 400, 50, "regression"),
    ]

    def _run_seed(ds_name: str, gen: Callable, n: int, p: int, task: str, seed: int) -> list[dict]:
        X, y, truth = gen(n, p, seed)
        out = []
        r_g = run_rs_greedy_h(X, y, task=task, n_restarts=5, seed=seed)
        ev_g = evaluate_selected_set(r_g["selected_features"], truth, p)
        out.append({
            "dataset": ds_name, "method": "RS-Greedy-H", "seed": seed,
            "Precision": ev_g["Precision"], "Recall": ev_g["Recall"],
            "F1": ev_g["F1"], "Hamming": ev_g["Hamming"], "FDP": ev_g["FDP"],
            "Time": r_g["time"], "n_selected": len(r_g["selected_features"]),
        })
        if task == "regression":
            rr = run_r_bart_sslasso(X, y, methods=("TVS_SSL",), seed=seed)["TVS_SSL"]
            ev_s = evaluate_selected_set(rr["selected_features"], truth, p)
            out.append({
                "dataset": ds_name, "method": "TVS-SSL", "seed": seed,
                "Precision": ev_s["Precision"], "Recall": ev_s["Recall"],
                "F1": ev_s["F1"], "Hamming": ev_s["Hamming"], "FDP": ev_s["FDP"],
                "Time": rr["time"], "n_selected": len(rr["selected_features"]),
            })
        return out

    wilcoxon_rows = []
    for tag, ds_name, gen, n, p, task in cfgs:
        raw_path = RESULTS_DIR / f"{tag}_raw.csv"
        sum_path = RESULTS_DIR / f"{tag}_summary.csv"
        df_old = pd.read_csv(raw_path)
        seeds = sorted(df_old["seed"].unique().tolist())

        nested = Parallel(n_jobs=n_jobs)(delayed(_run_seed)(ds_name, gen, n, p, task, s) for s in seeds)
        new_recs = [r for sub in nested for r in sub]
        df_new = pd.DataFrame(new_recs)

        drop_m = {"RS-Greedy-H", "TVS-SSL"}
        df_keep = df_old[~df_old["method"].isin(drop_m)].copy()
        df_all = pd.concat([df_keep, df_new], ignore_index=True)
        df_all.to_csv(raw_path, index=False)

        metric_cols = ["Precision", "Recall", "F1", "Hamming", "FDP", "Time"]
        df_sum = summarize_df(df_all, ["dataset", "method"], metric_cols)
        df_sum.to_csv(sum_path, index=False)

        for m_show in ("CATS", "RS-Greedy-H", "TVS-SSL"):
            row = df_sum[df_sum["method"] == m_show]
            if not row.empty:
                r0 = row.iloc[0]
                print(
                    f"  {tag:14s} | {m_show:11s} | F1={r0['F1_mean']:.4f}+-{r0['F1_std']:.4f} "
                    f"| HD={r0['Hamming_mean']:.2f}+-{r0['Hamming_std']:.2f} | FDP={r0['FDP_mean']:.4f}",
                    flush=True,
                )

        # Paired Wilcoxon: CATS vs best non-CATS competitor on F1 & HD (and vs RS-Greedy-H)
        cats_sub = df_all[df_all["method"] == "CATS"].sort_values("seed")
        comp_sum = df_sum[df_sum["method"] != "CATS"].copy()
        best_f1_m = comp_sum.sort_values("F1_mean", ascending=False).iloc[0]["method"]
        best_hd_m = comp_sum.sort_values("Hamming_mean", ascending=True).iloc[0]["method"]
        check_list = [(best_f1_m, "best_comp_F1")]
        if best_hd_m != best_f1_m:
            check_list.append((best_hd_m, "best_comp_HD"))
        if "RS-Greedy-H" not in {best_f1_m, best_hd_m}:
            check_list.append(("RS-Greedy-H", "shared_util_greedy"))

        for comp_m, role in check_list:
            c_sub = df_all[df_all["method"] == comp_m].sort_values("seed")
            df1 = cats_sub["F1"].values - c_sub["F1"].values
            dhd = cats_sub["Hamming"].values - c_sub["Hamming"].values
            p_f1 = 1.0 if np.allclose(df1, 0.0) else float(stats.wilcoxon(df1).pvalue)
            p_hd = 1.0 if np.allclose(dhd, 0.0) else float(stats.wilcoxon(dhd).pvalue)
            wilcoxon_rows.append({
                "tag": tag, "dataset": ds_name, "comparator": comp_m, "criterion": role,
                "CATS_F1": float(cats_sub["F1"].mean()), "Comp_F1": float(c_sub["F1"].mean()),
                "p_F1": p_f1,
                "CATS_HD": float(cats_sub["Hamming"].mean()), "Comp_HD": float(c_sub["Hamming"].mean()),
                "p_HD": p_hd,
                "CATS_exact_50": int((cats_sub["Hamming"] == 0).sum()),
            })

    df_w = pd.DataFrame(wilcoxon_rows)
    # Holm-adjust within best_comp_F1 family across the 10 benchmarks
    df_w["p_F1_holm"] = np.nan
    df_w["p_HD_holm"] = np.nan
    mask_main = df_w["criterion"] == "best_comp_F1"
    df_w.loc[mask_main, "p_F1_holm"] = _holm_adjust(df_w.loc[mask_main, "p_F1"].tolist())
    df_w.loc[mask_main, "p_HD_holm"] = _holm_adjust(df_w.loc[mask_main, "p_HD"].tolist())
    df_w.to_csv(RESULTS_DIR / "synth_wilcoxon_tests.csv", index=False)

    # Also evaluate RS-Greedy-H and TVS-SSL on Composite Proxy D7 (R=50)
    print("\n[Part B2] Adding RS-Greedy-H & TVS-SSL to Composite Proxy D7 (n=300, p=200, R=50)...", flush=True)
    d7_raw_path = RESULTS_DIR / "ablation_composite_proxy_raw.csv"
    d7_sum_path = RESULTS_DIR / "ablation_composite_proxy_summary.csv"
    df_d7_old = pd.read_csv(d7_raw_path)
    seeds_d7 = sorted(df_d7_old["seed"].unique().tolist())

    def _one_d7(seed: int) -> list[dict]:
        X, y, tru = generate_composite_proxy_d7(300, 200, seed, proxy_noise=0.45)
        recs = []
        r_g = run_rs_greedy_h(X, y, task="regression", n_restarts=5, seed=seed)
        ev_g = evaluate_selected_set(r_g["selected_features"], tru, 200)
        dec_g = len(set(r_g["selected_features"]).intersection({4, 5}))
        recs.append({
            "dataset": "Composite Proxy D7 (300, 200)", "variant": "RS-Greedy-H", "seed": seed,
            "Precision": ev_g["Precision"], "Recall": ev_g["Recall"],
            "F1": ev_g["F1"], "Hamming": ev_g["Hamming"], "Decoys": float(dec_g),
            "UniqueEvals": r_g["n_unique_evals"], "Time": r_g["time"],
        })
        rr = run_r_bart_sslasso(X, y, methods=("TVS_SSL",), seed=seed)["TVS_SSL"]
        ev_s = evaluate_selected_set(rr["selected_features"], tru, 200)
        dec_s = len(set(rr["selected_features"]).intersection({4, 5}))
        recs.append({
            "dataset": "Composite Proxy D7 (300, 200)", "variant": "TVS-SSL", "seed": seed,
            "Precision": ev_s["Precision"], "Recall": ev_s["Recall"],
            "F1": ev_s["F1"], "Hamming": ev_s["Hamming"], "Decoys": float(dec_s),
            "UniqueEvals": np.nan, "Time": rr["time"],
        })
        return recs

    d7_nested = Parallel(n_jobs=n_jobs)(delayed(_one_d7)(s) for s in seeds_d7)
    df_d7_new = pd.DataFrame([r for sub in d7_nested for r in sub])
    df_d7_keep = df_d7_old[~df_d7_old["variant"].isin({"RS-Greedy-H", "TVS-SSL"})].copy()
    df_d7_all = pd.concat([df_d7_keep, df_d7_new], ignore_index=True)
    df_d7_all.to_csv(d7_raw_path, index=False)
    df_d7_sum = summarize_df(df_d7_all, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "Decoys", "UniqueEvals", "Time"])
    df_d7_sum.to_csv(d7_sum_path, index=False)
    for _, r in df_d7_sum.iterrows():
        print(
            f"  D7 | {r['variant']:18s} | F1={r['F1_mean']:.4f}+-{r['F1_std']:.4f} "
            f"| HD={r['Hamming_mean']:.2f} | Dec={r['Decoys_mean']:.2f} | Ev={r['UniqueEvals_mean']:.0f}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Part C: Refresh Fixed FSTD-CV / FUSE-CV + Add RS-Greedy-H in A_budget
# ---------------------------------------------------------------------------

def run_budget_refresh(n_jobs: int = 8) -> None:
    print("\n[Part C] Refreshing A_budget (fixed plain CV R^2 for FSTD-CV/FUSE-CV + adding RS-Greedy-H)...", flush=True)
    raw_path = RESULTS_DIR / "ablation_budget_raw.csv"
    sum_path = RESULTS_DIR / "ablation_budget_summary.csv"
    df_old = pd.read_csv(raw_path)

    cfgs_b = [
        ("Liang D1 (200, 500)", generate_liang_d1, 200, 500, "regression", "linear_cv", 20),
        ("Redundant-Friedman (300, 200)", generate_redundant_friedman_d5, 300, 200, "regression", "linear_cv", 20),
        ("Multiclass D2 (300, 400)", generate_multiclass_d2, 300, 400, "classification", "logistic_l1", 10),
    ]

    def _one_b(ds_name, gen, n, p, task, cv_mode, seed):
        X, y, tru = gen(n, p, seed)
        out = []
        # Always add RS-Greedy-H
        rg = run_rs_greedy_h(X, y, task=task, n_restarts=5, seed=seed)
        ev_g = evaluate_selected_set(rg["selected_features"], tru, p)
        out.append({
            "dataset": ds_name, "method": "RS-Greedy-H (5 restarts)", "seed": seed,
            "Precision": ev_g["Precision"], "Recall": ev_g["Recall"],
            "F1": ev_g["F1"], "Hamming": ev_g["Hamming"],
            "UniqueEvals": rg["n_unique_evals"], "Time": rg["time"],
        })
        # Refresh FSTD-CV & FUSE-CV on regression (fixed plain CV R^2)
        if task == "regression":
            r_fc = run_fstd_fixed(X, y, task=task, n_episodes=300, utility_mode=cv_mode, seed=seed)
            ev_fc = evaluate_selected_set(r_fc["selected_features"], tru, p)
            out.append({
                "dataset": ds_name, "method": "FSTD-CV (K=300)", "seed": seed,
                "Precision": ev_fc["Precision"], "Recall": ev_fc["Recall"],
                "F1": ev_fc["F1"], "Hamming": ev_fc["Hamming"],
                "UniqueEvals": r_fc["n_unique_evals"], "Time": r_fc["time"],
            })
            r_uc = run_fuse(X, y, task=task, n_iterations=300, utility_mode=cv_mode, seed=seed)
            ev_uc = evaluate_selected_set(r_uc["selected_features"], tru, p)
            out.append({
                "dataset": ds_name, "method": "FUSE-CV (K=300)", "seed": seed,
                "Precision": ev_uc["Precision"], "Recall": ev_uc["Recall"],
                "F1": ev_uc["F1"], "Hamming": ev_uc["Hamming"],
                "UniqueEvals": r_uc["n_unique_evals"], "Time": r_uc["time"],
            })
        return out

    tasks = [
        (ds_name, gen, n, p, task, cv_mode, 2024 + i)
        for ds_name, gen, n, p, task, cv_mode, R in cfgs_b
        for i in range(R)
    ]
    nested = Parallel(n_jobs=n_jobs)(delayed(_one_b)(*t) for t in tasks)
    df_new = pd.DataFrame([r for sub in nested for r in sub])

    # Remove replaced rows cleanly
    drop_mask = (df_old["method"] == "RS-Greedy-H (5 restarts)") | (
        df_old["dataset"].isin(["Liang D1 (200, 500)", "Redundant-Friedman (300, 200)"])
        & df_old["method"].isin(["FSTD-CV (K=300)", "FUSE-CV (K=300)"])
    )
    df_all = pd.concat([df_old[~drop_mask], df_new], ignore_index=True)
    df_all.to_csv(raw_path, index=False)
    df_sum = summarize_df(df_all, ["dataset", "method"], ["Precision", "Recall", "F1", "Hamming", "UniqueEvals", "Time"])
    df_sum.to_csv(sum_path, index=False)
    for _, r in df_sum.iterrows():
        print(
            f"  {r['dataset']:29s} | {r['method']:30s} | F1={r['F1_mean']:.4f} | HD={r['Hamming_mean']:.2f} | Ev={r['UniqueEvals_mean']:.0f}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Part D: High-Dimensional Scaling Stress Test (p in {500, 1000, 2000})
# ---------------------------------------------------------------------------

def run_dim_scaling(n_jobs: int = 8) -> None:
    print("\n[Part D] High-Dimensional Scaling Benchmark (n=250, p in {500, 1000, 2000}, R=15)...", flush=True)
    cfgs = [
        ("Friedman D3", generate_friedman_d3, "regression"),
        ("Multiclass D2", generate_multiclass_d2, "classification"),
    ]
    p_grid = [500, 1000, 2000]
    R = 15

    def _one_dim(ds_name: str, gen: Callable, task: str, p: int, seed: int) -> list[dict]:
        X, y, tru = gen(250, p, seed)
        recs = []
        r_c = CATSSelector(n_features=p, n_episodes=300, task=task, q_blend=0.0, random_state=seed).fit_predict(X, y)
        ev_c = evaluate_selected_set(r_c["selected_features"], tru, p)
        recs.append({
            "dataset": ds_name, "p": p, "method": "CATS", "seed": seed,
            "F1": ev_c["F1"], "Hamming": ev_c["Hamming"], "FDP": ev_c["FDP"],
            "UniqueEvals": r_c["n_unique_evals"], "Time": r_c["time"],
        })
        r_g = run_rs_greedy_h(X, y, task=task, n_restarts=3, seed=seed)
        ev_g = evaluate_selected_set(r_g["selected_features"], tru, p)
        recs.append({
            "dataset": ds_name, "p": p, "method": "RS-Greedy-H", "seed": seed,
            "F1": ev_g["F1"], "Hamming": ev_g["Hamming"], "FDP": ev_g["FDP"],
            "UniqueEvals": r_g["n_unique_evals"], "Time": r_g["time"],
        })
        r_f = run_fstd_fixed(X, y, task=task, n_episodes=300, seed=seed)
        ev_f = evaluate_selected_set(r_f["selected_features"], tru, p)
        recs.append({
            "dataset": ds_name, "p": p, "method": "FSTD-H", "seed": seed,
            "F1": ev_f["F1"], "Hamming": ev_f["Hamming"], "FDP": ev_f["FDP"],
            "UniqueEvals": r_f["n_unique_evals"], "Time": r_f["time"],
        })
        r_rf = run_random_forest(X, y, task=task, seed=seed)
        ev_rf = evaluate_selected_set(r_rf["selected_features"], tru, p)
        recs.append({
            "dataset": ds_name, "p": p, "method": "RF", "seed": seed,
            "F1": ev_rf["F1"], "Hamming": ev_rf["Hamming"], "FDP": ev_rf["FDP"],
            "UniqueEvals": np.nan, "Time": r_rf["time"],
        })
        return recs

    tasks = [
        (ds_name, gen, task, p, 2024 + i)
        for ds_name, gen, task in cfgs
        for p in p_grid
        for i in range(R)
    ]
    nested = Parallel(n_jobs=n_jobs)(delayed(_one_dim)(*t) for t in tasks)
    df_dim = pd.DataFrame([r for sub in nested for r in sub])
    df_dim.to_csv(RESULTS_DIR / "dim_scaling_raw.csv", index=False)
    df_sum = summarize_df(df_dim, ["dataset", "p", "method"], ["F1", "Hamming", "FDP", "UniqueEvals", "Time"])
    df_sum.to_csv(RESULTS_DIR / "dim_scaling_summary.csv", index=False)
    for _, r in df_sum.iterrows():
        print(
            f"  {r['dataset']:13s} p={int(r['p']):4d} | {r['method']:11s} | F1={r['F1_mean']:.4f}+-{r['F1_std']:.4f} "
            f"| HD={r['Hamming_mean']:.2f} | FDP={r['FDP_mean']:.4f} | Ev={r['UniqueEvals_mean']:.0f} | t={r['Time_mean']:.2f}s",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Part E: Upgraded Real-Data Evaluation (LOSO LSVT + Symmetric Ties + RS-Greedy-H + TVS-SSL + Nadeau-Bengio)
# ---------------------------------------------------------------------------

def _rank_symmetric(
    primary: np.ndarray,
    rng: np.random.RandomState,
    secondary: np.ndarray | None = None,
) -> tuple[list[int], int]:
    """100% symmetric unbiased ranking across all methods; reports honest Raw Ties@30."""
    sc = np.asarray(primary, dtype=float)
    p = len(sc)
    tie_noise = rng.permutation(p)
    if secondary is not None:
        sec = np.asarray(secondary, dtype=float)
        order = sorted(range(p), key=lambda i: (-sc[i], -sec[i], tie_noise[i]))
        # Count top-30 entries sharing exact (primary, secondary) pair with another feature
        pairs = list(zip(np.round(sc, 12), np.round(sec, 12)))
        counts: dict[tuple[float, float], int] = {}
        for pr in pairs:
            counts[pr] = counts.get(pr, 0) + 1
        raw_ties = sum(1 for idx in order[: min(30, p)] if counts[pairs[idx]] > 1)
    else:
        order = sorted(range(p), key=lambda i: (-sc[i], tie_noise[i]))
        top30 = sc[order[: min(30, p)]]
        raw_ties = int(sum(np.sum(np.isclose(sc, val, atol=1e-12, rtol=0.0)) > 1 for val in top30))
    return order, int(raw_ties)


def _collinear_subspace_similarity(X: np.ndarray, subsets: list[list[int]]) -> float:
    if len(subsets) < 2:
        return np.nan
    Xc = X - X.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    Xn = Xc / sd
    C = np.abs((Xn.T @ Xn) / X.shape[0])
    vals = []
    for i in range(len(subsets)):
        for j in range(i + 1, len(subsets)):
            a, b = subsets[i], subsets[j]
            if not a and not b:
                vals.append(1.0)
            elif not a or not b:
                vals.append(0.0)
            else:
                sub = C[np.ix_(a, b)]
                vals.append(0.5 * (float(sub.max(axis=1).mean()) + float(sub.max(axis=0).mean())))
    return float(np.mean(vals)) if vals else np.nan


def _jaccard_stability(subsets: list[list[int]]) -> float:
    if len(subsets) < 2:
        return np.nan
    vals = []
    for i in range(len(subsets)):
        for j in range(i + 1, len(subsets)):
            a, b = set(subsets[i]), set(subsets[j])
            u = len(a | b)
            vals.append(1.0 if u == 0 else len(a & b) / u)
    return float(np.mean(vals)) if vals else np.nan


def _eval_one_real_fold(
    ds_name: str,
    X: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    task: str,
    k_grid: list[int],
    methods: list[str],
    repeat_idx: int,
    fold_idx: int,
    groups: np.ndarray | None = None,
) -> tuple[list[dict], list[dict]]:
    seed = 42 + repeat_idx * 100 + fold_idx * 10
    rng_tie = np.random.RandomState(seed + 777)
    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]
    p = X_tr.shape[1]
    n_ep = 200 if ds_name == "Madelon" else 300

    def _fit_score(Xtr_s, ytr_s, Xte_s, yte_s, learner: str) -> float:
        if Xtr_s.shape[1] == 0:
            if task == "classification":
                vals, cnts = np.unique(ytr_s, return_counts=True)
                maj = vals[int(np.argmax(cnts))]
                return float(np.mean(yte_s == maj))
            return 0.0
        if task == "classification":
            if learner == "rbf":
                clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
            else:
                clf = make_pipeline(
                    StandardScaler(),
                    LogisticRegressionCV(Cs=10, cv=3, penalty="l2", solver="lbfgs", max_iter=1000, random_state=seed),
                )
            clf.fit(Xtr_s, ytr_s)
            return float(accuracy_score(yte_s, clf.predict(Xte_s)))
        else:
            if learner == "rbf":
                reg = TransformedTargetRegressor(
                    regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, gamma="scale")),
                    transformer=StandardScaler(),
                )
            else:
                reg = TransformedTargetRegressor(
                    regressor=make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
                    transformer=StandardScaler(),
                )
            reg.fit(Xtr_s, ytr_s)
            return float(r2_score(yte_s, reg.predict(Xte_s)))

    base_rbf = _fit_score(X_tr, y_tr, X_te, y_te, "rbf")
    base_lin = _fit_score(X_tr, y_tr, X_te, y_te, "linear")

    # Inner 3-fold splits strictly inside outer training fold (subject-grouped for LSVT!)
    if groups is not None:
        g_tr = groups[tr]
        inner_splitter = StratifiedGroupKFold(n_splits=3)
        inner_splits = list(inner_splitter.split(X_tr, y_tr, g_tr))
    elif task == "classification":
        inner_splits = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(X_tr, y_tr))
    else:
        inner_splits = list(KFold(n_splits=3, shuffle=True, random_state=seed).split(X_tr, y_tr))

    rankings: dict[str, list[int]] = {}
    selected_sets: dict[str, list[int]] = {}
    raw_ties_top30: dict[str, int] = {}

    # 1. CATS (100% symmetric tie-breaking on raw posterior scores (theta, alpha-beta) ONLY!)
    res_a = CATSSelector(n_features=p, n_episodes=n_ep, task=task, q_blend=0.0, random_state=seed).fit_predict(X_tr, y_tr)
    rk_a, tie_a = _rank_symmetric(res_a["theta"], rng_tie, secondary=res_a["alpha"] - res_a["beta"])
    rankings["CATS"] = rk_a
    selected_sets["CATS"] = list(res_a["selected_features"])
    raw_ties_top30["CATS"] = tie_a

    # 2. RS-Greedy-H (shared-utility randomized-restart forward-backward greedy control)
    res_g = run_rs_greedy_h(X_tr, y_tr, task=task, n_restarts=5, seed=seed)
    rk_g, tie_g = _rank_symmetric(res_g["scores"], rng_tie)
    rankings["RS-Greedy-H"] = rk_g
    selected_sets["RS-Greedy-H"] = list(res_g["selected_features"])
    raw_ties_top30["RS-Greedy-H"] = tie_g

    # 3. FSTD-H
    res_fstd = run_fstd_fixed(X_tr, y_tr, task=task, n_episodes=n_ep, seed=seed)
    rk_fstd, tie_fstd = _rank_symmetric(res_fstd["scores"], rng_tie)
    rankings["FSTD-H"] = rk_fstd
    selected_sets["FSTD-H"] = list(res_fstd["selected_features"])
    raw_ties_top30["FSTD-H"] = tie_fstd

    # 4. FUSE-H
    res_fuse = run_fuse(X_tr, y_tr, task=task, n_iterations=n_ep, seed=seed)
    rk_fuse, tie_fuse = _rank_symmetric(res_fuse["scores"], rng_tie)
    rankings["FUSE-H"] = rk_fuse
    selected_sets["FUSE-H"] = list(res_fuse["selected_features"])
    raw_ties_top30["FUSE-H"] = tie_fuse

    # 5. TVS-RF (classification)
    if task == "classification":
        res_tvs = run_tvs_rf(X_tr, y_tr, task=task, n_iter=n_ep, seed=seed)
        rk_tvs, tie_tvs = _rank_symmetric(res_tvs["scores"], rng_tie)
        rankings["TVS-RF"] = rk_tvs
        selected_sets["TVS-RF"] = list(res_tvs["selected_features"])
        raw_ties_top30["TVS-RF"] = tie_tvs

    # 6. LASSO / L1-Logistic
    l1_name = "LASSO" if task == "regression" else "L1-Logistic"
    res_l1 = run_lasso_or_l1_logistic(X_tr, y_tr, task=task, seed=seed)
    rk_l1, tie_l1 = _rank_symmetric(res_l1["scores"], rng_tie)
    rankings[l1_name] = rk_l1
    selected_sets[l1_name] = list(res_l1["selected_features"])
    raw_ties_top30[l1_name] = tie_l1

    # 7. RF
    res_rf = run_random_forest(X_tr, y_tr, task=task, seed=seed)
    rk_rf, tie_rf = _rank_symmetric(res_rf["scores"], rng_tie)
    rankings["RF"] = rk_rf
    selected_sets["RF"] = list(res_rf["selected_features"])
    raw_ties_top30["RF"] = tie_rf

    # 8. Native R regression baselines (DART, SSLASSO, TVS-BART, TVS-SSL)
    if task == "regression":
        rr = run_r_bart_sslasso(X_tr, y_tr, methods=("DART", "SSLASSO", "TVS_BART", "TVS_SSL"), seed=seed)
        for m_key, m_disp in [
            ("DART", "DART"),
            ("SSLASSO", "SSLASSO"),
            ("TVS_BART", "TVS-BART"),
            ("TVS_SSL", "TVS-SSL"),
        ]:
            rk_r, tie_r = _rank_symmetric(rr[m_key]["scores"], rng_tie)
            rankings[m_disp] = rk_r
            selected_sets[m_disp] = list(rr[m_key]["selected_features"])
            raw_ties_top30[m_disp] = tie_r

    curve_recs: list[dict] = []
    fold_recs: list[dict] = []

    for m_name in methods:
        rk = rankings[m_name]
        sel_auto = selected_sets[m_name]

        auto_rbf = _fit_score(X_tr[:, sel_auto], y_tr, X_te[:, sel_auto], y_te, "rbf")
        auto_lin = _fit_score(X_tr[:, sel_auto], y_tr, X_te[:, sel_auto], y_te, "linear")

        # Fixed outer-training-ranking inner 3-fold CV for k (both RBF and Linear)
        best_k_rbf, best_in_rbf = k_grid[0], -1e9
        best_k_lin, best_in_lin = k_grid[0], -1e9
        for k in k_grid:
            top_k = rk[:k]
            s_rbf = [_fit_score(X_tr[itr][:, top_k], y_tr[itr], X_tr[iva][:, top_k], y_tr[iva], "rbf") for itr, iva in inner_splits]
            s_lin = [_fit_score(X_tr[itr][:, top_k], y_tr[itr], X_tr[iva][:, top_k], y_tr[iva], "linear") for itr, iva in inner_splits]
            if float(np.mean(s_rbf)) > best_in_rbf:
                best_in_rbf = float(np.mean(s_rbf))
                best_k_rbf = k
            if float(np.mean(s_lin)) > best_in_lin:
                best_in_lin = float(np.mean(s_lin))
                best_k_lin = k

        inner_rbf = _fit_score(X_tr[:, rk[:best_k_rbf]], y_tr, X_te[:, rk[:best_k_rbf]], y_te, "rbf")
        inner_lin = _fit_score(X_tr[:, rk[:best_k_lin]], y_tr, X_te[:, rk[:best_k_lin]], y_te, "linear")

        fold_recs.append({
            "dataset": ds_name,
            "method": m_name,
            "repeat": repeat_idx,
            "fold": fold_idx,
            "auto_rbf": auto_rbf,
            "auto_lin": auto_lin,
            "auto_k": len(sel_auto),
            "inner_rbf": inner_rbf,
            "inner_lin": inner_lin,
            "inner_k_rbf": best_k_rbf,
            "inner_k_lin": best_k_lin,
            "raw_ties_top30": raw_ties_top30[m_name],
            "baseline_rbf": base_rbf,
            "baseline_lin": base_lin,
            "selected_indices": ";".join(map(str, sel_auto)),
            "top30_ranking": ";".join(map(str, rk[:30])),
        })

        for k in k_grid:
            top_k = rk[:k]
            sc_k = _fit_score(X_tr[:, top_k], y_tr, X_te[:, top_k], y_te, "rbf")
            curve_recs.append({
                "dataset": ds_name,
                "method": m_name,
                "repeat": repeat_idx,
                "fold": fold_idx,
                "k": k,
                "score": sc_k,
                "baseline": base_rbf,
            })

    return curve_recs, fold_recs


def _nadeau_bengio_test(diff: np.ndarray, n_te_over_n_tr: float, independent: bool = False) -> dict:
    """Nadeau & Bengio (2003) corrected resampled t-test (or exact paired t/Wilcoxon when independent)."""
    d = np.asarray(diff, dtype=float)
    J = len(d)
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1)) if J > 1 else 0.0
    if independent:
        se = float(np.sqrt(var_d / J))
    else:
        se = float(np.sqrt((1.0 / J + n_te_over_n_tr) * var_d))
    if se < 1e-15:
        t_stat = 0.0 if abs(mean_d) < 1e-15 else np.sign(mean_d) * np.inf
        p_val = 1.0 if abs(mean_d) < 1e-15 else 0.0
        ci_lo, ci_hi = mean_d, mean_d
    else:
        t_stat = mean_d / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=J - 1))
        t_crit = float(stats.t.ppf(0.975, df=J - 1))
        ci_lo, ci_hi = mean_d - t_crit * se, mean_d + t_crit * se
    return {
        "mean_diff": mean_d,
        "se_corr": se,
        "t_stat": float(t_stat),
        "p_val": p_val,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
    }


def run_real_round3(n_jobs: int = 5) -> None:
    print("\n[Part E] Upgraded Real-Data Evaluation (LOSO LSVT + Symmetric Ties + RS-Greedy-H + TVS-SSL + Nadeau-Bengio)...", flush=True)
    X_mad, y_mad = load_madelon()
    X_lsvt, y_lsvt, g_lsvt = load_lsvt_voice_with_groups()
    X_pah, y_pah = load_pah()
    X_tec, y_tec = load_tecator()

    real_cfgs = [
        ("Madelon", X_mad, y_mad, None, "classification", 1, "strat_5fold",
         ["CATS", "RS-Greedy-H", "FSTD-H", "FUSE-H", "TVS-RF", "L1-Logistic", "RF"]),
        ("LSVT Voice", X_lsvt, y_lsvt, g_lsvt, "classification", 1, "loso_14",
         ["CATS", "RS-Greedy-H", "FSTD-H", "FUSE-H", "TVS-RF", "L1-Logistic", "RF"]),
        ("PAH", X_pah, y_pah, None, "regression", 3, "rep3x5",
         ["CATS", "RS-Greedy-H", "FSTD-H", "FUSE-H", "TVS-BART", "TVS-SSL", "LASSO", "RF", "DART", "SSLASSO"]),
        ("Tecator", X_tec, y_tec, None, "regression", 3, "rep3x5",
         ["CATS", "RS-Greedy-H", "FSTD-H", "FUSE-H", "TVS-BART", "TVS-SSL", "LASSO", "RF", "DART", "SSLASSO"]),
    ]
    k_grid = list(range(1, 31))

    all_curves: list[dict] = []
    all_folds: list[dict] = []
    ds_X_map = {"Madelon": X_mad, "LSVT Voice": X_lsvt, "PAH": X_pah, "Tecator": X_tec}
    ds_split_map: dict[str, tuple[str, float]] = {}

    for ds_name, X, y, grp, task, n_rep, split_kind, methods in real_cfgs:
        fold_jobs = []
        if split_kind == "loso_14":
            logo = LeaveOneGroupOut()
            for fi, (tr, te) in enumerate(logo.split(X, y, grp)):
                fold_jobs.append((0, fi, tr, te))
            ds_split_map[ds_name] = ("LOSO-14 (independent subjects)", 1.0 / 13.0)
        else:
            for rep in range(n_rep):
                sp_seed = 42 + rep * 17
                splitter = (
                    StratifiedKFold(n_splits=5, shuffle=True, random_state=sp_seed)
                    if task == "classification"
                    else KFold(n_splits=5, shuffle=True, random_state=sp_seed)
                )
                for fi, (tr, te) in enumerate(splitter.split(X, y)):
                    fold_jobs.append((rep, fi, tr, te))
            ds_split_map[ds_name] = (f"{n_rep}x5 CV", 1.0 / 4.0)

        print(f"  {ds_name:11s} ({split_kind}, {len(fold_jobs)} folds, {len(methods)} methods)...", flush=True)
        out = Parallel(n_jobs=n_jobs)(
            delayed(_eval_one_real_fold)(ds_name, X, y, tr, te, task, k_grid, methods, rep, fi, grp)
            for rep, fi, tr, te in fold_jobs
        )
        for cr, fr in out:
            all_curves.extend(cr)
            all_folds.extend(fr)

    df_curves = pd.DataFrame(all_curves)
    df_folds = pd.DataFrame(all_folds)
    df_folds.to_csv(RESULTS_DIR / "real_fold_details.csv", index=False)

    # Aggregate curves across all folds
    agg = df_curves.groupby(["dataset", "method", "k"], sort=False).agg(
        mean=("score", "mean"),
        std=("score", lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0),
        baseline=("baseline", "mean"),
    ).reset_index()
    agg.to_csv(RESULTS_DIR / "real_curves.csv", index=False)

    # Descriptive curve summary
    best_rows = []
    for (ds_name, m_name), grp in agg.groupby(["dataset", "method"], sort=False):
        g15 = grp[grp["k"] <= 15]
        pk = grp.loc[grp["mean"].idxmax()]
        f_sub = df_folds[(df_folds["dataset"] == ds_name) & (df_folds["method"] == m_name)]
        best_rows.append({
            "dataset": ds_name,
            "method": m_name,
            "mean_k15": float(g15["mean"].mean()),
            "mean_k30": float(grp["mean"].mean()),
            "curve_peak_mean": float(pk["mean"]),
            "curve_peak_std": float(pk["std"]),
            "curve_peak_k": int(pk["k"]),
            "baseline": float(f_sub["baseline_rbf"].mean()),
            "baseline_std": float(f_sub["baseline_rbf"].std(ddof=1)),
        })
    pd.DataFrame(best_rows).to_csv(RESULTS_DIR / "real_best_summary.csv", index=False)

    # Unbiased Auto + Inner-CV summary with Jaccard & Subspace Corr & Raw Ties@30
    ai_rows = []
    for (ds_name, m_name), grp in df_folds.groupby(["dataset", "method"], sort=False):
        subsets = [
            [int(v) for v in s.split(";") if v] if isinstance(s, str) and s else []
            for s in grp["selected_indices"].tolist()
        ]
        ai_rows.append({
            "dataset": ds_name,
            "method": m_name,
            "n_folds_total": len(grp),
            "auto_rbf_mean": float(grp["auto_rbf"].mean()),
            "auto_rbf_std": float(grp["auto_rbf"].std(ddof=1)),
            "auto_lin_mean": float(grp["auto_lin"].mean()),
            "auto_lin_std": float(grp["auto_lin"].std(ddof=1)),
            "auto_k_mean": float(grp["auto_k"].mean()),
            "auto_k_std": float(grp["auto_k"].std(ddof=1)),
            "jaccard_stability": _jaccard_stability(subsets),
            "subspace_corr": _collinear_subspace_similarity(ds_X_map[ds_name], subsets),
            "inner_rbf_mean": float(grp["inner_rbf"].mean()),
            "inner_rbf_std": float(grp["inner_rbf"].std(ddof=1)),
            "inner_lin_mean": float(grp["inner_lin"].mean()),
            "inner_lin_std": float(grp["inner_lin"].std(ddof=1)),
            "inner_k_mean": float(grp["inner_k_rbf"].mean()),
            "inner_k_std": float(grp["inner_k_rbf"].std(ddof=1)),
            "raw_ties_top30_mean": float(grp["raw_ties_top30"].mean()),
            "baseline_rbf": float(grp["baseline_rbf"].mean()),
            "baseline_rbf_std": float(grp["baseline_rbf"].std(ddof=1)),
            "baseline_lin": float(grp["baseline_lin"].mean()),
            "baseline_lin_std": float(grp["baseline_lin"].std(ddof=1)),
        })
    df_ai = pd.DataFrame(ai_rows)
    df_ai.to_csv(RESULTS_DIR / "real_auto_inner_summary.csv", index=False)

    # Proper Statistical Inference: Nadeau-Bengio corrected resampled t-test (or exact LOSO paired t) + Holm
    stat_rows = []
    for ds_name in ["Madelon", "LSVT Voice", "PAH", "Tecator"]:
        split_lbl, ratio = ds_split_map[ds_name]
        is_indep = (ds_name == "LSVT Voice")  # 14 disjoint patient test folds!
        # Wait: even in LOSO, training folds overlap (12/13), so Nadeau-Bengio with n_te/n_tr = 1/13 is MORE conservative and strictly accounts for training overlap!
        # We report Nadeau-Bengio corrected t-test uniformly across ALL 4 datasets (n_te/n_tr = 1/13 for LOSO-14, 1/4 for 5-fold)!
        sub = df_folds[df_folds["dataset"] == ds_name]
        cats = sub[sub["method"] == "CATS"].sort_values(["repeat", "fold"])
        tvs_m = "TVS-RF" if ds_name in ("Madelon", "LSVT Voice") else "TVS-BART"
        comparators = [("All-Features", None), (tvs_m, tvs_m), ("RS-Greedy-H", "RS-Greedy-H")]
        if ds_name in ("PAH", "Tecator"):
            comparators.append(("TVS-SSL", "TVS-SSL"))

        for metric_col, base_col in [
            ("auto_rbf", "baseline_rbf"),
            ("inner_rbf", "baseline_rbf"),
            ("auto_lin", "baseline_lin"),
            ("inner_lin", "baseline_lin"),
        ]:
            for comp_lbl, comp_m in comparators:
                if comp_m is None:
                    diff = cats[metric_col].values - cats[base_col].values
                    comp_mean = float(cats[base_col].mean())
                else:
                    cm = sub[sub["method"] == comp_m].sort_values(["repeat", "fold"])
                    diff = cats[metric_col].values - cm[metric_col].values
                    comp_mean = float(cm[metric_col].mean())
                res_nb = _nadeau_bengio_test(diff, n_te_over_n_tr=ratio, independent=False)
                stat_rows.append({
                    "dataset": ds_name,
                    "cv_scheme": split_lbl,
                    "metric": metric_col,
                    "comparator": comp_lbl,
                    "CATS_mean": float(cats[metric_col].mean()),
                    "Comp_mean": comp_mean,
                    **res_nb,
                })
    df_stat = pd.DataFrame(stat_rows)
    # Holm correction within each (dataset, comparator) family across the 4 metrics
    df_stat["p_holm"] = np.nan
    for (ds_name, comp_lbl), idx in df_stat.groupby(["dataset", "comparator"]).groups.items():
        df_stat.loc[idx, "p_holm"] = _holm_adjust(df_stat.loc[idx, "p_val"].tolist())
    df_stat.to_csv(RESULTS_DIR / "real_stat_tests.csv", index=False)

    print("\n  Real-Data Summary (Symmetric Tie-Breaking, LOSO-14 on LSVT):", flush=True)
    for _, r in df_ai.iterrows():
        print(
            f"  {r['dataset']:10s} | {r['method']:11s} | AutoRBF={r['auto_rbf_mean']:.4f} | InRBF={r['inner_rbf_mean']:.4f} "
            f"| AutoLin={r['auto_lin_mean']:.4f} | InLin={r['inner_lin_mean']:.4f} | |S|={r['auto_k_mean']:.1f} "
            f"| J={r['jaccard_stability']:.2f} | Corr={r['subspace_corr']:.2f} | RawTies={r['raw_ties_top30_mean']:.1f}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Part F: Strictly Single-Threaded Timing for RS-Greedy-H & TVS-SSL
# ---------------------------------------------------------------------------

def run_runtime_add() -> None:
    print("\n[Part F] Strictly single-threaded timing for RS-Greedy-H & TVS-SSL (9 datasets)...", flush=True)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"

    # Synthetic 5 datasets (R=10)
    syn_cfgs = [
        ("D1 (n=500, p=100, Reg.)", generate_liang_d1, 500, 100, "regression"),
        ("D1 (n=200, p=500, Reg.)", generate_liang_d1, 200, 500, "regression"),
        ("D2 (n=400, p=100, Cls.)", generate_multiclass_d2, 400, 100, "classification"),
        ("D2 (n=300, p=400, Cls.)", generate_multiclass_d2, 300, 400, "classification"),
        ("D3 (n=200, p=500, Reg.)", generate_friedman_d3, 200, 500, "regression"),
    ]
    syn_raw_path = RESULTS_DIR / "runtime_raw.csv"
    df_syn_old = pd.read_csv(syn_raw_path)
    syn_new = []
    for ds_lbl, gen, n, p, task in syn_cfgs:
        for i in range(10):
            seed = 2024 + i
            X, y, _ = gen(n, p, seed)
            rg = run_rs_greedy_h(X, y, task=task, n_restarts=5, seed=seed)
            syn_new.append({
                "dataset": ds_lbl, "method": "RS-Greedy-H", "run": i,
                "Time": rg["time"], "UniqueEvals": rg["n_unique_evals"],
            })
            if task == "regression":
                rr = run_r_bart_sslasso(X, y, methods=("TVS_SSL",), seed=seed)["TVS_SSL"]
                syn_new.append({
                    "dataset": ds_lbl, "method": "TVS-SSL", "run": i,
                    "Time": rr["time"], "UniqueEvals": np.nan,
                })
    df_syn_all = pd.concat(
        [df_syn_old[~df_syn_old["method"].isin({"RS-Greedy-H", "TVS-SSL"})], pd.DataFrame(syn_new)],
        ignore_index=True,
    )
    df_syn_all.to_csv(syn_raw_path, index=False)
    df_syn_sum = summarize_df(df_syn_all, ["dataset", "method"], ["Time", "UniqueEvals"])
    df_syn_sum.to_csv(RESULTS_DIR / "runtime_summary.csv", index=False)

    # Real 4 datasets
    X_mad, y_mad = load_madelon()
    X_lsvt, y_lsvt, _ = load_lsvt_voice_with_groups()
    X_pah, y_pah = load_pah()
    X_tec, y_tec = load_tecator()
    real_t_cfgs = [
        ("Madelon (n=2600, p=500, Cls.)", X_mad, y_mad, "classification", 5),
        ("LSVT Voice (n=126, p=307, Cls.)", X_lsvt, y_lsvt, "classification", 10),
        ("PAH (n=80, p=112, Reg.)", X_pah, y_pah, "regression", 8),
        ("Tecator (n=240, p=100, Reg.)", X_tec, y_tec, "regression", 8),
    ]
    real_raw_path = RESULTS_DIR / "runtime_real_raw.csv"
    df_real_old = pd.read_csv(real_raw_path)
    real_new = []
    for ds_lbl, X, y, task, n_runs in real_t_cfgs:
        for i in range(n_runs):
            seed = 42 + i
            rg = run_rs_greedy_h(X, y, task=task, n_restarts=5, seed=seed)
            real_new.append({
                "dataset": ds_lbl, "method": "RS-Greedy-H", "run": i,
                "Time": rg["time"], "UniqueEvals": rg["n_unique_evals"],
            })
            if task == "regression":
                rr = run_r_bart_sslasso(X, y, methods=("TVS_SSL",), seed=seed)["TVS_SSL"]
                real_new.append({
                    "dataset": ds_lbl, "method": "TVS-SSL", "run": i,
                    "Time": rr["time"], "UniqueEvals": np.nan,
                })
    df_real_all = pd.concat(
        [df_real_old[~df_real_old["method"].isin({"RS-Greedy-H", "TVS-SSL"})], pd.DataFrame(real_new)],
        ignore_index=True,
    )
    df_real_all.to_csv(real_raw_path, index=False)
    df_real_sum = summarize_df(df_real_all, ["dataset", "method"], ["Time", "UniqueEvals"])
    df_real_sum.to_csv(RESULTS_DIR / "runtime_real_summary.csv", index=False)

    for df_s in (df_syn_sum, df_real_sum):
        for _, r in df_s[df_s["method"].isin({"CATS", "RS-Greedy-H", "TVS-SSL"})].iterrows():
            print(
                f"  {r['dataset']:32s} | {r['method']:11s} | t={r['Time_mean']:.2f}+-{r['Time_std']:.2f}s | Ev={r['UniqueEvals_mean']:.0f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Round-3 revision experiments.")
    parser.add_argument(
        "--part",
        choices=["td_fig", "synth", "budget", "dim_scale", "real", "runtime", "all"],
        default="all",
    )
    parser.add_argument("--n_jobs", type=int, default=8)
    args = parser.parse_args()

    if args.part in ("td_fig", "all"):
        run_td_fig()
    if args.part in ("synth", "all"):
        run_synth_add(n_jobs=args.n_jobs)
    if args.part in ("budget", "all"):
        run_budget_refresh(n_jobs=args.n_jobs)
    if args.part in ("dim_scale", "all"):
        run_dim_scaling(n_jobs=args.n_jobs)
    if args.part in ("real", "all"):
        run_real_round3(n_jobs=min(args.n_jobs, 5))
    if args.part in ("runtime", "all"):
        run_runtime_add()


if __name__ == "__main__":
    main()
