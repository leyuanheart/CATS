"""Reproducible revision benchmark suite for CATS.

Implements:
  --part synth_refresh  : Surgically refresh CATS (default q_blend=0) & SSLASSO (variance='unknown')
                          across all S1-S4 synthetic CSVs (R=50) and compute paired Wilcoxon tests.
  --part composite_td   : Run Composite Multi-Parent Proxy Trap (D7, R=50) separating CF vs Immediate
                          vs TD-Error (with paired Wilcoxon tests), plus direct TD-collapse feedback-rate
                          diagnostic trajectories and vector PDF figure.
  --part ablations_add  : Add Pure-XOR D6 to utility ablation (A_util), add original CV-reward FSTD-CV
                          and FUSE-CV to budget comparison (A_budget), and refresh A_es / A_mech with
                          default q_blend=0 (including q_blend=0.25 appendix check).
  --part real_repeated  : Upgrade real-world evaluation to repeated 3x5-fold CV (15 outer test folds)
                          using tie-free conditional-utility ranking for CATS, evaluating BOTH
                          RBF-SVM/SVR and linear Ridge/L2-Logistic downstream models, computing
                          cross-fold collinearity/subspace correlation and paired Wilcoxon tests.
  --part speedup_ci     : Compute reproducible paired speedup ratios and 95% bootstrap CIs from
                          runtime_raw.csv and runtime_real_raw.csv into runtime_speedup_ci.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if any(s in sys.argv for s in ("ablations_es", "speedup_ci", "runtime_refresh", "es_mech_refresh")) or "--single_thread" in sys.argv:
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
from scipy.stats import wilcoxon
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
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
    generate_composite_proxy_d7,
    generate_friedman_d3,
    generate_liang_d1,
    generate_multiclass_d2,
    generate_pure_xor_d6,
    generate_redundant_friedman_d5,
    load_lsvt_voice,
    load_madelon,
    load_pah,
    load_tecator,
    run_fstd_fixed,
    run_fuse,
    run_lasso_or_l1_logistic,
    run_r_bart_sslasso,
    run_random_forest,
    run_tvs_rf,
)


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


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return 1.0
    return float(wilcoxon(nz).pvalue)


# ---------------------------------------------------------------------------
# 1. Surgical Refresh of CATS (q_blend=0) & SSLASSO (variance='unknown') + Wilcoxon
# ---------------------------------------------------------------------------

def run_synth_refresh(n_jobs: int = 8) -> None:
    print("\n[Part 1] Surgically refreshing CATS (q_blend=0.0) & SSLASSO (variance='unknown') across S1-S4...", flush=True)
    gen_map = {
        "D1": generate_liang_d1,
        "D2": generate_multiclass_d2,
        "D3": generate_friedman_d3,
        "D4": generate_binary_d4,
        "D5": generate_redundant_friedman_d5,
        "D6": generate_pure_xor_d6,
    }
    specs = [
        ("synth_D1_low", "D1", 500, 100, "regression", True),
        ("synth_D1_high", "D1", 200, 500, "regression", True),
        ("synth_D2_low", "D2", 400, 100, "classification", False),
        ("synth_D2_high", "D2", 300, 400, "classification", False),
        ("synth_D3_low", "D3", 500, 100, "regression", True),
        ("synth_D3_high", "D3", 200, 500, "regression", True),
        ("synth_D4_low", "D4", 500, 100, "classification", False),
        ("synth_D4_high", "D4", 300, 500, "classification", False),
        ("synth_D5_red", "D5", 300, 200, "regression", True),
        ("synth_D6_xor", "D6", 400, 50, "regression", True),
    ]

    wilcoxon_rows = []
    for tag, gkind, n, p, task, has_sslasso in specs:
        raw_path = RESULTS_DIR / f"{tag}_raw.csv"
        summ_path = RESULTS_DIR / f"{tag}_summary.csv"
        df_old = pd.read_csv(raw_path)
        ds_label = str(df_old["dataset"].iloc[0])
        seeds = sorted(df_old["seed"].unique().tolist())

        def _one_seed(seed: int):
            X, y, tru = gen_map[gkind](n, p, seed)
            out = []
            r_c = CATSSelector(n_features=p, task=task, q_blend=0.0, random_state=seed).fit_predict(X, y)
            ev_c = evaluate_selected_set(r_c["selected_features"], tru, p)
            out.append(
                {
                    "dataset": ds_label, "method": "CATS", "seed": seed,
                    "Precision": ev_c["Precision"], "Recall": ev_c["Recall"],
                    "F1": ev_c["F1"], "Hamming": ev_c["Hamming"],
                    "FDP": ev_c["FDP"], "Time": r_c["time"],
                }
            )
            if has_sslasso:
                rr = run_r_bart_sslasso(X, y, methods=("SSLASSO",), seed=seed)
                ev_s = evaluate_selected_set(rr["SSLASSO"]["selected_features"], tru, p)
                out.append(
                    {
                        "dataset": ds_label, "method": "SSLASSO", "seed": seed,
                        "Precision": ev_s["Precision"], "Recall": ev_s["Recall"],
                        "F1": ev_s["F1"], "Hamming": ev_s["Hamming"],
                        "FDP": ev_s["FDP"], "Time": rr["SSLASSO"]["time"],
                    }
                )
            return out

        nested = Parallel(n_jobs=n_jobs)(delayed(_one_seed)(s) for s in seeds)
        new_rows = [r for sub in nested for r in sub]
        df_new_part = pd.DataFrame(new_rows)

        # Preserve canonical method order
        method_order = df_old["method"].drop_duplicates().tolist()
        drop_methods = {"CATS", "AGTS-FS"} | ({"SSLASSO"} if has_sslasso else set())
        df_kept = df_old[~df_old["method"].isin(drop_methods)].copy()
        df_merged = pd.concat([df_new_part, df_kept], ignore_index=True)
        # Re-order by seed and canonical method order
        order_map = {m: i for i, m in enumerate(method_order)}
        df_merged["_mord"] = df_merged["method"].map(lambda m: order_map.get(m, 999))
        df_merged = df_merged.sort_values(["seed", "_mord"]).drop(columns=["_mord"]).reset_index(drop=True)
        df_merged.to_csv(raw_path, index=False)

        summ = summarize_df(df_merged, ["dataset", "method"], ["Precision", "Recall", "F1", "Hamming", "FDP", "Time"])
        summ["_mord"] = summ["method"].map(lambda m: order_map.get(m, 999))
        summ = summ.sort_values("_mord").drop(columns=["_mord"]).reset_index(drop=True)
        summ.to_csv(summ_path, index=False)

        # Compute paired Wilcoxon test: CATS vs strongest competing baseline (by F1_mean, excluding CATS and TVS-RF on reg)
        comp_summ = summ[summ["method"] != "CATS"].copy()
        if task == "regression":
            comp_summ = comp_summ[comp_summ["method"] != "TVS-RF"]
        best_comp_f1 = comp_summ.sort_values("F1_mean", ascending=False).iloc[0]["method"]
        best_comp_hd = comp_summ.sort_values("Hamming_mean", ascending=True).iloc[0]["method"]

        c_df = df_merged[df_merged["method"] == "CATS"].sort_values("seed")
        for comp_name, criterion in [(best_comp_f1, "best_comp_F1")] + (
            [(best_comp_hd, "best_comp_HD")] if best_comp_hd != best_comp_f1 else []
        ):
            b_df = df_merged[df_merged["method"] == comp_name].sort_values("seed")
            p_f1 = _safe_wilcoxon(c_df["F1"].values, b_df["F1"].values)
            p_hd = _safe_wilcoxon(c_df["Hamming"].values, b_df["Hamming"].values)
            wilcoxon_rows.append(
                {
                    "tag": tag,
                    "dataset": ds_label,
                    "comparator": comp_name,
                    "criterion": criterion,
                    "CATS_F1": float(c_df["F1"].mean()),
                    "Comp_F1": float(b_df["F1"].mean()),
                    "p_F1": p_f1,
                    "CATS_HD": float(c_df["Hamming"].mean()),
                    "Comp_HD": float(b_df["Hamming"].mean()),
                    "p_HD": p_hd,
                    "CATS_exact_50": int((c_df["Hamming"] == 0).sum()),
                }
            )

        c_row = summ[summ["method"] == "CATS"].iloc[0]
        ss_msg = ""
        if has_sslasso:
            s_row = summ[summ["method"] == "SSLASSO"].iloc[0]
            ss_msg = f" | SSLASSO(unk): F1={s_row['F1_mean']:.4f}, HD={s_row['Hamming_mean']:.2f}"
        print(
            f"  {tag:14s}: CATS(q=0) F1={c_row['F1_mean']:.4f}+-{c_row['F1_std']:.4f}, "
            f"HD={c_row['Hamming_mean']:.2f} (exact={(c_df['Hamming']==0).sum()}/50) | "
            f"vs {best_comp_f1}: p_F1={wilcoxon_rows[-1]['p_F1']:.4g}, p_HD={wilcoxon_rows[-1]['p_HD']:.4g}{ss_msg}",
            flush=True,
        )

    pd.DataFrame(wilcoxon_rows).to_csv(RESULTS_DIR / "synth_wilcoxon_tests.csv", index=False)

    # Also refresh large_sample (CATS only, p=200, R=50)
    print("\n  Refreshing large_sample scaling (CATS q_blend=0.0, p=200, R=50)...", flush=True)
    ls_tasks = [
        (ds_name, gkind, n_val, 200, task, 2024 + i)
        for ds_name, gkind, task in [("Liang D1", "D1", "regression"), ("Multiclass D2", "D2", "classification")]
        for n_val in [150, 200, 250, 300, 400]
        for i in range(50)
    ]

    def _one_ls(ds_name, gkind, n_val, p_val, task, seed):
        X, y, tru = gen_map[gkind](n_val, p_val, seed)
        r = CATSSelector(n_features=p_val, task=task, q_blend=0.0, random_state=seed).fit_predict(X, y)
        ev = evaluate_selected_set(r["selected_features"], tru, p_val)
        return {
            "dataset": ds_name, "n": n_val, "p": p_val, "seed": seed,
            "Precision": ev["Precision"], "Recall": ev["Recall"],
            "F1": ev["F1"], "Hamming": ev["Hamming"], "Time": r["time"],
        }

    ls_recs = Parallel(n_jobs=n_jobs)(delayed(_one_ls)(*t) for t in ls_tasks)
    ls_df = pd.DataFrame(ls_recs)
    ls_df.to_csv(RESULTS_DIR / "large_sample_raw.csv", index=False)
    ls_summ = summarize_df(ls_df, ["dataset", "n", "p"], ["Precision", "Recall", "F1", "Hamming", "Time"])
    ls_summ.to_csv(RESULTS_DIR / "large_sample_summary.csv", index=False)
    print(ls_summ[["dataset", "n", "F1_mean", "F1_std", "Hamming_mean", "Hamming_std"]].to_string(index=False), flush=True)


# ---------------------------------------------------------------------------
# 2. Composite Multi-Parent Proxy Trap (D7, R=50) & TD-Collapse Diagnostic Plot
# ---------------------------------------------------------------------------

def run_composite_and_td_diag(n_jobs: int = 8) -> None:
    print("\n[Part 2a] Composite Multi-Parent Proxy Trap (D7: n=300, p=200, R=50)...", flush=True)
    variants = [
        ("CATS (CF, W=5)", dict(credit_mode="counterfactual", lookahead_window=5, q_blend=0.0)),
        ("Immediate (W=5)", dict(credit_mode="immediate", lookahead_window=5, q_blend=0.0)),
        ("TD-Error (W=5)", dict(credit_mode="td_error", lookahead_window=5, q_blend=0.0)),
        ("CATS (CF, W=1)", dict(credit_mode="counterfactual", lookahead_window=1, q_blend=0.0)),
        ("Immediate (W=1)", dict(credit_mode="immediate", lookahead_window=1, q_blend=0.0)),
        ("TD-Error (W=1)", dict(credit_mode="td_error", lookahead_window=1, q_blend=0.0)),
    ]

    def _one_d7(seed: int):
        X, y, tru = generate_composite_proxy_d7(300, 200, seed, proxy_noise=0.45)
        out = []
        for v_name, kw in variants:
            r = CATSSelector(n_features=200, task="regression", random_state=seed, **kw).fit_predict(X, y)
            ev = evaluate_selected_set(r["selected_features"], tru, 200)
            decoys = len(set(r["selected_features"]) & {4, 5})
            out.append(
                {
                    "dataset": "Composite Proxy D7 (300, 200)",
                    "variant": v_name,
                    "seed": seed,
                    "Precision": ev["Precision"],
                    "Recall": ev["Recall"],
                    "F1": ev["F1"],
                    "Hamming": ev["Hamming"],
                    "Decoys": float(decoys),
                    "UniqueEvals": r["n_unique_evals"],
                    "Time": r["time"],
                }
            )
        return out

    nested = Parallel(n_jobs=n_jobs)(delayed(_one_d7)(2024 + i) for i in range(50))
    df_d7 = pd.DataFrame([r for sub in nested for r in sub])
    df_d7.to_csv(RESULTS_DIR / "ablation_composite_proxy_raw.csv", index=False)
    summ_d7 = summarize_df(df_d7, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "Decoys", "UniqueEvals", "Time"])
    summ_d7.to_csv(RESULTS_DIR / "ablation_composite_proxy_summary.csv", index=False)

    # Paired Wilcoxon: CF(W=5) vs Immediate(W=5) and TD-Error(W=5)
    cf5 = df_d7[df_d7["variant"] == "CATS (CF, W=5)"].sort_values("seed")
    im5 = df_d7[df_d7["variant"] == "Immediate (W=5)"].sort_values("seed")
    td5 = df_d7[df_d7["variant"] == "TD-Error (W=5)"].sort_values("seed")
    print(summ_d7[["variant", "Precision_mean", "Recall_mean", "F1_mean", "F1_std", "Hamming_mean", "Decoys_mean"]].to_string(index=False), flush=True)
    print(
        f"  Paired Wilcoxon CF(W=5) vs Immediate(W=5): "
        f"p_F1={_safe_wilcoxon(cf5['F1'], im5['F1']):.4g}, "
        f"p_HD={_safe_wilcoxon(cf5['Hamming'], im5['Hamming']):.4g}, "
        f"p_Decoys={_safe_wilcoxon(cf5['Decoys'], im5['Decoys']):.4g}",
        flush=True,
    )
    print(
        f"  Paired Wilcoxon CF(W=5) vs TD-Error(W=5):  "
        f"p_F1={_safe_wilcoxon(cf5['F1'], td5['F1']):.4g}, "
        f"p_HD={_safe_wilcoxon(cf5['Hamming'], td5['Hamming']):.4g}, "
        f"p_Decoys={_safe_wilcoxon(cf5['Decoys'], td5['Decoys']):.4g}",
        flush=True,
    )

    print("\n[Part 2b] Direct TD-Collapse Diagnostic Trajectories (R=20, 150 episodes)...", flush=True)
    diag_cfgs = [
        ("Dataset 2 (n=300, p=400, Multi-Class)", "D2", 300, 400, "classification"),
        ("Composite Proxy D7 (n=300, p=200, Reg.)", "D7", 300, 200, "regression"),
    ]

    def _one_diag(ds_lbl, gkind, n, p, task, credit, seed):
        if gkind == "D2":
            X, y, tru = generate_multiclass_d2(n, p, seed)
        else:
            X, y, tru = generate_composite_proxy_d7(n, p, seed, proxy_noise=0.45)
        sel = CATSSelector(
            n_features=p, n_episodes=150, early_stopping_patience=None,
            credit_mode=credit, lookahead_window=5, q_blend=0.0, task=task, random_state=seed,
        )
        sel.fit(X, y, track_features=tru)
        rows = []
        for h in sel.feedback_history_:
            rows.append(
                {
                    "dataset": ds_lbl,
                    "credit_mode": credit,
                    "seed": seed,
                    "episode": h["episode"],
                    "true_pos_rate": h["true_pos_rate"],
                    "mean_true_theta": h["mean_true_theta"],
                }
            )
        return rows

    diag_tasks = [
        (ds_lbl, gkind, n, p, task, credit, 2024 + i)
        for ds_lbl, gkind, n, p, task in diag_cfgs
        for credit in ("counterfactual", "td_error")
        for i in range(20)
    ]
    nested_diag = Parallel(n_jobs=n_jobs)(delayed(_one_diag)(*t) for t in diag_tasks)
    df_diag = pd.DataFrame([r for sub in nested_diag for r in sub])
    df_diag.to_csv(RESULTS_DIR / "td_collapse_diag.csv", index=False)

    # Generate 2-panel diagnostic vector PDF
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), dpi=300)
    for ax, (ds_lbl, _, _, _, _) in zip(axes, diag_cfgs):
        sub = df_diag[df_diag["dataset"] == ds_lbl]
        for credit, lbl, col, ls in [
            ("counterfactual", "CATS (Counterfactual LOO)", "#D62728", "-"),
            ("td_error", "Legacy TD-Error Sign (W=5)", "#1F77B4", "--"),
        ]:
            cs = sub[sub["credit_mode"] == credit]
            grp = cs.groupby("episode")["true_pos_rate"]
            eps = grp.mean().index.values
            mu = grp.mean().values
            se = grp.std(ddof=1).values / np.sqrt(grp.count().values)
            # 5-episode rolling smooth for readability (keeping raw values archived in CSV)
            mu_s = pd.Series(mu).rolling(5, min_periods=1, center=True).mean().values
            se_s = pd.Series(se).rolling(5, min_periods=1, center=True).mean().values
            ax.plot(eps, mu_s, color=col, linestyle=ls, linewidth=2.0, label=lbl)
            ax.fill_between(eps, np.clip(mu_s - 1.96 * se_s, 0, 1), np.clip(mu_s + 1.96 * se_s, 0, 1), color=col, alpha=0.16)
        ax.axhline(0.5, color="#444444", linestyle=":", linewidth=1.1, label="Neutral threshold (0.5)")
        ax.set_title(ds_lbl, fontsize=10.2, fontweight="bold")
        ax.set_xlabel("Episode ($k$)", fontsize=9.5)
        ax.set_ylabel("True-Feature Positive Feedback Rate", fontsize=9.2)
        ax.set_ylim(0.25, 1.03)
        ax.set_xlim(1, 150)
        ax.grid(True, linestyle="--", alpha=0.32)
        ax.legend(
            loc="lower right",
            fontsize=6.7,
            frameon=True,
            framealpha=0.92,
            borderpad=0.3,
            labelspacing=0.25,
            handlelength=1.8,
            handletextpad=0.5,
        )
    fig.tight_layout()
    out_pdf = FIGS_DIR / "td_collapse_diag.pdf"
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved TD-collapse diagnostic figure to {out_pdf}", flush=True)


# ---------------------------------------------------------------------------
# 3. Utility & Budget Additions (Pure-XOR in A_util; FSTD-CV & FUSE-CV in A_budget; Q-ablation)
# ---------------------------------------------------------------------------

def run_ablations_add(n_jobs: int = 8) -> None:
    print("\n[Part 3a] Refreshing A_util (including Pure-XOR D6 to demonstrate interaction layer)...", flush=True)
    cfgs_u = [
        ("Friedman D3 (200, 500)", generate_friedman_d3, 200, 500, "regression",
         [("Hierarchical EBIC", "hierarchical_ebic"), ("Poly2 EBIC", "poly2_ebic"), ("Linear EBIC", "linear_ebic"), ("Legacy Linear CV", "linear_cv")], 15),
        ("Liang D1 (500, 100)", generate_liang_d1, 500, 100, "regression",
         [("Hierarchical EBIC", "hierarchical_ebic"), ("Poly2 EBIC", "poly2_ebic"), ("Linear EBIC", "linear_ebic"), ("Legacy Linear CV", "linear_cv")], 15),
        ("Pure-XOR D6 (400, 50)", generate_pure_xor_d6, 400, 50, "regression",
         [("Hierarchical EBIC", "hierarchical_ebic"), ("Poly2 EBIC", "poly2_ebic"), ("Linear EBIC", "linear_ebic"), ("Legacy Linear CV", "linear_cv")], 20),
        ("Multiclass D2 (300, 400)", generate_multiclass_d2, 300, 400, "classification",
         [("Hierarchical EBIC", "hierarchical_ebic"), ("Linear EBIC", "linear_ebic"), ("Legacy L1-Logistic CV", "logistic_l1")], 5),
    ]
    u_recs = []
    for ds_name, gen, n, p, task, variants, R in cfgs_u:
        print(f"  Utility ablation: {ds_name}", flush=True)
        for v_name, umode in variants:
            for i in range(R):
                seed = 2024 + i
                X, y, tru = gen(n, p, seed)
                r = CATSSelector(n_features=p, task=task, utility_mode=umode, q_blend=0.0, random_state=seed).fit_predict(X, y)
                ev = evaluate_selected_set(r["selected_features"], tru, p)
                u_recs.append(
                    {
                        "dataset": ds_name, "variant": v_name, "seed": seed,
                        "Precision": ev["Precision"], "Recall": ev["Recall"], "F1": ev["F1"],
                        "Hamming": ev["Hamming"], "UniqueEvals": r["n_unique_evals"], "Time": r["time"],
                    }
                )
            sub = pd.DataFrame([x for x in u_recs if x["dataset"] == ds_name and x["variant"] == v_name])
            print(f"    {v_name:24s}: F1={sub['F1'].mean():.4f}+-{sub['F1'].std():.4f}, HD={sub['Hamming'].mean():.2f}, t={sub['Time'].mean():.2f}s", flush=True)
    df_u = pd.DataFrame(u_recs)
    df_u.to_csv(RESULTS_DIR / "ablation_util_raw.csv", index=False)
    summarize_df(df_u, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "UniqueEvals", "Time"]).to_csv(
        RESULTS_DIR / "ablation_util_summary.csv", index=False
    )

    print(f"\n[Part 3b] Expanding A_budget with original CV-reward FSTD-CV and FUSE-CV (n_jobs={n_jobs})...", flush=True)
    cfgs_b = [
        ("Liang D1 (200, 500)", "D1", 200, 500, "regression", "linear_cv", 20),
        ("Redundant-Friedman (300, 200)", "D5", 300, 200, "regression", "linear_cv", 20),
        ("Multiclass D2 (300, 400)", "D2", 300, 400, "classification", "logistic_l1", 10),
    ]
    gen_map = {"D1": generate_liang_d1, "D2": generate_multiclass_d2, "D5": generate_redundant_friedman_d5}

    def _one_b(ds_name, gkind, n, p, task, cv_mode, seed):
        X, y, tru = gen_map[gkind](n, p, seed)
        out = []
        for m_name, fn in [
            ("CATS (K=300)", lambda: CATSSelector(n_features=p, n_episodes=300, task=task, q_blend=0.0, random_state=seed).fit_predict(X, y)),
            ("FSTD-H (K=300)", lambda: run_fstd_fixed(X, y, task=task, n_episodes=300, utility_mode="hierarchical_ebic", seed=seed)),
            ("FSTD-CV (K=300)", lambda: run_fstd_fixed(X, y, task=task, n_episodes=300, utility_mode=cv_mode, seed=seed)),
            ("FUSE-H (K=300)", lambda: run_fuse(X, y, task=task, n_iterations=300, utility_mode="hierarchical_ebic", seed=seed)),
            ("FUSE-CV (K=300)", lambda: run_fuse(X, y, task=task, n_iterations=300, utility_mode=cv_mode, seed=seed)),
            ("FUSE-H (K=2500, budget-matched)", lambda: run_fuse(X, y, task=task, n_iterations=2500, utility_mode="hierarchical_ebic", seed=seed)),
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

    nested_b = Parallel(n_jobs=n_jobs)(
        delayed(_one_b)(ds_name, gkind, n, p, task, cv_mode, 2024 + i)
        for ds_name, gkind, n, p, task, cv_mode, R in cfgs_b
        for i in range(R)
    )
    df_b = pd.DataFrame([r for sub in nested_b for r in sub])
    df_b.to_csv(RESULTS_DIR / "ablation_budget_raw.csv", index=False)
    summ_b = summarize_df(df_b, ["dataset", "method"], ["Precision", "Recall", "F1", "Hamming", "UniqueEvals", "Time"])
    summ_b.to_csv(RESULTS_DIR / "ablation_budget_summary.csv", index=False)
    print(summ_b[["dataset", "method", "F1_mean", "Hamming_mean", "UniqueEvals_mean", "Time_mean"]].to_string(index=False), flush=True)


# ---------------------------------------------------------------------------
# 4. Upgraded Repeated Outer CV Real-Data Evaluation (Tie-Free CATS + 2 Downstream Models)
# ---------------------------------------------------------------------------

def _rank_with_tiebreak(scores: np.ndarray, rng: np.random.RandomState) -> tuple[list[int], int]:
    sc = np.asarray(scores, dtype=float)
    p = len(sc)
    tie_noise = rng.permutation(p)
    order = sorted(range(p), key=lambda i: (-sc[i], tie_noise[i]))
    top30 = sc[order[: min(30, p)]]
    n_tied = int(sum(np.sum(np.isclose(sc, val, atol=1e-12, rtol=0.0)) > 1 for val in top30))
    return order, n_tied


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


def _mean_pairwise_max_corr(X: np.ndarray, sets_list: list[list[int]]) -> float:
    """Measure cross-fold collinear subspace similarity: average max |corr| between sets."""
    Xs = StandardScaler().fit_transform(X)
    Cmat = np.abs(np.corrcoef(Xs, rowvar=False))
    Cmat = np.nan_to_num(Cmat, nan=0.0)
    vals = []
    n = len(sets_list)
    for i in range(n):
        si = sets_list[i]
        for j in range(i + 1, n):
            sj = sets_list[j]
            if not si or not sj:
                vals.append(0.0)
                continue
            sub = Cmat[np.ix_(si, sj)]
            sim = 0.5 * (float(sub.max(axis=1).mean()) + float(sub.max(axis=0).mean()))
            vals.append(sim)
    return float(np.mean(vals)) if vals else 0.0


def run_real_repeated(n_jobs: int = 8) -> None:
    print(f"\n[Part 4] Upgraded Repeated Outer 5-Fold CV Real-Data Evaluation (Tie-Free CATS + 2 Downstream Models, n_jobs={n_jobs})...", flush=True)
    # 3 repeats x 5 folds = 15 folds on LSVT/PAH/Tecator; 1 repeat x 5 folds on Madelon (n=2600 is large & low-variance)
    datasets = [
        ("Madelon", load_madelon(), "classification", 1, "Madelon.pdf", "Out-of-Sample Accuracy (SVM-RBF)"),
        ("LSVT Voice", load_lsvt_voice(), "classification", 3, "LSVT.pdf", "Out-of-Sample Accuracy (SVM-RBF)"),
        ("PAH", load_pah(), "regression", 3, "PAH.pdf", "Out-of-Sample $R^2$ (SVR-RBF)"),
        ("Tecator", load_tecator(), "regression", 3, "Tecator.pdf", "Out-of-Sample $R^2$ (SVR-RBF)"),
    ]
    max_k = 30
    all_curve_rows = []
    all_best_rows = []
    all_summary_rows = []
    all_fold_rows = []

    def _fit_eval(Xtr_s, ytr_s, Xte_s, yte_s, task: str, model_kind: str) -> float:
        if Xtr_s.shape[1] == 0:
            if task == "classification":
                vals, cnts = np.unique(ytr_s, return_counts=True)
                maj = vals[int(np.argmax(cnts))]
                return float(np.mean(yte_s == maj))
            return 0.0
        if task == "classification":
            if model_kind == "rbf":
                clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
            else:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            clf.fit(Xtr_s, ytr_s)
            return float(accuracy_score(yte_s, clf.predict(Xte_s)))
        else:
            if model_kind == "rbf":
                reg = TransformedTargetRegressor(
                    regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, gamma="scale")),
                    transformer=StandardScaler(),
                )
            else:
                reg = TransformedTargetRegressor(
                    regressor=make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 15))),
                    transformer=StandardScaler(),
                )
            reg.fit(Xtr_s, ytr_s)
            return float(r2_score(yte_s, reg.predict(Xte_s)))

    def _one_fold(ds_name, X, y, tr, te, task, k_grid, methods, rep_idx, fold_idx):
        seed = 42 + rep_idx * 100 + fold_idx * 10
        rng_tie = np.random.RandomState(seed + 777)
        X_tr, y_tr = X[tr], y[tr]
        X_te, y_te = X[te], y[te]
        p = X_tr.shape[1]
        n_ep = 200 if ds_name == "Madelon" else 300

        base_rbf = _fit_eval(X_tr, y_tr, X_te, y_te, task, "rbf")
        base_lin = _fit_eval(X_tr, y_tr, X_te, y_te, task, "linear")

        inner_splitter = (
            StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
            if task == "classification"
            else KFold(n_splits=3, shuffle=True, random_state=seed)
        )
        inner_splits = list(inner_splitter.split(X_tr, y_tr))

        rankings: dict[str, list[int]] = {}
        selected_sets: dict[str, list[int]] = {}
        n_tied_top30: dict[str, int] = {}

        # CATS (q_blend=0.0, tie-free conditional marginal utility full ranking)
        sel_c = CATSSelector(n_features=p, n_episodes=n_ep, task=task, q_blend=0.0, random_state=seed)
        res_c = sel_c.fit_predict(X_tr, y_tr)
        rk_c, margins_c = sel_c.get_full_ranking()
        rankings["CATS"] = rk_c
        selected_sets["CATS"] = list(res_c["selected_features"])
        # Check exact composite-key ties in top 30 (theta, net, cond_margin)
        comp_keys = [
            (round(float(sel_c.theta_[i]), 12), round(float(sel_c.alpha_[i] - sel_c.beta_[i]), 12), round(float(margins_c[i]), 12))
            for i in range(p)
        ]
        n_tied_top30["CATS"] = int(sum(comp_keys.count(comp_keys[idx]) > 1 for idx in rk_c[: min(30, p)]))

        res_fstd = run_fstd_fixed(X_tr, y_tr, task=task, n_episodes=n_ep, seed=seed)
        rankings["FSTD-H"], n_tied_top30["FSTD-H"] = _rank_with_tiebreak(res_fstd["scores"], rng_tie)
        selected_sets["FSTD-H"] = list(res_fstd["selected_features"])

        res_fuse = run_fuse(X_tr, y_tr, task=task, n_iterations=n_ep, seed=seed)
        rankings["FUSE-H"], n_tied_top30["FUSE-H"] = _rank_with_tiebreak(res_fuse["scores"], rng_tie)
        selected_sets["FUSE-H"] = list(res_fuse["selected_features"])

        if task == "classification":
            res_tvs = run_tvs_rf(X_tr, y_tr, task=task, n_iter=n_ep, seed=seed)
            rankings["TVS-RF"], n_tied_top30["TVS-RF"] = _rank_with_tiebreak(res_tvs["scores"], rng_tie)
            selected_sets["TVS-RF"] = list(res_tvs["selected_features"])

        l1_name = "LASSO" if task == "regression" else "L1-Logistic"
        res_l1 = run_lasso_or_l1_logistic(X_tr, y_tr, task=task, seed=seed)
        rankings[l1_name], n_tied_top30[l1_name] = _rank_with_tiebreak(res_l1["scores"], rng_tie)
        selected_sets[l1_name] = list(res_l1["selected_features"])

        res_rf = run_random_forest(X_tr, y_tr, task=task, seed=seed)
        rankings["RF"], n_tied_top30["RF"] = _rank_with_tiebreak(res_rf["scores"], rng_tie)
        selected_sets["RF"] = list(res_rf["selected_features"])

        if task == "regression":
            rr = run_r_bart_sslasso(X_tr, y_tr, methods=("DART", "SSLASSO", "TVS_BART"), seed=seed)
            for mk, ml in [("DART", "DART"), ("SSLASSO", "SSLASSO"), ("TVS_BART", "TVS-BART")]:
                rankings[ml], n_tied_top30[ml] = _rank_with_tiebreak(rr[mk]["scores"], rng_tie)
                selected_sets[ml] = list(rr[mk]["selected_features"])

        fold_curves_rbf: dict[str, np.ndarray] = {}
        auto_rbf: dict[str, float] = {}
        auto_lin: dict[str, float] = {}
        inner_rbf: dict[str, float] = {}
        inner_lin: dict[str, float] = {}
        inner_k: dict[str, int] = {}

        for m in methods:
            rk = rankings[m]
            arr_rbf = np.array([_fit_eval(X_tr[:, rk[:k]], y_tr, X_te[:, rk[:k]], y_te, task, "rbf") for k in k_grid])
            fold_curves_rbf[m] = arr_rbf

            sel_idx = selected_sets[m]
            auto_rbf[m] = _fit_eval(X_tr[:, sel_idx], y_tr, X_te[:, sel_idx], y_te, task, "rbf")
            auto_lin[m] = _fit_eval(X_tr[:, sel_idx], y_tr, X_te[:, sel_idx], y_te, task, "linear")

            # Inner 3-fold CV k selection (RBF)
            best_sc, best_k = -1e18, k_grid[0]
            for k in k_grid:
                idx = rk[:k]
                sc_in = float(np.mean([_fit_eval(X_tr[itr][:, idx], y_tr[itr], X_tr[iva][:, idx], y_tr[iva], task, "rbf") for itr, iva in inner_splits]))
                if sc_in > best_sc:
                    best_sc, best_k = sc_in, k
            inner_k[m] = int(best_k)
            inner_rbf[m] = float(arr_rbf[k_grid.index(best_k)])

            # Inner 3-fold CV k selection (Linear/Ridge)
            best_sc_l, best_k_l = -1e18, k_grid[0]
            for k in k_grid:
                idx = rk[:k]
                sc_in = float(np.mean([_fit_eval(X_tr[itr][:, idx], y_tr[itr], X_tr[iva][:, idx], y_tr[iva], task, "linear") for itr, iva in inner_splits]))
                if sc_in > best_sc_l:
                    best_sc_l, best_k_l = sc_in, k
            inner_lin[m] = _fit_eval(X_tr[:, rk[:best_k_l]], y_tr, X_te[:, rk[:best_k_l]], y_te, task, "linear")

        return {
            "rep": rep_idx, "fold": fold_idx,
            "base_rbf": base_rbf, "base_lin": base_lin,
            "curves_rbf": fold_curves_rbf,
            "auto_rbf": auto_rbf, "auto_lin": auto_lin,
            "inner_rbf": inner_rbf, "inner_lin": inner_lin,
            "inner_k": inner_k,
            "selected_sets": selected_sets,
            "n_tied_top30": n_tied_top30,
            "rankings_top30": {m: rankings[m][:30] for m in methods},
        }

    for ds_name, (X, y), task, n_repeats, fig_name, ylabel in datasets:
        p = X.shape[1]
        k_grid = list(range(1, min(max_k, p) + 1))
        methods = (
            ["CATS", "FSTD-H", "FUSE-H", "TVS-BART", "LASSO", "RF", "DART", "SSLASSO"]
            if task == "regression"
            else ["CATS", "FSTD-H", "FUSE-H", "TVS-RF", "L1-Logistic", "RF"]
        )
        fold_specs = []
        for rep in range(n_repeats):
            splitter = (
                StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + rep * 17)
                if task == "classification"
                else KFold(n_splits=5, shuffle=True, random_state=42 + rep * 17)
            )
            for fi, (tr, te) in enumerate(splitter.split(X, y)):
                fold_specs.append((rep, fi, tr, te))

        print(f"\n  Real Dataset: {ds_name} (n={X.shape[0]}, p={p}, {n_repeats}x5={len(fold_specs)} outer folds)", flush=True)
        fold_outputs = Parallel(n_jobs=min(n_jobs, len(fold_specs)))(
            delayed(_one_fold)(ds_name, X, y, tr, te, task, k_grid, methods, rep, fi)
            for rep, fi, tr, te in fold_specs
        )

        base_rbf_arr = np.array([fo["base_rbf"] for fo in fold_outputs])
        base_lin_arr = np.array([fo["base_lin"] for fo in fold_outputs])
        print(
            f"    All-features ({p}): RBF={base_rbf_arr.mean():.4f}+-{base_rbf_arr.std(ddof=1):.4f} | "
            f"Linear={base_lin_arr.mean():.4f}+-{base_lin_arr.std(ddof=1):.4f}",
            flush=True,
        )

        for m in methods:
            curves_m = np.vstack([fo["curves_rbf"][m] for fo in fold_outputs])
            means = curves_m.mean(axis=0)
            stds = curves_m.std(axis=0, ddof=1)
            for ki, k in enumerate(k_grid):
                all_curve_rows.append(
                    {
                        "dataset": ds_name, "method": m, "k": k,
                        "mean": float(means[ki]), "std": float(stds[ki]),
                        "baseline": float(base_rbf_arr.mean()), "baseline_std": float(base_rbf_arr.std(ddof=1)),
                    }
                )
            best_i = int(np.argmax(means))
            all_best_rows.append(
                {
                    "dataset": ds_name, "method": m,
                    "mean_k15": float(means[: min(15, len(means))].mean()),
                    "mean_k30": float(means.mean()),
                    "curve_peak_mean": float(means[best_i]),
                    "curve_peak_std": float(stds[best_i]),
                    "curve_peak_k": int(k_grid[best_i]),
                    "baseline": float(base_rbf_arr.mean()),
                    "baseline_std": float(base_rbf_arr.std(ddof=1)),
                }
            )

            auto_r = np.array([fo["auto_rbf"][m] for fo in fold_outputs])
            auto_l = np.array([fo["auto_lin"][m] for fo in fold_outputs])
            in_r = np.array([fo["inner_rbf"][m] for fo in fold_outputs])
            in_l = np.array([fo["inner_lin"][m] for fo in fold_outputs])
            in_k = np.array([fo["inner_k"][m] for fo in fold_outputs], dtype=float)
            sel_lists = [fo["selected_sets"][m] for fo in fold_outputs]
            sel_k = np.array([len(s) for s in sel_lists], dtype=float)
            ties30 = np.array([fo["n_tied_top30"][m] for fo in fold_outputs], dtype=float)
            jacc = _mean_pairwise_jaccard(sel_lists)
            subcorr = _mean_pairwise_max_corr(X, sel_lists)

            all_summary_rows.append(
                {
                    "dataset": ds_name, "method": m, "n_folds_total": len(fold_outputs),
                    "auto_rbf_mean": float(auto_r.mean()), "auto_rbf_std": float(auto_r.std(ddof=1)),
                    "auto_lin_mean": float(auto_l.mean()), "auto_lin_std": float(auto_l.std(ddof=1)),
                    "auto_k_mean": float(sel_k.mean()), "auto_k_std": float(sel_k.std(ddof=1)),
                    "jaccard_stability": jacc, "subspace_corr": subcorr,
                    "inner_rbf_mean": float(in_r.mean()), "inner_rbf_std": float(in_r.std(ddof=1)),
                    "inner_lin_mean": float(in_l.mean()), "inner_lin_std": float(in_l.std(ddof=1)),
                    "inner_k_mean": float(in_k.mean()), "inner_k_std": float(in_k.std(ddof=1)),
                    "n_tied_top30_mean": float(ties30.mean()),
                    "baseline_rbf": float(base_rbf_arr.mean()), "baseline_rbf_std": float(base_rbf_arr.std(ddof=1)),
                    "baseline_lin": float(base_lin_arr.mean()), "baseline_lin_std": float(base_lin_arr.std(ddof=1)),
                }
            )
            for fo in fold_outputs:
                all_fold_rows.append(
                    {
                        "dataset": ds_name, "method": m, "rep": fo["rep"], "fold": fo["fold"],
                        "base_rbf": fo["base_rbf"], "base_lin": fo["base_lin"],
                        "auto_rbf": fo["auto_rbf"][m], "auto_lin": fo["auto_lin"][m],
                        "auto_k": len(fo["selected_sets"][m]),
                        "auto_selected": ",".join(map(str, fo["selected_sets"][m])),
                        "inner_rbf": fo["inner_rbf"][m], "inner_lin": fo["inner_lin"][m],
                        "inner_k": fo["inner_k"][m],
                        "n_tied_top30": fo["n_tied_top30"][m],
                        "ranking_top30": ",".join(map(str, fo["rankings_top30"][m])),
                    }
                )
            print(
                f"    {m:12s}: AutoRBF={auto_r.mean():.4f} (|S|={sel_k.mean():.1f}, J={jacc:.2f}, Corr={subcorr:.2f}) | "
                f"InRBF={in_r.mean():.4f} (k={in_k.mean():.1f}) | AutoLin={auto_l.mean():.4f} | InLin={in_l.mean():.4f} | Ties30={ties30.mean():.1f}",
                flush=True,
            )

    pd.DataFrame(all_curve_rows).to_csv(RESULTS_DIR / "real_curves.csv", index=False)
    pd.DataFrame(all_best_rows).to_csv(RESULTS_DIR / "real_best_summary.csv", index=False)
    pd.DataFrame(all_summary_rows).to_csv(RESULTS_DIR / "real_auto_inner_summary.csv", index=False)
    pd.DataFrame(all_fold_rows).to_csv(RESULTS_DIR / "real_fold_details.csv", index=False)

    # Replot vector figures from updated real_curves.csv
    from plot_real_figures import plot_all
    plot_all(RESULTS_DIR / "real_curves.csv", FIGS_DIR)


# ---------------------------------------------------------------------------
# 5. Strictly Single-Threaded Surgical Runtime Refresh (CATS q=0 & SSLASSO unk) + Speedup CIs
# ---------------------------------------------------------------------------

def run_runtime_refresh() -> None:
    print("\n[Part 5a] Strictly single-threaded refresh of CATS (q=0) & SSLASSO (variance='unknown') runtimes...", flush=True)
    synth_cfgs = [
        ("D1 (n=500, p=100, Reg.)", lambda s: generate_liang_d1(500, 100, s)[:2], "regression", 10, 300),
        ("D1 (n=200, p=500, Reg.)", lambda s: generate_liang_d1(200, 500, s)[:2], "regression", 10, 300),
        ("D2 (n=400, p=100, Cls.)", lambda s: generate_multiclass_d2(400, 100, s)[:2], "classification", 10, 300),
        ("D2 (n=300, p=400, Cls.)", lambda s: generate_multiclass_d2(300, 400, s)[:2], "classification", 10, 300),
        ("D3 (n=200, p=500, Reg.)", lambda s: generate_friedman_d3(200, 500, s)[:2], "regression", 10, 300),
    ]
    real_cfgs = [
        ("Madelon (n=2600, p=500, Cls.)", lambda s, _d=load_madelon(): _d, "classification", 5, 200),
        ("LSVT Voice (n=126, p=307, Cls.)", lambda s, _d=load_lsvt_voice(): _d, "classification", 10, 300),
        ("PAH (n=80, p=112, Reg.)", lambda s, _d=load_pah(): _d, "regression", 8, 300),
        ("Tecator (n=240, p=100, Reg.)", lambda s, _d=load_tecator(): _d, "regression", 8, 300),
    ]

    for fname_raw, fname_sum, cfgs in [
        ("runtime_raw.csv", "runtime_summary.csv", synth_cfgs),
        ("runtime_real_raw.csv", "runtime_real_summary.csv", real_cfgs),
    ]:
        df_old = pd.read_csv(RESULTS_DIR / fname_raw)
        ds_order = df_old["dataset"].drop_duplicates().tolist()
        m_order = df_old["method"].drop_duplicates().tolist()
        new_recs = []
        for ds_name, get_xy, task, R, n_ep in cfgs:
            for i in range(R):
                seed = 2024 + i
                X, y = get_xy(seed)
                p = X.shape[1]
                r_c = CATSSelector(n_features=p, n_episodes=n_ep, task=task, q_blend=0.0, random_state=seed).fit_predict(X, y)
                new_recs.append({"dataset": ds_name, "method": "CATS", "run": i, "Time": r_c["time"], "UniqueEvals": r_c["n_unique_evals"]})
                if task == "regression":
                    rr = run_r_bart_sslasso(X, y, methods=("SSLASSO",), seed=seed)
                    new_recs.append({"dataset": ds_name, "method": "SSLASSO", "run": i, "Time": rr["SSLASSO"]["time"], "UniqueEvals": np.nan})
            sub_c = [r["Time"] for r in new_recs if r["dataset"] == ds_name and r["method"] == "CATS"]
            sub_e = [r["UniqueEvals"] for r in new_recs if r["dataset"] == ds_name and r["method"] == "CATS"]
            msg = f"  {ds_name:34s}: CATS(q=0)={np.mean(sub_c):.2f}+-{np.std(sub_c, ddof=1):.2f}s (Evals={np.mean(sub_e):.0f})"
            if task == "regression":
                sub_s = [r["Time"] for r in new_recs if r["dataset"] == ds_name and r["method"] == "SSLASSO"]
                msg += f" | SSLASSO(unk)={np.mean(sub_s):.2f}+-{np.std(sub_s, ddof=1):.2f}s"
            print(msg, flush=True)

        df_kept = df_old[~df_old["method"].isin(["CATS", "SSLASSO"])].copy()
        df_merged = pd.concat([df_kept, pd.DataFrame(new_recs)], ignore_index=True)
        d_map = {d: i for i, d in enumerate(ds_order)}
        m_map = {m: i for i, m in enumerate(m_order)}
        df_merged["_do"] = df_merged["dataset"].map(lambda x: d_map.get(x, 999))
        df_merged["_mo"] = df_merged["method"].map(lambda x: m_map.get(x, 999))
        df_merged = df_merged.sort_values(["_do", "run", "_mo"]).drop(columns=["_do", "_mo"]).reset_index(drop=True)
        df_merged.to_csv(RESULTS_DIR / fname_raw, index=False)

        summ = summarize_df(df_merged, ["dataset", "method"], ["Time", "UniqueEvals"])
        summ["_do"] = summ["dataset"].map(lambda x: d_map.get(x, 999))
        summ["_mo"] = summ["method"].map(lambda x: m_map.get(x, 999))
        summ = summ.sort_values(["_do", "_mo"]).drop(columns=["_do", "_mo"]).reset_index(drop=True)
        summ.to_csv(RESULTS_DIR / fname_sum, index=False)

    run_speedup_ci()


def run_es_mech_refresh() -> None:
    print("\n[Part 5b] Strictly single-threaded refresh of A_es & A_mech with default q_blend=0.0...", flush=True)
    variants_es = [
        ("Full CATS", dict(within_episode_patience=None, early_stopping_patience=30, min_coverage_pulls=2, q_blend=0.0)),
        ("No Coverage Gate (m_min=0)", dict(within_episode_patience=None, early_stopping_patience=30, min_coverage_pulls=0, q_blend=0.0)),
        ("Within-Only (P=None)", dict(within_episode_patience=None, early_stopping_patience=None, min_coverage_pulls=2, q_blend=0.0)),
        ("Across-Only (Fixed T_probe=25)", dict(within_episode_patience=-1, max_probes_per_episode=25, early_stopping_patience=30, min_coverage_pulls=2, q_blend=0.0)),
        ("No ES (Fixed T_probe=25, P=None)", dict(within_episode_patience=-1, max_probes_per_episode=25, early_stopping_patience=None, min_coverage_pulls=0, q_blend=0.0)),
    ]
    cfgs_es = [
        ("Liang D1 (500, 100)", lambda s: generate_liang_d1(500, 100, s), 100, "regression", 150, 15),
        ("Friedman D3 (200, 500)", lambda s: generate_friedman_d3(200, 500, s), 500, "regression", 200, 10),
        ("Multiclass D2 (300, 400)", lambda s: generate_multiclass_d2(300, 400, s), 400, "classification", 200, 10),
    ]
    es_recs = []
    for ds_name, gen, p, task, K, R in cfgs_es:
        print(f"  A_es: {ds_name}", flush=True)
        for v_name, kw in variants_es:
            for i in range(R):
                seed = 2024 + i
                X, y, tru = gen(seed)
                r = CATSSelector(n_features=p, n_episodes=K, task=task, random_state=seed, **kw).fit_predict(X, y)
                ev = evaluate_selected_set(r["selected_features"], tru, p)
                es_recs.append(
                    {
                        "dataset": ds_name, "variant": v_name, "seed": seed,
                        "Precision": ev["Precision"], "Recall": ev["Recall"], "F1": ev["F1"],
                        "Hamming": ev["Hamming"], "Episodes": r["episodes_run"],
                        "UniqueEvals": r["n_unique_evals"], "Time": r["time"],
                        "StopReason": r["stop_reason"],
                    }
                )
            sub = pd.DataFrame([x for x in es_recs if x["dataset"] == ds_name and x["variant"] == v_name])
            print(f"    {v_name:34s}: F1={sub['F1'].mean():.4f}, HD={sub['Hamming'].mean():.2f}, Ep={sub['Episodes'].mean():.1f}, Evals={sub['UniqueEvals'].mean():.0f}, t={sub['Time'].mean():.2f}s", flush=True)
    df_es = pd.DataFrame(es_recs)
    df_es.to_csv(RESULTS_DIR / "ablation_es_raw.csv", index=False)
    summarize_df(df_es, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "Episodes", "UniqueEvals", "Time"]).to_csv(
        RESULTS_DIR / "ablation_es_summary.csv", index=False
    )

    variants_m = [
        ("Full CATS (CF, W=5)", dict(credit_mode="counterfactual", lookahead_window=5, q_blend=0.0)),
        ("With Q-Guidance (CF, W=5, q=0.25)", dict(credit_mode="counterfactual", lookahead_window=5, q_blend=0.25)),
        ("Counterfactual (W=1)", dict(credit_mode="counterfactual", lookahead_window=1, q_blend=0.0)),
        ("Immediate (W=5)", dict(credit_mode="immediate", lookahead_window=5, q_blend=0.0)),
        ("Immediate (W=1)", dict(credit_mode="immediate", lookahead_window=1, q_blend=0.0)),
        ("TD-Error (W=5)", dict(credit_mode="td_error", lookahead_window=5, q_blend=0.0)),
        ("TD-Error (W=1)", dict(credit_mode="td_error", lookahead_window=1, q_blend=0.0)),
    ]
    cfgs_m = [
        ("Liang D1 (200, 500)", lambda s: generate_liang_d1(200, 500, s), 500, "regression", 20),
        ("Redundant-Friedman (300, 200)", lambda s: generate_redundant_friedman_d5(300, 200, s), 200, "regression", 20),
        ("Pure-XOR (400, 50)", lambda s: generate_pure_xor_d6(400, 50, s), 50, "regression", 20),
        ("Multiclass D2 (300, 400)", lambda s: generate_multiclass_d2(300, 400, s), 400, "classification", 20),
    ]
    m_recs = []
    for ds_name, gen, p, task, R in cfgs_m:
        print(f"  A_mech: {ds_name}", flush=True)
        for v_name, kw in variants_m:
            for i in range(R):
                seed = 2024 + i
                X, y, tru = gen(seed)
                r = CATSSelector(n_features=p, task=task, random_state=seed, **kw).fit_predict(X, y)
                ev = evaluate_selected_set(r["selected_features"], tru, p)
                m_recs.append(
                    {
                        "dataset": ds_name, "variant": v_name, "seed": seed,
                        "Precision": ev["Precision"], "Recall": ev["Recall"], "F1": ev["F1"],
                        "Hamming": ev["Hamming"], "Episodes": r["episodes_run"],
                        "UniqueEvals": r["n_unique_evals"], "Time": r["time"],
                        "StopReason": r["stop_reason"],
                    }
                )
            sub = pd.DataFrame([x for x in m_recs if x["dataset"] == ds_name and x["variant"] == v_name])
            print(f"    {v_name:34s}: F1={sub['F1'].mean():.4f}, HD={sub['Hamming'].mean():.2f}, Evals={sub['UniqueEvals'].mean():.0f}, t={sub['Time'].mean():.2f}s", flush=True)
    df_m = pd.DataFrame(m_recs)
    df_m.to_csv(RESULTS_DIR / "ablation_mech_raw.csv", index=False)
    summarize_df(df_m, ["dataset", "variant"], ["Precision", "Recall", "F1", "Hamming", "Episodes", "UniqueEvals", "Time"]).to_csv(
        RESULTS_DIR / "ablation_mech_summary.csv", index=False
    )


def run_speedup_ci(seed: int = 42, n_boot: int = 10000) -> None:
    print(f"\n[Part 5] Computing reproducible paired TVS/CATS speedup ratios & 95% bootstrap CIs (seed={seed}, B={n_boot})...", flush=True)
    rng = np.random.RandomState(seed)
    rows = []
    for fn in ["runtime_raw.csv", "runtime_real_raw.csv"]:
        df = pd.read_csv(RESULTS_DIR / fn)
        for ds, grp in df.groupby("dataset", sort=False):
            tc = grp[grp["method"] == "CATS"].sort_values("run")["Time"].values
            tvs_m = "TVS-BART" if "TVS-BART" in grp["method"].values else "TVS-RF"
            tt = grp[grp["method"] == tvs_m].sort_values("run")["Time"].values
            n = len(tc)
            ratio_mean = float(tt.mean() / tc.mean())
            med_pair = float(np.median(tt / tc))
            boots = [float(tt[idx].mean() / tc[idx].mean()) for idx in rng.randint(0, n, size=(n_boot, n))]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(
                {
                    "dataset": ds,
                    "tvs_method": tvs_m,
                    "n_runs": n,
                    "CATS_mean_s": float(tc.mean()),
                    "TVS_mean_s": float(tt.mean()),
                    "speedup_ratio_of_means": ratio_mean,
                    "ci95_low": float(lo),
                    "ci95_high": float(hi),
                    "median_paired_speedup": med_pair,
                }
            )
            print(f"  {ds:34s} ({tvs_m:8s}): {ratio_mean:.2f}x [95% CI {lo:.2f}x, {hi:.2f}x], med={med_pair:.2f}x", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "runtime_speedup_ci.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        choices=["synth_refresh", "composite_td", "ablations_add", "real_repeated", "runtime_refresh", "es_mech_refresh", "speedup_ci", "all"],
        required=True,
    )
    parser.add_argument("--n_jobs", type=int, default=8)
    parser.add_argument("--single_thread", action="store_true")
    args = parser.parse_args()

    if args.part in ("synth_refresh", "all"):
        run_synth_refresh(args.n_jobs)
    if args.part in ("composite_td", "all"):
        run_composite_and_td_diag(args.n_jobs)
    if args.part in ("ablations_add", "all"):
        run_ablations_add(args.n_jobs)
    if args.part in ("real_repeated", "all"):
        run_real_repeated(args.n_jobs)
    if args.part in ("runtime_refresh", "all"):
        run_runtime_refresh()
    if args.part in ("es_mech_refresh", "all"):
        run_es_mech_refresh()
    if args.part == "speedup_ci":
        run_speedup_ci()


if __name__ == "__main__":
    main()
