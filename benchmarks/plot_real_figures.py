"""Generate publication-grade vector PDFs (Figure 4.1) from saved real-data CV curves."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CURVES = REPO_ROOT / "results" / "real_curves.csv"
DEFAULT_OUT = REPO_ROOT / "results" / "figures"

PALETTE = {
    "CATS":        ("#D62728", "-",  "o", 2.4, 5.0, 10),
    "RS-Greedy-H": ("#000000", "--", "p", 1.7, 4.2, 9),
    "TVS-BART":    ("#17BECF", "-",  "D", 1.8, 4.0, 8),
    "TVS-SSL":     ("#BCBD22", ":",  "h", 1.6, 4.2, 5),
    "FSTD-H":      ("#1F77B4", "--", "s", 1.6, 3.8, 6),
    "FSTD":        ("#1F77B4", "--", "s", 1.6, 3.8, 6),
    "FUSE-H":      ("#9467BD", "-.", "^", 1.5, 4.0, 5),
    "FUSE":        ("#9467BD", "-.", "^", 1.5, 4.0, 5),
    "TVS-RF":      ("#2CA02C", ":",  "d", 1.7, 4.2, 7),
    "L1-Logistic": ("#FF7F0E", "--", "v", 1.5, 4.0, 4),
    "LASSO":       ("#FF7F0E", "--", "v", 1.5, 4.0, 4),
    "RF":          ("#8C564B", "-.", "P", 1.6, 4.2, 6),
    "DART":        ("#E377C2", ":",  "X", 1.6, 4.2, 4),
    "SSLASSO":     ("#7F7F7F", "--", "*", 1.5, 4.5, 4),
}

SPECS = [
    (
        "Madelon", "Madelon.pdf", "Madelon ($n=2600, p=500$, 5-Fold CV)",
        "Out-of-Sample Accuracy (SVM-RBF)", 500,
        ["CATS", "RS-Greedy-H", "FSTD-H", "FUSE-H", "TVS-RF", "L1-Logistic", "RF"],
        (0.575, 0.885), "outside_top",
    ),
    (
        "LSVT Voice", "LSVT.pdf", "LSVT Voice ($n=126, p=307$, 14-Subject LOSO)",
        "Out-of-Sample Accuracy (SVM-RBF)", 307,
        ["CATS", "RS-Greedy-H", "FSTD-H", "FUSE-H", "TVS-RF", "L1-Logistic", "RF"],
        (0.58, 0.90), "lower right",
    ),
    (
        "PAH", "PAH.pdf", "PAH ($n=80, p=112$, $3\\times 5$-Fold CV)",
        "Out-of-Sample $R^2$ (SVR-RBF)", 112,
        ["CATS", "RS-Greedy-H", "FSTD-H", "FUSE-H", "TVS-BART", "TVS-SSL", "LASSO", "RF", "DART", "SSLASSO"],
        (0.15, 0.68), "lower right",
    ),
    (
        "Tecator", "Tecator.pdf", "Tecator NIR ($n=240, p=100$, $3\\times 5$-Fold CV)",
        "Out-of-Sample $R^2$ (SVR-RBF)", 100,
        ["CATS", "RS-Greedy-H", "FSTD-H", "FUSE-H", "TVS-BART", "TVS-SSL", "LASSO", "RF", "DART", "SSLASSO"],
        (0.02, 0.84), "lower right",
    ),
]


def plot_all(curves_csv: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(curves_csv)

    for ds_name, fig_name, title, ylabel, p, methods, ylim, leg_mode in SPECS:
        sub = df[df["dataset"] == ds_name]
        base_mean = float(sub["baseline"].iloc[0])

        figsize = (5.0, 3.85) if leg_mode == "outside_top" else (5.0, 3.55)
        fig, ax = plt.subplots(figsize=figsize, dpi=300)

        ax.axhline(
            base_mean, color="#222222", linestyle=":", linewidth=1.4,
            label=f"All ($p={p}$)" if leg_mode != "outside_top" else f"All Features ($p={p}$)",
            zorder=2,
        )

        if ds_name == "Madelon":
            ax.axvline(5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.65, zorder=1)
            ax.text(
                5.4, 0.878, "Intrinsic dim ($k=5$)", fontsize=7.6,
                color="#333333", ha="left", va="top",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
            )

        for m_idx, m in enumerate(methods):
            ms = sub[sub["method"] == m].sort_values("k")
            col, ls, mk, lw, ms_sz, z = PALETTE[m]
            ax.plot(
                ms["k"].values, ms["mean"].values,
                color=col, linestyle=ls, marker=mk,
                markevery=(m_idx % 3, 3),
                markersize=ms_sz,
                linewidth=lw, alpha=0.95 if m == "CATS" else 0.88,
                label=m, zorder=z,
            )

        ax.set_xlim(0.5, 30.5)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Number of Selected Features ($k$)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.2)
        ax.grid(True, linestyle="--", alpha=0.32)

        if leg_mode == "outside_top":
            ax.legend(
                loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=3, fontsize=7.3, frameon=True, framealpha=0.95,
                columnspacing=0.9, handlelength=2.1, borderpad=0.35,
            )
            ax.set_title(title, fontsize=10.8, fontweight="bold", pad=52)
        else:
            ax.legend(
                loc=leg_mode, ncol=2 if len(methods) <= 6 else 3,
                fontsize=6.9, frameon=True, framealpha=0.92,
                columnspacing=0.75, handlelength=1.9, borderpad=0.35,
            )
            ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)

        fig.tight_layout()
        out_path = out_dir / fig_name
        fig.savefig(out_path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot real-world CV selection path PDFs.")
    parser.add_argument("--curves_csv", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    plot_all(args.curves_csv, args.out_dir)


if __name__ == "__main__":
    main()
