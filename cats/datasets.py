"""Synthetic benchmark generators (Datasets 1-6) and high-dimensional real-world dataset loaders."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

__all__ = [
    "generate_liang_d1",
    "generate_multiclass_d2",
    "generate_friedman_d3",
    "generate_binary_d4",
    "generate_redundant_friedman_d5",
    "generate_pure_xor_d6",
    "generate_composite_proxy_d7",
    "load_madelon",
    "load_lsvt_voice",
    "load_lsvt_voice_with_groups",
    "load_pah",
    "load_tecator",
]


def generate_liang_d1(
    n: int, p: int, seed: int, sigma: float = 2.0
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Dataset 1 (Liang et al.): Correlated uniform covariates with nonlinear response."""
    rng = np.random.RandomState(seed)
    e = rng.randn(n, 1)
    z = rng.randn(n, p)
    X = norm.cdf((e + z) / 2.0)
    y = (
        10.0 * X[:, 1] / (1.0 + X[:, 0] ** 2)
        + 5.0 * np.sin(X[:, 2] * X[:, 3])
        + 2.0 * X[:, 4]
        + rng.randn(n) * sigma
    )
    return X, y, [0, 1, 2, 3, 4]


def generate_multiclass_d2(
    n: int, p: int, seed: int, sigma: float = 3.0
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Dataset 2: 3-class classification with linear + nonlinear components."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    l0 = (
        3.2 * X[:, 0] + 2.8 * X[:, 1] - 1.5 * X[:, 2]
        + 2.1 * X[:, 3] - 1.8 * X[:, 4] + rng.randn(n) * sigma + 2.0
    )
    l1 = (
        -2.5 * X[:, 0] + 1.9 * X[:, 1] + 2.3 * X[:, 2]
        - 1.7 * X[:, 3] + 2.0 * X[:, 4] + rng.randn(n) * sigma
    )
    l2 = (
        -1.8 * X[:, 0] - 2.2 * X[:, 1] + 1.2 * X[:, 2]
        - 2.4 * X[:, 3] - 1.5 * X[:, 4] + rng.randn(n) * sigma - 2.0
    )
    nl0 = 0.8 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 0.5 * (X[:, 2] ** 2)
    nl1 = 0.6 * np.cos(np.pi * X[:, 2] * X[:, 3]) + 0.4 * (X[:, 4] ** 2)
    nl2 = 0.7 * np.sin(np.pi * X[:, 4] * X[:, 0]) + 0.3 * (X[:, 1] ** 2)

    scores = np.column_stack([l0 + nl0, l1 + nl1, l2 + nl2])
    scores -= scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in probs], dtype=int)
    return X, y, [0, 1, 2, 3, 4]


def generate_friedman_d3(
    n: int, p: int, seed: int, sigma: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Dataset 3: Friedman nonlinear regression benchmark."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(0.0, 1.0, size=(n, p))
    y = (
        10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20.0 * (X[:, 2] - 0.5) ** 2
        + 10.0 * X[:, 3]
        + 5.0 * X[:, 4]
        + rng.randn(n) * sigma
    )
    return X, y, [0, 1, 2, 3, 4]


def generate_binary_d4(
    n: int, p: int, seed: int, sigma: float = 2.0
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Dataset 4: Binary classification with linear + trigonometric/quadratic terms."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    l_pos = (
        2.5 * X[:, 0] + 2.0 * X[:, 1] - 1.2 * X[:, 2]
        + 1.8 * X[:, 3] - 1.5 * X[:, 4] + rng.randn(n) * sigma + 1.0
    )
    l_neg = (
        -2.0 * X[:, 0] - 1.5 * X[:, 1] + 1.0 * X[:, 2]
        - 1.2 * X[:, 3] + 1.3 * X[:, 4] + rng.randn(n) * sigma - 1.0
    )
    nl_pos = (
        0.6 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 0.4 * np.cos(2.0 * np.pi * X[:, 2] * X[:, 3])
        + 0.5 * (X[:, 2] ** 2 - X[:, 3] ** 2)
    )
    nl_neg = (
        0.5 * np.cos(np.pi * X[:, 1] * X[:, 2])
        + 0.3 * np.sin(2.0 * np.pi * X[:, 3])
        + 0.4 * (X[:, 0] * X[:, 4])
    )
    prob = 1.0 / (1.0 + np.exp(-((l_pos + nl_pos) - (l_neg + nl_neg))))
    y = rng.binomial(1, prob).astype(int)
    return X, y, [0, 1, 2, 3, 4]


def generate_redundant_friedman_d5(
    n: int, p: int, seed: int, sigma: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Dataset 5: Friedman benchmark augmented with 3 collinear redundant proxies (corr~0.90)."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(0.0, 1.0, size=(n, p))
    X[:, 5] = np.clip(X[:, 0] + 0.14 * rng.randn(n), 0.0, 1.0)
    X[:, 6] = np.clip(X[:, 2] + 0.14 * rng.randn(n), 0.0, 1.0)
    X[:, 7] = np.clip(X[:, 3] + 0.14 * rng.randn(n), 0.0, 1.0)
    y = (
        10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20.0 * (X[:, 2] - 0.5) ** 2
        + 10.0 * X[:, 3]
        + 5.0 * X[:, 4]
        + rng.randn(n) * sigma
    )
    return X, y, [0, 1, 2, 3, 4]


def generate_pure_xor_d6(
    n: int, p: int, seed: int, sigma: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Dataset 6: Pure 2-way interactions with zero marginal linear or quadratic main effects."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    y = 4.0 * X[:, 0] * X[:, 1] + 4.0 * X[:, 2] * X[:, 3] + rng.randn(n) * sigma
    return X, y, [0, 1, 2, 3]


def generate_composite_proxy_d7(
    n: int, p: int, seed: int, sigma: float = 1.0, proxy_noise: float = 0.45
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Dataset 7: Multi-parent composite decoy proxy trap separating CF from Immediate credit.

    Two composite decoy covariates (indices 4 and 5) correlate with pairs of true predictors
    and thus exhibit higher univariate marginal correlation with y than any single true feature,
    trapping forward-only immediate credit once they enter s_L first, whereas counterfactual LOO
    advantage eliminates them once their parent features join s_L.
    """
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    y = (
        4.0 * X[:, 0] + 4.0 * X[:, 1] + 4.0 * X[:, 2] + 4.0 * X[:, 3]
        + rng.randn(n) * sigma
    )
    X[:, 4] = (X[:, 0] + X[:, 1]) / np.sqrt(2.0) + proxy_noise * rng.randn(n)
    X[:, 5] = (X[:, 2] + X[:, 3]) / np.sqrt(2.0) + proxy_noise * rng.randn(n)
    return X, y, [0, 1, 2, 3]


def load_madelon() -> Tuple[np.ndarray, np.ndarray]:
    """Load NIPS 2003 Madelon high-dimensional noisy benchmark (n=2600, p=500, binary)."""
    df = pd.read_csv(DATA_DIR / "madelon" / "madelon.csv")
    y = df["target"].values.astype(int)
    X = df.drop(columns=["target"]).values.astype(float)
    return X, y


def load_lsvt_voice() -> Tuple[np.ndarray, np.ndarray]:
    """Load UCI LSVT Voice Rehabilitation clinical speech dataset (n=126, p=307, binary, p > n)."""
    df = pd.read_csv(DATA_DIR / "lsvt_voice" / "lsvt_voice.csv")
    y = df["target"].values.astype(int)
    X = df.drop(columns=["target"]).values.astype(float)
    return X, y


def load_lsvt_voice_with_groups() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load LSVT Voice Rehabilitation with official UCI subject IDs (14 subjects x 9 recordings)."""
    X, y = load_lsvt_voice()
    subj_df = pd.read_csv(DATA_DIR / "lsvt_voice" / "lsvt_subjects.csv")
    groups = subj_df["subject_id"].values.astype(int)
    if len(groups) != len(y):
        raise ValueError(f"Subject ID length {len(groups)} != sample count {len(y)}")
    return X, y, groups


def load_pah() -> Tuple[np.ndarray, np.ndarray]:
    """Load QSAR Polycyclic Aromatic Hydrocarbons (PAH) regression dataset (n=80, p=112, p > n)."""
    df = pd.read_csv(DATA_DIR / "pah" / "pah.csv")
    y = df["target"].values.astype(float)
    X = df.drop(columns=["target"]).values.astype(float)
    return X, y


def load_tecator() -> Tuple[np.ndarray, np.ndarray]:
    """Load Tecator Near-Infrared (NIR) 100-wavelength spectroscopy dataset (n=240, p=100)."""
    df = pd.read_csv(DATA_DIR / "tecator" / "tecator_nir100.csv")
    y = df["target"].values.astype(float)
    X = df.drop(columns=["target"]).values.astype(float)
    return X, y
