"""Evaluation metrics for feature selection results."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Union

import numpy as np

__all__ = ["evaluate_selection", "evaluate_selected_set"]


def evaluate_selected_set(
    selected_indices: Sequence[int],
    true_idx: Union[np.ndarray, List[int]],
    p: int,
) -> dict:
    """Evaluate a discrete selected feature index set against ground truth."""
    sel = np.zeros(p, dtype=int)
    valid = [int(i) for i in selected_indices if 0 <= int(i) < p]
    if valid:
        sel[valid] = 1

    truth = np.zeros(p, dtype=int)
    truth[list(true_idx)] = 1

    TP = int(np.sum((sel == 1) & (truth == 1)))
    FP = int(np.sum((sel == 1) & (truth == 0)))
    FN = int(np.sum((sel == 0) & (truth == 1)))
    TN = int(np.sum((sel == 0) & (truth == 0)))

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (TP + TN) / p if p > 0 else 0.0
    fdp = FP / (TP + FP) if (TP + FP) > 0 else 0.0
    hamming = int(np.sum(sel != truth))

    return {
        "FDP": fdp,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Accuracy": accuracy,
        "Hamming": hamming,
        "n_selected": int(np.sum(sel)),
        "selected_features": sorted(set(valid)),
    }


def evaluate_selection(
    prob_scores: Union[np.ndarray, Iterable[float]],
    true_idx: Union[np.ndarray, List[int]],
    threshold: float = 0.5,
) -> dict:
    """Evaluate feature selection by thresholding inclusion probabilities at ``threshold``."""
    prob_scores = np.asarray(prob_scores, dtype=float)
    p = prob_scores.shape[0]
    selected_indices = np.where(prob_scores > threshold)[0].tolist()
    return evaluate_selected_set(selected_indices, true_idx, p)
