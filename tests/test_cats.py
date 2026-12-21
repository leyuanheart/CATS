"""Automated pytest unit and smoke tests for CATS."""

from __future__ import annotations

import numpy as np

from cats import (
    CATSSelector,
    SubsetUtility,
    evaluate_selected_set,
    generate_multiclass_d2,
    generate_pure_xor_d6,
    generate_redundant_friedman_d5,
    load_lsvt_voice,
    load_madelon,
    load_pah,
    load_tecator,
)


def test_utility_loocv_shapes_and_null_anchor() -> None:
    rng = np.random.RandomState(0)
    X = rng.randn(80, 15)
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] ** 2 + 0.2 * rng.randn(80)
    util = SubsetUtility(X, y, task="regression")
    assert util.eval_subset(()) == 0.0
    assert util.eval_subset((0, 1)) > 0.0


def test_cats_collinear_proxy_rejection() -> None:
    X, y, truth = generate_redundant_friedman_d5(n=220, p=40, seed=2024)
    res = CATSSelector(n_features=40, n_episodes=150, task="regression", random_state=2024).fit_predict(X, y)
    ev = evaluate_selected_set(res["selected_features"], truth, p=40)
    assert ev["F1"] >= 0.90
    # Collinear proxies at indices 5, 6, 7 should be eliminated by counterfactual LOO advantage
    assert len(set(res["selected_features"]).intersection({5, 6, 7})) == 0


def test_cats_pure_xor_lookahead() -> None:
    X, y, truth = generate_pure_xor_d6(n=300, p=20, seed=2024)
    res = CATSSelector(n_features=20, n_episodes=150, task="regression", random_state=2024).fit_predict(X, y)
    ev = evaluate_selected_set(res["selected_features"], truth, p=20)
    assert ev["Recall"] >= 0.50
    assert ev["Precision"] >= 0.75


def test_cats_multiclass_high_dim() -> None:
    X, y, truth = generate_multiclass_d2(n=180, p=80, seed=2024)
    res = CATSSelector(n_features=80, n_episodes=150, task="classification", random_state=2024).fit_predict(X, y)
    ev = evaluate_selected_set(res["selected_features"], truth, p=80)
    assert ev["F1"] >= 0.90


def test_real_dataset_loaders() -> None:
    datasets = [
        (load_madelon, (2600, 500)),
        (load_lsvt_voice, (126, 307)),
        (load_pah, (80, 112)),
        (load_tecator, (240, 100)),
    ]
    for loader, expected_shape in datasets:
        X, y = loader()
        assert X.shape == expected_shape
        assert y.shape == (expected_shape[0],)
        assert not np.isnan(X).any()
        assert not np.isnan(y).any()


if __name__ == "__main__":
    for fn in [
        test_utility_loocv_shapes_and_null_anchor,
        test_cats_collinear_proxy_rejection,
        test_cats_pure_xor_lookahead,
        test_cats_multiclass_high_dim,
        test_real_dataset_loaders,
    ]:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("All CATS tests passed!")
