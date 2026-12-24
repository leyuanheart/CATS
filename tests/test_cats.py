"""Automated pytest unit and smoke tests for CATS."""

from __future__ import annotations

from unittest import mock

import numpy as np

from cats import (
    CATSSelector,
    SubsetUtility,
    evaluate_selected_set,
    generate_composite_proxy_d7,
    generate_multiclass_d2,
    generate_pure_xor_d6,
    generate_redundant_friedman_d5,
    load_lsvt_voice,
    load_lsvt_voice_with_groups,
    load_madelon,
    load_pah,
    load_tecator,
    run_r_bart_sslasso,
    run_rs_greedy_h,
)


def test_utility_loocv_shapes_and_null_anchor() -> None:
    rng = np.random.RandomState(0)
    X = rng.randn(80, 15)
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] ** 2 + 0.2 * rng.randn(80)
    util = SubsetUtility(X, y, task="regression")
    assert util.eval_subset(()) == 0.0
    assert util.eval_subset((0, 1)) > 0.0


def test_spectral_loocv_exactness_vs_bruteforce() -> None:
    """Verify spectral LOOCV matches brute-force leave-one-out refits to machine precision."""
    rng = np.random.RandomState(7)
    n, d = 45, 6
    X = rng.randn(n, d)
    y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] + 0.3 * rng.randn(n)
    util = SubsetUtility(X, y, task="regression")
    Phi = util.X[:, :4]
    lam = 1.5
    # Spectral gain from utility
    spec_gain = util._ridge_loo_log_gain(Phi, (lam,))
    # Brute-force leave-one-out ridge with intercept on fixed centered design
    Phi_c = Phi - Phi.mean(axis=0, keepdims=True)
    yc = util.Y[:, 0]
    errs = np.zeros(n)
    for i in range(n):
        mask = np.arange(n) != i
        Xi = np.column_stack([np.ones(n - 1), Phi_c[mask]])
        yi = yc[mask]
        P = np.diag([0.0] + [lam] * Phi_c.shape[1])
        beta = np.linalg.solve(Xi.T @ Xi + P, Xi.T @ yi)
        pred_i = beta[0] + Phi_c[i] @ beta[1:]
        errs[i] = yc[i] - pred_i
    brute_mse = float(np.mean(errs ** 2))
    brute_gain = util.log_mse0 - float(np.log(brute_mse))
    assert abs(spec_gain - brute_gain) < 1e-12, f"Mismatch: {abs(spec_gain - brute_gain)}"


def test_cache_order_invariance_and_constant_columns() -> None:
    """Verify subset cache is invariant to index ordering and tolerates constant columns."""
    rng = np.random.RandomState(11)
    X = rng.randn(60, 8)
    X[:, 3] = 5.0  # constant column
    y = 2.0 * X[:, 0] + 0.5 * rng.randn(60)
    util = SubsetUtility(X, y, task="regression")
    v1 = util.eval_subset((2, 0, 3))
    n_after_first = util.n_unique_evals
    v2 = util.eval_subset((3, 2, 0))
    assert v1 == v2
    assert util.n_unique_evals == n_after_first
    assert np.isfinite(v1)


def test_invalid_inputs_and_stopping_controls() -> None:
    """Verify invalid inputs raise ValueError and coverage-gated early stopping behaves cleanly."""
    rng = np.random.RandomState(13)
    X = rng.randn(50, 10)
    y = 2.5 * X[:, 0] - 2.0 * X[:, 1] + 0.2 * rng.randn(50)

    # Invalid NaN input should raise ValueError
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    raised = False
    try:
        SubsetUtility(X_nan, y, task="regression")
    except ValueError:
        raised = True
    assert raised, "Expected ValueError on NaN input"

    # Stopping rule with coverage gate and decoupled lookahead/credit modes
    res_es = CATSSelector(
        n_features=10,
        n_episodes=150,
        early_stopping_patience=15,
        min_coverage_pulls=2,
        random_state=13,
    ).fit_predict(X, y)
    assert res_es["stop_reason"] == "stability"
    assert res_es["episodes_run"] < 150
    assert np.all(res_es["pulls"] >= 2)

    # Verify decoupled credit_mode='td_error' + lookahead_window=5 runs cleanly
    res_td_w5 = CATSSelector(
        n_features=10,
        n_episodes=40,
        credit_mode="td_error",
        lookahead_window=5,
        random_state=13,
    ).fit_predict(X, y)
    assert len(res_td_w5["theta"]) == 10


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


def test_cats_full_ranking_and_composite_proxy() -> None:
    """Verify tie-free conditional marginal utility ranking and composite-proxy generator."""
    X, y, truth = generate_composite_proxy_d7(n=260, p=40, seed=2024)
    sel = CATSSelector(n_features=40, n_episodes=150, task="regression", random_state=2024)
    res = sel.fit_predict(X, y)
    ev = evaluate_selected_set(res["selected_features"], truth, p=40)
    assert ev["F1"] >= 0.85
    ranking, margins = sel.get_full_ranking()
    assert len(ranking) == 40 and set(ranking) == set(range(40))
    assert len(margins) == 40 and np.all(np.isfinite(margins))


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


def test_cats_single_update_per_episode_invariant() -> None:
    """Verify exact pull-update identity: pulls == (alpha - a0) + (beta - b0) across modes."""
    X, y, _ = generate_pure_xor_d6(n=200, p=20, seed=7)
    for cmode in ("counterfactual", "immediate", "td_error"):
        for W in (1, 5):
            sel = CATSSelector(
                n_features=20,
                n_episodes=35,
                credit_mode=cmode,
                lookahead_window=W,
                early_stopping_patience=None,
                random_state=7,
            )
            res = sel.fit_predict(X, y)
            updates = (res["alpha"] - 1.0) + (res["beta"] - 1.0)
            assert np.allclose(res["pulls"], updates), (
                f"Mismatch for credit={cmode}, W={W}: pulls={res['pulls']}, updates={updates}"
            )


def test_rs_greedy_h_and_lsvt_groups() -> None:
    """Verify RS-Greedy-H shared-utility control and LSVT 14-subject group loader."""
    X, y, truth = generate_redundant_friedman_d5(n=220, p=30, seed=2024)
    res = run_rs_greedy_h(X, y, task="regression", n_restarts=3, seed=2024)
    ev = evaluate_selected_set(res["selected_features"], truth, p=30)
    assert ev["F1"] >= 0.80
    assert res["n_unique_evals"] > 0

    X_l, y_l, g_l = load_lsvt_voice_with_groups()
    assert X_l.shape == (126, 307)
    assert len(g_l) == 126
    assert len(np.unique(g_l)) == 14


def test_r_wrapper_error_handling() -> None:
    """Verify R bridge raises RuntimeError when an R method reports STATUS=ERROR."""
    rng = np.random.RandomState(0)
    X = rng.randn(30, 5)
    y = rng.randn(30)

    def _fake_run(cmd, **kwargs):
        out_path = cmd[4]
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("DART_STATUS=ERROR\nDART_ERR=simulated failure\nDART_TIME=0.01\n")
        return mock.Mock(returncode=0, stdout="", stderr="")

    raised = False
    with mock.patch("cats.baselines.subprocess.run", side_effect=_fake_run):
        try:
            run_r_bart_sslasso(X, y, methods=("DART",), seed=42)
        except RuntimeError as exc:
            raised = "simulated failure" in str(exc)
    assert raised, "Expected RuntimeError on R STATUS=ERROR"


if __name__ == "__main__":
    for fn in [
        test_utility_loocv_shapes_and_null_anchor,
        test_spectral_loocv_exactness_vs_bruteforce,
        test_cache_order_invariance_and_constant_columns,
        test_invalid_inputs_and_stopping_controls,
        test_cats_collinear_proxy_rejection,
        test_cats_pure_xor_lookahead,
        test_cats_multiclass_high_dim,
        test_cats_full_ranking_and_composite_proxy,
        test_cats_single_update_per_episode_invariant,
        test_rs_greedy_h_and_lsvt_groups,
        test_r_wrapper_error_handling,
        test_real_dataset_loaders,
    ]:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("All CATS tests passed!")
