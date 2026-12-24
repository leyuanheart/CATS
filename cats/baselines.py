"""Faithful, bug-free implementations of competing feature selection baselines.

Includes:
- FSTD (Hazrati Fard et al., CAMWA 2013): bug-fixed TD(0) + UCG progressive widening +
  true marginal AOR + F-FSTD validation cutoff (sharing SubsetUtility oracle for fair RL comparison).
- FUSE (Gaudel & Sebag, ICML 2010): Monte-Carlo UCT + progressive widening + g-RAVE +
  FUSE^R validation cutoff (sharing SubsetUtility oracle).
- TVS-RF (Liu & Rockova, JASA 2023): Beta-Bernoulli Thompson Variable Selection with RF importance.
- LASSO / L1-Logistic: 5-fold cross-validated L1-penalized regression/classification.
- Random Forest: impurity-importance selection.
- DART (Sparse BART, Linero 2018) & SSLASSO (Rockova & George 2018): native R bridge.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

from .utility import SubsetUtility

import shutil


def _resolve_rscript() -> Path:
    """Locate Rscript executable portably across Linux, macOS, and Windows."""
    env_r = os.environ.get("RSCRIPT_EXE")
    if env_r and Path(env_r).exists():
        return Path(env_r)
    which_r = shutil.which("Rscript")
    if which_r:
        return Path(which_r)
    candidates: List[Path] = []
    prog_r = Path(r"C:\Program Files\R")
    if prog_r.exists():
        candidates.extend(sorted(prog_r.glob("R-*/bin/x64/Rscript.exe"), reverse=True))
    for c in candidates:
        if c.exists():
            return c
    return Path("Rscript")


RSCRIPT_EXE = _resolve_rscript()
R_HELPER_SCRIPT = Path(__file__).resolve().parent / "r" / "r_baselines.R"

__all__ = [
    "run_fstd_fixed",
    "run_fuse",
    "run_rs_greedy_h",
    "run_tvs_rf",
    "run_lasso_or_l1_logistic",
    "run_random_forest",
    "run_r_bart_sslasso",
]


def _select_top_k_by_utility(
    ranking: Sequence[int], util: SubsetUtility, max_k: Optional[int] = None
) -> List[int]:
    """Select nested top-k subset maximizing SubsetUtility (F-FSTD / FUSE^R protocol)."""
    p = util.p
    if max_k is None:
        max_k = min(p, max(10, int(np.ceil(np.sqrt(p)))))
    best_k = 0
    best_u = 0.0
    for k in range(1, max_k + 1):
        sub = tuple(sorted(int(i) for i in ranking[:k]))
        u = util.eval_subset(sub)
        if u > best_u:
            best_u = u
            best_k = k
    return sorted(int(i) for i in ranking[:best_k])


# ---------------------------------------------------------------------------
# 1. Faithful Bug-Fixed FSTD (Hazrati Fard et al., CAMWA 2013)
# ---------------------------------------------------------------------------

def run_fstd_fixed(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    n_episodes: int = 300,
    alpha_td: float = 0.2,
    gamma: float = 0.9,
    eps: float = 0.1,
    pw_b: float = 0.7,
    decline_patience: int = 5,
    max_steps: int = 25,
    utility_mode: str = "hierarchical_ebic",
    ebic_gamma: float = 0.35,
    seed: int = 42,
) -> dict:
    """Faithful bug-fixed FSTD (TD(0) + UCG progressive widening + true marginal AOR).

    Fixes all 4 bugs in the third-party ``FSRLearning`` library:
    (1) M(empty) = 0.0 instead of hardcoded 0.75;
    (2) uses passed (alpha_td, gamma) instead of hardcoded (0.99, 0.99);
    (3) updates AOR_f with true marginal reward r_t = M(s U {f}) - M(s) instead of V(s_t);
    (4) uses O(1) hash-cached state evaluations instead of O(p) State-object reconstruction.
    """
    t0 = time.time()
    rng = np.random.RandomState(seed)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    p = X.shape[1]

    util = SubsetUtility(
        X, y, task=task, mode=utility_mode, ebic_gamma=ebic_gamma, random_state=seed
    )

    V: Dict[Tuple[int, ...], float] = {}
    node_visits: Dict[Tuple[int, ...], int] = {}
    edge_visits: Dict[Tuple[Tuple[int, ...], int], int] = {}
    edge_q: Dict[Tuple[Tuple[int, ...], int], float] = {}
    repo: Dict[Tuple[int, ...], List[int]] = {}

    aor_cnt = np.zeros(p, dtype=float)
    aor_val = np.zeros(p, dtype=float)

    max_st = min(max_steps, p)
    for _ in range(n_episodes):
        cur_key: Tuple[int, ...] = ()
        cur_perf = 0.0
        used = set()
        declines = 0

        for _step in range(max_st):
            T_F = node_visits.get(cur_key, 0)
            avail = [i for i in range(p) if i not in used]
            if not avail:
                break

            node_repo = repo.get(cur_key, [])
            if T_F == 0 or len(node_repo) == 0:
                # Explore-based: unseen state -> uniform random
                f = int(avail[rng.randint(len(avail))])
            else:
                # Exploit-based (Algorithm 2 of Hazrati Fard et al. 2013):
                # Progressive widening vs UCB on repository
                if rng.rand() < eps:
                    f = int(avail[rng.randint(len(avail))])
                elif int((T_F + 1) ** pw_b) > int(T_F ** pw_b):
                    unseen_in_repo = [i for i in avail if i not in node_repo]
                    if unseen_in_repo:
                        f = int(unseen_in_repo[int(np.argmax(aor_val[unseen_in_repo]))])
                    else:
                        f = int(avail[rng.randint(len(avail))])
                else:
                    # UCB selection from repository
                    best_f = node_repo[0]
                    best_ucb = -1e18
                    log_TF = np.log(max(T_F, 1) + 1.0)
                    for cand in node_repo:
                        if cand in used:
                            continue
                        n_fa = edge_visits.get((cur_key, cand), 1)
                        q_fa = edge_q.get((cur_key, cand), 0.0)
                        ucb = q_fa + np.sqrt(2.0 * log_TF / n_fa)
                        if ucb > best_ucb:
                            best_ucb = ucb
                            best_f = cand
                    f = int(best_f)

            nxt_key = tuple(sorted(cur_key + (f,)))
            nxt_perf = util.eval_subset(nxt_key)
            rew = nxt_perf - cur_perf

            # TD(0) update
            v_cur = V.get(cur_key, 0.0)
            v_nxt = V.get(nxt_key, 0.0)
            V[cur_key] = v_cur + alpha_td * (rew + gamma * v_nxt - v_cur)

            # Update graph repository & edge statistics
            node_visits[cur_key] = T_F + 1
            if cur_key not in repo:
                repo[cur_key] = [f]
            elif f not in repo[cur_key]:
                repo[cur_key].append(f)
            ek = (cur_key, f)
            ev = edge_visits.get(ek, 0) + 1
            edge_visits[ek] = ev
            edge_q[ek] = edge_q.get(ek, 0.0) + (rew - edge_q.get(ek, 0.0)) / ev

            # Incremental true marginal AOR update
            aor_cnt[f] += 1.0
            aor_val[f] += (rew - aor_val[f]) / aor_cnt[f]

            used.add(f)
            cur_key = nxt_key
            cur_perf = nxt_perf

            if rew <= 0.0:
                declines += 1
                if declines >= decline_patience:
                    break
            else:
                declines = 0

    ranking = np.argsort(-aor_val).tolist()
    selected = _select_top_k_by_utility(ranking, util)
    elapsed = time.time() - t0
    return {
        "selected_features": selected,
        "scores": aor_val,
        "ranking": ranking,
        "time": elapsed,
        "n_unique_evals": util.n_unique_evals,
    }


# ---------------------------------------------------------------------------
# 2. Faithful FUSE (Gaudel & Sebag, ICML 2010)
# ---------------------------------------------------------------------------

def run_fuse(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    n_iterations: int = 300,
    pw_b: float = 0.7,
    c_e: float = 0.5,
    q_stop: float = 0.85,
    max_depth: int = 20,
    utility_mode: str = "hierarchical_ebic",
    ebic_gamma: float = 0.35,
    seed: int = 42,
) -> dict:
    """Faithful FUSE (UCT with progressive widening + g-RAVE) sharing SubsetUtility."""
    t0 = time.time()
    rng = np.random.RandomState(seed)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    p = X.shape[1]

    util = SubsetUtility(
        X, y, task=task, mode=utility_mode, ebic_gamma=ebic_gamma, random_state=seed
    )

    tree_visits: Dict[Tuple[int, ...], int] = {}
    children: Dict[Tuple[int, ...], List[int]] = {}
    sa_visits: Dict[Tuple[Tuple[int, ...], int], int] = {}
    sa_mean: Dict[Tuple[Tuple[int, ...], int], float] = {}
    sa_m2: Dict[Tuple[Tuple[int, ...], int], float] = {}

    grave_cnt = np.zeros(p, dtype=float)
    grave_val = np.zeros(p, dtype=float)

    for _ in range(n_iterations):
        cur_key: Tuple[int, ...] = ()
        path: List[Tuple[Tuple[int, ...], int]] = []
        used = set()

        # Bandit tree phase
        while len(used) < min(max_depth, p):
            T_F = tree_visits.get(cur_key, 0)
            if T_F == 0:
                # Expand node and switch to random rollout phase
                tree_visits[cur_key] = 1
                children[cur_key] = []
                break

            node_children = children[cur_key]
            avail = [i for i in range(p) if i not in used]
            if not avail:
                break

            # Discrete progressive widening (Section 5.1 & 5.3 of Gaudel & Sebag 2010)
            need_new = (len(node_children) == 0) or (
                int((T_F + 1) ** pw_b) > int(T_F ** pw_b)
            )
            if need_new:
                unexpanded = [i for i in avail if i not in node_children]
                if unexpanded:
                    if np.any(grave_cnt[unexpanded] > 0):
                        # Pick top g-RAVE unexpanded feature (with small tie-break noise)
                        scores_u = grave_val[unexpanded] + 1e-9 * rng.randn(len(unexpanded))
                        f = int(unexpanded[int(np.argmax(scores_u))])
                    else:
                        f = int(unexpanded[rng.randint(len(unexpanded))])
                    node_children.append(f)
                else:
                    need_new = False

            if not need_new:
                # UCB1-tuned over expanded children
                best_f = node_children[0]
                best_u = -1e18
                log_TF = np.log(max(T_F, 1) + 1.0)
                for cand in node_children:
                    n_fa = sa_visits.get((cur_key, cand), 0)
                    if n_fa == 0:
                        best_f = cand
                        break
                    mu_fa = sa_mean[(cur_key, cand)]
                    var_fa = sa_m2[(cur_key, cand)] / max(n_fa, 1)
                    v_term = min(0.25, var_fa + np.sqrt(2.0 * log_TF / n_fa))
                    u_val = mu_fa + np.sqrt(c_e * log_TF / n_fa * v_term)
                    if u_val > best_u:
                        best_u = u_val
                        best_f = cand
                f = int(best_f)

            path.append((cur_key, f))
            used.add(f)
            cur_key = tuple(sorted(cur_key + (f,)))

        # Random rollout phase with geometric stopping probability 1 - q^|F|
        while len(used) < min(max_depth, p) and (len(used) == 0 or rng.rand() < (q_stop ** len(used))):
            avail = [i for i in range(p) if i not in used]
            if not avail:
                break
            f = int(avail[rng.randint(len(avail))])
            used.add(f)
            cur_key = tuple(sorted(cur_key + (f,)))

        # Evaluate terminal subset utility V(F_t)
        v_term = util.eval_subset(cur_key)

        # Update g-RAVE for all features in terminal subset
        for f in cur_key:
            grave_cnt[f] += 1.0
            grave_val[f] += (v_term - grave_val[f]) / grave_cnt[f]

        # Backpropagate along bandit tree path
        for s_node, a_feat in path:
            tree_visits[s_node] = tree_visits.get(s_node, 0) + 1
            ek = (s_node, a_feat)
            n_old = sa_visits.get(ek, 0)
            n_new = n_old + 1
            sa_visits[ek] = n_new
            mu_old = sa_mean.get(ek, 0.0)
            delta = v_term - mu_old
            mu_new = mu_old + delta / n_new
            sa_mean[ek] = mu_new
            sa_m2[ek] = sa_m2.get(ek, 0.0) + delta * (v_term - mu_new)

    # FUSE^R ranking via g-RAVE (preferring visited features)
    eff_scores = np.where(grave_cnt > 0, grave_val, -1e9)
    ranking = np.argsort(-eff_scores).tolist()
    selected = _select_top_k_by_utility(ranking, util)
    elapsed = time.time() - t0
    return {
        "selected_features": selected,
        "scores": eff_scores,
        "ranking": ranking,
        "time": elapsed,
        "n_unique_evals": util.n_unique_evals,
    }


# ---------------------------------------------------------------------------
# 3. Faithful TVS-RF (Liu & Rockova, JASA 2023)
# ---------------------------------------------------------------------------

def run_tvs_rf(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    n_iter: int = 300,
    n_estimators: int = 50,
    stop_crit: int = 30,
    seed: int = 42,
) -> dict:
    """Faithful Thompson Variable Selection with Random Forest split importance."""
    t0 = time.time()
    rng = np.random.RandomState(seed)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    p = X.shape[1]

    alpha = np.ones(p, dtype=float)
    beta = np.ones(p, dtype=float)
    prev_model = np.zeros(p, dtype=int)
    no_change = 0

    for it in range(n_iter):
        thetas = rng.beta(alpha, beta)
        sel_idx = np.where(thetas > 0.5)[0]
        if len(sel_idx) == 0:
            sel_idx = np.argsort(thetas)[-min(5, p):]

        X_sel = X[:, sel_idx]
        if task == "regression":
            rf = RandomForestRegressor(
                n_estimators=n_estimators,
                max_features=0.333,
                max_depth=12,
                random_state=seed + it,
                n_jobs=1,
            )
        else:
            rf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_features="sqrt",
                max_depth=12,
                random_state=seed + it,
                n_jobs=1,
            )
        rf.fit(X_sel, y)
        imp = np.asarray(rf.feature_importances_, dtype=float)
        imp = np.nan_to_num(imp, nan=0.0)

        # Normalized Bernoulli reward (matching Liu & Rockova 2023 / TVS-RF.R)
        max_imp = float(np.max(imp)) if len(imp) > 0 else 0.0
        if max_imp > 0.0:
            rprob = np.clip(imp / max_imp, 0.0, 1.0)
            rbin = rng.binomial(1, rprob).astype(float)
        else:
            rbin = np.zeros(len(sel_idx), dtype=float)
        alpha[sel_idx] += rbin
        beta[sel_idx] += 1.0 - rbin

        cur_model = ((alpha / (alpha + beta)) > 0.5).astype(int)
        if np.array_equal(cur_model, prev_model):
            no_change += 1
        else:
            prev_model = cur_model
            no_change = 0

        if no_change >= stop_crit and it >= 30:
            break

    theta = alpha / (alpha + beta)
    selected = np.where(theta > 0.5)[0].tolist()
    ranking = np.argsort(-theta).tolist()
    elapsed = time.time() - t0
    return {
        "selected_features": selected,
        "scores": theta,
        "ranking": ranking,
        "time": elapsed,
    }


# ---------------------------------------------------------------------------
# 4. LASSO / L1-Logistic
# ---------------------------------------------------------------------------

def run_lasso_or_l1_logistic(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    seed: int = 42,
) -> dict:
    """5-fold cross-validated LASSO (regression) or L1-Logistic (classification)."""
    t0 = time.time()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    Xs = StandardScaler().fit_transform(X)

    if task == "regression":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LassoCV(cv=5, random_state=seed, max_iter=3000)
            model.fit(Xs, y)
        scores = np.abs(model.coef_)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LogisticRegressionCV(
                cv=5,
                penalty="l1",
                solver="liblinear",
                Cs=np.logspace(-2, 0.5, 8),
                random_state=seed,
                max_iter=500,
            )
            model.fit(Xs, y)
        coef = np.asarray(model.coef_)
        scores = np.max(np.abs(coef), axis=0) if coef.ndim == 2 else np.abs(coef)

    selected = np.where(scores > 1e-6)[0].tolist()
    ranking = np.argsort(-scores).tolist()
    elapsed = time.time() - t0
    return {
        "selected_features": selected,
        "scores": scores,
        "ranking": ranking,
        "time": elapsed,
    }


# ---------------------------------------------------------------------------
# 5. Random Forest
# ---------------------------------------------------------------------------

def run_random_forest(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    n_estimators: int = 100,
    seed: int = 42,
) -> dict:
    """Random Forest feature selection (normalized impurity importance > 0.25)."""
    t0 = time.time()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    if task == "regression":
        rf = RandomForestRegressor(
            n_estimators=n_estimators, max_features=0.333, random_state=seed, n_jobs=1
        )
    else:
        rf = RandomForestClassifier(
            n_estimators=n_estimators, max_features="sqrt", random_state=seed, n_jobs=1
        )
    rf.fit(X, y)
    imp = np.asarray(rf.feature_importances_, dtype=float)
    max_imp = float(np.max(imp)) if len(imp) > 0 else 0.0
    norm_imp = imp / max_imp if max_imp > 0 else np.zeros_like(imp)
    # Standard threshold: features exceeding mean + 1 SD (adaptive to p)
    thr = float(np.mean(imp) + np.std(imp))
    selected = np.where(imp > thr)[0].tolist()
    ranking = np.argsort(-imp).tolist()
    elapsed = time.time() - t0
    return {
        "selected_features": selected,
        "scores": norm_imp,
        "ranking": ranking,
        "time": elapsed,
    }


# ---------------------------------------------------------------------------
# 6. Native R DART (Sparse BART) & SSLASSO
# ---------------------------------------------------------------------------

def run_r_bart_sslasso(
    X: np.ndarray,
    y: np.ndarray,
    methods: Sequence[str] = ("DART", "SSLASSO"),
    seed: int = 42,
) -> Dict[str, dict]:
    """Run native R BART::wbart(sparse=TRUE) [DART], SSLASSO, and official TVS_BART cleanly."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    p = X.shape[1]

    # Isolate TVS_BART / TVS_SSL cleanly from DART/SSLASSO to prevent Windows R 3.6.3 BART heap collisions
    method_groups: List[List[str]] = []
    other_methods = [m for m in methods if m not in ("TVS_BART", "TVS_SSL")]
    if other_methods:
        method_groups.append(other_methods)
    if "TVS_BART" in methods:
        method_groups.append(["TVS_BART"])
    if "TVS_SSL" in methods:
        method_groups.append(["TVS_SSL"])

    parsed: Dict[str, str] = {}
    retries_by_method: Dict[str, int] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        x_path = os.path.join(tmpdir, "X.csv")
        y_path = os.path.join(tmpdir, "y.csv")
        np.savetxt(x_path, X, delimiter=",", fmt="%.12g")
        np.savetxt(y_path, y, delimiter=",", fmt="%.12g")

        for g_idx, grp in enumerate(method_groups):
            out_path = os.path.join(tmpdir, f"out_{g_idx}.txt")
            last_err = ""
            ok = False
            used_attempt = 0
            for attempt in range(3):
                used_attempt = attempt
                run_seed = int(seed) if attempt == 0 else int(seed) + 100003 * attempt
                cmd = [
                    str(RSCRIPT_EXE),
                    str(R_HELPER_SCRIPT),
                    x_path,
                    y_path,
                    out_path,
                    str(run_seed),
                    ",".join(grp),
                ]
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, check=False, timeout=600
                )
                if proc.returncode == 0 and os.path.exists(out_path):
                    grp_parsed: Dict[str, str] = {}
                    with open(out_path, "r", encoding="utf-8") as fh:
                        for line in fh:
                            if "=" in line:
                                k, v = line.strip().split("=", 1)
                                grp_parsed[k] = v
                    failed_m = [
                        (m, grp_parsed.get(f"{m}_ERR", "unknown error"))
                        for m in grp
                        if grp_parsed.get(f"{m}_STATUS", "OK") != "OK"
                    ]
                    if not failed_m:
                        parsed.update(grp_parsed)
                        ok = True
                        break
                    last_err = f"R method error(s): {failed_m}"
                else:
                    last_err = (
                        f"rc={proc.returncode}, stderr={proc.stderr[:300]!r}, "
                        f"stdout_tail={proc.stdout[-300:]!r}"
                    )
            if not ok:
                raise RuntimeError(f"R baseline ({','.join(grp)}) failed: {last_err}")
            for m in grp:
                retries_by_method[m] = used_attempt

    results: Dict[str, dict] = {}
    for m in methods:
        t_val = float(parsed.get(f"{m}_TIME", "0.0"))
        status = parsed.get(f"{m}_STATUS", "OK")
        sel_str = parsed.get(f"{m}_SEL", "").strip()
        sel = [int(s) for s in sel_str.split(",") if s] if sel_str else []
        sc_str = parsed.get(f"{m}_SCORES", "").strip()
        scores = (
            np.array([float(s) for s in sc_str.split(",")], dtype=float)
            if sc_str
            else np.zeros(p, dtype=float)
        )
        ranking = np.argsort(-scores).tolist()
        results[m] = {
            "selected_features": sel,
            "scores": scores,
            "ranking": ranking,
            "time": t_val,
            "status": status,
            "retries": retries_by_method.get(m, 0),
        }
    return results


# ---------------------------------------------------------------------------
# 7. Shared-Utility Randomized-Restart Forward-Backward Greedy Control (RS-Greedy-H)
# ---------------------------------------------------------------------------

def run_rs_greedy_h(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    max_steps: int = 25,
    n_restarts: int = 5,
    top_k_rand: int = 3,
    utility_mode: str = "hierarchical_ebic",
    seed: int = 42,
) -> dict:
    """Shared-utility Forward-Backward Greedy + Randomized Restarts control baseline.

    Maximizes the exact same cached hierarchical LOOCV-EBIC utility M(S) as CATS:
      - Restart 0 runs deterministic exact forward stepwise selection followed by
        backward pruning (removing any feature whose deletion does not decrease M).
      - Restarts 1..n_restarts-1 run randomized top-k improving forward steps
        followed by backward pruning under the shared cache to escape greedy basins.
    """
    t0 = time.time()
    rng = np.random.RandomState(seed)
    p = X.shape[1]
    util = SubsetUtility(X, y, task=task, mode=utility_mode, random_state=seed)
    max_st = min(max_steps, p)

    best_key: Tuple[int, ...] = ()
    best_perf = 0.0

    for r_idx in range(max(1, n_restarts)):
        cur_key: Tuple[int, ...] = ()
        cur_perf = 0.0
        cur_set: set[int] = set()

        while len(cur_key) < max_st:
            improving: List[Tuple[float, int]] = []
            for f in range(p):
                if f in cur_set:
                    continue
                cand_k = tuple(sorted(cur_key + (f,)))
                cand_p = util.eval_subset(cand_k)
                if cand_p > cur_perf:
                    improving.append((cand_p, f))
            if not improving:
                break
            improving.sort(key=lambda x: (-x[0], x[1]))
            if r_idx == 0 or len(improving) == 1:
                chosen_p, chosen_f = improving[0]
            else:
                k_pick = min(top_k_rand, len(improving))
                pick_i = int(rng.randint(0, k_pick))
                chosen_p, chosen_f = improving[pick_i]
            cur_key = tuple(sorted(cur_key + (chosen_f,)))
            cur_set.add(chosen_f)
            cur_perf = chosen_p

        # Deterministic backward pruning pass to eliminate redundant passengers/proxies
        pruned = True
        while pruned and len(cur_key) > 0:
            pruned = False
            best_drop_p = cur_perf
            best_drop_k: Optional[Tuple[int, ...]] = None
            for f in cur_key:
                minus_k = tuple(x for x in cur_key if x != f)
                minus_p = util.eval_subset(minus_k)
                if minus_p >= best_drop_p:
                    best_drop_p = minus_p
                    best_drop_k = minus_k
            if best_drop_k is not None:
                cur_key = best_drop_k
                cur_perf = best_drop_p
                pruned = True

        if cur_perf > best_perf:
            best_perf = cur_perf
            best_key = cur_key

    # Primary scores: exact LOO marginal contribution for selected features, 0.0 outside
    scores = np.zeros(p, dtype=float)
    for f in best_key:
        minus_k = tuple(x for x in best_key if x != f)
        scores[f] = max(0.0, best_perf - util.eval_subset(minus_k))

    selected = sorted(best_key)
    ranking = np.argsort(-scores).tolist()
    return {
        "selected_features": selected,
        "scores": scores,
        "ranking": ranking,
        "time": time.time() - t0,
        "n_unique_evals": util.n_unique_evals,
        "best_utility": best_perf,
    }
