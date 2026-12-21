"""CATS: Counterfactual Advantage-Guided Thompson Sampling for High-Dimensional Feature Selection."""

from __future__ import annotations

import time
import warnings
from typing import Optional, Tuple

import numpy as np
from tqdm import tqdm

from .utility import SubsetUtility

warnings.filterwarnings("ignore")

__all__ = ["CATSSelector", "AGTSSelector"]


class CATSSelector:
    """Counterfactual Advantage-Guided Thompson Sampling (CATS) for Feature Selection.

    Integrates:
    1. Exact closed-form Hierarchical LOOCV-EBIC subset utility (linear, additive
       quadratic, and pairwise interactions; regression & multi-class classification).
    2. Value-Guided Thompson Sampling over a safe-transition MDP with bounded
       speculative synergy lookahead (for pure multi-way interactions such as XOR).
    3. Zero-double-counting backward TD value updates (terminal value V(s_L) = 0).
    4. Non-collapsing episodic Counterfactual Leave-One-Out (LOO) Advantage
       ``A_CF(f; s_L) = M(s_L) - M(s_L \\ {f})`` for Beta-Bernoulli posterior updates.
    5. Coverage-aware dual-layer early stopping (dimension-scaled within-episode
       patience H and across-episode stability patience P gated on minimum pull coverage).
    """

    def __init__(
        self,
        n_features: int,
        n_episodes: int = 300,
        alpha_td: float = 0.2,
        gamma: float = 0.9,
        beta_prior: Tuple[float, float] = (1.0, 1.0),
        random_state: int = 42,
        max_episode_steps: int = 25,
        early_stopping_patience: Optional[int] = 30,
        within_episode_patience: Optional[int] = None,
        min_coverage_pulls: int = 2,
        lookahead_window: int = 5,
        q_blend: float = 0.25,
        ebic_gamma: float = 0.35,
        utility_mode: str = "hierarchical_ebic",
        credit_mode: str = "counterfactual",
        estimator_C: float = 0.05,
        task: str = "regression",
        # Backward-compatible legacy aliases
        reward_estimator: Optional[str] = None,
        feedback_mode: Optional[str] = None,
    ):
        if task not in ("classification", "regression"):
            raise ValueError(f"task must be 'classification' or 'regression', got {task!r}")

        # Map legacy parameter names if supplied
        if reward_estimator is not None:
            legacy_map = {
                "linear_reg": "linear_cv",
                "linear_regression": "linear_cv",
                "poly2": "poly2_ebic",
                "logistic_l1": "logistic_l1",
                "hierarchical_ebic": "hierarchical_ebic",
                "linear_ebic": "linear_ebic",
                "poly2_ebic": "poly2_ebic",
            }
            utility_mode = legacy_map.get(reward_estimator, utility_mode)

        if feedback_mode is not None:
            fb_map = {
                "advantage": "counterfactual",
                "counterfactual": "counterfactual",
                "immediate_reward": "immediate",
                "immediate": "immediate",
                "td_error": "td_error",
            }
            credit_mode = fb_map.get(feedback_mode, credit_mode)

        if credit_mode not in ("counterfactual", "immediate", "td_error"):
            raise ValueError(
                f"credit_mode must be 'counterfactual', 'immediate', or 'td_error', got {credit_mode!r}"
            )

        self.n_features = int(n_features)
        self.n_episodes = int(n_episodes)
        self.alpha_td = float(alpha_td)
        self.gamma = float(gamma)
        self.beta_prior = beta_prior
        self.random_state = int(random_state)
        self.max_episode_steps = int(max_episode_steps)
        self.early_stopping_patience = early_stopping_patience
        self.within_episode_patience = within_episode_patience
        self.min_coverage_pulls = int(min_coverage_pulls)
        self.lookahead_window = int(lookahead_window)
        self.q_blend = float(q_blend)
        self.ebic_gamma = float(ebic_gamma)
        self.utility_mode = utility_mode
        self.credit_mode = credit_mode
        self.estimator_C = float(estimator_C)
        self.task = task

        # Fitted attributes
        self.alpha_: Optional[np.ndarray] = None
        self.beta_: Optional[np.ndarray] = None
        self.theta_: Optional[np.ndarray] = None
        self.pulls_: Optional[np.ndarray] = None
        self.episodes_run_: int = 0
        self.n_total_steps_: int = 0
        self.n_unique_evals_: int = 0
        self.elapsed_: float = 0.0
        self.best_subset_: Tuple[int, ...] = ()
        self.best_utility_: float = 0.0

    def _effective_within_patience(self) -> Optional[int]:
        if self.within_episode_patience is None:
            return None
        if self.within_episode_patience <= 0:
            return max(5, int(np.ceil(np.sqrt(self.n_features) / 2.0)))
        return int(self.within_episode_patience)

    def fit(self, X, y, verbose: bool = False) -> "AGTSSelector":
        """Fit CATS 2.0 on ``(X, y)``."""
        t0 = time.time()
        X_np = np.asarray(X, dtype=float)
        y_np = np.asarray(y)
        p = X_np.shape[1]
        self.n_features = p

        rng = np.random.RandomState(self.random_state)
        util = SubsetUtility(
            X_np,
            y_np,
            task=self.task,
            mode=self.utility_mode,
            ebic_gamma=self.ebic_gamma,
            estimator_C=self.estimator_C,
            random_state=self.random_state,
        )

        # Default dimension-scaled within-episode patience unless explicitly disabled (None) or set
        if self.within_episode_patience is None:
            # Distinguish explicit disable vs default auto-scale via sentinel -1
            H_eff = max(5, int(np.ceil(np.sqrt(p) / 2.0)))
        elif self.within_episode_patience < 0:
            H_eff = None  # Explicitly disabled (for No-ES / Across-Only ablations)
        else:
            H_eff = int(self.within_episode_patience)

        W_eff = self.lookahead_window if self.credit_mode == "counterfactual" else 1

        alpha = np.full(p, float(self.beta_prior[0]), dtype=float)
        beta = np.full(p, float(self.beta_prior[1]), dtype=float)
        pulls = np.zeros(p, dtype=int)
        V: dict[Tuple[int, ...], float] = {}
        visits: dict[Tuple[int, ...], int] = {}

        prev_sel: set[int] = set()
        no_change = 0
        episodes_run = 0
        total_steps = 0
        global_best_key: Tuple[int, ...] = ()
        global_best_perf = 0.0

        cov_ep_cap = max(
            50,
            int(p * max(self.min_coverage_pulls, 1) / max(H_eff if H_eff else 10, 1)),
        )

        iterator = tqdm(range(self.n_episodes), desc="CATS 2.0", disable=not verbose)
        for ep in iterator:
            episodes_run += 1
            commit_key: Tuple[int, ...] = ()
            commit_perf = 0.0
            tent_buffer: list[int] = []

            avail = list(range(p))
            rng.shuffle(avail)

            accepted_states: list[Tuple[int, ...]] = []
            accepted_actions: list[int] = []
            accepted_rewards: list[float] = []
            accepted_next_states: list[Tuple[int, ...]] = []
            rejected_actions: list[int] = []

            no_impr_steps = 0
            max_st = min(self.max_episode_steps, p)
            ep_steps = 0

            while avail and len(commit_key) < max_st:
                if H_eff is not None and no_impr_steps >= H_eff:
                    break
                if H_eff is None and ep_steps >= max_st:
                    break

                # Value-Guided Thompson Sampling
                samples = rng.beta(alpha[avail], beta[avail])
                if self.min_coverage_pulls > 0 and ep < cov_ep_cap:
                    unseen = pulls[avail] < self.min_coverage_pulls
                    if np.any(unseen):
                        samples[unseen] = np.maximum(
                            samples[unseen],
                            rng.uniform(0.45, 0.75, size=int(np.sum(unseen))),
                        )

                if (
                    self.q_blend > 0.0
                    and len(tent_buffer) == 0
                    and visits.get(commit_key, 0) > 0
                ):
                    bonuses = np.zeros(len(avail), dtype=float)
                    has_v = False
                    for idx_loc, f_cand in enumerate(avail):
                        nxt_k = tuple(sorted(commit_key + (f_cand,)))
                        if nxt_k in util.cache:
                            q_est = (util.cache[nxt_k] - commit_perf) + self.gamma * V.get(
                                nxt_k, 0.0
                            )
                            if q_est != 0.0:
                                bonuses[idx_loc] = q_est
                                has_v = True
                    if has_v:
                        q_prob = 1.0 / (
                            1.0 + np.exp(-5.0 * np.clip(bonuses, -10.0, 10.0))
                        )
                        mask = bonuses != 0.0
                        samples[mask] = (
                            (1.0 - self.q_blend) * samples[mask]
                            + self.q_blend * q_prob[mask]
                        )

                loc = int(np.argmax(samples))
                f = avail.pop(loc)
                pulls[f] += 1
                ep_steps += 1
                total_steps += 1

                # (1) Clean direct marginal transition from commit_key
                direct_key = tuple(sorted(commit_key + (f,)))
                direct_perf = util.eval_subset(direct_key)

                if direct_perf > commit_perf:
                    # Flush any un-committed tentative features cleanly
                    if tent_buffer:
                        rejected_actions.extend(tent_buffer)
                        tent_buffer = []
                    rew = direct_perf - commit_perf
                    accepted_states.append(commit_key)
                    accepted_actions.append(f)
                    accepted_rewards.append(rew)
                    accepted_next_states.append(direct_key)
                    commit_key = direct_key
                    commit_perf = direct_perf
                    no_impr_steps = 0
                    continue

                # (2) Bounded speculative synergy lookahead (for pure interactions / XOR)
                synergy_found = False
                if (
                    W_eff > 1
                    and len(tent_buffer) > 0
                    and len(commit_key) + len(tent_buffer) + 1 <= 10
                ):
                    syn_key = tuple(sorted(commit_key + tuple(tent_buffer) + (f,)))
                    syn_perf = util.eval_subset(syn_key)
                    if syn_perf > commit_perf:
                        new_key = syn_key
                        new_perf = syn_perf
                        for g in list(tent_buffer):
                            if g in new_key:
                                minus_k = tuple(x for x in new_key if x != g)
                                minus_p = util.eval_subset(minus_k)
                                if minus_p >= new_perf:
                                    new_key = minus_k
                                    new_perf = minus_p
                                    rejected_actions.append(g)
                        rew = new_perf - commit_perf
                        accepted_states.append(commit_key)
                        accepted_actions.append(f)
                        accepted_rewards.append(rew)
                        accepted_next_states.append(new_key)
                        commit_key = new_key
                        commit_perf = new_perf
                        tent_buffer = []
                        no_impr_steps = 0
                        synergy_found = True

                if not synergy_found:
                    no_impr_steps += 1
                    if (
                        W_eff > 1
                        and len(tent_buffer) + 1 < W_eff
                        and len(commit_key) + len(tent_buffer) + 1 <= 10
                    ):
                        tent_buffer.append(f)
                    else:
                        rejected_actions.extend(tent_buffer)
                        rejected_actions.append(f)
                        tent_buffer = []

            if tent_buffer:
                rejected_actions.extend(tent_buffer)

            if commit_perf > global_best_perf:
                global_best_perf = commit_perf
                global_best_key = commit_key

            # Backward episodic TD value update with terminal V(s_L) = 0 (zero double counting)
            G_ret = 0.0
            for t in range(len(accepted_actions) - 1, -1, -1):
                s_t = accepted_states[t]
                G_ret = accepted_rewards[t] + self.gamma * G_ret
                V[s_t] = (1.0 - self.alpha_td) * V.get(s_t, 0.0) + self.alpha_td * G_ret
                visits[s_t] = visits.get(s_t, 0) + 1

            # Posterior Beta-Bernoulli updates
            for f in rejected_actions:
                beta[f] += 1.0

            if self.credit_mode == "counterfactual":
                # Non-collapsing counterfactual LOO advantage on clean terminal subset
                for f in list(commit_key):
                    minus_k = tuple(x for x in commit_key if x != f)
                    adv_cf = commit_perf - util.eval_subset(minus_k)
                    if adv_cf > 0.0:
                        alpha[f] += 1.0
                    else:
                        beta[f] += 1.0
            elif self.credit_mode == "immediate":
                for f in commit_key:
                    alpha[f] += 1.0
            else:  # legacy td_error (for ablation comparison)
                for t, f in enumerate(accepted_actions):
                    s_t = accepted_states[t]
                    s_n = accepted_next_states[t]
                    adv_td = accepted_rewards[t] + self.gamma * V.get(s_n, 0.0) - V.get(s_t, 0.0)
                    if adv_td > 0.0:
                        alpha[f] += 1.0
                    else:
                        beta[f] += 1.0

            # Coverage-aware across-episode stability early stopping
            theta = alpha / (alpha + beta)
            sel = set(np.where(theta > 0.5)[0].tolist())
            covered = (self.min_coverage_pulls == 0) or bool(
                np.all(pulls >= self.min_coverage_pulls)
            )
            if covered and sel == prev_sel and len(sel) > 0:
                no_change += 1
            else:
                prev_sel = sel
                no_change = 0

            if (
                self.early_stopping_patience is not None
                and no_change >= self.early_stopping_patience
            ):
                break

        self.alpha_ = alpha
        self.beta_ = beta
        self.theta_ = alpha / (alpha + beta)
        self.pulls_ = pulls
        self.episodes_run_ = episodes_run
        self.n_total_steps_ = total_steps
        self.n_unique_evals_ = util.n_unique_evals
        self.best_subset_ = global_best_key
        self.best_utility_ = global_best_perf
        self.elapsed_ = time.time() - t0
        return self

    def fit_predict(self, X, y, verbose: bool = False) -> dict:
        self.fit(X, y, verbose=verbose)
        return {
            "theta": self.theta_,
            "alpha": self.alpha_,
            "beta": self.beta_,
            "pulls": self.pulls_,
            "selected_features": self.get_selected_features(),
            "best_subset": list(self.best_subset_),
            "time": self.elapsed_,
            "episodes_run": self.episodes_run_,
            "n_unique_evals": self.n_unique_evals_,
            "n_total_steps": self.n_total_steps_,
        }

    def get_selected_features(self, threshold: float = 0.5) -> list[int]:
        if self.theta_ is None:
            raise RuntimeError("Call fit() before get_selected_features().")
        return np.where(self.theta_ > threshold)[0].tolist()


# Backward-compatible alias
AGTSSelector = CATSSelector
