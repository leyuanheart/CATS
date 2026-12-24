"""CATS: Counterfactual Advantage-Guided Thompson Sampling for High-Dimensional Feature Selection."""

from .baselines import (
    run_fstd_fixed,
    run_fuse,
    run_lasso_or_l1_logistic,
    run_r_bart_sslasso,
    run_random_forest,
    run_rs_greedy_h,
    run_tvs_rf,
)
from .datasets import (
    generate_binary_d4,
    generate_composite_proxy_d7,
    generate_friedman_d3,
    generate_liang_d1,
    generate_multiclass_d2,
    generate_pure_xor_d6,
    generate_redundant_friedman_d5,
    load_lsvt_voice,
    load_lsvt_voice_with_groups,
    load_madelon,
    load_pah,
    load_tecator,
)
from .metrics import evaluate_selected_set, evaluate_selection
from .selectors import CATSSelector
from .utility import SubsetUtility

__version__ = "1.0.0"
__all__ = [
    "CATSSelector",
    "SubsetUtility",
    "evaluate_selection",
    "evaluate_selected_set",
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
    "run_fstd_fixed",
    "run_fuse",
    "run_rs_greedy_h",
    "run_tvs_rf",
    "run_lasso_or_l1_logistic",
    "run_random_forest",
    "run_r_bart_sslasso",
    "__version__",
]
