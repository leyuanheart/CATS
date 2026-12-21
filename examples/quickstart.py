"""Quickstart demonstration of CATS (Counterfactual Advantage-Guided Thompson Sampling)."""

from cats import (
    CATSSelector,
    evaluate_selected_set,
    generate_multiclass_d2,
    generate_redundant_friedman_d5,
)


def main() -> None:
    # 1. Nonlinear Regression with Strongly Collinear Proxies (Dataset 5, p=100)
    X_reg, y_reg, true_reg = generate_redundant_friedman_d5(n=250, p=100, seed=42)
    reg_selector = CATSSelector(
        n_features=X_reg.shape[1],
        task="regression",
        random_state=42,
    )
    res_reg = reg_selector.fit_predict(X_reg, y_reg)
    metrics_reg = evaluate_selected_set(res_reg["selected_features"], true_reg, p=X_reg.shape[1])
    print("=== Regression Demo (Redundant-Friedman with Collinear Proxies) ===")
    print(f"True support     : {true_reg}")
    print(f"Selected support : {res_reg['selected_features']}")
    print(
        f"Precision={metrics_reg['Precision']:.4f} | Recall={metrics_reg['Recall']:.4f} | "
        f"F1={metrics_reg['F1']:.4f} | Hamming={metrics_reg['Hamming']} | Time={res_reg['time']:.2f}s\n"
    )

    # 2. High-Dimensional Multi-Class Classification (Dataset 2, n=250, p=300, p > n)
    X_cls, y_cls, true_cls = generate_multiclass_d2(n=250, p=300, seed=42)
    cls_selector = CATSSelector(
        n_features=X_cls.shape[1],
        task="classification",
        random_state=42,
    )
    res_cls = cls_selector.fit_predict(X_cls, y_cls)
    metrics_cls = evaluate_selected_set(res_cls["selected_features"], true_cls, p=X_cls.shape[1])
    print("=== High-Dimensional Classification Demo (n=250, p=300, p > n) ===")
    print(f"True support     : {true_cls}")
    print(f"Selected support : {res_cls['selected_features']}")
    print(
        f"Precision={metrics_cls['Precision']:.4f} | Recall={metrics_cls['Recall']:.4f} | "
        f"F1={metrics_cls['F1']:.4f} | Hamming={metrics_cls['Hamming']} | Time={res_cls['time']:.2f}s"
    )


if __name__ == "__main__":
    main()
