"""Example E: Global permutation importance and local prediction explanations."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression

import metriva
from metriva.explainability import ExplainabilityConfig


def main() -> None:
    rng = np.random.default_rng(33)
    X = rng.normal(0.0, 1.0, size=(100, 3))
    y = 4.0 * X[:, 0] - 1.5 * X[:, 1] + 0.05 * rng.normal(size=100)
    model = LinearRegression().fit(X, y)

    explanation = metriva.explain_model(
        model,
        X,
        y=y,
        feature_names=["strong_driver", "secondary_driver", "noise"],
        task_type="regression",
        primary_metric="r2",
        config=ExplainabilityConfig(n_repeats=5, local_instance_indices=[0, 1], random_seed=42),
    )
    print(explanation.summary())
    for entry in explanation.global_importances:
        print(
            f"Rank {entry.rank}: {entry.feature} = {entry.importance:.4f} "
            f"[{entry.origin.value}/{entry.method}]"
        )


if __name__ == "__main__":
    main()
