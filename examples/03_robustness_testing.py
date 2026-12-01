"""Example C: Model robustness testing across controlled perturbation scenarios."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import metriva
from metriva.robustness import PerturbationStrategy, RobustnessConfig


def main() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(100, 3))
    y = (2.0 * X[:, 0] - X[:, 1] > 0.0).astype(int)
    model = RandomForestClassifier(n_estimators=20, random_state=11).fit(X, y)

    cfg = RobustnessConfig(
        scenarios=[
            PerturbationStrategy.GAUSSIAN_NOISE,
            PerturbationStrategy.SMALL_VARIATION,
            PerturbationStrategy.SCALING_VARIATION,
        ],
        intensities=[0.05, 0.20],
        random_seed=42,
    )
    result = metriva.run_robustness_test(
        model,
        X,
        y,
        task_type="binary_classification",
        primary_metric="accuracy",
        config=cfg,
    )
    print(result.summary())
    print("Most sensitive features:", result.perturbation_report.most_sensitive_features)


if __name__ == "__main__":
    main()
