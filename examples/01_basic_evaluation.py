"""Example A: Basic model evaluation using MetrivaClient."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from metriva import MetrivaClient


def main() -> None:
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 1.0, size=(120, 3))
    y_train = (X_train[:, 0] + 0.5 * X_train[:, 1] > 0.2).astype(int)

    X_test = rng.normal(0.0, 1.0, size=(60, 3))
    y_test = (X_test[:, 0] + 0.5 * X_test[:, 1] > 0.2).astype(int)

    model = LogisticRegression(random_state=42).fit(X_train, y_train)

    with MetrivaClient() as client:
        result = client.evaluate_model(
            model=model,
            X_test=X_test,
            y_test=y_test,
            task_type="binary_classification",
            primary_metric="accuracy",
            additional_metrics=["f1", "roc_auc", "brier_score"],
        )
        print(result.summary())
        print(result.to_json(indent=2))


if __name__ == "__main__":
    main()
