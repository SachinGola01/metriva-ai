"""Example D: Data, prediction, and concept drift detection."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

import metriva


def main() -> None:
    rng = np.random.default_rng(21)
    n = 120
    X_ref = rng.normal(0.0, 1.0, size=(n, 2))
    y_ref = (X_ref[:, 0] > 0.0).astype(int)
    model = LogisticRegression(random_state=21).fit(X_ref, y_ref)

    # Simulate covariate shift on feature 0 and label relationship shift
    X_cur = rng.normal(1.8, 1.0, size=(n, 2))
    y_cur = (X_cur[:, 0] < 1.5).astype(int)

    drift = metriva.detect_model_drift(
        X_ref,
        X_cur,
        model=model,
        y_reference=y_ref,
        y_current=y_cur,
        feature_names=["primary_signal", "stable_feature"],
        task_type="binary_classification",
        primary_metric="accuracy",
    )
    print(drift.summary())
    print("Drifted features:", drift.data_drift.drifted_features)


if __name__ == "__main__":
    main()
