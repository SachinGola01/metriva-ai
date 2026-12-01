"""Example F: End-to-end unified model auditing and advanced testing workflow."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from metriva import MetrivaClient, MetrivaConfig


def main() -> None:
    rng = np.random.default_rng(99)
    X_ref = rng.normal(0.0, 1.0, size=(100, 3))
    y_ref = (X_ref[:, 0] + 0.5 * X_ref[:, 1] > 0.3).astype(int)
    model = RandomForestClassifier(n_estimators=25, random_state=99).fit(X_ref, y_ref)

    X_cur = rng.normal(1.2, 1.0, size=(100, 3))
    y_cur = (X_cur[:, 0] + 0.5 * X_cur[:, 1] > 0.3).astype(int)

    core_cfg = MetrivaConfig()
    with MetrivaClient(config=core_cfg) as client:
        audit_report = client.audit_model(
            model,
            X_ref,
            y=y_ref,
            X_reference=X_ref,
            y_reference=y_ref,
            X_current=X_cur,
            y_current=y_cur,
            task_type="binary_classification",
            primary_metric="accuracy",
            additional_metrics=["f1"],
            feature_names=["f0", "f1", "f2"],
        )
        print(audit_report.summary())
        print("Canonical scores:", audit_report.scores)


if __name__ == "__main__":
    main()
