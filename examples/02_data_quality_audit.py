"""Example B: Non-mutating data quality & data leakage auditing."""

from __future__ import annotations

import numpy as np

import metriva


def main() -> None:
    rng = np.random.default_rng(7)
    n = 80
    signal = rng.normal(0.0, 1.0, size=n)
    feature_noise = rng.normal(5.0, 2.0, size=n)
    # Deliberately introduce one target-leaking surrogate column and some missing values
    target = (signal > 0.0).astype(int)
    leaked_proxy = target.astype(float)
    feature_noise[:12] = np.nan

    X = np.column_stack([signal, feature_noise, leaked_proxy])
    result = metriva.audit_data_quality(
        X,
        target=target,
        feature_names=["signal", "noisy_measurement", "post_outcome_proxy"],
        task_type="binary_classification",
    )
    print(result.summary())
    print("Leakage findings:", [f.title for f in result.leakage.findings])


if __name__ == "__main__":
    main()
