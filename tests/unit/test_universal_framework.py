"""Comprehensive deterministic unit and integration tests for Phase 14 Universal Framework."""

from __future__ import annotations

import builtins
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline

import metriva
from metriva.adapters import (
    CustomModelAdapter,
    DetectionAnnotation,
    adapt_domain_inputs,
    inspect_image_file_header,
)
from metriva.ai import ImprovementAdvisorEngine, ModelHealthEngine
from metriva.core.enums import ModelDomain, SeverityLevel, TaskType
from metriva.core.models import EvaluationConfig
from metriva.core.validation import normalize_model_domain, normalize_task_type
from metriva.evaluation import EvaluationEngine
from metriva.reporting import ReportBuilder, export_report
from metriva.sdk import (
    AdversarialBudgetError,
    AdversarialTestConfig,
    MetrivaClient,
    NLPAuditConfig,
    TestRegime,
    TimeSeriesAuditConfig,
    UniversalAuditConfig,
    VisionAuditConfig,
    audit_model,
    audit_universal_domain,
    load_model,
    run_adversarial_test,
    to_json,
)
from metriva.universal import (
    analyze_sentiment_or_text_errors,
    apply_image_perturbation,
    apply_text_perturbation,
    apply_time_series_perturbation,
    audit_image_data_quality,
    audit_text_data_quality,
    audit_time_series_quality,
    compute_iou,
    evaluate_object_detection,
    evaluate_time_series_anomaly,
)
from metriva.universal import test_image_robustness as run_image_robustness_check
from metriva.universal import test_text_robustness as run_text_robustness_check
from metriva.universal import test_time_series_robustness as run_ts_robustness_check


def _write_minimal_png(
    path: Path,
    width: int = 8,
    height: int = 8,
    color: tuple[int, int, int] = (20, 40, 200),
) -> None:
    """Write a valid RGB PNG file using pure stdlib without requiring Pillow."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    raw_rows = b"".join(
        b"\x00" + bytes(color) * width for _ in range(height)
    )
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


class _DummyImageClassifier:
    """Deterministic brightness/channel-based image classifier callable."""

    def predict(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        means = arr.reshape(arr.shape[0], -1).mean(axis=1)
        return (means > 100.0).astype(int)

    def predict_proba(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        means = arr.reshape(arr.shape[0], -1).mean(axis=1)
        p1 = np.clip(means / 255.0, 0.01, 0.99)
        return np.column_stack([1.0 - p1, p1])


class _DummyThreeClassImageClassifier:
    """Deterministic 3-class brightness classifier for multiclass + top-k + ROC-AUC."""

    def predict(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        means = arr.reshape(arr.shape[0], -1).mean(axis=1)
        out = np.zeros(len(means), dtype=int)
        out[means >= 90.0] = 1
        out[means >= 170.0] = 2
        return out

    def predict_proba(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        means = arr.reshape(arr.shape[0], -1).mean(axis=1)
        probs = []
        for m in means:
            centers = np.array([40.0, 120.0, 200.0])
            logits = -np.abs(m - centers) / 30.0
            exps = np.exp(logits - np.max(logits))
            probs.append(exps / np.sum(exps))
        return np.asarray(probs, dtype=float)


class _StaticDetectionAdapter:
    """Deterministic callable returning fixed bounding-box predictions."""

    def __init__(self, preds: list[dict[str, Any]]) -> None:
        self._preds = preds

    def predict(self, X: Any) -> list[dict[str, Any]]:
        n = len(X)
        return list(self._preds[:n])


class _DummyAnomalyDetector:
    """Threshold-based deterministic anomaly detector."""

    def __init__(self, threshold: float = 3.0) -> None:
        self._threshold = threshold

    def predict(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        vals = arr if arr.ndim == 1 else arr[:, 0]
        return (vals > self._threshold).astype(int)


def _make_synthetic_image_batch(n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    imgs = []
    labels = []
    for idx in range(n):
        lbl = idx % 2
        base_val = 40 if lbl == 0 else 180
        img = np.clip(
            base_val + rng.normal(0.0, 10.0, size=(8, 8, 3)), 0, 255
        ).astype(np.uint8)
        imgs.append(img)
        labels.append(lbl)
    return np.stack(imgs, axis=0), np.asarray(labels, dtype=int)


def _make_nlp_data() -> tuple[list[str], np.ndarray]:
    texts = [
        "good fast product loved every minute",
        "excellent happy service works fast",
        "great reliable tool happy user",
        "good quality clean design fast shipping",
        "excellent build love this item",
        "great smooth performance very happy",
        "bad slow broken on arrival",
        "terrible poor support hate this",
        "awful slow crash every time",
        "bad quality poor value hate it",
        "terrible experience broken and slow",
        "poor design awful battery life",
    ]
    y = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    return texts, y


# ---------------------------------------------------------------------------
# 1. Core Domain Enums, Normalization & Input Adapters
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_domain_and_task_aliases_and_backward_compatibility() -> None:
    assert normalize_model_domain("vision") == ModelDomain.VISION
    assert normalize_model_domain("cv") == ModelDomain.VISION
    assert normalize_model_domain("nlp") == ModelDomain.NLP
    assert normalize_model_domain("time_series") == ModelDomain.TIME_SERIES
    assert normalize_model_domain("tabular") == ModelDomain.TABULAR

    assert normalize_task_type("classification") == TaskType.BINARY_CLASSIFICATION
    assert normalize_task_type("image_classification") == TaskType.IMAGE_CLASSIFICATION
    assert normalize_task_type("object_detection") == TaskType.OBJECT_DETECTION
    assert normalize_task_type("text_classification") == TaskType.TEXT_CLASSIFICATION
    assert normalize_task_type("sentiment_analysis") == TaskType.SENTIMENT_ANALYSIS
    assert normalize_task_type("forecasting") == TaskType.TIME_SERIES_FORECASTING
    assert normalize_task_type("anomaly_detection") == TaskType.TIME_SERIES_ANOMALY_DETECTION


@pytest.mark.unit
def test_input_adapters_detect_vision_nlp_and_time_series_contracts(tmp_path: Path) -> None:
    X_img, _ = _make_synthetic_image_batch(4)
    v_dom, v_contract, _ = adapt_domain_inputs(X_img, domain=ModelDomain.VISION)
    assert v_dom == ModelDomain.VISION
    assert v_contract.layout == "NHWC"
    assert v_contract.sample_count == 4

    n_dom, n_contract, _ = adapt_domain_inputs(
        ["hello world", "good service"], domain=ModelDomain.NLP
    )
    assert n_dom == ModelDomain.NLP
    assert n_contract.input_kind == "raw_text"
    assert n_contract.sample_count == 2

    ts_idx = pd.date_range("2025-01-01", periods=6, freq="h")
    df_ts = pd.DataFrame({"timestamp": ts_idx, "lag1": np.arange(6, dtype=float)})
    t_dom, t_contract, _ = adapt_domain_inputs(
        df_ts, domain=ModelDomain.TIME_SERIES, timestamp_column="timestamp"
    )
    assert t_dom == ModelDomain.TIME_SERIES
    assert t_contract.observation_count == 6
    assert t_contract.timestamps_present is True


# ---------------------------------------------------------------------------
# 2. Computer Vision: Classification, Data Quality, Robustness, Detection
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_vision_image_classification_top_k_and_roc_auc() -> None:
    X_img, y_img = _make_synthetic_image_batch(16)
    res_bin = audit_universal_domain(
        CustomModelAdapter(_DummyImageClassifier()),
        X_img,
        y_img,
        domain=ModelDomain.VISION,
        task_type=TaskType.IMAGE_CLASSIFICATION,
        additional_metrics=["roc_auc", "f1_macro"],
        config=UniversalAuditConfig(include_robustness=False),
    )
    assert res_bin.domain == ModelDomain.VISION
    assert res_bin.evaluation is not None
    assert res_bin.evaluation.metrics["accuracy"] >= 0.9
    assert "roc_auc" in res_bin.evaluation.metrics

    # 3-class top-k & ROC-AUC OvR check
    imgs_3 = np.stack(
        [np.full((8, 8, 3), c, dtype=np.uint8) for c in (40, 120, 200, 40, 120, 200)],
        axis=0,
    )
    y_3 = np.array([0, 1, 2, 0, 1, 2], dtype=int)
    res_mc = audit_universal_domain(
        CustomModelAdapter(_DummyThreeClassImageClassifier()),
        imgs_3,
        y_3,
        domain=ModelDomain.VISION,
        task_type=TaskType.IMAGE_CLASSIFICATION,
        evaluation_config=EvaluationConfig(
            task_type=TaskType.IMAGE_CLASSIFICATION,
            primary_metric="accuracy",
            additional_metrics=["roc_auc", "top_k_accuracy"],
            evaluation_options={"top_k": 2},
        ),
        config=UniversalAuditConfig(include_robustness=False),
    )
    assert res_mc.evaluation is not None
    assert res_mc.evaluation.metrics["top_k_accuracy"] == pytest.approx(1.0)
    assert res_mc.evaluation.metrics["roc_auc"] >= 0.99


@pytest.mark.unit
def test_vision_image_quality_files_channels_duplicates_and_bboxes(tmp_path: Path) -> None:
    valid_a = tmp_path / "a.png"
    valid_b = tmp_path / "b.png"
    corrupt = tmp_path / "bad.png"
    unsupported = tmp_path / "doc.txt"
    missing = tmp_path / "missing.png"

    _write_minimal_png(valid_a, width=8, height=8, color=(10, 20, 30))
    _write_minimal_png(valid_b, width=8, height=8, color=(10, 20, 30))
    corrupt.write_bytes(b"\x89PNG\r\n\x1a\nbadbytes")
    unsupported.write_text("not an image", encoding="utf-8")

    # Verify non-Pillow PNG header inspection works directly
    dims, err = inspect_image_file_header(valid_a)
    assert err is None
    assert dims == (8, 8, 3)

    annotations = [
        {"boxes": [[1, 1, 5, 5]], "labels": ["cat"]},
        {"boxes": [[10, 2, 12, 6]], "labels": ["dog"]},  # x2=12 > width=8 -> invalid
        {"boxes": [], "labels": []},  # empty annotation
        {"boxes": [[3, 3, 2, 4]], "labels": ["bad_coords"]},  # x2 <= x1 -> invalid
        {"boxes": [[0, 0, 2, 2]], "labels": ["cat"]},
    ]
    dq, contract = audit_image_data_quality(
        [valid_a, valid_b, corrupt, unsupported, missing],
        y=["cat", "cat", "cat", "dog", "dog"],
        annotations=annotations,
    )
    assert dq.valid_image_count == 2
    assert dq.missing_file_count == 1
    assert dq.corrupted_image_count == 1
    assert dq.unsupported_format_count == 1
    assert dq.duplicate_image_count == 1
    assert dq.empty_annotation_count >= 1
    assert dq.invalid_bbox_count >= 2
    assert len(contract.valid_indices) == 2

    # Mixed channel consistency on NumPy image list
    ch_dq, _ = audit_image_data_quality(
        [np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((8, 8, 1), dtype=np.uint8)]
    )
    assert ch_dq.channel_inconsistency_detected is True
    assert ch_dq.unique_channel_counts == [1, 3]


@pytest.mark.unit
def test_vision_image_robustness_non_mutating_and_missing_pillow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X_img, y_img = _make_synthetic_image_batch(10)
    X_orig = X_img.copy()
    adapter = CustomModelAdapter(_DummyImageClassifier())

    # Simulate missing Pillow cleanly
    real_find_spec = __import__("importlib").util.find_spec

    def _fake_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("PIL"):
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr("importlib.util.find_spec", _fake_find_spec)

    # Non-mutating check
    pert_bright, _, err = apply_image_perturbation(X_img, strategy="brightness", intensity=0.2)
    assert err is None and pert_bright is not None
    assert np.array_equal(X_img, X_orig)

    # Compression returns clear unsupported_reason when Pillow unavailable
    scenarios = run_image_robustness_check(
        adapter,
        X_img,
        y_img,
        baseline_metric_value=1.0,
        baseline_predictions=np.asarray(adapter.predict(X_img)),
        metric_fn=lambda yt, yp: float(np.mean(yt == yp)),
        config=VisionAuditConfig(
            robustness_strategies=[
                "brightness",
                "gaussian_noise",
                "blur",
                "compression_artifacts",
            ]
        ),
    )
    by_name = {s.strategy: s for s in scenarios}
    assert by_name["brightness"].executed is True
    assert by_name["gaussian_noise"].executed is True
    assert by_name["blur"].executed is True
    assert by_name["compression_artifacts"].executed is False
    assert by_name["compression_artifacts"].unsupported_reason is not None


@pytest.mark.unit
def test_vision_object_detection_iou_ap_and_map() -> None:
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
    assert compute_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50.0 / 150.0, rel=1e-4)

    gt = [
        DetectionAnnotation(boxes=[[0, 0, 10, 10], [20, 20, 30, 30]], labels=["car", "person"]),
        DetectionAnnotation(boxes=[[2, 2, 12, 12]], labels=["car"]),
    ]
    preds = [
        {
            "boxes": [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]],
            "labels": ["car", "person", "car"],
            "scores": [0.95, 0.9, 0.85],  # 0.85 is a high-conf FP
        },
        {
            "boxes": [[2, 2, 12, 12]],
            "labels": ["car"],
            "scores": [0.92],
        },
    ]
    det_report = evaluate_object_detection(gt, preds, iou_threshold=0.5)
    assert det_report.true_positives == 3
    assert det_report.false_positives == 1
    assert det_report.false_negatives == 0
    assert det_report.high_confidence_fp_count == 1
    assert det_report.recall == pytest.approx(1.0)
    assert det_report.precision == pytest.approx(0.75)
    assert det_report.map_50 == pytest.approx(det_report.map)
    assert "car" in det_report.per_class and "person" in det_report.per_class

    # Integration through UniversalAuditEngine
    res = audit_universal_domain(
        CustomModelAdapter(_StaticDetectionAdapter(preds)),
        np.zeros((2, 64, 64, 3), dtype=np.uint8),
        domain=ModelDomain.VISION,
        task_type=TaskType.OBJECT_DETECTION,
        annotations=gt,
        config=UniversalAuditConfig(include_robustness=False),
    )
    assert res.object_detection is not None
    assert res.object_detection.map > 0.8


# ---------------------------------------------------------------------------
# 3. NLP: Classification, Sentiment Errors, Data Quality, Robustness
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_nlp_classification_sentiment_errors_and_quality() -> None:
    texts, y = _make_nlp_data()
    pipe = make_pipeline(CountVectorizer(), LogisticRegression(random_state=42))
    pipe.fit(texts, y)

    test_texts = [
        "good service happy",
        "",  # empty text
        "bad broken slow",
        "good service happy",  # duplicate inside batch AND matches index 0
    ]
    test_y = np.array([1, 0, 0, 1])

    res = audit_universal_domain(
        pipe,
        texts,
        y,
        domain=ModelDomain.NLP,
        task_type=TaskType.SENTIMENT_ANALYSIS,
        test_X=test_texts,
        test_y=test_y,
    )
    assert res.domain == ModelDomain.NLP
    assert res.evaluation is not None
    assert res.sentiment_analysis is not None
    assert res.text_quality is not None
    assert "0" in res.sentiment_analysis.per_class_metrics
    assert res.sentiment_analysis.mean_confidence is not None

    # Direct Text Quality leakage + encoding/empty/outlier checks
    dirty = [
        "normal review",
        "normal review",
        "",
        None,
        "bad\ufffdchar",
        "very " + ("long " * 40) + "review",
    ]
    tq, _ = audit_text_data_quality(
        dirty,
        y=[0, 0, 1, 1, 0, 1],
        test_X=["normal review", "unseen text"],
    )
    assert tq.empty_text_count >= 1
    assert tq.missing_text_count == 1
    assert tq.duplicate_text_count == 1
    assert tq.invalid_encoding_count == 1
    assert tq.train_test_overlap_count == 1
    assert len(tq.length_outlier_indices) >= 1

    sa = analyze_sentiment_or_text_errors(
        np.array(["neg", "pos", "pos", "neg"]),
        np.array(["neg", "neg", "pos", "neg"]),
        y_proba=np.array([[0.9, 0.1], [0.55, 0.45], [0.2, 0.8], [0.85, 0.15]]),
        low_confidence_threshold=0.6,
    )
    assert sa.error_breakdown == {"pos->neg": 1}
    assert sa.low_confidence_rate == pytest.approx(0.25)


@pytest.mark.unit
def test_nlp_robustness_distinguishes_meaning_preserving_and_works_without_nltk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    texts, y = _make_nlp_data()
    pipe = make_pipeline(CountVectorizer(), LogisticRegression(random_state=42)).fit(texts, y)
    adapter = load_model(pipe)

    real_import = builtins.__import__

    def _no_nltk(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "nltk" or name.startswith("nltk."):
            raise ImportError("nltk disabled")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_nltk)

    pert_case, _, is_mp, err = apply_text_perturbation(texts, strategy="case_change", seed=42)
    assert err is None and pert_case is not None
    assert is_mp is True
    assert pert_case[0] != texts[0]

    scenarios = run_text_robustness_check(
        adapter,
        texts,
        y,
        baseline_metric_value=1.0,
        baseline_predictions=np.asarray(adapter.predict(texts)),
        metric_fn=lambda yt, yp: float(np.mean(yt == yp)),
        config=NLPAuditConfig(),
    )
    by_strat = {s.strategy: s for s in scenarios}
    assert by_strat["case_change"].meaning_preserving is True
    assert by_strat["whitespace_change"].meaning_preserving is True
    assert by_strat["punctuation_change"].meaning_preserving is True
    assert by_strat["token_synonym_swap"].meaning_preserving is True
    assert by_strat["character_noise"].meaning_preserving is False
    assert by_strat["typo_noise"].meaning_preserving is False
    assert by_strat["length_variation"].meaning_preserving is False
    assert all(s.executed for s in scenarios)


# ---------------------------------------------------------------------------
# 4. Time Series: Forecasting, Quality & Leakage, Robustness, Anomaly
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_time_series_forecasting_bias_mase_and_quality_leakage() -> None:
    rng = np.random.default_rng(7)
    n = 40
    t = np.arange(n, dtype=float)
    y_ts = 2.0 * t + rng.normal(0.0, 0.2, size=n)
    X_ts = np.column_stack([t, np.sin(t)])
    ts_train = pd.date_range("2025-01-01", periods=n, freq="h")

    model = Ridge(random_state=42).fit(X_ts[:30], y_ts[:30])
    # Evaluate on future holdout (preserving temporal ordering)
    res = audit_universal_domain(
        model,
        X_ts[:30],
        y_ts[:30],
        test_X=X_ts[30:],
        test_y=y_ts[30:],
        timestamps=ts_train[:30],
        test_timestamps=ts_train[30:],
        domain=ModelDomain.TIME_SERIES,
        task_type=TaskType.TIME_SERIES_FORECASTING,
    )
    assert res.evaluation is not None
    assert "mae" in res.evaluation.metrics
    assert "forecast_bias" in res.evaluation.metrics
    assert res.time_series_quality is not None
    assert res.time_series_quality.future_leakage_suspected is False

    # Out-of-order, duplicate, gap, missing, and future leakage checks
    bad_ts = [
        "2025-01-01T00:00:00Z",
        "2025-01-01T01:00:00Z",
        "2025-01-01T02:00:00Z",
        "2025-01-01T01:30:00Z",  # out of order
        "2025-01-01T01:30:00Z",  # duplicate
        "2025-01-01T12:00:00Z",  # large gap (10.5h vs median ~1h)
        None,  # missing timestamp
    ]
    bad_X = np.array([[1.0], [2.0], [np.nan], [3.0], [4.0], [5.0], [6.0]])
    ts_q = audit_time_series_quality(
        bad_X,
        timestamps=bad_ts,
        test_timestamps=["2025-01-01T01:45:00Z", "2025-01-02T00:00:00Z"],
        config=TimeSeriesAuditConfig(gap_multiplier=2.0),
    )
    assert ts_q.missing_value_count == 1
    assert ts_q.missing_timestamp_count == 1
    assert ts_q.out_of_order_count >= 1
    assert ts_q.duplicate_timestamp_count >= 1
    assert ts_q.gap_count >= 1
    assert ts_q.future_leakage_suspected is True


@pytest.mark.unit
def test_time_series_robustness_preserves_order_and_anomaly_metrics() -> None:
    # Anomaly detection with event delay
    y_true = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0])
    # FP at 5, delay 1 on event1, delay 0 on event2
    y_pred = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 0])
    anom = evaluate_time_series_anomaly(y_true, y_pred)
    assert anom.true_anomaly_events == 2
    assert anom.detected_anomaly_events == 2
    assert anom.mean_detection_delay_steps == pytest.approx(0.5)
    assert anom.false_positive_rate > 0.0
    assert 0.0 < anom.f1 <= 1.0

    # Preserves row count & chronological structure across scenarios
    X_seq = np.column_stack(
        [np.linspace(0, 5, 20), np.linspace(1, 6, 20), np.ones(20), np.arange(20) * 0.1]
    )
    X_orig = X_seq.copy()
    pert_spike, params, err = apply_time_series_perturbation(
        X_seq, strategy="sudden_spikes", seed=9
    )
    assert err is None and pert_spike is not None
    assert params["preserves_temporal_order"] is True
    assert np.array_equal(X_seq, X_orig)

    adapter = CustomModelAdapter(_DummyAnomalyDetector(threshold=3.5))
    y_anom = (X_seq[:, 0] > 3.5).astype(int)
    scenarios = run_ts_robustness_check(
        adapter,
        X_seq,
        y_anom,
        baseline_metric_value=1.0,
        baseline_predictions=np.asarray(adapter.predict(X_seq)),
        metric_fn=lambda yt, yp: float(np.mean(yt == yp)),
    )
    assert len(scenarios) == 6
    assert all(s.executed for s in scenarios)
    assert all(s.regime == TestRegime.ORDINARY_ROBUSTNESS for s in scenarios)


# ---------------------------------------------------------------------------
# 5. Adversarial Testing (Bounded, Defensive, Explicit Non-Certification)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_adversarial_testing_budgets_reproducibility_and_non_certification() -> None:
    X_img, y_img = _make_synthetic_image_batch(10)
    X_orig = X_img.copy()
    adapter = CustomModelAdapter(_DummyImageClassifier())

    with pytest.raises(AdversarialBudgetError):
        run_adversarial_test(
            adapter,
            X_img,
            y_img,
            domain=ModelDomain.VISION,
            config=AdversarialTestConfig.model_construct(
                enabled=True, epsilon=0.0, max_char_edits=2, domain=ModelDomain.VISION
            ),
        )

    cfg = AdversarialTestConfig(
        enabled=True,
        regime=TestRegime.ADVERSARIAL_ROBUSTNESS,
        domain=ModelDomain.VISION,
        epsilon=0.08,
        random_seed=123,
    )
    r1 = run_adversarial_test(adapter, X_img, y_img, domain=ModelDomain.VISION, config=cfg)
    r2 = run_adversarial_test(adapter, X_img, y_img, domain=ModelDomain.VISION, config=cfg)

    assert np.array_equal(X_img, X_orig)
    assert r1.is_formal_certification is False
    assert r1.regime == TestRegime.ADVERSARIAL_ROBUSTNESS
    assert "non-certifying" in r1.certification_disclaimer.lower() or "empirical" in (
        r1.certification_disclaimer.lower()
    )
    assert r1.scenarios[0].degradation == r2.scenarios[0].degradation
    assert r1.scenarios[0].prediction_flip_rate == r2.scenarios[0].prediction_flip_rate

    # NLP adversarial character budget
    texts, y_txt = _make_nlp_data()
    pipe = make_pipeline(CountVectorizer(), LogisticRegression(random_state=42)).fit(texts, y_txt)
    nlp_adv = run_adversarial_test(
        pipe,
        texts,
        y_txt,
        domain=ModelDomain.NLP,
        max_char_edits=2,
        random_seed=42,
    )
    assert nlp_adv.is_formal_certification is False
    assert len(nlp_adv.scenarios) >= 1

    # JSON serialization round-trip
    raw_json = to_json(nlp_adv)
    assert "is_formal_certification" in raw_json


# ---------------------------------------------------------------------------
# 6. SDK, EvaluationEngine, Advisor, Health Score & Reporting Integration
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_end_to_end_sdk_advisor_health_and_reporting_universal(tmp_path: Path) -> None:
    X_img, y_img = _make_synthetic_image_batch(14)
    report = audit_model(
        CustomModelAdapter(_DummyImageClassifier()),
        X_img,
        y_img,
        task="image_classification",
        domain="vision",
        include_adversarial=True,
    )
    assert report.universal_domain is not None
    assert report.model_metadata.domain == ModelDomain.VISION
    assert report.health is not None
    assert report.health.overall_score is not None
    assert report.advisor is not None
    assert "universal" in report.advisor.analyzed_sources

    # Structured reporting + HTML/JSON export
    structured = ReportBuilder().build_audit_report(report)
    assert structured.executive_summary.domain == "vision"
    assert structured.universal["domain"] == "vision"

    html_out = tmp_path / "vision_audit.html"
    export_report(structured, output_format="html", output_path=html_out)
    html_text = html_out.read_text(encoding="utf-8")
    assert "Universal Domain Breakdown" in html_text
    assert "Formal Certification" in html_text


@pytest.mark.unit
def test_advisor_triggers_domain_quality_and_temporal_leakage_findings() -> None:
    ts_bad = ["2025-01-01T02:00:00Z", "2025-01-01T01:00:00Z", "2025-01-01T03:00:00Z"]
    X_bad = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    y_bad = np.array([1.0, 2.0, 3.0])
    reg = Ridge(random_state=42).fit(X_bad, y_bad)

    with MetrivaClient() as client:
        univ = client.audit_universal_domain(
            reg,
            X_bad,
            y_bad,
            domain="time_series",
            task_type="time_series_forecasting",
            timestamps=ts_bad,
            test_X=X_bad,
            test_y=y_bad,
            test_timestamps=[
                "2025-01-01T01:30:00Z",
                "2025-01-01T02:30:00Z",
                "2025-01-01T04:00:00Z",
            ],
        )
    advisor = ImprovementAdvisorEngine().advise(universal=univ)
    health = ModelHealthEngine().calculate(universal=univ, advisor_result=advisor)
    assert any(
        issue.severity in {SeverityLevel.HIGH, SeverityLevel.CRITICAL}
        for issue in advisor.issues
    )
    assert any(
        rec.rule_id == "ACT_FIX_TEMPORAL_ORDER_AND_LEAKAGE"
        for rec in advisor.recommendations
    )
    assert health.overall_score is not None


@pytest.mark.unit
def test_evaluation_engine_supports_time_series_forecasting_directly() -> None:
    X = np.column_stack([np.arange(10, dtype=float), np.ones(10)])
    y = 3.0 * X[:, 0] + 1.0
    reg = Ridge(random_state=42).fit(X, y)
    adapter = load_model(reg)
    res = EvaluationEngine().evaluate(
        adapter=adapter,
        X_test=X,
        y_test=y,
        config=EvaluationConfig(
            task_type=TaskType.TIME_SERIES_FORECASTING,
            primary_metric="mae",
            additional_metrics=["forecast_bias", "rmse"],
        ),
    )
    assert "forecast_bias" in res.metrics
    assert "mae" in res.metrics


@pytest.mark.unit
def test_tabular_backward_compatibility_and_top_level_exports() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    clf = LogisticRegression(random_state=42).fit(X, y)
    report = metriva.audit_model(clf, X, y, task_type="binary_classification")
    assert report.universal_domain is None
    assert report.model_metadata.domain == ModelDomain.TABULAR
    assert report.health is not None and report.health.overall_score is not None
    assert hasattr(metriva, "UniversalAuditEngine")
    assert hasattr(metriva, "run_adversarial_test")
    assert hasattr(metriva, "audit_universal_domain")
