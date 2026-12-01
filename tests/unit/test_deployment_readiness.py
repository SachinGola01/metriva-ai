"""Comprehensive Phase 13 unit & integration tests for Deployment Readiness Engine."""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import joblib
import numpy as np
import pytest
from pydantic import ValidationError as PydanticValidationError
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import metriva
from metriva.adapters import BaseModelAdapter, get_default_registry
from metriva.adapters.capabilities import ModelCapabilities
from metriva.benchmarking import BenchmarkConfig, BenchmarkEngine, ModelBenchmarkResult
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.models import ModelMetadata
from metriva.deployment import (
    CompatibilityStatus,
    ConcurrencyConfig,
    ConstraintStatus,
    DeploymentAssessmentError,
    DeploymentAssessmentResult,
    DeploymentConfig,
    DeploymentConstraints,
    DeploymentReadinessEngine,
    DeploymentThresholds,
    ReadinessStatus,
    SoftDeploymentPreferences,
)
from metriva.reporting import ReportingEngine, StructuredAuditReport
from metriva.sdk import MetrivaClient, assess_deployment, summarize_result, to_json


class _CustomTestAdapter(BaseModelAdapter):
    """Minimal deterministic custom adapter for controlled unit scenarios."""

    framework = FrameworkType.SCIKIT_LEARN
    adapter_name = "custom_test"

    def __init__(
        self,
        *,
        thread_safe: bool | None = True,
        fail_predict: bool = False,
        fail_batch_over: int | None = None,
        fail_every_other: bool = False,
        missing_pkgs: list[str] | None = None,
        model_path: str | None = None,
    ) -> None:
        super().__init__(model=object())
        self._thread_safe = thread_safe
        self._fail_predict = fail_predict
        self._fail_batch_over = fail_batch_over
        self._fail_every_other = fail_every_other
        self._missing_pkgs = list(missing_pkgs or [])
        self._model_path = model_path
        self._calls = 0

    def load_model(self, model_ref: Any = None) -> Any:
        return self.model

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        return False

    def predict(self, X: Any) -> np.ndarray[Any, Any]:
        self._calls += 1
        n = len(X)
        if self._fail_predict:
            raise RuntimeError("Synthetic prediction failure")
        if self._fail_batch_over is not None and n > self._fail_batch_over:
            raise RuntimeError(f"Batch size {n} exceeds limit {self._fail_batch_over}")
        if self._fail_every_other and self._calls % 2 == 0:
            raise RuntimeError("Intermittent prediction failure")
        return np.zeros(n, dtype=np.int64)

    def predict_proba(self, X: Any) -> np.ndarray[Any, Any] | None:
        return None

    def get_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            predict=True,
            predict_proba=False,
            batch_inference=True,
            custom_capabilities={"thread_safe": self._thread_safe},
        )

    def inspect_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_name="custom_test_model",
            framework=FrameworkType.SCIKIT_LEARN,
            task_type=TaskType.BINARY_CLASSIFICATION,
            model_path=self._model_path,
        )

    def missing_dependencies(self) -> list[str]:
        return list(self._missing_pkgs)


@pytest.fixture()
def sklearn_bundle(tmp_path: Path) -> tuple[LogisticRegression, np.ndarray[Any, Any], Path]:
    X, y = make_classification(
        n_samples=80,
        n_features=6,
        n_informative=4,
        random_state=42,
    )
    model = LogisticRegression(max_iter=300, random_state=42).fit(X, y)
    artifact = tmp_path / "logreg.joblib"
    joblib.dump(model, artifact)
    return model, X, artifact


@pytest.mark.unit
def test_latency_percentiles_warm_and_cold_start(
    sklearn_bundle: tuple[LogisticRegression, np.ndarray[Any, Any], Path],
) -> None:
    """Verify monotonic latency stats, P50/P90/P95, cold-start, and P99 gating at 20 iters."""
    model, X, artifact = sklearn_bundle
    adapter = get_default_registry().get_adapter(model)

    cfg_short = DeploymentConfig(
        warmup_iterations=2,
        measured_iterations=10,
        single_sample_iterations=10,
        batch_sizes=[1, 8, 16],
        measure_cold_start=True,
    )
    res_short = DeploymentReadinessEngine().assess(
        adapter,
        X,
        config=cfg_short,
        artifact_path=artifact,
    )
    assert res_short.latency.executed is True
    assert not res_short.latency.failed
    ss_short = res_short.latency.single_sample
    assert ss_short is not None
    assert ss_short.p50_ms is not None
    assert ss_short.p90_ms is not None
    assert ss_short.p95_ms is not None
    assert ss_short.p99_ms is None
    assert res_short.latency.cold_start_ms is not None
    assert res_short.latency.warm_single_mean_ms == ss_short.mean_ms

    cfg_long = DeploymentConfig(
        warmup_iterations=2,
        measured_iterations=22,
        single_sample_iterations=22,
        batch_sizes=[1, 8],
    )
    res_long = DeploymentReadinessEngine().assess(adapter, X, config=cfg_long)
    ss_long = res_long.latency.single_sample
    assert ss_long is not None
    assert ss_long.p99_ms is not None
    assert math.isfinite(ss_long.p99_ms)


@pytest.mark.unit
def test_throughput_batch_sweep_and_partial_failure_isolation() -> None:
    """Verify throughput stats, optimal batch selection, and isolation of failing batch sizes."""
    X = np.ones((40, 4), dtype=np.float64)
    adapter = _CustomTestAdapter(fail_batch_over=16)
    cfg = DeploymentConfig(
        warmup_iterations=1,
        measured_iterations=4,
        single_sample_iterations=4,
        batch_sizes=[1, 8, 16, 32],
    )
    result = DeploymentReadinessEngine().assess(adapter, X, config=cfg)
    assert not result.latency.failed
    assert result.throughput.single_samples_per_sec is not None
    assert result.throughput.single_samples_per_sec > 0.0
    assert result.batch_sweep.tested_batch_sizes == [1, 8, 16, 32]
    assert 32 in result.batch_sweep.failed_batch_sizes
    assert result.batch_sweep.optimal_throughput_batch_size in (1, 8, 16)
    assert result.batch_sweep.lowest_latency_batch_size in (1, 8, 16)
    assert any(bn.finding_id == "bn_batch_sweep_failures" for bn in result.bottleneck_findings)


@pytest.mark.unit
def test_primary_inference_failure_marks_not_ready() -> None:
    """Failing predict() must not fabricate zero latencies and must classify NOT_READY."""
    X = np.ones((12, 3), dtype=np.float64)
    adapter = _CustomTestAdapter(fail_predict=True)
    result = DeploymentReadinessEngine().assess(adapter, X)
    assert result.latency.failed is True
    assert result.readiness_status == ReadinessStatus.NOT_READY
    assert result.dimension_scores["operational_reliability"].score == 0.0
    assert any(bn.finding_id == "bn_inference_failure" for bn in result.bottleneck_findings)


@pytest.mark.unit
def test_memory_rss_and_unavailable_psutil_fallback(
    sklearn_bundle: tuple[LogisticRegression, np.ndarray[Any, Any], Path],
) -> None:
    """Missing psutil leaves RSS as None cleanly while keeping honest limitations."""
    model, X, _ = sklearn_bundle
    adapter = get_default_registry().get_adapter(model)
    cfg = DeploymentConfig(
        warmup_iterations=1,
        measured_iterations=4,
        single_sample_iterations=4,
        batch_sizes=[1, 8],
        constraints=DeploymentConstraints(max_memory_mb=1024.0),
    )

    real_find_spec = importlib.util.find_spec

    def _no_psutil_spec(name: str, package: str | None = None) -> object | None:
        if name == "psutil":
            return None
        return real_find_spec(name, package)

    with (
        patch("metriva.deployment.resources.measure_psutil_rss_mb", return_value=None),
        patch("metriva.benchmarking.profiler._measure_psutil_rss_mb", return_value=None),
        patch("importlib.util.find_spec", side_effect=_no_psutil_spec),
    ):
        res = DeploymentReadinessEngine().assess(adapter, X, config=cfg)

    assert res.resources.memory.peak_rss_mb is None
    assert res.resources.memory.tracemalloc_peak_kb is not None
    assert any("psutil" in note.lower() for note in res.resources.memory.limitations)
    mem_gate = next(c for c in res.constraint_results if c.constraint_name == "max_memory_mb")
    assert mem_gate.status == ConstraintStatus.INCONCLUSIVE
    assert res.readiness_status == ReadinessStatus.INCONCLUSIVE


@pytest.mark.unit
def test_gpu_unavailable_and_mocked_cuda_detection() -> None:
    """GPU reporting cleanly separates hardware availability from active model device execution."""
    X = np.ones((12, 3), dtype=np.float64)
    adapter = _CustomTestAdapter()
    cfg = DeploymentConfig(
        warmup_iterations=1,
        measured_iterations=4,
        single_sample_iterations=4,
        batch_sizes=[1, 8],
        profile_gpu=True,
    )
    res_cpu = DeploymentReadinessEngine().assess(adapter, X, config=cfg)
    assert res_cpu.resources.gpu.gpu_available is False
    assert res_cpu.resources.gpu.gpu_used_by_model is False
    assert res_cpu.resources.gpu.gpu_measured is False

    class _FakeParam:
        device = types.SimpleNamespace(type="cuda")

    class _CudaModel:
        def parameters(self) -> list[_FakeParam]:
            return [_FakeParam()]

    cuda_adapter = _CustomTestAdapter()
    cuda_adapter.model = _CudaModel()

    fake_torch = types.ModuleType("torch")
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda idx=0: "Mock NVIDIA A100",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=40 * 1024**3),
        memory_allocated=lambda idx=0: 256 * 1024**2,
        utilization=lambda idx=0: 42.0,
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

    def _fake_find_spec(name: str) -> object | None:
        return object() if name == "torch" else None

    with (
        patch("metriva.deployment.resources.importlib.util.find_spec", side_effect=_fake_find_spec),
        patch("metriva.deployment.resources.importlib.import_module", return_value=fake_torch),
        patch.dict(sys.modules, {"torch": fake_torch}),
    ):
        res_gpu = DeploymentReadinessEngine().assess(cuda_adapter, X, config=cfg)

    assert res_gpu.resources.gpu.gpu_available is True
    assert res_gpu.resources.gpu.gpu_used_by_model is True
    assert res_gpu.resources.gpu.gpu_measured is True
    assert res_gpu.resources.gpu.device_name == "Mock NVIDIA A100"
    assert res_gpu.resources.gpu.memory_allocated_mb == pytest.approx(256.0)


@pytest.mark.unit
def test_concurrency_default_off_opt_in_and_thread_safety_guard() -> None:
    """Concurrency stays strictly off by default, bounded <=32, and refuses thread_safe=False."""
    X = np.ones((16, 4), dtype=np.float64)
    safe_adapter = _CustomTestAdapter(thread_safe=True)

    res_default = DeploymentReadinessEngine().assess(
        safe_adapter,
        X,
        config=DeploymentConfig(batch_sizes=[1, 8]),
    )
    assert res_default.concurrency.requested is False
    assert res_default.concurrency.executed is False
    assert res_default.concurrency.strategy == "sequential_only"

    with pytest.raises(PydanticValidationError):
        ConcurrencyConfig(enabled=True, num_workers=64)

    res_conc = DeploymentReadinessEngine().assess(
        safe_adapter,
        X,
        config=DeploymentConfig(
            batch_sizes=[1, 8],
            concurrency=ConcurrencyConfig(enabled=True, num_workers=3, num_requests=9),
        ),
    )
    assert res_conc.concurrency.executed is True
    assert res_conc.concurrency.supported is True
    assert res_conc.concurrency.completed_requests == 9
    assert res_conc.concurrency.error_rate == 0.0
    assert res_conc.concurrency.p95_latency_ms is not None

    unsafe_adapter = _CustomTestAdapter(thread_safe=False)
    res_refused = DeploymentReadinessEngine().assess(
        unsafe_adapter,
        X,
        config=DeploymentConfig(
            batch_sizes=[1, 8],
            concurrency=ConcurrencyConfig(enabled=True, num_workers=2, num_requests=4),
        ),
    )
    assert res_refused.concurrency.requested is True
    assert res_refused.concurrency.executed is False
    assert res_refused.concurrency.strategy == "refused_unsafe"

    intermittent_adapter = _CustomTestAdapter(thread_safe=True, fail_every_other=True)
    res_err = DeploymentReadinessEngine().assess(
        intermittent_adapter,
        X,
        config=DeploymentConfig(
            warmup_iterations=0,
            measured_iterations=1,
            single_sample_iterations=1,
            batch_sizes=[1],
            concurrency=ConcurrencyConfig(enabled=True, num_workers=2, num_requests=6),
            constraints=DeploymentConstraints(max_error_rate=0.0),
        ),
    )
    assert res_err.concurrency.executed is True
    assert res_err.concurrency.failed_requests > 0
    assert res_err.readiness_status == ReadinessStatus.NOT_READY


@pytest.mark.unit
def test_artifact_non_deserializing_and_offline_env_compatibility(
    sklearn_bundle: tuple[LogisticRegression, np.ndarray[Any, Any], Path],
) -> None:
    """Artifact inspection hashes/sizes safely without loading pickle; env checks stay offline."""
    model, X, artifact = sklearn_bundle
    adapter = get_default_registry().get_adapter(model)

    with patch("joblib.load", side_effect=AssertionError("joblib.load must never run!")):
        res = DeploymentReadinessEngine().assess(
            adapter,
            X,
            config=DeploymentConfig(batch_sizes=[1, 8]),
            artifact_path=artifact,
        )

    assert res.artifact.available is True
    assert res.artifact.size_bytes is not None and res.artifact.size_bytes > 0
    assert res.artifact.sha256_prefix is not None and len(res.artifact.sha256_prefix) == 16
    assert res.artifact.requires_trust_opt_in is True
    assert res.environment.compatibility_status == CompatibilityStatus.POTENTIALLY_COMPATIBLE

    missing_adapter = _CustomTestAdapter(missing_pkgs=["nonexistent_runtime_pkg"])
    res_incompat = DeploymentReadinessEngine().assess(
        missing_adapter,
        X,
        config=DeploymentConfig(batch_sizes=[1, 8]),
    )
    assert res_incompat.environment.compatibility_status == CompatibilityStatus.INCOMPATIBLE
    assert res_incompat.readiness_status == ReadinessStatus.NOT_READY


@pytest.mark.unit
def test_hard_constraints_soft_prefs_coverage_and_no_duplicate_benchmark(
    sklearn_bundle: tuple[LogisticRegression, np.ndarray[Any, Any], Path],
) -> None:
    """Test PASS/FAIL/INCONCLUSIVE gates, score coverage, and precomputed benchmark reuse."""
    model, X, artifact = sklearn_bundle
    adapter = get_default_registry().get_adapter(model)
    X_orig = X.copy()

    precomputed: ModelBenchmarkResult = BenchmarkEngine().benchmark(
        adapter,
        X,
        config=BenchmarkConfig(batch_size=16, warmup_iterations=1, measured_iterations=5),
        artifact_path=artifact,
    )

    cfg = DeploymentConfig(
        batch_sizes=[1, 16],
        constraints=DeploymentConstraints(
            max_single_latency_ms=5000.0,
            max_model_size_mb=50.0,
        ),
        soft_preferences=SoftDeploymentPreferences(
            prefer_batch_throughput_over_sps=1e9,
        ),
    )
    with patch.object(
        BenchmarkEngine,
        "benchmark",
        side_effect=AssertionError("BenchmarkEngine.benchmark must not re-run when reused!"),
    ):
        res = DeploymentReadinessEngine().assess(
            adapter,
            X,
            config=cfg,
            artifact_path=artifact,
            benchmark_result=precomputed,
        )

    np.testing.assert_array_equal(X, X_orig)
    assert res.execution_metadata["reused_benchmark_result"] is True
    assert res.readiness_status == ReadinessStatus.READY_WITH_WARNINGS
    assert res.readiness_score is not None and 0.0 <= res.readiness_score <= 100.0
    assert any(
        c.constraint_name == "prefer_batch_throughput_over_sps"
        and c.status == ConstraintStatus.FAIL
        for c in res.soft_preference_results
    )

    fail_cfg = DeploymentConfig(
        batch_sizes=[1, 16],
        constraints=DeploymentConstraints(max_model_size_mb=1e-9),
    )
    res_fail = DeploymentReadinessEngine().assess(
        adapter,
        X,
        config=fail_cfg,
        artifact_path=artifact,
        benchmark_result=precomputed,
    )
    assert res_fail.readiness_status == ReadinessStatus.NOT_READY

    # Insufficient dimension coverage -> INCONCLUSIVE score & status
    low_cov_cfg = DeploymentConfig(
        batch_sizes=[1, 16],
        thresholds=DeploymentThresholds(min_dimensions_for_score=7, min_coverage_for_score=0.99),
    )
    res_low_cov = DeploymentReadinessEngine().assess(
        adapter,
        X,
        config=low_cov_cfg,
        benchmark_result=precomputed,
    )
    assert res_low_cov.readiness_score is None
    assert res_low_cov.readiness_status == ReadinessStatus.INCONCLUSIVE

    with pytest.raises(DeploymentAssessmentError):
        DeploymentReadinessEngine().assess(adapter)


@pytest.mark.unit
def test_sdk_and_phase12_reporting_integration(
    sklearn_bundle: tuple[LogisticRegression, np.ndarray[Any, Any], Path],
    tmp_path: Path,
) -> None:
    """Verify SDK functions, lazy exports, JSON serialization, and Phase 12 Reporting exports."""
    model, X, artifact = sklearn_bundle

    with MetrivaClient() as client:
        res1 = client.assess_deployment(
            model,
            X,
            batch_sizes=[1, 8],
            artifact_path=artifact,
        )
    res2 = assess_deployment(model, X, batch_sizes=[1, 8])

    assert hasattr(metriva, "assess_deployment")
    assert isinstance(res1, DeploymentAssessmentResult)
    assert isinstance(res2, DeploymentAssessmentResult)
    assert "DeploymentAssessmentResult" in summarize_result(res1)
    assert '"readiness_score"' in to_json(res1)

    built = ReportingEngine().build(res1)
    assert isinstance(built, StructuredAuditReport)
    assert built.deployment["available"] is True
    assert built.deployment["readiness_status"] == res1.readiness_status.value

    html_out = tmp_path / "dep_report.html"
    res1.export(html_out, format="html", overwrite=True)
    assert html_out.is_file()
    html_txt = html_out.read_text(encoding="utf-8")
    assert "Deployment Readiness Diagnosis" in html_txt

    human_out = tmp_path / "dep_report.txt"
    res1.export(human_out, format="human", overwrite=True)
    assert "DeploymentAssessmentResult" in human_out.read_text(encoding="utf-8")

    json_out = tmp_path / "dep_report.json"
    res1.export(json_out, format="json", overwrite=True)
    assert json_out.is_file()

    csv_out = tmp_path / "dep_report.csv"
    res1.export(csv_out, format="csv", overwrite=True)
    assert csv_out.is_file()
