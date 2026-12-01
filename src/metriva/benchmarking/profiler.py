"""Low-level timing, environment, memory, GPU, and artifact measurement utilities."""

from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import time
import tracemalloc
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from metriva.adapters.base import BaseModelAdapter
from metriva.benchmarking.config import BenchmarkConfig
from metriva.benchmarking.results import (
    EnvironmentSnapshot,
    LatencyStats,
    ResourceUtilization,
)


def capture_environment_snapshot() -> EnvironmentSnapshot:
    """Capture host CPU, OS, architecture, and Python runtime metadata."""
    return EnvironmentSnapshot(
        python_version=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine() or "unknown",
        processor=platform.processor() or "unknown",
        cpu_count=os.cpu_count(),
    )


def clone_input_slice(X: Any, start: int, stop: int) -> Any:
    """Extract an immutable copy of rows [start:stop] without mutating caller inputs."""
    cls = type(X)
    if cls.__name__ == "DataFrame" and cls.__module__.startswith("pandas"):
        return X.iloc[start:stop].copy(deep=True)
    if isinstance(X, np.ndarray):
        return np.array(X[start:stop], copy=True)
    if isinstance(X, Sequence) and not isinstance(X, (str, bytes)):
        return list(X[start:stop])
    return X


def infer_input_row_count(X: Any) -> int:
    """Safely inspect sample row count from tabular or tensor-like inputs."""
    if hasattr(X, "shape") and isinstance(X.shape, tuple) and len(X.shape) >= 1:
        return int(X.shape[0])
    if isinstance(X, Sequence) and not isinstance(X, (str, bytes)):
        return len(X)
    return 0


def build_benchmark_condition_id(
    *,
    dataset_sample_count: int,
    batch_size: int,
    config: BenchmarkConfig,
) -> str:
    """Build deterministic condition fingerprint to verify uniform benchmark conditions."""
    return (
        f"n={dataset_sample_count}|batch={batch_size}|warmup={config.warmup_iterations}"
        f"|iters={config.measured_iterations}|single={config.single_sample_iterations}"
        f"|seed={config.random_seed}"
    )


def time_predict_iterations(
    predict_fn: Callable[[Any], Any],
    X_payload: Any,
    *,
    sample_count: int,
    warmup_iterations: int,
    measured_iterations: int,
    measure_cold_start: bool = False,
) -> tuple[LatencyStats, list[str]]:
    """Measure predict() latency using monotonic perf_counter excluding warm-up passes."""
    limitations: list[str] = []
    cold_start_ms: float | None = None
    for idx in range(warmup_iterations):
        if measure_cold_start and idx == 0:
            t_cold = time.perf_counter()
            _ = predict_fn(X_payload)
            cold_start_ms = max(0.0, (time.perf_counter() - t_cold) * 1000.0)
        else:
            _ = predict_fn(X_payload)

    timings_ms: list[float] = []
    for idx in range(measured_iterations):
        t0 = time.perf_counter()
        _ = predict_fn(X_payload)
        elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        if measure_cold_start and warmup_iterations == 0 and idx == 0:
            cold_start_ms = elapsed_ms
        timings_ms.append(elapsed_ms)

    arr = np.asarray(timings_ms, dtype=float)
    mean_ms = float(np.mean(arr))
    median_ms = float(np.median(arr))
    std_ms = float(np.std(arr))
    min_ms = float(np.min(arr))
    max_ms = float(np.max(arr))
    elapsed_total_ms = float(np.sum(arr))
    p50_ms = float(np.percentile(arr, 50))

    p90_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    if measured_iterations >= 5:
        p90_ms = float(np.percentile(arr, 90))
        p95_ms = float(np.percentile(arr, 95))
    else:
        limitations.append(
            f"P90/P95 latency omitted for {measured_iterations} iterations (requires >= 5)."
        )

    if measured_iterations >= 20:
        p99_ms = float(np.percentile(arr, 99))
    else:
        limitations.append(
            f"P99 latency omitted for {measured_iterations} iterations (requires >= 20)."
        )

    effective_mean_sec = max(mean_ms / 1000.0, 1e-9)
    throughput = float(sample_count / effective_mean_sec)
    preds_per_sec = float(1.0 / effective_mean_sec)

    stats = LatencyStats(
        sample_count=sample_count,
        iterations=measured_iterations,
        warmup_iterations=warmup_iterations,
        mean_ms=mean_ms,
        median_ms=median_ms,
        std_ms=std_ms,
        min_ms=min_ms,
        max_ms=max_ms,
        p50_ms=p50_ms,
        p90_ms=p90_ms,
        p95_ms=p95_ms,
        p99_ms=p99_ms,
        cold_start_ms=cold_start_ms,
        elapsed_total_ms=elapsed_total_ms,
        predictions_per_sec=preds_per_sec,
        throughput_samples_per_sec=throughput,
    )
    return stats, limitations


def measure_psutil_rss_mb() -> float | None:
    """Measure current process RSS memory in MiB via optional `psutil`."""
    if importlib.util.find_spec("psutil") is None:
        return None
    try:
        psutil = importlib.import_module("psutil")
        rss_bytes = int(psutil.Process(os.getpid()).memory_info().rss)
        return float(rss_bytes / (1024.0 * 1024.0))
    except Exception:
        return None


def _measure_psutil_rss_mb() -> float | None:
    return measure_psutil_rss_mb()


def _measure_gpu_utilization(
    adapter: BaseModelAdapter,
    *,
    measure_gpu: bool,
) -> tuple[bool, bool, str | None, float | None, str | None]:
    """Check real GPU device usage only when enabled and supported."""
    if not measure_gpu:
        return False, False, None, None, "GPU measurement disabled in BenchmarkConfig."

    if importlib.util.find_spec("torch") is not None:
        try:
            torch = importlib.import_module("torch")
            if bool(torch.cuda.is_available()):
                model = adapter.model
                on_cuda = False
                if hasattr(model, "parameters") and callable(model.parameters):
                    for param in model.parameters():
                        if getattr(getattr(param, "device", None), "type", None) == "cuda":
                            on_cuda = True
                            break
                if on_cuda:
                    device_name = str(torch.cuda.get_device_name(0))
                    alloc_mb = float(torch.cuda.memory_allocated(0) / (1024.0 * 1024.0))
                    return True, True, device_name, alloc_mb, None
                return (
                    True,
                    False,
                    str(torch.cuda.get_device_name(0)),
                    None,
                    "CUDA is available, but this model is not executing on a CUDA device.",
                )
        except Exception as exc:
            return (
                False,
                False,
                None,
                None,
                f"GPU measurement unavailable: {exc}",
            )

    return False, False, None, None, "No supported GPU runtime telemetry available."


def measure_resources(
    adapter: BaseModelAdapter,
    *,
    config: BenchmarkConfig,
    artifact_path: Path | None = None,
    baseline_rss_mb: float | None = None,
    tracemalloc_peak_kb: float | None = None,
    training_time_seconds: float | None = None,
    model_load_time_ms: float | None = None,
) -> ResourceUtilization:
    """Assemble honest, non-fabricated resource and artifact measurements."""
    limitations: list[str] = []

    after_rss_mb = _measure_psutil_rss_mb() if config.measure_memory else None
    rss_delta_mb: float | None = None
    if after_rss_mb is not None and baseline_rss_mb is not None:
        rss_delta_mb = max(0.0, float(after_rss_mb - baseline_rss_mb))

    if not config.measure_memory:
        mem_method = "disabled"
        limitations.append("Memory measurement disabled in BenchmarkConfig.")
    elif after_rss_mb is not None and tracemalloc_peak_kb is not None:
        mem_method = "psutil_rss+tracemalloc"
    elif after_rss_mb is not None:
        mem_method = "psutil_rss"
    elif tracemalloc_peak_kb is not None:
        mem_method = "tracemalloc_python_allocations"
        limitations.append(
            "psutil is unavailable; process RSS memory was not measured "
            "(reporting Python allocation peak via tracemalloc)."
        )
    else:
        mem_method = "unavailable"
        limitations.append("Process memory measurement was unavailable.")

    gpu_avail, gpu_measured, gpu_name, gpu_mem_mb, gpu_note = _measure_gpu_utilization(
        adapter,
        measure_gpu=config.measure_gpu,
    )
    if gpu_note is not None:
        limitations.append(gpu_note)

    resolved_path = artifact_path
    if resolved_path is None:
        meta_path = adapter.inspect_metadata().model_path
        if meta_path is not None:
            resolved_path = Path(meta_path)

    artifact_bytes: int | None = None
    artifact_mb: float | None = None
    artifact_source: str | None = None
    if config.measure_artifact_size:
        if resolved_path is not None and resolved_path.is_file():
            try:
                artifact_bytes = int(resolved_path.stat().st_size)
                artifact_mb = float(artifact_bytes / (1024.0 * 1024.0))
                artifact_source = "artifact_file"
            except OSError as exc:
                limitations.append(f"Failed to stat artifact file '{resolved_path}': {exc}")
        else:
            limitations.append(
                "Model artifact file path unavailable for in-memory object; "
                "disk artifact size was not measured."
            )
    else:
        limitations.append("Artifact size measurement disabled in BenchmarkConfig.")

    if training_time_seconds is None:
        limitations.append(
            "Training time was not measured because a pre-trained model was supplied."
        )

    return ResourceUtilization(
        process_rss_mb=after_rss_mb,
        rss_delta_mb=rss_delta_mb,
        tracemalloc_peak_kb=tracemalloc_peak_kb,
        memory_measurement_method=mem_method,
        gpu_available=gpu_avail,
        gpu_measured=gpu_measured,
        gpu_device_name=gpu_name,
        gpu_memory_allocated_mb=gpu_mem_mb,
        artifact_size_bytes=artifact_bytes,
        artifact_size_mb=artifact_mb,
        artifact_size_source=artifact_source,
        training_time_seconds=training_time_seconds,
        model_load_time_ms=model_load_time_ms,
        limitations=limitations,
    )


def run_with_tracemalloc(
    fn: Callable[[], None],
    *,
    enabled: bool,
) -> tuple[float | None, float | None]:
    """Run callable while capturing Python allocation peak and optional psutil RSS."""
    baseline_rss = _measure_psutil_rss_mb() if enabled else None
    if not enabled:
        fn()
        return None, None

    already_tracing = tracemalloc.is_tracing()
    started_here = False
    peak_kb: float | None = None
    try:
        if not already_tracing:
            tracemalloc.start()
            started_here = True
        else:
            tracemalloc.reset_peak()
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
        peak_kb = float(peak_bytes / 1024.0)
    finally:
        if started_here and tracemalloc.is_tracing():
            tracemalloc.stop()

    return baseline_rss, peak_kb
