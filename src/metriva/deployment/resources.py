"""Honest CPU, process RSS / tracemalloc memory, and optional GPU telemetry."""

from __future__ import annotations

import importlib
import importlib.util
import os
import time
from collections.abc import Callable
from typing import Any, TypeVar

from metriva.adapters.base import BaseModelAdapter
from metriva.benchmarking.profiler import measure_psutil_rss_mb, run_with_tracemalloc
from metriva.benchmarking.results import ModelBenchmarkResult
from metriva.deployment.config import DeploymentConfig
from metriva.deployment.results import (
    CPUUtilizationReport,
    GPUProfileReport,
    MemoryProfileReport,
    ResourceProfileReport,
)

_T = TypeVar("_T")


def _probe_gpu(
    adapter: BaseModelAdapter,
    bench: ModelBenchmarkResult,
    *,
    profile_gpu: bool,
) -> GPUProfileReport:
    """Distinguish hardware GPU availability, model device binding, and telemetry."""
    if not profile_gpu:
        return GPUProfileReport(
            gpu_available=bench.resources.gpu_available,
            gpu_used_by_model=bench.resources.gpu_measured,
            gpu_measured=bench.resources.gpu_measured,
            device_name=bench.resources.gpu_device_name,
            memory_allocated_mb=bench.resources.gpu_memory_allocated_mb,
            unavailable_reason="GPU profiling disabled in DeploymentConfig.",
            limitations=["GPU profiling was not enabled for this run."],
        )

    if importlib.util.find_spec("torch") is not None:
        try:
            torch = importlib.import_module("torch")
            if bool(torch.cuda.is_available()):
                device_name = str(torch.cuda.get_device_name(0))
                props = torch.cuda.get_device_properties(0)
                total_mb = float(getattr(props, "total_memory", 0) / (1024.0 * 1024.0))
                model = adapter.model
                on_cuda = False
                if hasattr(model, "parameters") and callable(model.parameters):
                    for param in model.parameters():
                        if getattr(getattr(param, "device", None), "type", None) == "cuda":
                            on_cuda = True
                            break
                if on_cuda:
                    alloc_mb = float(torch.cuda.memory_allocated(0) / (1024.0 * 1024.0))
                    util_pct: float | None = None
                    if hasattr(torch.cuda, "utilization"):
                        try:
                            util_pct = float(torch.cuda.utilization(0))
                        except Exception:
                            util_pct = None
                    return GPUProfileReport(
                        gpu_available=True,
                        gpu_used_by_model=True,
                        gpu_measured=True,
                        device_name=device_name,
                        memory_allocated_mb=alloc_mb,
                        memory_total_mb=total_mb if total_mb > 0.0 else None,
                        utilization_pct=util_pct,
                    )
                return GPUProfileReport(
                    gpu_available=True,
                    gpu_used_by_model=False,
                    gpu_measured=False,
                    device_name=device_name,
                    memory_total_mb=total_mb if total_mb > 0.0 else None,
                    unavailable_reason=(
                        "CUDA hardware is available, but this model is not executing on GPU."
                    ),
                    limitations=[
                        "Detected CUDA device is idle for this model (CPU execution)."
                    ],
                )
        except Exception as exc:
            return GPUProfileReport(
                gpu_available=False,
                gpu_used_by_model=False,
                gpu_measured=False,
                unavailable_reason=f"GPU telemetry error: {exc}",
                limitations=[f"GPU probe raised an exception: {exc}"],
            )

    return GPUProfileReport(
        gpu_available=False,
        gpu_used_by_model=False,
        gpu_measured=False,
        unavailable_reason="No active CUDA GPU runtime detected on this machine.",
        limitations=["Running on CPU; GPU telemetry unavailable."],
    )


def profile_execution_resources(
    adapter: BaseModelAdapter,
    *,
    config: DeploymentConfig,
    workload_fn: Callable[[], _T],
) -> tuple[_T, float | None, float | None, float | None, float | None, float, float]:
    """Run an inference workload once while measuring CPU times, RSS delta, and tracemalloc."""
    rss_before = measure_psutil_rss_mb() if config.profile_memory else None
    psutil_proc: Any = None
    if config.profile_cpu and importlib.util.find_spec("psutil") is not None:
        try:
            psutil_mod = importlib.import_module("psutil")
            psutil_proc = psutil_mod.Process(os.getpid())
            psutil_proc.cpu_percent(interval=None)
        except Exception:
            psutil_proc = None

    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    holder: list[_T] = []

    def _run() -> None:
        holder.append(workload_fn())

    _, tm_peak_kb = run_with_tracemalloc(_run, enabled=config.profile_memory)
    result = holder[0]
    wall_seconds = max(0.0, time.perf_counter() - wall_start)
    cpu_seconds = max(0.0, time.process_time() - cpu_start)
    rss_after = measure_psutil_rss_mb() if config.profile_memory else None

    psutil_cpu_pct: float | None = None
    if psutil_proc is not None:
        try:
            raw_pct = float(psutil_proc.cpu_percent(interval=None))
            cores = os.cpu_count() or 1
            psutil_cpu_pct = min(100.0, max(0.0, raw_pct / max(1, cores)))
        except Exception:
            psutil_cpu_pct = None

    return (
        result,
        rss_before,
        rss_after,
        tm_peak_kb,
        psutil_cpu_pct,
        cpu_seconds,
        wall_seconds,
    )


def build_resource_profile(
    adapter: BaseModelAdapter,
    bench: ModelBenchmarkResult,
    *,
    config: DeploymentConfig,
    rss_before_mb: float | None,
    rss_after_mb: float | None,
    tracemalloc_peak_kb: float | None,
    psutil_cpu_pct: float | None,
    process_cpu_seconds: float,
    wall_time_seconds: float,
) -> ResourceProfileReport:
    """Build CPU, memory, and GPU reports with transparent measurement boundaries."""
    cpu_count = bench.environment.cpu_count or os.cpu_count()
    cpu_limits: list[str] = []
    cpu_util_pct: float | None = None
    cpu_method = "unavailable"

    if not config.profile_cpu:
        cpu_method = "disabled"
        cpu_limits.append("CPU profiling disabled in DeploymentConfig.")
    elif psutil_cpu_pct is not None:
        cpu_util_pct = psutil_cpu_pct
        cpu_method = "psutil_process_cpu"
        cpu_limits.append(
            "CPU utilization measures current Python process usage normalized by logical cores."
        )
    elif wall_time_seconds > 0.0 and cpu_count is not None:
        cpu_util_pct = min(
            100.0,
            max(0.0, (process_cpu_seconds / (wall_time_seconds * cpu_count)) * 100.0),
        )
        cpu_method = "process_time_ratio"
        cpu_limits.append(
            "CPU utilization derived from process_time / (wall_time * cpu_count); "
            "psutil process sampling unavailable."
        )
    else:
        cpu_method = "process_time_only"
        cpu_limits.append("Wall duration too brief for reliable CPU utilization percentage.")

    cpu_report = CPUUtilizationReport(
        cpu_count=cpu_count,
        process_cpu_time_seconds=process_cpu_seconds if config.profile_cpu else None,
        wall_time_seconds=wall_time_seconds if config.profile_cpu else None,
        cpu_utilization_pct=cpu_util_pct,
        measurement_method=cpu_method,
        limitations=cpu_limits,
    )

    mem_limits: list[str] = []
    eff_after = rss_after_mb if rss_after_mb is not None else bench.resources.process_rss_mb
    eff_tm = (
        tracemalloc_peak_kb
        if tracemalloc_peak_kb is not None
        else bench.resources.tracemalloc_peak_kb
    )
    peak_candidates = [
        v
        for v in (rss_before_mb, eff_after, bench.resources.process_rss_mb)
        if v is not None
    ]
    peak_rss = max(peak_candidates) if peak_candidates else None
    rss_delta = (
        max(0.0, eff_after - rss_before_mb)
        if eff_after is not None and rss_before_mb is not None
        else bench.resources.rss_delta_mb
    )

    if not config.profile_memory:
        mem_method = "disabled"
        mem_limits.append("Memory profiling disabled in DeploymentConfig.")
    else:
        if peak_rss is not None and eff_tm is not None:
            mem_method = "psutil_rss+tracemalloc"
        elif peak_rss is not None:
            mem_method = "psutil_rss"
        elif eff_tm is not None:
            mem_method = "tracemalloc_python_allocations"
            mem_limits.append(
                "psutil is unavailable; process RSS memory was not measured "
                "(reporting Python tracemalloc peak only)."
            )
        else:
            mem_method = "unavailable"
            mem_limits.append("Process memory measurement was unavailable.")

        mem_limits.append(
            "Process RSS measures resident memory of the whole Python interpreter process, "
            "not isolated model weights alone."
        )

    memory_report = MemoryProfileReport(
        rss_before_mb=rss_before_mb if config.profile_memory else None,
        rss_after_mb=eff_after if config.profile_memory else None,
        peak_rss_mb=peak_rss if config.profile_memory else None,
        rss_delta_mb=rss_delta if config.profile_memory else None,
        tracemalloc_peak_kb=eff_tm if config.profile_memory else None,
        measurement_method=mem_method,
        limitations=mem_limits,
    )

    gpu_report = _probe_gpu(adapter, bench, profile_gpu=config.profile_gpu)
    return ResourceProfileReport(cpu=cpu_report, memory=memory_report, gpu=gpu_report)


__all__ = ["build_resource_profile", "profile_execution_resources"]
