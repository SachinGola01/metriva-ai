"""Strictly opt-in, bounded concurrent inference test runner."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from metriva.adapters.base import BaseModelAdapter
from metriva.benchmarking.profiler import clone_input_slice
from metriva.deployment.config import ConcurrencyConfig
from metriva.deployment.results import ConcurrencyTestReport


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


def _check_thread_safety(adapter: BaseModelAdapter) -> bool | None:
    caps = adapter.get_capabilities()
    custom = caps.custom_capabilities or {}
    if "thread_safe" in custom:
        val = custom["thread_safe"]
        return bool(val) if val is not None else None
    attr = getattr(adapter, "is_thread_safe", None)
    if isinstance(attr, bool):
        return attr
    meta = adapter.inspect_metadata().metadata or {}
    if isinstance(meta.get("thread_safe"), bool):
        return bool(meta["thread_safe"])
    return None


def run_concurrency_test(
    adapter: BaseModelAdapter,
    X: Any,
    *,
    config: ConcurrencyConfig,
) -> ConcurrencyTestReport:
    """Execute bounded concurrent ThreadPool requests only when explicitly enabled."""
    if not config.enabled:
        return ConcurrencyTestReport(
            requested=False,
            executed=False,
            supported=False,
            strategy="sequential_only",
            unsupported_reason=(
                "Concurrency testing is opt-in (ConcurrencyConfig.enabled=False)."
            ),
        )

    thread_safe = _check_thread_safety(adapter)
    warnings: list[str] = []
    if thread_safe is False and not config.allow_unsafe_concurrency:
        return ConcurrencyTestReport(
            requested=True,
            executed=False,
            supported=False,
            strategy="refused_unsafe",
            num_workers=0,
            concurrent_requests=0,
            unsupported_reason=(
                "Adapter or model reported thread_safe=False; concurrent execution refused "
                "unless allow_unsafe_concurrency=True."
            ),
        )

    if thread_safe is False:
        warnings.append(
            "Adapter reported thread_safe=False; running due to allow_unsafe_concurrency=True."
        )
    elif thread_safe is None:
        warnings.append(
            "Adapter thread safety was unverified (thread_safe=None); "
            "executed under bounded workers."
        )

    workers = min(config.num_workers, 32)
    total_requests = config.num_requests
    # Pre-clone separate immutable slices before spawning workers to avoid shared-input races.
    payloads = [clone_input_slice(X, 0, 1) for _ in range(total_requests)]

    latencies_ms: list[float] = []
    failed_count = 0

    def _invoke(payload: Any) -> float:
        t0 = time.perf_counter()
        adapter.predict(payload)
        return max(0.0, (time.perf_counter() - t0) * 1000.0)

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="metriva-conc") as pool:
        futures = [pool.submit(_invoke, payload) for payload in payloads]
        for fut in as_completed(futures):
            try:
                latencies_ms.append(fut.result())
            except Exception:
                failed_count += 1
    elapsed_seconds = max(0.0, time.perf_counter() - wall_start)

    completed_count = len(latencies_ms)
    error_rate = float(failed_count / total_requests) if total_requests > 0 else 0.0
    if error_rate > config.max_error_rate_warning:
        warnings.append(
            f"Concurrent inference error rate ({error_rate * 100:.1f}%) exceeded "
            f"warning threshold ({config.max_error_rate_warning * 100:.1f}%)."
        )

    mean_ms = float(sum(latencies_ms) / completed_count) if completed_count > 0 else None
    p95_ms = _percentile(latencies_ms, 0.95) if completed_count >= 5 else None
    rps = float(completed_count / elapsed_seconds) if elapsed_seconds > 0.0 else None

    return ConcurrencyTestReport(
        requested=True,
        executed=True,
        supported=failed_count == 0 and thread_safe is not False,
        strategy="thread_pool_bounded",
        num_workers=workers,
        concurrent_requests=min(workers, total_requests),
        total_requests=total_requests,
        completed_requests=completed_count,
        failed_requests=failed_count,
        elapsed_seconds=elapsed_seconds,
        throughput_requests_per_sec=rps,
        mean_latency_ms=mean_ms,
        p95_latency_ms=p95_ms,
        error_rate=error_rate,
        warnings=warnings,
    )


__all__ = ["run_concurrency_test"]
