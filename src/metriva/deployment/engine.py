"""Orchestrator for Phase 13 Deployment Readiness & Performance Testing Engine."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from metriva.adapters.base import BaseModelAdapter
from metriva.benchmarking.profiler import clone_input_slice, infer_input_row_count
from metriva.benchmarking.results import ModelBenchmarkResult
from metriva.deployment.concurrency import run_concurrency_test
from metriva.deployment.config import DeploymentConfig
from metriva.deployment.constraints import evaluate_constraints
from metriva.deployment.environment import (
    assess_environment_compatibility,
    inspect_deployment_artifact,
)
from metriva.deployment.exceptions import DeploymentAssessmentError
from metriva.deployment.latency import assess_latency
from metriva.deployment.readiness import compute_readiness_synthesis
from metriva.deployment.resources import build_resource_profile, profile_execution_resources
from metriva.deployment.results import (
    BatchSweepReport,
    ConcurrencyTestReport,
    DeploymentAssessmentResult,
    LatencyAssessmentReport,
)
from metriva.deployment.throughput import build_throughput_report, run_batch_sweep


class DeploymentReadinessEngine:
    """Assess production deployment readiness reusing Benchmarking, Adapters & Reporting."""

    def assess(
        self,
        adapter: BaseModelAdapter,
        X: Any = None,
        *,
        config: DeploymentConfig | None = None,
        model_name: str | None = None,
        artifact_path: str | Path | None = None,
        benchmark_result: ModelBenchmarkResult | None = None,
        model_load_time_ms: float | None = None,
        training_time_seconds: float | None = None,
    ) -> DeploymentAssessmentResult:
        """Run complete performance, resource, safety, constraint, and readiness analysis."""
        if X is None and benchmark_result is None:
            raise DeploymentAssessmentError(
                "DeploymentReadinessEngine.assess requires either evaluation input X "
                "or a precomputed benchmark_result."
            )

        cfg = config if config is not None else DeploymentConfig()
        wall_start = time.perf_counter()
        meta = adapter.inspect_metadata()
        resolved_name = model_name or meta.model_name
        resolved_artifact = (
            Path(artifact_path)
            if artifact_path is not None
            else (Path(meta.model_path) if meta.model_path is not None else None)
        )

        # Slice caller data safely without ever mutating X in place.
        X_capped = X
        if X is not None:
            row_count = infer_input_row_count(X)
            if row_count > cfg.max_samples:
                X_capped = clone_input_slice(X, 0, cfg.max_samples)

        def _run_workloads() -> tuple[
            LatencyAssessmentReport,
            ModelBenchmarkResult,
            BatchSweepReport,
            ConcurrencyTestReport,
        ]:
            latency_report, bench = assess_latency(
                adapter,
                X_capped,
                config=cfg,
                benchmark_result=benchmark_result,
                artifact_path=resolved_artifact,
                model_name=resolved_name,
                model_load_time_ms=model_load_time_ms,
                training_time_seconds=training_time_seconds,
            )

            if X_capped is not None and not latency_report.failed:
                sweep = run_batch_sweep(
                    adapter,
                    X_capped,
                    config=cfg,
                    single_stats=latency_report.single_sample,
                    batch_stats=latency_report.batch,
                )
            elif latency_report.failed:
                sweep = BatchSweepReport(
                    notes=["Batch sweep skipped because primary inference failed."],
                )
            else:
                sweep = BatchSweepReport(
                    notes=["Batch sweep skipped because raw input X was omitted."],
                )

            if X_capped is not None and not latency_report.failed:
                concurrency = run_concurrency_test(
                    adapter,
                    X_capped,
                    config=cfg.concurrency,
                )
            else:
                concurrency = ConcurrencyTestReport(
                    requested=cfg.concurrency.enabled,
                    executed=False,
                    supported=False,
                    strategy="sequential_only",
                    unsupported_reason=(
                        "Primary inference failed."
                        if latency_report.failed
                        else "Concurrency test skipped (opt-in disabled or input omitted)."
                    ),
                )
            return latency_report, bench, sweep, concurrency

        (
            (latency_report, bench, batch_sweep, concurrency_report),
            rss_before,
            rss_after,
            tm_peak_kb,
            psutil_cpu_pct,
            process_cpu_sec,
            workload_wall_sec,
        ) = profile_execution_resources(adapter, config=cfg, workload_fn=_run_workloads)

        throughput_report = build_throughput_report(bench, sweep=batch_sweep)
        resource_profile = build_resource_profile(
            adapter,
            bench,
            config=cfg,
            rss_before_mb=rss_before,
            rss_after_mb=rss_after,
            tracemalloc_peak_kb=tm_peak_kb,
            psutil_cpu_pct=psutil_cpu_pct,
            process_cpu_seconds=process_cpu_sec,
            wall_time_seconds=workload_wall_sec,
        )
        artifact_report = inspect_deployment_artifact(
            adapter,
            artifact_path=resolved_artifact,
        )
        env_report = assess_environment_compatibility(
            adapter,
            snapshot=bench.environment,
            artifact=artifact_report,
        )

        hard_results, soft_results = evaluate_constraints(
            cfg.constraints,
            cfg.soft_preferences,
            latency=latency_report,
            throughput=throughput_report,
            resources=resource_profile,
            artifact=artifact_report,
            concurrency=concurrency_report,
        )

        (
            dim_scores,
            eff_weights,
            readiness_score,
            score_coverage,
            evaluated_count,
            status,
            rationale,
            bottlenecks,
            recommendations,
            synthesis_warnings,
        ) = compute_readiness_synthesis(
            config=cfg,
            latency=latency_report,
            throughput=throughput_report,
            batch_sweep=batch_sweep,
            resources=resource_profile,
            artifact=artifact_report,
            environment=env_report,
            concurrency=concurrency_report,
            constraint_results=hard_results,
            soft_preference_results=soft_results,
        )

        unsupported: dict[str, str] = {}
        if not artifact_report.available and artifact_report.missing_reason:
            unsupported["artifact"] = artifact_report.missing_reason
        if resource_profile.gpu.unavailable_reason:
            unsupported["gpu"] = resource_profile.gpu.unavailable_reason
        if concurrency_report.unsupported_reason:
            unsupported["concurrency"] = concurrency_report.unsupported_reason

        all_warnings = list(dict.fromkeys(list(bench.warnings) + synthesis_warnings))
        duration_seconds = max(0.0, time.perf_counter() - wall_start)

        return DeploymentAssessmentResult(
            model_name=resolved_name,
            framework=env_report.framework,
            artifact=artifact_report,
            latency=latency_report,
            throughput=throughput_report,
            batch_sweep=batch_sweep,
            resources=resource_profile,
            concurrency=concurrency_report,
            environment=env_report,
            constraints=cfg.constraints,
            constraint_results=hard_results,
            soft_preference_results=soft_results,
            dimension_scores=dim_scores,
            dimension_weights=cfg.weights,
            effective_weights=eff_weights,
            readiness_score=readiness_score,
            score_coverage=score_coverage,
            evaluated_dimension_count=evaluated_count,
            total_dimension_count=7,
            readiness_status=status,
            diagnosis_rationale=rationale,
            bottleneck_findings=bottlenecks,
            recommendations=recommendations,
            warnings=all_warnings,
            unsupported_capabilities=unsupported,
            execution_metadata={
                "reused_benchmark_result": benchmark_result is not None,
                "benchmark_condition_id": bench.benchmark_condition_id,
                "random_seed": cfg.random_seed,
            },
            duration_seconds=round(duration_seconds, 6),
            assessed_at=datetime.now(timezone.utc),
        )


__all__ = ["DeploymentReadinessEngine"]
