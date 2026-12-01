# Deployment Readiness & Performance Testing Engine

Phase 13 introduces the `metriva.deployment` package (`DeploymentReadinessEngine`) to answer a focused operational question before moving an ML model into production:

> **Can this model meet operational latency, throughput, memory, artifact, compatibility, concurrency, and serving constraints safely?**

It extends MetrivaAI's existing `BenchmarkEngine`, Universal Model Adapters, Python SDK, CLI, and Phase 12 Reporting & Dashboard Engine without duplicating their responsibilities.

---

## Core Capabilities

| Capability | Module | Key Metrics / Behavior |
|---|---|---|
| Latency Profiling | `metriva.deployment.latency` | Warm-up separated single-sample & batch latency (`mean_ms`, `median_ms`, `std_ms`, `min_ms`, `max_ms`, `p50_ms`, `p90_ms`, `p95_ms`, `p99_ms` when `iterations >= 20`) + optional `cold_start_ms`. |
| Throughput & Batch Sweep | `metriva.deployment.throughput` | Single and batch `samples/sec` & `predictions/sec`, batch sweep across `[1, 8, 16, 32, 64, 128, 256]`, optimal throughput batch size, practical `recommended_batch_range`, and isolated per-batch error handling. |
| CPU, Memory & GPU Profiling | `metriva.deployment.resources` | Logical CPU count, process CPU time vs wall time, optional process RSS (`psutil`) + Python `tracemalloc` allocation peak, and honest GPU reporting distinguishing hardware presence from model device usage. |
| Bounded Concurrency Testing | `metriva.deployment.concurrency` | Strictly opt-in (`ConcurrencyConfig(enabled=False)` by default), bounded `<= 32` worker threads, `thread_safe=False` safety gate, completion counts, error rate, and mean/P95 request latencies. |
| Safe Artifact & Offline Env Checks | `metriva.deployment.environment` | Non-deserializing inspection (`size_bytes`, `size_mb`, `sha256_prefix`, `requires_trust_opt_in`) and 100% offline dependency compatibility (`COMPATIBLE`, `POTENTIALLY_COMPATIBLE`, `INCOMPATIBLE`, `UNKNOWN`). |
| Constraints & Readiness Score | `metriva.deployment.constraints`, `readiness` | Hard `DeploymentConstraints` (`PASS`/`FAIL`/`INCONCLUSIVE` — never `PASS` if unmeasured), soft `SoftDeploymentPreferences`, and a 7-dimension `0–100` `readiness_score` distinct from Phase 11 `ModelHealthResult`. |

---

## Python SDK Usage

```python
from metriva import (
    ConcurrencyConfig,
    DeploymentConfig,
    DeploymentConstraints,
    MetrivaClient,
    SoftDeploymentPreferences,
)

cfg = DeploymentConfig(
    batch_sizes=[1, 8, 16, 32, 64],
    warmup_iterations=3,
    measured_iterations=25,
    concurrency=ConcurrencyConfig(enabled=True, num_workers=4, num_requests=16),
    constraints=DeploymentConstraints(
        max_single_latency_ms=25.0,
        max_p95_latency_ms=40.0,
        min_batch_throughput_sps=500.0,
        max_model_size_mb=50.0,
    ),
    soft_preferences=SoftDeploymentPreferences(
        prefer_p95_under_ms=20.0,
        prefer_concurrency_ready=True,
    ),
)

with MetrivaClient() as client:
    result = client.assess_deployment(model, X_test, config=cfg, artifact_path="model.joblib")
    print(result.summary())
    result.export("deployment_report.html", format="html", overwrite=True)
```

Reusing an existing `ModelBenchmarkResult` (`benchmark_result=...`) avoids repeating primary single/batch latency passes.

---

## CLI Usage

```bash
metriva deployment assess \
  --model model.joblib \
  --data test.csv \
  --target target \
  --trust-model \
  --batch-sizes 1,8,16,32,64 \
  --concurrency --workers 4 --requests 16 \
  --max-p95-latency-ms 40.0 \
  --max-model-size-mb 50.0 \
  --format html \
  --output deployment_report.html \
  --fail-on-not-ready
```

---

## Readiness Score vs. Model Health Score

`DeploymentAssessmentResult.readiness_score` (7 operational dimensions: `latency`, `throughput`, `resource_efficiency`, `artifact_suitability`, `environment_compatibility`, `operational_reliability`, `constraint_compliance`) is **explicitly separate** from Phase 11's `ModelHealthResult.overall_score` (quality, generalization, data quality, robustness, reliability, benchmark speed). Both scores use coverage-normalized availability handling so missing telemetry never acts as a synthetic zero.
