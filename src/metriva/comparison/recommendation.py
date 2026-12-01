"""Deterministic, rule-based winner recommendation and trade-off explanation."""

from __future__ import annotations

from metriva.comparison.results import (
    MetricComparisonEntry,
    ModelCandidateRecord,
    ModelExecutionStatus,
    RankedModelEntry,
    WinnerRecommendation,
)
from metriva.evaluation.metrics import OptimizationDirection


def _pick_best(
    candidates: list[tuple[str, float | None]],
    *,
    higher_is_better: bool,
) -> str | None:
    valid = [(name, float(val)) for name, val in candidates if val is not None]
    if not valid:
        return None
    valid.sort(key=lambda pair: (-pair[1] if higher_is_better else pair[1], pair[0]))
    return valid[0][0]


def synthesize_recommendation(
    *,
    records: dict[str, ModelCandidateRecord],
    metric_table: list[MetricComparisonEntry],
    ranking: list[RankedModelEntry],
    primary_metric: str,
) -> WinnerRecommendation:
    """Select evidence-grounded winners per dimension, detect trade-offs, and explain why."""
    succeeded = {
        name: rec
        for name, rec in records.items()
        if rec.status == ModelExecutionStatus.SUCCEEDED and rec.evaluation is not None
    }
    warnings: list[str] = []

    primary_row = next((r for r in metric_table if r.metric_id == primary_metric), None)
    primary_higher = (
        primary_row.optimization_direction != OptimizationDirection.MINIMIZE.value
        if primary_row is not None
        else True
    )
    best_predictive = _pick_best(
        [
            (n, rec.evaluation.metrics.get(primary_metric))
            for n, rec in succeeded.items()
            if rec.evaluation is not None
        ],
        higher_is_better=primary_higher,
    )

    best_generalizing = _pick_best(
        [
            (
                n,
                abs(rec.generalization.generalization_gap.generalization_gap)
                if rec.generalization
                and rec.generalization.generalization_gap
                and rec.generalization.generalization_gap.generalization_gap is not None
                else None,
            )
            for n, rec in succeeded.items()
        ],
        higher_is_better=False,
    )
    most_robust = _pick_best(
        [
            (n, float(rec.robustness.score.overall_score) if rec.robustness else None)
            for n, rec in succeeded.items()
        ],
        higher_is_better=True,
    )
    fastest = _pick_best(
        [
            (
                n,
                rec.benchmark.batch_latency.mean_ms
                if rec.benchmark and rec.benchmark.executed and rec.benchmark.batch_latency
                else (
                    rec.benchmark.single_sample_latency.mean_ms
                    if rec.benchmark
                    and rec.benchmark.executed
                    and rec.benchmark.single_sample_latency
                    else None
                ),
            )
            for n, rec in succeeded.items()
        ],
        higher_is_better=False,
    )
    smallest = _pick_best(
        [
            (
                n,
                float(rec.benchmark.resources.artifact_size_bytes)
                if rec.benchmark and rec.benchmark.resources.artifact_size_bytes is not None
                else None,
            )
            for n, rec in succeeded.items()
        ],
        higher_is_better=False,
    )
    lowest_mem = _pick_best(
        [
            (
                n,
                float(rec.benchmark.resources.process_rss_mb)
                if rec.benchmark and rec.benchmark.resources.process_rss_mb is not None
                else (
                    float(rec.benchmark.resources.tracemalloc_peak_kb / 1024.0)
                    if rec.benchmark and rec.benchmark.resources.tracemalloc_peak_kb is not None
                    else None
                ),
            )
            for n, rec in succeeded.items()
        ],
        higher_is_better=False,
    )
    lowest_cost = _pick_best(
        [(n, rec.expected_misclassification_cost) for n, rec in succeeded.items()],
        higher_is_better=False,
    )

    any_valid_metrics = any(
        any(v is not None for v in rec.evaluation.metrics.values())
        for rec in succeeded.values()
        if rec.evaluation is not None
    )
    failed_count = len(records) - len(succeeded)
    if failed_count > 0:
        warnings.append(
            f"{failed_count} of {len(records)} supplied model(s) failed or were incompatible; "
            "review per-model statuses."
        )

    if len(succeeded) < 2 or not any_valid_metrics:
        reasons = [
            "Comparison is inconclusive: at least two successfully evaluated models with "
            "comparable metrics are required to establish an evidence-based winner "
            f"(succeeded={len(succeeded)}/{len(records)})."
        ]
        return WinnerRecommendation(
            status="inconclusive",
            overall_winner=None,
            best_predictive_model=best_predictive,
            best_generalizing_model=best_generalizing,
            most_robust_model=most_robust,
            fastest_model=fastest,
            smallest_model=smallest,
            lowest_memory_model=lowest_mem,
            lowest_cost_model=lowest_cost,
            best_constrained_model=None,
            confidence=0.25 if len(succeeded) == 1 and any_valid_metrics else 0.0,
            reasons=reasons,
            tradeoffs=[],
            warnings=warnings,
        )

    eligible_ranked = [
        r
        for r in ranking
        if r.eligible and r.model_name in succeeded and r.overall_score is not None
    ]

    tradeoffs: list[str] = []
    if best_predictive and fastest and best_predictive != fastest:
        tradeoffs.append(
            f"Accuracy-latency trade-off: '{best_predictive}' leads on {primary_metric}, "
            f"while '{fastest}' achieves lower prediction latency."
        )
    if best_predictive and best_generalizing and best_predictive != best_generalizing:
        tradeoffs.append(
            f"Quality-generalization trade-off: '{best_predictive}' leads test {primary_metric}, "
            f"while '{best_generalizing}' exhibits a smaller train/test generalization gap."
        )
    if best_predictive and most_robust and best_predictive != most_robust:
        tradeoffs.append(
            f"Quality-robustness trade-off: '{best_predictive}' leads {primary_metric}, "
            f"while '{most_robust}' is more stable under input perturbations."
        )
    if best_predictive and smallest and best_predictive != smallest:
        tradeoffs.append(
            f"Quality-footprint trade-off: '{best_predictive}' leads {primary_metric}, "
            f"while '{smallest}' has the smallest model artifact size."
        )

    if not eligible_ranked:
        warnings.append(
            "No model satisfied all configured hard deployment/business constraints."
        )
        reasons = [
            "No eligible winner exists because every candidate violated at least one hard "
            "business constraint."
        ]
        for entry in ranking:
            if entry.constraint_evaluation.violations:
                reasons.append(
                    f"'{entry.model_name}' disqualified: "
                    + "; ".join(entry.constraint_evaluation.violations)
                )
        return WinnerRecommendation(
            status="no_eligible_winner",
            overall_winner=None,
            best_predictive_model=best_predictive,
            best_generalizing_model=best_generalizing,
            most_robust_model=most_robust,
            fastest_model=fastest,
            smallest_model=smallest,
            lowest_memory_model=lowest_mem,
            lowest_cost_model=lowest_cost,
            best_constrained_model=None,
            confidence=0.75,
            reasons=reasons,
            tradeoffs=tradeoffs,
            warnings=warnings,
        )

    winner_entry = eligible_ranked[0]
    winner = winner_entry.model_name
    reasons = [
        f"'{winner}' ranked #1 among eligible models with overall score "
        f"{winner_entry.overall_score:.2f}/100 ({winner_entry.rank_explanation})."
    ]
    if best_predictive == winner:
        reasons.append(f"'{winner}' achieved the strongest test '{primary_metric}'.")
    if best_generalizing == winner:
        reasons.append(f"'{winner}' achieved the smallest generalization gap.")
    if most_robust == winner:
        reasons.append(f"'{winner}' achieved the highest perturbation robustness score.")
    if fastest == winner:
        reasons.append(f"'{winner}' delivered the lowest measured inference latency.")
    if smallest == winner:
        reasons.append(f"'{winner}' has the smallest measured artifact size on disk.")

    ineligible_names = [r.model_name for r in ranking if not r.eligible]
    if ineligible_names:
        reasons.append(
            f"Excluded ineligible model(s) from winning due to hard constraint violations: "
            f"{', '.join(ineligible_names)}."
        )

    margin = 0.0
    if len(eligible_ranked) >= 2 and eligible_ranked[1].overall_score is not None:
        margin = max(
            0.0, float((winner_entry.overall_score or 0.0) - eligible_ranked[1].overall_score)
        )
    dim_coverage = len(winner_entry.available_dimensions) / 5.0
    confidence = min(0.99, max(0.45, 0.55 + 0.25 * dim_coverage + min(0.20, margin / 50.0)))

    return WinnerRecommendation(
        status="recommended",
        overall_winner=winner,
        best_predictive_model=best_predictive,
        best_generalizing_model=best_generalizing,
        most_robust_model=most_robust,
        fastest_model=fastest,
        smallest_model=smallest,
        lowest_memory_model=lowest_mem,
        lowest_cost_model=lowest_cost,
        best_constrained_model=winner,
        confidence=round(confidence, 4),
        reasons=reasons,
        tradeoffs=tradeoffs,
        warnings=warnings,
    )


__all__ = ["synthesize_recommendation"]
