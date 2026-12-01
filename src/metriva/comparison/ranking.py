"""Transparent multi-dimension metric normalization, weighting, and deterministic ranking."""

from __future__ import annotations

from typing import Any

from metriva.comparison.config import RankingWeights, SoftPreferences
from metriva.comparison.results import (
    DimensionScoreBreakdown,
    MetricComparisonEntry,
    ModelCandidateRecord,
    ModelConstraintEvaluation,
    ModelExecutionStatus,
    RankedModelEntry,
)
from metriva.core.enums import SeverityLevel
from metriva.evaluation.metrics import MetricRegistry, OptimizationDirection
from metriva.generalization.config import GeneralizationDiagnosis

_ALL_DIMENSIONS: tuple[str, ...] = (
    "quality",
    "generalization",
    "robustness",
    "latency",
    "resource",
)


def _normalize_values(
    raw_by_model: dict[str, float | None],
    *,
    higher_is_better: bool,
) -> dict[str, float | None]:
    """Min-max normalize available values into [0.0, 1.0]; preserve None cleanly."""
    valid = {name: float(val) for name, val in raw_by_model.items() if val is not None}
    out: dict[str, float | None] = {name: None for name in raw_by_model}
    if not valid:
        return out
    if len(valid) == 1:
        only_name = next(iter(valid))
        out[only_name] = 1.0
        return out

    vals = list(valid.values())
    v_min = min(vals)
    v_max = max(vals)
    span = v_max - v_min
    if span <= 1e-12:
        for name in valid:
            out[name] = 1.0
        return out

    for name, val in valid.items():
        if higher_is_better:
            out[name] = float((val - v_min) / span)
        else:
            out[name] = float((v_max - val) / span)
    return out


def build_metric_comparison_table(
    records: dict[str, ModelCandidateRecord],
    metrics_evaluated: list[str],
    metric_registry: MetricRegistry,
) -> list[MetricComparisonEntry]:
    """Build cross-model metric comparison rows identifying best models and unavailable metrics."""
    rows: list[MetricComparisonEntry] = []
    for metric_id in metrics_evaluated:
        if metric_registry.has(metric_id):
            defn = metric_registry.get(metric_id).definition
            display_name = defn.display_name
            direction = defn.optimization_direction
        else:
            display_name = metric_id
            direction = OptimizationDirection.NONE

        values: dict[str, float | None] = {}
        unavailable: dict[str, str] = {}
        for name, rec in records.items():
            if rec.status != ModelExecutionStatus.SUCCEEDED or rec.evaluation is None:
                values[name] = None
                unavailable[name] = rec.failure_reason or f"Model status: {rec.status.value}"
                continue
            val = rec.evaluation.metrics.get(metric_id)
            values[name] = val
            if val is None:
                reason = rec.evaluation.warnings[0] if rec.evaluation.warnings else "Undefined."
                meta_entry = rec.evaluation.metric_metadata.get(metric_id)
                if meta_entry is not None and meta_entry.reason:
                    reason = meta_entry.reason
                elif metric_id in rec.evaluation.undefined_metrics:
                    reason = rec.evaluation.undefined_metrics[metric_id]
                unavailable[name] = reason

        valid_pairs = [(n, float(v)) for n, v in values.items() if v is not None]
        best_model: str | None = None
        best_tied: list[str] = []
        best_val: float | None = None
        if valid_pairs and direction != OptimizationDirection.NONE:
            best_val = (
                max(v for _, v in valid_pairs)
                if direction == OptimizationDirection.MAXIMIZE
                else min(v for _, v in valid_pairs)
            )
            best_tied = sorted(
                n for n, v in valid_pairs if abs(v - best_val) <= 1e-12
            )
            best_model = best_tied[0] if best_tied else None

        rows.append(
            MetricComparisonEntry(
                metric_id=metric_id,
                display_name=display_name,
                optimization_direction=direction.value,
                values=values,
                best_model=best_model,
                best_models_tied=best_tied,
                best_value=best_val,
                unavailable_models=unavailable,
            )
        )
    return rows


def _compute_quality_scores(
    succeeded: dict[str, ModelCandidateRecord],
    metric_table: list[MetricComparisonEntry],
    primary_metric: str,
    weights: RankingWeights,
) -> tuple[dict[str, float | None], dict[str, float | None], dict[str, str]]:
    """Compute weighted normalized predictive quality scores and explanations."""
    if not succeeded:
        return {}, {}, {}

    row_by_id = {row.metric_id: row for row in metric_table}
    norm_by_metric: dict[str, dict[str, float | None]] = {}
    for mid, row in row_by_id.items():
        if row.optimization_direction == OptimizationDirection.NONE.value:
            continue
        norm_by_metric[mid] = _normalize_values(
            row.values,
            higher_is_better=(row.optimization_direction == OptimizationDirection.MAXIMIZE.value),
        )

    # Determine per-metric base weights inside Quality
    metric_weights: dict[str, float] = {}
    if weights.metric_weights:
        metric_weights = dict(weights.metric_weights)
    else:
        others = [m for m in norm_by_metric if m != primary_metric]
        if primary_metric in norm_by_metric and others:
            metric_weights[primary_metric] = 0.60
            per_other = 0.40 / len(others)
            for m in others:
                metric_weights[m] = per_other
        elif primary_metric in norm_by_metric:
            metric_weights[primary_metric] = 1.0
        elif others:
            per_other = 1.0 / len(others)
            for m in others:
                metric_weights[m] = per_other

    # If user explicitly supplied cost, blend lowest cost into quality tie-awareness cleanly?
    # Keep cost separate via soft preference / recommendation while keeping metric_weights pure.
    raw_primary: dict[str, float | None] = {}
    quality_scores: dict[str, float | None] = {}
    explanations: dict[str, str] = {}

    for name, rec in succeeded.items():
        p_val = rec.evaluation.metrics.get(primary_metric) if rec.evaluation else None
        raw_primary[name] = p_val
        num = 0.0
        den = 0.0
        used_metrics: list[str] = []
        for mid, m_weight in metric_weights.items():
            if m_weight <= 0.0:
                continue
            m_norm = norm_by_metric.get(mid, {}).get(name)
            if m_norm is not None:
                num += m_weight * m_norm
                den += m_weight
                used_metrics.append(f"{mid}={m_norm:.2f}")
        if den <= 0.0:
            quality_scores[name] = None
            explanations[name] = "No comparable quality metrics available."
        else:
            quality_scores[name] = float(num / den)
            explanations[name] = (
                f"Weighted normalized quality across {len(used_metrics)} metrics "
                f"({', '.join(used_metrics[:4])})."
            )
    return raw_primary, quality_scores, explanations


def _compute_generalization_scores(
    succeeded: dict[str, ModelCandidateRecord],
) -> tuple[dict[str, float | None], dict[str, float | None], dict[str, str]]:
    """Score generalization (higher normalized score = smaller gap & healthier diagnosis)."""
    raw_gap: dict[str, float | None] = {}
    composite_penalty: dict[str, float | None] = {}
    notes: dict[str, str] = {}
    sev_penalties = {
        SeverityLevel.LOW: 0.02,
        SeverityLevel.MEDIUM: 0.06,
        SeverityLevel.HIGH: 0.14,
        SeverityLevel.CRITICAL: 0.25,
    }
    diag_penalties = {
        GeneralizationDiagnosis.GOOD_GENERALIZATION: 0.0,
        GeneralizationDiagnosis.INCONCLUSIVE: 0.05,
        GeneralizationDiagnosis.UNDERFITTING: 0.08,
        GeneralizationDiagnosis.HIGH_VARIANCE: 0.10,
        GeneralizationDiagnosis.OVERFITTING: 0.12,
    }

    for name, rec in succeeded.items():
        gen = rec.generalization
        if (
            gen is None
            or gen.generalization_gap is None
            or gen.generalization_gap.generalization_gap is None
        ):
            raw_gap[name] = None
            composite_penalty[name] = None
            notes[name] = "Generalization unavailable (training dataset missing or unsupported)."
            continue
        gap_val = float(gen.generalization_gap.generalization_gap)
        raw_gap[name] = gap_val
        penalty = max(0.0, gap_val) + diag_penalties.get(gen.diagnosis, 0.05) + sev_penalties.get(
            gen.severity, 0.05
        )
        composite_penalty[name] = penalty
        notes[name] = (
            f"Diagnosis={gen.diagnosis.value} ({gen.severity.value}), gap={gap_val:.4f}."
        )

    norm = _normalize_values(composite_penalty, higher_is_better=False)
    return raw_gap, norm, notes


def _compute_robustness_scores(
    succeeded: dict[str, ModelCandidateRecord],
) -> tuple[dict[str, float | None], dict[str, float | None], dict[str, str]]:
    raw: dict[str, float | None] = {}
    notes: dict[str, str] = {}
    for name, rec in succeeded.items():
        if rec.robustness is None:
            raw[name] = None
            notes[name] = "Robustness testing not executed or unavailable."
        else:
            score = float(rec.robustness.score.overall_score)
            raw[name] = score
            notes[name] = f"Robustness overall_score={score:.1f}/100."
    norm = _normalize_values(raw, higher_is_better=True)
    return raw, norm, notes


def _compute_latency_scores(
    succeeded: dict[str, ModelCandidateRecord],
) -> tuple[dict[str, float | None], dict[str, float | None], dict[str, str]]:
    raw_ms: dict[str, float | None] = {}
    notes: dict[str, str] = {}
    for name, rec in succeeded.items():
        b = rec.benchmark
        if b is None or not b.executed:
            raw_ms[name] = None
            notes[name] = "Latency benchmark disabled or unavailable."
            continue
        batch_ms = b.batch_latency.mean_ms if b.batch_latency is not None else None
        single_ms = b.single_sample_latency.mean_ms if b.single_sample_latency is not None else None
        if batch_ms is not None and single_ms is not None:
            combined = 0.5 * batch_ms + 0.5 * single_ms
            raw_ms[name] = float(combined)
            notes[name] = f"single_mean={single_ms:.3f}ms, batch_mean={batch_ms:.3f}ms."
        elif batch_ms is not None:
            raw_ms[name] = float(batch_ms)
            notes[name] = f"batch_mean={batch_ms:.3f}ms."
        elif single_ms is not None:
            raw_ms[name] = float(single_ms)
            notes[name] = f"single_mean={single_ms:.3f}ms."
        else:
            raw_ms[name] = None
            notes[name] = "No latency workload statistics collected."
    norm = _normalize_values(raw_ms, higher_is_better=False)
    return raw_ms, norm, notes


def _compute_resource_scores(
    succeeded: dict[str, ModelCandidateRecord],
) -> tuple[dict[str, float | None], dict[str, float | None], dict[str, str]]:
    """Normalize resource efficiency over measured size, memory, and throughput sub-metrics."""
    size_bytes: dict[str, float | None] = {}
    memory_mb: dict[str, float | None] = {}
    throughput_sps: dict[str, float | None] = {}
    for name, rec in succeeded.items():
        b = rec.benchmark
        if b is None or not b.executed:
            size_bytes[name] = None
            memory_mb[name] = None
            throughput_sps[name] = None
            continue
        res = b.resources
        size_bytes[name] = (
            float(res.artifact_size_bytes) if res.artifact_size_bytes is not None else None
        )
        if res.process_rss_mb is not None:
            memory_mb[name] = float(res.process_rss_mb)
        elif res.tracemalloc_peak_kb is not None:
            memory_mb[name] = float(res.tracemalloc_peak_kb / 1024.0)
        else:
            memory_mb[name] = None
        throughput_sps[name] = (
            float(b.batch_throughput_samples_per_sec)
            if b.batch_throughput_samples_per_sec is not None
            else None
        )

    size_norm = _normalize_values(size_bytes, higher_is_better=False)
    mem_norm = _normalize_values(memory_mb, higher_is_better=False)
    thru_norm = _normalize_values(throughput_sps, higher_is_better=True)

    raw_out: dict[str, float | None] = {}
    norm_out: dict[str, float | None] = {}
    notes: dict[str, str] = {}
    for name in succeeded:
        parts: list[float] = []
        desc: list[str] = []
        s_n = size_norm[name]
        s_b = size_bytes[name]
        if s_n is not None and s_b is not None:
            parts.append(float(s_n))
            desc.append(f"artifact={s_b / (1024.0 * 1024.0):.3f}MB")
        m_n = mem_norm[name]
        m_mb = memory_mb[name]
        if m_n is not None and m_mb is not None:
            parts.append(float(m_n))
            desc.append(f"mem={m_mb:.2f}MB")
        t_n = thru_norm[name]
        t_s = throughput_sps[name]
        if t_n is not None and t_s is not None:
            parts.append(float(t_n))
            desc.append(f"throughput={t_s:.0f}/s")

        if not parts:
            raw_out[name] = None
            norm_out[name] = None
            notes[name] = "Resource measurements unavailable."
        else:
            avg_score = float(sum(parts) / len(parts))
            raw_out[name] = avg_score
            norm_out[name] = avg_score
            notes[name] = "Resource efficiency from " + ", ".join(desc) + "."
    return raw_out, norm_out, notes


def _compute_soft_bonus(
    name: str,
    succeeded: dict[str, ModelCandidateRecord],
    soft_prefs: SoftPreferences,
    *,
    gen_norm: dict[str, float | None],
    rob_norm: dict[str, float | None],
    lat_norm: dict[str, float | None],
) -> float:
    """Compute bounded soft preference bonus (at most 5 points on 0..100 scale)."""
    if not succeeded:
        return 0.0
    cost_raw = {n: rec.expected_misclassification_cost for n, rec in succeeded.items()}
    cost_norm = _normalize_values(cost_raw, higher_is_better=False)
    size_raw = {
        n: (
            float(rec.benchmark.resources.artifact_size_bytes)
            if rec.benchmark and rec.benchmark.resources.artifact_size_bytes is not None
            else None
        )
        for n, rec in succeeded.items()
    }
    size_norm = _normalize_values(size_raw, higher_is_better=False)
    mem_raw = {
        n: (
            float(rec.benchmark.resources.process_rss_mb)
            if rec.benchmark and rec.benchmark.resources.process_rss_mb is not None
            else (
                float(rec.benchmark.resources.tracemalloc_peak_kb / 1024.0)
                if rec.benchmark and rec.benchmark.resources.tracemalloc_peak_kb is not None
                else None
            )
        )
        for n, rec in succeeded.items()
    }
    mem_norm = _normalize_values(mem_raw, higher_is_better=False)

    signals: list[float] = []
    if soft_prefs.prefer_lower_latency and (v_lat := lat_norm.get(name)) is not None:
        signals.append(float(v_lat))
    if soft_prefs.prefer_smaller_memory and (v_mem := mem_norm.get(name)) is not None:
        signals.append(float(v_mem))
    if soft_prefs.prefer_smaller_model_size and (v_size := size_norm.get(name)) is not None:
        signals.append(float(v_size))
    if soft_prefs.prefer_better_generalization and (v_gen := gen_norm.get(name)) is not None:
        signals.append(float(v_gen))
    if soft_prefs.prefer_higher_robustness and (v_rob := rob_norm.get(name)) is not None:
        signals.append(float(v_rob))
    if soft_prefs.prefer_lower_cost and (v_cost := cost_norm.get(name)) is not None:
        signals.append(float(v_cost))

    if not signals:
        return 0.0
    return float(5.0 * (sum(signals) / len(signals)))


def rank_models(
    *,
    records: dict[str, ModelCandidateRecord],
    metric_table: list[MetricComparisonEntry],
    constraint_results: dict[str, ModelConstraintEvaluation],
    primary_metric: str,
    weights: RankingWeights,
    soft_preferences: SoftPreferences,
    metric_registry: MetricRegistry,
) -> tuple[list[RankedModelEntry], dict[str, float], str]:
    """Produce deterministic, transparent ranking preserving hard constraint eligibility."""
    succeeded = {
        name: rec
        for name, rec in records.items()
        if rec.status == ModelExecutionStatus.SUCCEEDED and rec.evaluation is not None
    }
    base_weights = weights.normalized_dimensions()

    q_raw, q_norm, q_notes = _compute_quality_scores(
        succeeded, metric_table, primary_metric, weights
    )
    g_raw, g_norm, g_notes = _compute_generalization_scores(succeeded)
    r_raw, r_norm, r_notes = _compute_robustness_scores(succeeded)
    l_raw, l_norm, l_notes = _compute_latency_scores(succeeded)
    res_raw, res_norm, res_notes = _compute_resource_scores(succeeded)

    dim_maps: dict[
        str, tuple[dict[str, float | None], dict[str, float | None], dict[str, str]]
    ] = {
        "quality": (q_raw, q_norm, q_notes),
        "generalization": (g_raw, g_norm, g_notes),
        "robustness": (r_raw, r_norm, r_notes),
        "latency": (l_raw, l_norm, l_notes),
        "resource": (res_raw, res_norm, res_notes),
    }

    primary_dir = (
        metric_registry.get(primary_metric).definition.optimization_direction
        if metric_registry.has(primary_metric)
        else OptimizationDirection.MAXIMIZE
    )

    preliminary: list[dict[str, Any]] = []
    any_non_quality_dim = False
    max_effective_weights: dict[str, float] = {d: 0.0 for d in _ALL_DIMENSIONS}

    for name, rec in records.items():
        c_eval = constraint_results[name]
        if name not in succeeded:
            dim_breakdowns = {
                dim: DimensionScoreBreakdown(
                    dimension=dim,
                    available=False,
                    raw_value=None,
                    normalized_score=None,
                    configured_weight=base_weights[dim],
                    effective_weight=0.0,
                    weighted_contribution=None,
                    explanation=rec.failure_reason or f"Model status: {rec.status.value}.",
                )
                for dim in _ALL_DIMENSIONS
            }
            preliminary.append(
                {
                    "name": name,
                    "eligible": False,
                    "overall_score": None,
                    "dim_breakdowns": dim_breakdowns,
                    "avail_dims": [],
                    "missing_dims": list(_ALL_DIMENSIONS),
                    "soft_bonus": 0.0,
                    "primary_val": None,
                    "c_eval": c_eval,
                    "explanation": (
                        f"Excluded from performance winner: "
                        f"{rec.failure_reason or rec.status.value}"
                    ),
                    "tie_tuple": (1, 1.0, 0.0, float("inf"), float("inf"), name),
                }
            )
            continue

        avail_dims = [d for d in _ALL_DIMENSIONS if dim_maps[d][1].get(name) is not None]
        missing_dims = [d for d in _ALL_DIMENSIONS if d not in avail_dims]
        if any(d != "quality" for d in avail_dims):
            any_non_quality_dim = True

        avail_weight_sum = sum(base_weights[d] for d in avail_dims)
        dim_breakdowns = {}
        weighted_sum = 0.0
        for dim in _ALL_DIMENSIONS:
            raw_m, norm_m, note_m = dim_maps[dim]
            n_val = norm_m.get(name)
            r_val = raw_m.get(name)
            if n_val is not None and avail_weight_sum > 0.0:
                eff_w = float(base_weights[dim] / avail_weight_sum)
                contrib = float(eff_w * n_val)
                weighted_sum += contrib
                max_effective_weights[dim] = max(max_effective_weights[dim], eff_w)
                dim_breakdowns[dim] = DimensionScoreBreakdown(
                    dimension=dim,
                    available=True,
                    raw_value=r_val,
                    normalized_score=n_val,
                    configured_weight=base_weights[dim],
                    effective_weight=eff_w,
                    weighted_contribution=contrib,
                    explanation=note_m.get(name, ""),
                )
            else:
                dim_breakdowns[dim] = DimensionScoreBreakdown(
                    dimension=dim,
                    available=False,
                    raw_value=r_val,
                    normalized_score=None,
                    configured_weight=base_weights[dim],
                    effective_weight=0.0,
                    weighted_contribution=None,
                    explanation=note_m.get(name, "Dimension unavailable."),
                )

        soft_bonus = _compute_soft_bonus(
            name,
            succeeded,
            soft_preferences,
            gen_norm=g_norm,
            rob_norm=r_norm,
            lat_norm=l_norm,
        )
        overall = (
            min(100.0, max(0.0, float(weighted_sum * 100.0 + soft_bonus)))
            if avail_dims and avail_weight_sum > 0.0
            else None
        )
        p_val = q_raw.get(name)
        p_sort = (
            float(-p_val if primary_dir == OptimizationDirection.MAXIMIZE else p_val)
            if p_val is not None
            else float("inf")
        )
        gap_val = g_raw.get(name)
        gap_sort = abs(float(gap_val)) if gap_val is not None else float("inf")
        lat_val = l_raw.get(name)
        lat_sort = float(lat_val) if lat_val is not None else float("inf")

        score_part = f"{overall:.2f}/100" if overall is not None else "n/a"
        top_contrib_parts = []
        for d in avail_dims:
            wc = dim_breakdowns[d].weighted_contribution
            if wc is not None:
                top_contrib_parts.append(f"{d}={wc * 100.0:.1f}pts")
        expl = (
            f"Score {score_part} across {len(avail_dims)} dimension(s) "
            f"[{', '.join(top_contrib_parts)}]"
        )
        if not c_eval.eligible:
            expl += f" | INELIGIBLE ({len(c_eval.violations)} hard constraint violation(s))"

        preliminary.append(
            {
                "name": name,
                "eligible": c_eval.eligible,
                "overall_score": overall,
                "dim_breakdowns": dim_breakdowns,
                "avail_dims": avail_dims,
                "missing_dims": missing_dims,
                "soft_bonus": soft_bonus,
                "primary_val": p_val,
                "c_eval": c_eval,
                "explanation": expl,
                "tie_tuple": (
                    0 if c_eval.eligible else 1,
                    -(round(overall, 9) if overall is not None else -1.0),
                    p_sort,
                    gap_sort,
                    lat_sort,
                    name,
                ),
            }
        )

    preliminary.sort(key=lambda item: item["tie_tuple"])

    ranking_mode = "multi_dimension" if any_non_quality_dim else "metric_only"
    ranked: list[RankedModelEntry] = []
    elig_counter = 0
    for idx, item in enumerate(preliminary, start=1):
        elig_rank: int | None = None
        if item["eligible"]:
            elig_counter += 1
            elig_rank = elig_rank = elig_counter

        tie_note: str | None = None
        for other in preliminary:
            if other["name"] != item["name"] and (
                other["eligible"] == item["eligible"]
                and item["overall_score"] is not None
                and other["overall_score"] is not None
                and abs(item["overall_score"] - other["overall_score"]) <= 1e-6
            ):
                tie_note = (
                    f"Tie-breaker applied against '{other['name']}' using "
                    f"({primary_metric}, generalization_gap, latency, model_name)."
                )
                break

        ranked.append(
            RankedModelEntry(
                rank=idx,
                eligible=bool(item["eligible"]),
                eligible_rank=elig_rank,
                model_name=str(item["name"]),
                overall_score=item["overall_score"],
                dimension_scores=item["dim_breakdowns"],
                available_dimensions=item["avail_dims"],
                missing_dimensions=item["missing_dims"],
                soft_bonus=float(item["soft_bonus"]),
                primary_metric_value=item["primary_val"],
                constraint_evaluation=item["c_eval"],
                rank_explanation=str(item["explanation"]),
                tie_breaker_used=tie_note,
            )
        )

    eff_sum = sum(max_effective_weights.values())
    final_effective = (
        {k: float(v / eff_sum) for k, v in max_effective_weights.items()}
        if eff_sum > 0.0
        else base_weights
    )
    return ranked, final_effective, ranking_mode


__all__ = ["build_metric_comparison_table", "rank_models"]
