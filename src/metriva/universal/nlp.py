"""NLP text data quality, sentiment/error diagnostics, and lexical/noise robustness."""

from __future__ import annotations

import importlib
import importlib.util
import re
from collections import Counter
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.data import NLPInputContract, normalize_nlp_inputs
from metriva.evaluation.metrics import OptimizationDirection
from metriva.universal.config import NLPAuditConfig, TestRegime
from metriva.universal.results import (
    DomainPerturbationScenarioResult,
    SentimentAnalysisReport,
    TextDataQualityReport,
)

SUPPORTED_NLP_STRATEGIES: tuple[str, ...] = (
    "case_change",
    "whitespace_change",
    "punctuation_change",
    "character_noise",
    "typo_noise",
    "token_synonym_swap",
    "length_variation",
)

MEANING_PRESERVING_STRATEGIES: frozenset[str] = frozenset(
    {"case_change", "whitespace_change", "punctuation_change", "token_synonym_swap"}
)

_BUILTIN_SYNONYMS: dict[str, str] = {
    "good": "great",
    "great": "good",
    "bad": "poor",
    "poor": "bad",
    "fast": "quick",
    "quick": "fast",
    "happy": "pleased",
    "sad": "unhappy",
    "excellent": "outstanding",
    "terrible": "awful",
    "love": "like",
    "hate": "dislike",
}


def _normalize_text_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def audit_text_data_quality(
    X: Any,
    *,
    y: Any = None,
    test_X: Any = None,
    config: NLPAuditConfig | None = None,
) -> tuple[TextDataQualityReport, NLPInputContract]:
    """Audit text samples for empty, missing, duplicate, encoding, type, and overlap leakage."""
    cfg = config or NLPAuditConfig()
    contract, adapted = normalize_nlp_inputs(X)

    empty_cnt = len(contract.empty_indices)
    unexpected_cnt = len(contract.unexpected_type_indices)
    encoding_cnt = len(contract.encoding_error_indices)
    missing_cnt = 0
    dup_cnt = 0
    lengths: list[int] = []
    outlier_idx: list[int] = []
    norm_train_texts: list[str] = []

    if contract.input_kind == "raw_text":
        seen_norm: set[str] = set()
        for item in adapted:
            if item is None or (isinstance(item, float) and np.isnan(item)):
                missing_cnt += 1
                continue
            if isinstance(item, str):
                lengths.append(len(item))
                norm = _normalize_text_for_match(item)
                if norm:
                    norm_train_texts.append(norm)
                    if norm in seen_norm:
                        dup_cnt += 1
                    else:
                        seen_norm.add(norm)
    elif contract.input_kind == "tokenized":
        for seq in adapted:
            lengths.append(len(seq))

    if len(lengths) >= 4:
        q1, q3 = np.percentile(lengths, [25.0, 75.0])
        iqr = float(q3 - q1)
        lo = float(q1 - cfg.length_outlier_iqr_factor * iqr)
        hi = float(q3 + cfg.length_outlier_iqr_factor * iqr)
        for idx, length in enumerate(lengths):
            if length < lo or length > hi:
                outlier_idx.append(idx)

    overlap_cnt = 0
    overlap_ratio = 0.0
    if test_X is not None and contract.input_kind == "raw_text":
        test_contract, test_adapted = normalize_nlp_inputs(test_X)
        if test_contract.input_kind == "raw_text" and test_contract.sample_count > 0:
            train_set = set(norm_train_texts)
            test_norms = [
                _normalize_text_for_match(it) for it in test_adapted if isinstance(it, str)
            ]
            overlap_cnt = sum(1 for it in test_norms if it and it in train_set)
            overlap_ratio = float(overlap_cnt / max(1, len(test_norms)))

    label_dist: dict[str, int] = {}
    imb_ratio: float | None = None
    imb_detected = False
    if y is not None:
        counts = Counter(str(v) for v in np.asarray(y).ravel())
        label_dist = dict(sorted(counts.items()))
        if len(counts) >= 2:
            imb_ratio = round(float(max(counts.values()) / max(1, min(counts.values()))), 4)
            imb_detected = imb_ratio >= cfg.imbalance_ratio_threshold

    issues: list[str] = []
    if empty_cnt > 0 or missing_cnt > 0:
        issues.append(f"Found empty={empty_cnt} and missing={missing_cnt} text entries.")
    if dup_cnt > 0:
        issues.append(f"Detected {dup_cnt} duplicate text entry/entries.")
    if encoding_cnt > 0 or unexpected_cnt > 0:
        issues.append(
            f"Detected encoding_errors={encoding_cnt} and unexpected_types={unexpected_cnt}."
        )
    if overlap_cnt > 0:
        issues.append(
            f"Potential train/test text leakage: {overlap_cnt} overlapping text sample(s) "
            f"({overlap_ratio * 100:.1f}%)."
        )
    if imb_detected:
        issues.append(f"Label imbalance detected (ratio={imb_ratio}).")

    report = TextDataQualityReport(
        total_samples=contract.sample_count,
        empty_text_count=empty_cnt,
        missing_text_count=missing_cnt,
        duplicate_text_count=dup_cnt,
        invalid_encoding_count=encoding_cnt,
        unexpected_type_count=unexpected_cnt,
        min_char_length=min(lengths) if lengths else 0,
        max_char_length=max(lengths) if lengths else 0,
        mean_char_length=round(float(np.mean(lengths)), 2) if lengths else 0.0,
        length_outlier_indices=outlier_idx,
        label_distribution=label_dist,
        imbalance_ratio=imb_ratio,
        class_imbalance_detected=imb_detected,
        train_test_overlap_count=overlap_cnt,
        train_test_overlap_ratio=round(overlap_ratio, 6),
        issues=issues,
        warnings=list(contract.warnings),
    )
    return report, contract


def analyze_sentiment_or_text_errors(
    y_true: npt.NDArray[Any],
    y_pred: npt.NDArray[Any],
    *,
    y_proba: npt.NDArray[Any] | None = None,
    low_confidence_threshold: float = 0.6,
) -> SentimentAnalysisReport:
    """Compute per-class metrics, class imbalance, confidence stats, and error breakdown."""
    skm = importlib.import_module("sklearn.metrics")
    labels = sorted({str(v) for v in np.concatenate([y_true, y_pred])})
    y_t_str = np.asarray([str(v) for v in y_true])
    y_p_str = np.asarray([str(v) for v in y_pred])

    p_arr, r_arr, f_arr, sup_arr = skm.precision_recall_fscore_support(
        y_t_str, y_p_str, labels=labels, zero_division=0
    )
    per_class: dict[str, dict[str, float]] = {}
    for idx, lbl in enumerate(labels):
        per_class[lbl] = {
            "precision": round(float(p_arr[idx]), 6),
            "recall": round(float(r_arr[idx]), 6),
            "f1": round(float(f_arr[idx]), 6),
            "support": float(sup_arr[idx]),
        }

    true_counts = Counter(y_t_str.tolist())
    imb_ratio = (
        round(float(max(true_counts.values()) / max(1, min(true_counts.values()))), 4)
        if len(true_counts) >= 2
        else None
    )

    mean_conf: float | None = None
    low_conf_rate: float | None = None
    if y_proba is not None and y_proba.ndim in (1, 2) and len(y_proba) == len(y_true):
        confs = (
            np.maximum(y_proba, 1.0 - y_proba)
            if y_proba.ndim == 1
            else np.max(y_proba, axis=1)
        )
        mean_conf = round(float(np.mean(confs)), 6)
        low_conf_rate = round(float(np.mean(confs < low_confidence_threshold)), 6)

    errors: Counter[str] = Counter()
    for yt, yp in zip(y_t_str, y_p_str, strict=True):
        if yt != yp:
            errors[f"{yt}->{yp}"] += 1

    return SentimentAnalysisReport(
        per_class_metrics=per_class,
        class_imbalance_ratio=imb_ratio,
        mean_confidence=mean_conf,
        low_confidence_rate=low_conf_rate,
        error_count=sum(errors.values()),
        error_breakdown=dict(errors),
    )


def _perturb_single_text(
    text: str,
    *,
    strategy: str,
    max_char_edits: int,
    rng: np.random.Generator,
) -> str:
    if not text:
        return text
    if strategy == "case_change":
        return text.upper() if text != text.upper() else text.lower()
    if strategy == "whitespace_change":
        return re.sub(r"\s+", "  ", text.strip())
    if strategy == "punctuation_change":
        stripped = re.sub(r"[.,!?;:]+", "", text)
        return stripped if stripped != text else f"{text}."
    if strategy == "token_synonym_swap":
        words = text.split(" ")
        swapped = [
            _BUILTIN_SYNONYMS.get(w.lower(), w) if w.lower() in _BUILTIN_SYNONYMS else w
            for w in words
        ]
        return " ".join(swapped)
    if strategy in ("character_noise", "typo_noise"):
        chars = list(text)
        n_edits = min(max_char_edits, max(1, len(chars) // 8))
        alpha_positions = [i for i, ch in enumerate(chars) if ch.isalnum()]
        if not alpha_positions:
            return text
        for _ in range(n_edits):
            pos = int(rng.choice(alpha_positions))
            if strategy == "typo_noise" and pos + 1 < len(chars) and chars[pos + 1].isalnum():
                chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
            else:
                chars[pos] = "x" if chars[pos] != "x" else "z"
        return "".join(chars)
    if strategy == "length_variation":
        words = text.split()
        if len(words) > 4:
            return " ".join(words[: max(2, len(words) // 2)])
        return f"{text} neutral context"
    return text


def apply_text_perturbation(
    X: Any,
    *,
    strategy: str,
    max_char_edits: int = 2,
    seed: int = 42,
) -> tuple[list[str] | None, dict[str, Any], bool, str | None]:
    """Produce a copied perturbed list of strings without mutating caller data or labels."""
    contract, adapted = normalize_nlp_inputs(X)
    meaning_preserving = strategy in MEANING_PRESERVING_STRATEGIES
    params: dict[str, Any] = {
        "strategy": strategy,
        "meaning_preserving": meaning_preserving,
        "max_char_edits": max_char_edits,
        "seed": seed,
    }
    if contract.input_kind != "raw_text":
        return (
            None,
            params,
            meaning_preserving,
            f"Text perturbation '{strategy}' requires raw text string inputs.",
        )
    if strategy not in SUPPORTED_NLP_STRATEGIES:
        return None, params, meaning_preserving, f"Unsupported NLP strategy '{strategy}'."

    rng = np.random.default_rng(seed)
    perturbed = [
        _perturb_single_text(
            item if isinstance(item, str) else "",
            strategy=strategy,
            max_char_edits=max_char_edits,
            rng=rng,
        )
        for item in adapted
    ]
    return perturbed, params, meaning_preserving, None


def test_text_robustness(
    adapter: BaseModelAdapter,
    X: Any,
    y_true: Any,
    *,
    baseline_metric_value: float,
    baseline_predictions: npt.NDArray[Any],
    metric_fn: Any,
    direction: OptimizationDirection = OptimizationDirection.MAXIMIZE,
    config: NLPAuditConfig | None = None,
) -> list[DomainPerturbationScenarioResult]:
    """Run deterministic NLP perturbations separating meaning-preserving vs noise transforms."""
    cfg = config or NLPAuditConfig()
    results: list[DomainPerturbationScenarioResult] = []
    for idx, strategy in enumerate(cfg.robustness_strategies):
        pert_texts, params, meaning_pres, err = apply_text_perturbation(
            X,
            strategy=strategy,
            max_char_edits=cfg.max_char_edits,
            seed=cfg.random_seed + idx,
        )
        if pert_texts is None:
            results.append(
                DomainPerturbationScenarioResult(
                    strategy=strategy,
                    regime=TestRegime.ORDINARY_ROBUSTNESS,
                    meaning_preserving=meaning_pres,
                    parameters=params,
                    executed=False,
                    unsupported_reason=err or "NLP transformation unavailable.",
                )
            )
            continue

        pert_pred = np.asarray(adapter.predict(pert_texts))
        pert_metric = float(metric_fn(y_true, pert_pred))
        deg = (
            max(0.0, pert_metric - baseline_metric_value)
            if direction == OptimizationDirection.MINIMIZE
            else max(0.0, baseline_metric_value - pert_metric)
        )
        rel_deg = deg / max(abs(baseline_metric_value), 1e-6)
        flip_rate = float(np.mean(pert_pred != baseline_predictions))
        results.append(
            DomainPerturbationScenarioResult(
                strategy=strategy,
                regime=TestRegime.ORDINARY_ROBUSTNESS,
                meaning_preserving=meaning_pres,
                parameters=params,
                executed=True,
                baseline_metric=round(baseline_metric_value, 6),
                perturbed_metric=round(pert_metric, 6),
                degradation=round(deg, 6),
                relative_degradation=round(rel_deg, 6),
                prediction_flip_rate=round(flip_rate, 6),
                prediction_consistency=round(1.0 - flip_rate, 6),
            )
        )
    return results


def has_nltk_installed() -> bool:
    """Check whether optional nltk library is available without triggering network downloads."""
    return importlib.util.find_spec("nltk") is not None


__all__ = [
    "MEANING_PRESERVING_STRATEGIES",
    "SUPPORTED_NLP_STRATEGIES",
    "analyze_sentiment_or_text_errors",
    "apply_text_perturbation",
    "audit_text_data_quality",
    "has_nltk_installed",
    "test_text_robustness",
]
