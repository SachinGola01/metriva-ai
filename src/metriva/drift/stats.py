"""Deterministic statistical methods for data, prediction, and concept drift."""

from __future__ import annotations

import importlib
import math
from collections import Counter
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.drift.config import MultipleComparisonMethod


def _get_scipy_stats() -> Any | None:
    """Import scipy.stats lazily if present (avoiding top-level stubless dependency)."""
    try:
        return importlib.import_module("scipy.stats")
    except Exception:
        return None


def compute_js_divergence(
    p: npt.NDArray[np.float64],
    q: npt.NDArray[np.float64],
    *,
    eps: float = 1e-12,
) -> float:
    """Compute base-2 Jensen-Shannon divergence bounded in [0.0, 1.0]."""
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    p_sum = float(np.sum(p_arr))
    q_sum = float(np.sum(q_arr))
    if p_sum <= 0.0 or q_sum <= 0.0:
        return 0.0
    p_norm = (p_arr / p_sum) + eps
    q_norm = (q_arr / q_sum) + eps
    p_norm = p_norm / float(np.sum(p_norm))
    q_norm = q_norm / float(np.sum(q_norm))
    m = 0.5 * (p_norm + q_norm)

    kl_pm = float(np.sum(p_norm * np.log2(p_norm / m)))
    kl_qm = float(np.sum(q_norm * np.log2(q_norm / m)))
    jsd = 0.5 * (kl_pm + kl_qm)
    return float(max(0.0, min(1.0, jsd)))


def compute_numeric_psi_and_jsd(
    ref: npt.NDArray[np.float64],
    cur: npt.NDArray[np.float64],
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Compute Population Stability Index (PSI) and Jensen-Shannon divergence for numeric data."""
    if len(ref) == 0 or len(cur) == 0:
        return 0.0, 0.0

    quantiles = np.linspace(0.0, 100.0, n_bins + 1)
    edges = np.percentile(ref, quantiles)
    edges = np.unique(edges)
    if len(edges) < 2:
        val = float(ref[0])
        if float(np.std(cur)) == 0.0 and float(cur[0]) == val:
            return 0.0, 0.0
        # Degenerate constant reference: build two bins splitting below/above val
        edges = np.array([-np.inf, val - 1e-9, val + 1e-9, np.inf], dtype=float)
    else:
        edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    return compute_discrete_psi_and_jsd(ref_counts, cur_counts, eps=eps)


def compute_discrete_psi_and_jsd(
    ref_counts: npt.NDArray[Any],
    cur_counts: npt.NDArray[Any],
    *,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Compute PSI and base-2 JSD from aligned bin/category count arrays."""
    ref_arr = np.asarray(ref_counts, dtype=float)
    cur_arr = np.asarray(cur_counts, dtype=float)
    ref_tot = float(np.sum(ref_arr))
    cur_tot = float(np.sum(cur_arr))
    if ref_tot <= 0.0 or cur_tot <= 0.0:
        return 0.0, 0.0

    p = ref_arr / ref_tot
    q = cur_arr / cur_tot
    if float(np.max(np.abs(p - q))) < 1e-12:
        return 0.0, 0.0

    p_clip = np.maximum(p, eps)
    q_clip = np.maximum(q, eps)
    p_clip = p_clip / float(np.sum(p_clip))
    q_clip = q_clip / float(np.sum(q_clip))

    psi = float(np.sum((q_clip - p_clip) * np.log(q_clip / p_clip)))
    jsd = compute_js_divergence(p, q, eps=1e-12)
    return max(0.0, psi), jsd


def _kolmogorov_asymptotic_p(d_stat: float, n1: int, n2: int) -> float:
    if d_stat <= 0.0:
        return 1.0
    en = math.sqrt((n1 * n2) / float(n1 + n2))
    lam = (en + 0.12 + 0.11 / max(1.0, en)) * d_stat
    if lam <= 0.0:
        return 1.0
    total = 0.0
    for j in range(1, 101):
        term = ((-1.0) ** (j - 1)) * math.exp(-2.0 * (j * j) * (lam * lam))
        total += term
        if abs(term) < 1e-12:
            break
    return float(max(0.0, min(1.0, 2.0 * total)))


def compute_ks_2samp(
    ref: npt.NDArray[np.float64],
    cur: npt.NDArray[np.float64],
) -> tuple[float, float] | None:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    if len(ref) < 2 or len(cur) < 2:
        return None
    stats_mod = _get_scipy_stats()
    if stats_mod is not None:
        res = stats_mod.ks_2samp(ref, cur)
        stat = float(res.statistic)
        pval = float(res.pvalue)
        if math.isfinite(stat) and math.isfinite(pval):
            return max(0.0, min(1.0, stat)), max(0.0, min(1.0, pval))

    data_all = np.sort(np.concatenate([ref, cur]))
    cdf1 = np.searchsorted(np.sort(ref), data_all, side="right") / float(len(ref))
    cdf2 = np.searchsorted(np.sort(cur), data_all, side="right") / float(len(cur))
    d_stat = float(np.max(np.abs(cdf1 - cdf2)))
    pval = _kolmogorov_asymptotic_p(d_stat, len(ref), len(cur))
    return max(0.0, min(1.0, d_stat)), pval


def compute_chi2_categorical(
    ref_labels: list[str],
    cur_labels: list[str],
) -> tuple[float | None, float | None, float, float, str | None]:
    """Compute PSI, JSD, and Chi-square homogeneity test for categorical samples."""
    if not ref_labels or not cur_labels:
        return None, None, 0.0, 0.0, "Insufficient non-missing categorical samples."

    ref_counter = Counter(ref_labels)
    cur_counter = Counter(cur_labels)
    categories = sorted(set(ref_counter) | set(cur_counter))
    ref_counts = np.array([ref_counter.get(c, 0) for c in categories], dtype=float)
    cur_counts = np.array([cur_counter.get(c, 0) for c in categories], dtype=float)

    psi, jsd = compute_discrete_psi_and_jsd(ref_counts, cur_counts)
    if len(categories) < 2:
        return (
            None,
            None,
            psi,
            jsd,
            "Fewer than 2 observed categories across reference and current.",
        )

    table = np.vstack([ref_counts, cur_counts])
    col_sums = table.sum(axis=0)
    nonzero_cols = col_sums > 0
    table = table[:, nonzero_cols]
    if table.shape[1] < 2:
        return None, None, psi, jsd, "Fewer than 2 populated categories for chi-square test."

    stats_mod = _get_scipy_stats()
    if stats_mod is not None:
        chi2, pval, _, _ = stats_mod.chi2_contingency(table, correction=False)
        return (
            float(max(0.0, chi2)),
            float(max(0.0, min(1.0, pval))),
            psi,
            jsd,
            None,
        )

    # Pure NumPy chi-square fallback (exact statistic)
    tot = float(table.sum())
    row_sums = table.sum(axis=1, keepdims=True)
    c_sums = table.sum(axis=0, keepdims=True)
    expected = (row_sums @ c_sums) / tot
    chi2_val = float(np.sum(((table - expected) ** 2) / np.maximum(expected, 1e-12)))
    dof = max(1, table.shape[1] - 1)
    # Wilson-Hilferty normal approximation to chi2 survival when scipy absent
    z = (((chi2_val / dof) ** (1.0 / 3.0)) - (1.0 - 2.0 / (9.0 * dof))) / math.sqrt(
        2.0 / (9.0 * dof)
    )
    pval_approx = 0.5 * math.erfc(z / math.sqrt(2.0))
    return max(0.0, chi2_val), float(max(0.0, min(1.0, pval_approx))), psi, jsd, None


def adjust_p_values(
    p_values: list[float | None],
    method: MultipleComparisonMethod,
) -> list[float | None]:
    """Adjust p-values for multiple hypothesis testing across features."""
    indexed = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None]
    m = len(indexed)
    result: list[float | None] = [None] * len(p_values)
    if m == 0:
        return result

    if method == MultipleComparisonMethod.NONE:
        for idx, val in indexed:
            result[idx] = max(0.0, min(1.0, val))
        return result

    if method == MultipleComparisonMethod.BONFERRONI:
        for idx, val in indexed:
            result[idx] = max(0.0, min(1.0, val * m))
        return result

    # Benjamini-Hochberg FDR control with step-up monotonicity
    indexed.sort(key=lambda pair: pair[1])
    raw_adj = [0.0] * m
    for rank_0, (_, pval) in enumerate(indexed):
        rank = rank_0 + 1
        raw_adj[rank_0] = (pval * m) / float(rank)

    running_min = 1.0
    for pos in range(m - 1, -1, -1):
        running_min = min(running_min, raw_adj[pos])
        orig_idx = indexed[pos][0]
        result[orig_idx] = max(0.0, min(1.0, running_min))
    return result


__all__ = [
    "adjust_p_values",
    "compute_chi2_categorical",
    "compute_discrete_psi_and_jsd",
    "compute_js_divergence",
    "compute_ks_2samp",
    "compute_numeric_psi_and_jsd",
]
