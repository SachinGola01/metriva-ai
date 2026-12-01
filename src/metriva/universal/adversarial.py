"""Defensive bounded adversarial & stress perturbation testing (non-certifying)."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.adapters.base import BaseModelAdapter
from metriva.core.enums import ModelDomain
from metriva.evaluation.metrics import OptimizationDirection
from metriva.universal.config import AdversarialTestConfig, TestRegime
from metriva.universal.exceptions import AdversarialBudgetError
from metriva.universal.nlp import _perturb_single_text
from metriva.universal.results import (
    AdversarialAssessmentReport,
    DomainPerturbationScenarioResult,
)


def _try_pytorch_fgsm(
    adapter: BaseModelAdapter,
    X_arr: npt.NDArray[Any],
    y_true: Any,
    *,
    epsilon_scaled: float,
) -> tuple[npt.NDArray[Any] | None, str | None]:
    """Optional signed-gradient FGSM bounded within [-epsilon_scaled, +epsilon_scaled]."""
    if adapter.framework.value != "pytorch" or y_true is None:
        return None, None
    if importlib.util.find_spec("torch") is None:
        return None, None
    try:
        torch = importlib.import_module("torch")
        model = adapter.model
        was_training = bool(getattr(model, "training", False))
        model.eval()
        tensor_x = torch.tensor(X_arr, dtype=torch.float32, requires_grad=True)
        tensor_y = torch.tensor(np.asarray(y_true).ravel(), dtype=torch.long)
        logits = model(tensor_x)
        if not isinstance(logits, torch.Tensor) or logits.ndim < 2:
            return None, None
        loss = torch.nn.functional.cross_entropy(logits, tensor_y)
        loss.backward()
        if tensor_x.grad is None:
            return None, None
        pert = tensor_x.detach() + epsilon_scaled * tensor_x.grad.detach().sign()
        delta = np.clip(pert.numpy() - X_arr, -epsilon_scaled, epsilon_scaled)
        if was_training:
            model.train()
        return (X_arr + delta).astype(X_arr.dtype), "fgsm_linf_gradient"
    except Exception:
        return None, None


def run_adversarial_test(
    adapter: BaseModelAdapter,
    X: Any,
    y_true: Any = None,
    *,
    domain: ModelDomain,
    baseline_metric_value: float | None = None,
    baseline_predictions: npt.NDArray[Any] | None = None,
    metric_fn: Any = None,
    direction: OptimizationDirection = OptimizationDirection.MAXIMIZE,
    config: AdversarialTestConfig | None = None,
) -> AdversarialAssessmentReport:
    """Execute bounded empirical defensive perturbation tests with explicit non-certification."""
    cfg = config or AdversarialTestConfig(enabled=True, domain=domain)
    if cfg.epsilon <= 0.0 or cfg.max_char_edits < 1:
        raise AdversarialBudgetError(
            "Adversarial budget must satisfy epsilon > 0 and max_char_edits >= 1."
        )

    base_pred = (
        np.asarray(baseline_predictions)
        if baseline_predictions is not None
        else np.asarray(adapter.predict(X))
    )
    if baseline_metric_value is None and metric_fn is not None and y_true is not None:
        baseline_metric_value = float(metric_fn(y_true, base_pred))

    rng = np.random.default_rng(cfg.random_seed)
    scenarios: list[DomainPerturbationScenarioResult] = []
    warnings: list[str] = []

    def _record_scenario(
        *,
        strategy: str,
        X_pert: Any,
        params: dict[str, Any],
        budget_used: float,
        budget_ok: bool,
        meaning_preserving: bool | None = None,
    ) -> None:
        pert_pred = np.asarray(adapter.predict(X_pert))
        flip_rate = float(np.mean(pert_pred != base_pred))
        pert_metric: float | None = None
        deg: float | None = None
        rel_deg: float | None = None
        if metric_fn is not None and y_true is not None and baseline_metric_value is not None:
            pert_metric = float(metric_fn(y_true, pert_pred))
            deg = (
                max(0.0, pert_metric - baseline_metric_value)
                if direction == OptimizationDirection.MINIMIZE
                else max(0.0, baseline_metric_value - pert_metric)
            )
            rel_deg = deg / max(abs(baseline_metric_value), 1e-6)
        scenarios.append(
            DomainPerturbationScenarioResult(
                strategy=strategy,
                regime=cfg.regime,
                meaning_preserving=meaning_preserving,
                parameters=params,
                budget_used=round(budget_used, 6),
                budget_within_limit=budget_ok,
                executed=True,
                baseline_metric=round(baseline_metric_value, 6)
                if baseline_metric_value is not None
                else None,
                perturbed_metric=round(pert_metric, 6) if pert_metric is not None else None,
                degradation=round(deg, 6) if deg is not None else None,
                relative_degradation=round(rel_deg, 6) if rel_deg is not None else None,
                prediction_flip_rate=round(flip_rate, 6),
                prediction_consistency=round(1.0 - flip_rate, 6),
            )
        )

    if domain == ModelDomain.VISION:
        if not isinstance(X, np.ndarray) or not np.issubdtype(X.dtype, np.number):
            scenarios.append(
                DomainPerturbationScenarioResult(
                    strategy="vision_linf_pixel",
                    regime=cfg.regime,
                    executed=False,
                    unsupported_reason=(
                        "Adversarial vision test requires numeric image array batch."
                    ),
                )
            )
        else:
            is_u8 = np.issubdtype(X.dtype, np.uint8)
            scale = 255.0 if is_u8 or float(np.max(X)) > 1.5 else 1.0
            eff_eps = cfg.epsilon * scale * (
                cfg.stress_multiplier if cfg.regime == TestRegime.STRESS_TESTING else 1.0
            )
            fgsm_x, fgsm_kind = _try_pytorch_fgsm(
                adapter, X.astype(float), y_true, epsilon_scaled=eff_eps
            )
            if fgsm_x is not None and fgsm_kind is not None:
                delta = np.clip(fgsm_x - X.astype(float), -eff_eps, eff_eps)
                used = float(np.max(np.abs(delta)))
                out_arr = np.clip(X.astype(float) + delta, 0.0, scale)
                _record_scenario(
                    strategy=fgsm_kind,
                    X_pert=np.rint(out_arr).astype(np.uint8)
                    if is_u8
                    else out_arr.astype(X.dtype),
                    params={
                        "epsilon": cfg.epsilon,
                        "scaled_linf": round(eff_eps, 6),
                        "seed": cfg.random_seed,
                    },
                    budget_used=used / scale,
                    budget_ok=used <= eff_eps + 1e-6,
                )

            # Black-box Rademacher L_inf pixel perturbation
            signs = rng.choice([-1.0, 1.0], size=X.shape)
            delta = signs * eff_eps
            raw_pert = np.clip(X.astype(float) + delta, 0.0, scale)
            final_pert = np.rint(raw_pert).astype(np.uint8) if is_u8 else raw_pert.astype(X.dtype)
            actual_linf = float(np.max(np.abs(final_pert.astype(float) - X.astype(float)))) / scale
            mult_val = cfg.stress_multiplier if cfg.regime == TestRegime.STRESS_TESTING else 1.0
            _record_scenario(
                strategy="linf_rademacher_pixel",
                X_pert=final_pert,
                params={
                    "epsilon": cfg.epsilon,
                    "regime": cfg.regime.value,
                    "seed": cfg.random_seed,
                },
                budget_used=actual_linf,
                budget_ok=actual_linf <= (
                    cfg.epsilon * mult_val + (1.0 / scale if is_u8 else 1e-6)
                ),
            )

    elif domain == ModelDomain.NLP:
        if not isinstance(X, (list, tuple, np.ndarray)) or (
            len(X) > 0 and not isinstance(X[0], str)
        ):
            scenarios.append(
                DomainPerturbationScenarioResult(
                    strategy="nlp_char_budget",
                    regime=cfg.regime,
                    executed=False,
                    unsupported_reason="NLP adversarial test requires raw string sequences.",
                )
            )
        else:
            texts = [str(it) for it in X]
            budget = (
                cfg.max_char_edits * round(cfg.stress_multiplier)
                if cfg.regime == TestRegime.STRESS_TESTING
                else cfg.max_char_edits
            )
            typo_pert = [
                _perturb_single_text(t, strategy="typo_noise", max_char_edits=budget, rng=rng)
                for t in texts
            ]
            ws_pert = [
                _perturb_single_text(
                    t, strategy="whitespace_change", max_char_edits=budget, rng=rng
                )
                for t in texts
            ]
            _record_scenario(
                strategy="bounded_char_typo",
                X_pert=typo_pert,
                params={"max_char_edits": budget, "seed": cfg.random_seed},
                budget_used=float(budget),
                budget_ok=True,
                meaning_preserving=False,
            )
            _record_scenario(
                strategy="whitespace_punctuation_shift",
                X_pert=ws_pert,
                params={"seed": cfg.random_seed},
                budget_used=0.0,
                budget_ok=True,
                meaning_preserving=True,
            )

    else:
        # Tabular / Time Series continuous numeric bounded L_inf & boundary tests
        cls = type(X)
        is_df = cls.__name__ == "DataFrame" and cls.__module__.startswith("pandas")
        arr = X.to_numpy(dtype=float, copy=True) if is_df else np.array(X, dtype=float, copy=True)
        col_std = np.nanstd(arr, axis=0)
        col_std = np.where(col_std > 1e-8, col_std, 1.0)
        mult = cfg.stress_multiplier if cfg.regime == TestRegime.STRESS_TESTING else 1.0
        eps_bound = cfg.epsilon * mult * col_std
        tab_signs = rng.choice([-1.0, 1.0], size=arr.shape)
        if arr.ndim == 2 and cfg.max_feature_fraction < 1.0:
            n_cols = arr.shape[1]
            k_cols = max(1, round(n_cols * cfg.max_feature_fraction))
            chosen_cols = rng.choice(n_cols, size=k_cols, replace=False)
            mask = np.zeros_like(arr, dtype=bool)
            mask[:, chosen_cols] = True
            delta = np.where(mask, tab_signs * eps_bound, 0.0)
        else:
            delta = tab_signs * eps_bound

        pert_arr = arr + delta
        if is_df:
            pert_input: Any = X.copy()
            for c_idx, c_name in enumerate(pert_input.columns):
                pert_input[c_name] = pert_arr[:, c_idx]
        else:
            pert_input = pert_arr

        norm_used = float(np.max(np.abs(delta / np.where(col_std > 0, col_std, 1.0))))
        strat_name = (
            "linf_feature_budget"
            if cfg.regime != TestRegime.STRESS_TESTING
            else "boundary_stress_shift"
        )
        _record_scenario(
            strategy=strat_name,
            X_pert=pert_input,
            params={
                "epsilon": cfg.epsilon,
                "max_feature_fraction": cfg.max_feature_fraction,
                "multiplier": mult,
                "seed": cfg.random_seed,
            },
            budget_used=norm_used,
            budget_ok=norm_used <= (cfg.epsilon * mult + 1e-6),
        )

    exec_scens = [s for s in scenarios if s.executed]
    worst_deg = max(
        (s.degradation for s in exec_scens if s.degradation is not None),
        default=None,
    )
    max_flip = max(
        (s.prediction_flip_rate for s in exec_scens if s.prediction_flip_rate is not None),
        default=None,
    )
    rob_score = (
        round(max(0.0, min(100.0, 100.0 * (1.0 - max_flip))), 2)
        if max_flip is not None
        else None
    )

    return AdversarialAssessmentReport(
        regime=cfg.regime,
        domain=domain,
        is_formal_certification=False,
        budget=cfg.model_dump(mode="json"),
        scenarios=scenarios,
        worst_case_degradation=worst_deg,
        max_flip_rate=max_flip,
        robustness_score=rob_score,
        warnings=warnings,
    )


__all__ = ["run_adversarial_test"]
