"""LightGBM model adapter supporting sklearn estimators and native Boosters."""

from __future__ import annotations

import importlib
from typing import Any, ClassVar

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.capabilities import ModelCapabilities
from metriva.adapters.exceptions import AdapterError, UnsupportedModelError
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.models import ModelMetadata


class LightGBMAdapter(BaseModelAdapter):
    """Adapter for LightGBM estimators (LGBMClassifier/LGBMRegressor) and Boosters."""

    framework: ClassVar[FrameworkType] = FrameworkType.LIGHTGBM
    adapter_name: ClassVar[str] = "lightgbm"
    install_extra: ClassVar[str | None] = "lightgbm"
    required_packages: ClassVar[tuple[str, ...]] = ("lightgbm",)

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        """Return True for lightgbm.LGBMModel or lightgbm.Booster instances."""
        if model is None or not cls.is_available():
            return False
        lgb = importlib.import_module("lightgbm")
        return isinstance(model, (lgb.LGBMModel, lgb.Booster))

    def _is_native_booster(self) -> bool:
        if self.is_available():
            lgb = importlib.import_module("lightgbm")
            return isinstance(self.model, lgb.Booster)
        return callable(getattr(self.model, "feature_name", None)) and not hasattr(
            self.model, "get_params"
        )

    def get_capabilities(self) -> ModelCapabilities:
        """Inspect actual capabilities of the LightGBM model or Booster."""
        self.validate_model()
        is_booster = self._is_native_booster()
        has_predict = callable(getattr(self.model, "predict", None))
        has_proba = (not is_booster) and callable(getattr(self.model, "predict_proba", None))
        has_importance = hasattr(self.model, "feature_importances_") or callable(
            getattr(self.model, "feature_importance", None)
        )
        has_feat_names = bool(
            getattr(self.model, "feature_name_", None)
            or (is_booster and callable(getattr(self.model, "feature_name", None)))
        )

        return ModelCapabilities(
            predict=has_predict,
            predict_proba=has_proba,
            decision_function=False,
            feature_importance=has_importance,
            feature_names=has_feat_names,
            metadata_inspection=True,
            batch_inference=has_predict,
            serialization=True,
            native_loading=True,
        )

    def _infer_task_type(self) -> TaskType | None:
        classes = getattr(self.model, "classes_", None)
        if classes is not None:
            try:
                return (
                    TaskType.BINARY_CLASSIFICATION
                    if len(classes) == 2
                    else TaskType.MULTICLASS_CLASSIFICATION
                )
            except TypeError:
                return None
        objective = str(getattr(self.model, "objective", "") or "").lower()
        if objective in {"regression", "regression_l1", "huber", "fair", "poisson", "quantile"}:
            return TaskType.REGRESSION
        return None

    def inspect_metadata(self) -> ModelMetadata:
        """Inspect LightGBM metadata, feature names, and model attributes."""
        self.validate_model()
        input_features: list[str] = []
        raw_features = getattr(self.model, "feature_name_", None)
        if raw_features is not None:
            input_features = [str(f) for f in raw_features]
        elif callable(getattr(self.model, "feature_name", None)):
            input_features = [str(f) for f in self.model.feature_name()]

        output_info: dict[str, Any] = {}
        classes = getattr(self.model, "classes_", None)
        if classes is not None:
            output_info["classes"] = [
                c.item() if hasattr(c, "item") else c for c in classes
            ]

        return ModelMetadata(
            model_name=self._default_model_name(),
            framework=self.framework,
            model_path=self._resolved_model_path(),
            task_type=self._infer_task_type(),
            input_features=input_features,
            output_info=output_info,
            metadata={
                "model_class": type(self.model).__name__,
                "is_native_booster": self._is_native_booster(),
            },
        )

    def predict(self, inputs: Any) -> Any:
        """Execute prediction via LightGBM estimator or Booster."""
        self.validate_model()
        try:
            return self.model.predict(inputs)
        except Exception as exc:
            raise AdapterError(
                f"LightGBM prediction failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc

    def predict_proba(self, inputs: Any) -> Any:
        """Execute predict_proba on sklearn-style LightGBM classifiers."""
        self.validate_model()
        if self._is_native_booster() or not callable(getattr(self.model, "predict_proba", None)):
            raise UnsupportedModelError(
                f"LightGBM model '{self._default_model_name()}' does not support predict_proba().",
                context={"framework": self.framework.value},
            )
        try:
            return self.model.predict_proba(inputs)
        except Exception as exc:
            raise AdapterError(
                f"LightGBM predict_proba() failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc


__all__ = ["LightGBMAdapter"]
