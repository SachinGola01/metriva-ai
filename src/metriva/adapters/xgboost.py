"""XGBoost model adapter supporting sklearn estimators and native Boosters."""

from __future__ import annotations

import importlib
from typing import Any, ClassVar

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.capabilities import ModelCapabilities
from metriva.adapters.exceptions import AdapterError, UnsupportedModelError
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.models import ModelMetadata


class XGBoostAdapter(BaseModelAdapter):
    """Adapter for XGBoost estimators (XGBClassifier/XGBRegressor) and Boosters."""

    framework: ClassVar[FrameworkType] = FrameworkType.XGBOOST
    adapter_name: ClassVar[str] = "xgboost"
    install_extra: ClassVar[str | None] = "xgboost"
    required_packages: ClassVar[tuple[str, ...]] = ("xgboost",)

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        """Return True for xgboost.XGBModel or xgboost.Booster instances."""
        if model is None or not cls.is_available():
            return False
        xgb = importlib.import_module("xgboost")
        return isinstance(model, (xgb.XGBModel, xgb.Booster))

    def _is_native_booster(self) -> bool:
        if self.is_available():
            xgb = importlib.import_module("xgboost")
            return isinstance(self.model, xgb.Booster)
        return hasattr(self.model, "get_score") and not hasattr(self.model, "get_xgb_params")

    def get_capabilities(self) -> ModelCapabilities:
        """Inspect actual capabilities of the XGBoost estimator or Booster."""
        self.validate_model()
        is_booster = self._is_native_booster()
        has_predict = callable(getattr(self.model, "predict", None))
        has_proba = (not is_booster) and callable(getattr(self.model, "predict_proba", None))
        has_importance = hasattr(self.model, "feature_importances_") or callable(
            getattr(self.model, "get_score", None)
        )
        has_feat_names = bool(
            getattr(self.model, "feature_names_in_", None)
            or getattr(self.model, "feature_names", None)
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
        if objective.startswith("reg:"):
            return TaskType.REGRESSION
        return None

    def inspect_metadata(self) -> ModelMetadata:
        """Inspect XGBoost model metadata, features, and native attributes."""
        self.validate_model()
        raw_features = getattr(self.model, "feature_names_in_", None)
        if raw_features is None:
            raw_features = getattr(self.model, "feature_names", None)
        input_features = [str(f) for f in raw_features] if raw_features is not None else []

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
        """Execute prediction via XGBModel.predict or Booster.predict(DMatrix)."""
        self.validate_model()
        try:
            if self._is_native_booster():
                xgb = importlib.import_module("xgboost")
                dmatrix = inputs if isinstance(inputs, xgb.DMatrix) else xgb.DMatrix(inputs)
                return self.model.predict(dmatrix)
            return self.model.predict(inputs)
        except Exception as exc:
            raise AdapterError(
                f"XGBoost prediction failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc

    def predict_proba(self, inputs: Any) -> Any:
        """Execute predict_proba on sklearn-style XGBoost classifiers."""
        self.validate_model()
        if self._is_native_booster() or not callable(getattr(self.model, "predict_proba", None)):
            raise UnsupportedModelError(
                f"XGBoost model '{self._default_model_name()}' does not support predict_proba().",
                context={"framework": self.framework.value},
            )
        try:
            return self.model.predict_proba(inputs)
        except Exception as exc:
            raise AdapterError(
                f"XGBoost predict_proba() failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc


__all__ = ["XGBoostAdapter"]
