"""Scikit-learn model adapter implementation."""

from __future__ import annotations

import importlib
from typing import Any, ClassVar

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.capabilities import ModelCapabilities
from metriva.adapters.detection import detect_framework_hints_from_object
from metriva.adapters.exceptions import AdapterError, ModelError, UnsupportedModelError
from metriva.core.enums import FrameworkType, TaskType
from metriva.core.models import ModelMetadata

_SCALER_CLASS_NAMES = frozenset(
    {
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "Normalizer",
        "QuantileTransformer",
        "PowerTransformer",
    }
)
_ENCODER_CLASS_NAMES = frozenset(
    {
        "OneHotEncoder",
        "OrdinalEncoder",
        "TargetEncoder",
        "LabelEncoder",
        "MultiLabelBinarizer",
        "CountVectorizer",
        "TfidfVectorizer",
    }
)
_IMPUTER_CLASS_NAMES = frozenset(
    {"SimpleImputer", "KNNImputer", "IterativeImputer", "MissingIndicator"}
)


def _walk_sklearn_transformers(
    estimator: Any,
    scalers: list[str],
    encoders: list[str],
    imputers: list[str],
    expected_columns: list[str],
    state: dict[str, bool],
) -> None:
    if estimator is None or isinstance(estimator, str):
        return
    cls_name = type(estimator).__name__
    if cls_name in _SCALER_CLASS_NAMES:
        scalers.append(cls_name)
    if cls_name in _ENCODER_CLASS_NAMES:
        encoders.append(cls_name)
    if cls_name in _IMPUTER_CLASS_NAMES:
        imputers.append(cls_name)

    steps = getattr(estimator, "steps", None)
    if isinstance(steps, (list, tuple)):
        for _step_name, step_est in steps:
            _walk_sklearn_transformers(
                step_est, scalers, encoders, imputers, expected_columns, state
            )

    transformer_list = getattr(estimator, "transformers_", None) or getattr(
        estimator, "transformers", None
    )
    if isinstance(transformer_list, (list, tuple)):
        state["has_column_transformer"] = True
        for entry in transformer_list:
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                continue
            _t_name, trans_est, cols = entry[0], entry[1], entry[2]
            if isinstance(cols, (list, tuple, set)):
                for col in cols:
                    if isinstance(col, str) and col not in expected_columns:
                        expected_columns.append(col)
            _walk_sklearn_transformers(
                trans_est, scalers, encoders, imputers, expected_columns, state
            )

    sub_transformers = getattr(estimator, "transformer_list", None)
    if isinstance(sub_transformers, (list, tuple)):
        for entry in sub_transformers:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                _walk_sklearn_transformers(
                    entry[1], scalers, encoders, imputers, expected_columns, state
                )


def _inspect_sklearn_pipeline_preprocessing(model: Any) -> dict[str, Any]:
    """Summarize internal preprocessing stages inside a scikit-learn Pipeline."""
    scalers: list[str] = []
    encoders: list[str] = []
    imputers: list[str] = []
    expected_columns: list[str] = []
    state = {"has_column_transformer": False}
    _walk_sklearn_transformers(model, scalers, encoders, imputers, expected_columns, state)

    hints: dict[str, Any] = {
        "has_internal_preprocessing": bool(
            scalers or encoders or imputers or state["has_column_transformer"]
        ),
        "has_internal_scaler": bool(scalers),
        "has_internal_encoder": bool(encoders),
        "has_internal_imputer": bool(imputers),
        "has_scaler": bool(scalers),
        "has_encoder": bool(encoders),
        "has_imputer": bool(imputers),
        "has_column_transformer": state["has_column_transformer"],
        "scaler_steps": scalers,
        "encoder_steps": encoders,
        "imputer_steps": imputers,
    }
    if expected_columns:
        hints["expected_input_columns"] = expected_columns
    return hints


class SklearnAdapter(BaseModelAdapter):
    """Concrete adapter for fitted scikit-learn estimators and Pipelines."""

    framework: ClassVar[FrameworkType] = FrameworkType.SCIKIT_LEARN
    adapter_name: ClassVar[str] = "sklearn"
    install_extra: ClassVar[str | None] = "sklearn"
    required_packages: ClassVar[tuple[str, ...]] = ("sklearn",)

    @classmethod
    def can_handle(cls, model: Any) -> bool:
        """Return True for native scikit-learn BaseEstimator instances."""
        if model is None or not cls.is_available():
            return False
        # Exclude XGBoost/LightGBM sklearn-API wrappers so their dedicated adapters win.
        hints = detect_framework_hints_from_object(model)
        if FrameworkType.XGBOOST in hints or FrameworkType.LIGHTGBM in hints:
            return False
        sklearn_base = importlib.import_module("sklearn.base")
        return bool(isinstance(model, sklearn_base.BaseEstimator))

    def _final_estimator(self) -> Any:
        """Return the underlying estimator (unwrapping Pipeline if applicable)."""
        if self.is_available():
            sklearn_pipeline = importlib.import_module("sklearn.pipeline")
            if isinstance(self.model, sklearn_pipeline.Pipeline) and self.model.steps:
                return self.model.steps[-1][1]
        return self.model

    def validate_model(self) -> None:
        """Validate that the wrapped scikit-learn estimator is non-None and fitted."""
        super().validate_model()
        self.ensure_available()
        sklearn_validation = importlib.import_module("sklearn.utils.validation")
        sklearn_exceptions = importlib.import_module("sklearn.exceptions")
        try:
            sklearn_validation.check_is_fitted(self.model)
        except sklearn_exceptions.NotFittedError as exc:
            raise ModelError(
                f"Scikit-learn model '{self._default_model_name()}' is not fitted.",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc

    def _has_feature_importance(self) -> bool:
        est = self._final_estimator()
        return hasattr(est, "feature_importances_") or hasattr(est, "coef_")

    def get_capabilities(self) -> ModelCapabilities:
        """Inspect actual runtime capabilities of the bound estimator or Pipeline."""
        self.validate_model()
        has_predict = callable(getattr(self.model, "predict", None))
        has_proba = callable(getattr(self.model, "predict_proba", None))
        has_decision = callable(getattr(self.model, "decision_function", None))
        has_feat_names = hasattr(self.model, "feature_names_in_")
        has_importance = self._has_feature_importance()

        return ModelCapabilities(
            predict=has_predict,
            predict_proba=has_proba,
            decision_function=has_decision,
            feature_importance=has_importance,
            feature_names=has_feat_names,
            metadata_inspection=True,
            batch_inference=has_predict,
            serialization=True,
            native_loading=False,
            capability_notes={
                "native_loading": (
                    "Scikit-learn models typically serialize via pickle/joblib, which "
                    "requires explicit trust validation before loading."
                ),
            },
        )

    def _infer_task_type(self) -> TaskType | None:
        sklearn_base = importlib.import_module("sklearn.base")
        if sklearn_base.is_classifier(self.model):
            classes = getattr(self.model, "classes_", None)
            if classes is not None:
                try:
                    n_classes = len(classes)
                except TypeError:
                    return None
                if n_classes == 2:
                    return TaskType.BINARY_CLASSIFICATION
                if n_classes > 2:
                    return TaskType.MULTICLASS_CLASSIFICATION
            return None
        if sklearn_base.is_regressor(self.model):
            return TaskType.REGRESSION
        if sklearn_base.is_clusterer(self.model):
            return TaskType.CLUSTERING
        return None

    def inspect_metadata(self) -> ModelMetadata:
        """Extract framework, task, feature names, and output metadata."""
        self.validate_model()
        sklearn_mod = importlib.import_module("sklearn")
        sklearn_pipeline = importlib.import_module("sklearn.pipeline")

        raw_feat_names = getattr(self.model, "feature_names_in_", None)
        input_features = (
            [str(name) for name in raw_feat_names] if raw_feat_names is not None else []
        )
        n_features = getattr(self.model, "n_features_in_", None)

        output_info: dict[str, Any] = {}
        classes = getattr(self.model, "classes_", None)
        if classes is not None:
            output_info["classes"] = [
                item.item() if hasattr(item, "item") else item for item in classes
            ]
            output_info["n_classes"] = len(output_info["classes"])

        is_pipeline = isinstance(self.model, sklearn_pipeline.Pipeline)
        extra_meta: dict[str, Any] = {
            "estimator_class": type(self.model).__name__,
            "estimator_module": type(self.model).__module__,
            "sklearn_version": getattr(sklearn_mod, "__version__", "unknown"),
            "is_pipeline": is_pipeline,
        }
        if is_pipeline:
            step_names = [(name, type(step).__name__) for name, step in self.model.steps]
            extra_meta["pipeline_steps"] = step_names
            preprocessing_hints = _inspect_sklearn_pipeline_preprocessing(self.model)
            extra_meta.update(preprocessing_hints)
        if n_features is not None:
            extra_meta["n_features_in"] = int(n_features)
        feature_names_in = getattr(self.model, "feature_names_in_", None)
        if feature_names_in is not None:
            extra_meta["feature_names_in"] = [str(name) for name in feature_names_in]

        return ModelMetadata(
            model_name=self._default_model_name(),
            framework=self.framework,
            model_path=self._resolved_model_path(),
            task_type=self._infer_task_type(),
            input_features=input_features,
            output_info=output_info,
            metadata=extra_meta,
        )

    def get_feature_importance(self) -> dict[str, float] | None:
        """Extract feature_importances_ or normalized linear coef_ if available."""
        self.validate_model()
        est = self._final_estimator()
        raw_values: Any = None
        if hasattr(est, "feature_importances_"):
            raw_values = est.feature_importances_
        elif hasattr(est, "coef_"):
            coef = est.coef_
            numpy = importlib.import_module("numpy")
            arr = numpy.asarray(coef, dtype=float)
            raw_values = numpy.abs(arr).mean(axis=0) if arr.ndim > 1 else numpy.abs(arr)

        if raw_values is None:
            return None

        values_list = [float(val) for val in raw_values]
        feat_names = self.get_input_features()
        if len(feat_names) != len(values_list):
            feat_names = [f"feature_{idx}" for idx in range(len(values_list))]
        return dict(zip(feat_names, values_list, strict=True))

    def predict(self, inputs: Any) -> Any:
        """Run estimator.predict(inputs)."""
        self.validate_model()
        if not callable(getattr(self.model, "predict", None)):
            raise UnsupportedModelError(
                f"Scikit-learn model '{self._default_model_name()}' has no predict() method."
            )
        try:
            return self.model.predict(inputs)
        except Exception as exc:
            raise AdapterError(
                f"Scikit-learn predict() failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc

    def predict_proba(self, inputs: Any) -> Any:
        """Run estimator.predict_proba(inputs) when supported."""
        self.validate_model()
        if not callable(getattr(self.model, "predict_proba", None)):
            raise UnsupportedModelError(
                f"Model '{self._default_model_name()}' does not support predict_proba().",
                context={"framework": self.framework.value},
            )
        try:
            return self.model.predict_proba(inputs)
        except Exception as exc:
            raise AdapterError(
                f"Scikit-learn predict_proba() failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc

    def decision_function(self, inputs: Any) -> Any:
        """Run estimator.decision_function(inputs) when supported."""
        self.validate_model()
        if not callable(getattr(self.model, "decision_function", None)):
            raise UnsupportedModelError(
                f"Model '{self._default_model_name()}' does not support decision_function().",
                context={"framework": self.framework.value},
            )
        try:
            return self.model.decision_function(inputs)
        except Exception as exc:
            raise AdapterError(
                f"Scikit-learn decision_function() failed: {exc}",
                context={"framework": self.framework.value},
                cause=exc,
            ) from exc


__all__ = ["SklearnAdapter"]
