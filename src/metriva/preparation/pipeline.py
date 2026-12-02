"""Split-safe, non-mutating data preparation pipeline and multi-format exporters."""

from __future__ import annotations

import copy
import csv
import importlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from metriva.data_quality.results import DataQualityResult
from metriva.preparation.config import (
    EncodingStrategy,
    ImbalanceStrategy,
    MissingCategoricalStrategy,
    MissingNumericStrategy,
    OutlierStrategy,
    PreparationConfig,
    PreparationMode,
    ScalingStrategy,
    TransformationSafety,
)
from metriva.preparation.results import (
    AppliedPreparationOperation,
    PreparationPlan,
    PreparationStepSpec,
    finite_or_none,
)

_MISSING_STRING_TOKENS = frozenset(
    {"", "na", "n/a", "null", "none", "nan", "?", "--", "unknown", "missing"}
)
_INF_STRING_TOKENS = frozenset({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})
_TRUE_TOKENS = frozenset({"true", "yes", "y", "t"})
_FALSE_TOKENS = frozenset({"false", "no", "n", "f"})


def is_pandas_dataframe(obj: Any) -> bool:
    """Detect a pandas DataFrame without requiring pandas at import time."""
    return (
        obj is not None
        and getattr(type(obj), "__module__", "").startswith("pandas.")
        and hasattr(obj, "columns")
        and hasattr(obj, "to_dict")
    )


def _is_missing_cell(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(np.isnan(val))
    try:
        if type(val).__name__ in {"NAType", "NaTType"}:
            return True
    except Exception:
        pass
    return False


def _is_inf_cell(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (float, int, np.number)):
        try:
            return bool(np.isinf(float(val)))
        except (TypeError, ValueError, OverflowError):
            return False
    return False


def _to_python_scalar(val: Any) -> Any:
    if _is_missing_cell(val):
        return None
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        f = float(val)
        return f if math.isfinite(f) else val
    return val


def _table_from_input(
    data: Any,
    *,
    target: Any = None,
    feature_names: list[str] | None = None,
    target_column_name: str | None = None,
) -> tuple[list[str], list[dict[str, Any]], str]:
    """Deep-copy raw DataFrame / dict / ndarray / records into an isolated table."""
    if is_pandas_dataframe(data):
        df_copy = data.copy(deep=True)
        cols = [str(c) for c in df_copy.columns]
        raw_records = df_copy.to_dict(orient="records")
        rows = [{str(k): _to_python_scalar(v) for k, v in rec.items()} for rec in raw_records]
        kind = "dataframe"
    elif isinstance(data, dict):
        cols = [str(k) for k in data]
        n_rows = max((len(v) for v in data.values()), default=0)
        rows = []
        for idx in range(n_rows):
            row: dict[str, Any] = {}
            for col in cols:
                seq = data[col]
                val = seq[idx] if idx < len(seq) else None
                row[col] = _to_python_scalar(val)
            rows.append(row)
        kind = "dict"
    elif isinstance(data, list):
        if data and isinstance(data[0], dict):
            cols = []
            for rec in data:
                for k in rec:
                    sk = str(k)
                    if sk not in cols:
                        cols.append(sk)
            rows = [{col: _to_python_scalar(rec.get(col)) for col in cols} for rec in data]
            kind = "records"
        else:
            arr = np.asarray(data)
            return _table_from_input(
                arr,
                target=target,
                feature_names=feature_names,
                target_column_name=target_column_name,
            )
    else:
        arr = np.asarray(data).copy()
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        n_cols = arr.shape[1] if arr.ndim >= 2 else 0
        cols = (
            list(feature_names)
            if feature_names and len(feature_names) == n_cols
            else [f"feature_{i}" for i in range(n_cols)]
        )
        rows = [
            {cols[j]: _to_python_scalar(arr[i, j]) for j in range(n_cols)}
            for i in range(arr.shape[0])
        ]
        kind = "ndarray"

    if target is not None:
        t_name = target_column_name or "target"
        t_arr = list(target) if not isinstance(target, np.ndarray) else target.tolist()
        if t_name not in cols:
            cols.append(t_name)
        for idx, row in enumerate(rows):
            row[t_name] = _to_python_scalar(t_arr[idx]) if idx < len(t_arr) else None

    return cols, rows, kind


def _rows_to_output(
    cols: list[str],
    rows: list[dict[str, Any]],
    *,
    kind: str,
) -> Any:
    if kind == "dataframe":
        try:
            pd = importlib.import_module("pandas")
            return pd.DataFrame([{c: row.get(c) for c in cols} for row in rows], columns=cols)
        except ImportError:
            pass
    if kind == "ndarray":
        if not rows:
            return np.empty((0, len(cols)), dtype=float)
        matrix = [[row.get(c) if row.get(c) is not None else np.nan for c in cols] for row in rows]
        return np.asarray(matrix)
    if kind == "records":
        return [{c: row.get(c) for c in cols} for row in rows]
    return {c: [row.get(c) for row in rows] for c in cols}


def _try_parse_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float, np.number)):
        return float(val)
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def _try_parse_datetime_key(val: Any) -> tuple[int, Any]:
    if val is None:
        return (1, "")
    if isinstance(val, datetime):
        return (0, val.timestamp())
    if isinstance(val, str):
        stripped = val.strip()
        try:
            return (0, datetime.fromisoformat(stripped.replace("Z", "+00:00")).timestamp())
        except ValueError:
            for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y", "%m/%d/%Y"):
                try:
                    return (0, datetime.strptime(stripped, fmt).timestamp())
                except ValueError:
                    continue
    return (0, str(val))


def _canonical_cell(val: Any) -> tuple[int, Any]:
    if _is_missing_cell(val):
        return (0, None)
    if isinstance(val, bool):
        return (1, int(val))
    if isinstance(val, (int, float, np.number)):
        return (2, float(val))
    return (3, str(val))


def _split_features_and_target(
    cols: list[str],
    rows: list[dict[str, Any]],
    *,
    target_col: str | None,
    output_kind: str,
) -> tuple[Any, Any, list[str]]:
    feat_cols = [c for c in cols if c != target_col]
    y_out: Any = None
    if target_col and target_col in cols:
        y_vals = [row.get(target_col) for row in rows]
        y_out = np.asarray(y_vals)
    if output_kind == "dataframe":
        try:
            pd = importlib.import_module("pandas")
            x_df = pd.DataFrame([{c: r.get(c) for c in feat_cols} for r in rows], columns=feat_cols)
            return x_df, y_out, feat_cols
        except ImportError:
            pass
    if not rows:
        return np.empty((0, len(feat_cols)), dtype=float), y_out, feat_cols
    all_numeric = True
    for r in rows:
        for c in feat_cols:
            v = r.get(c)
            if v is not None and not isinstance(v, (int, float, bool, np.number)):
                all_numeric = False
                break
        if not all_numeric:
            break
    if all_numeric:
        mat = np.asarray(
            [[float(r[c]) if r.get(c) is not None else np.nan for c in feat_cols] for r in rows],
            dtype=float,
        )
    else:
        mat = np.asarray(
            [[r.get(c) for c in feat_cols] for r in rows],
            dtype=object,
        )
    return mat, y_out, feat_cols


def _export_table(
    cols: list[str],
    rows: list[dict[str, Any]],
    *,
    export_dir: str,
    stem: str,
    export_format: str,
    metadata: dict[str, Any],
) -> dict[str, str]:
    target_dir = Path(export_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    fmt = export_format.lower().strip()
    exported: dict[str, str] = {}

    if fmt == "csv":
        out_path = target_dir / f"{stem}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=cols)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        c: (
                            ""
                            if _is_missing_cell(row.get(c))
                            else (None if _is_inf_cell(row.get(c)) else row.get(c))
                        )
                        for c in cols
                    }
                )
        exported["dataset"] = str(out_path)
    elif fmt == "json":
        out_path = target_dir / f"{stem}.json"
        clean_rows = []
        for row in rows:
            clean_rows.append(
                {
                    c: (
                        None
                        if (_is_missing_cell(row.get(c)) or _is_inf_cell(row.get(c)))
                        else _to_python_scalar(row.get(c))
                    )
                    for c in cols
                }
            )
        out_path.write_text(json.dumps(clean_rows, indent=2, allow_nan=False), encoding="utf-8")
        exported["dataset"] = str(out_path)
    elif fmt == "parquet":
        try:
            pd = importlib.import_module("pandas")
            importlib.import_module("pyarrow")
        except ImportError as exc:
            raise ImportError(f"No module named '{exc.name or 'pyarrow'}'") from exc
        out_path = target_dir / f"{stem}.parquet"
        df = pd.DataFrame([{c: row.get(c) for c in cols} for row in rows], columns=cols)
        df.to_parquet(out_path, index=False)
        exported["dataset"] = str(out_path)
    elif fmt in {"npz", "npy"}:
        x_arr, y_arr, _ = _split_features_and_target(
            cols, rows, target_col=metadata.get("target_column"), output_kind="ndarray"
        )
        if fmt == "npz":
            out_path = target_dir / f"{stem}.npz"
            payload: dict[str, Any] = {"X": x_arr}
            if y_arr is not None:
                payload["y"] = y_arr
            np.savez(out_path, **payload)
        else:
            out_path = target_dir / f"{stem}.npy"
            np.save(out_path, x_arr)
        exported["dataset"] = str(out_path)
    else:
        raise ValueError(f"Unsupported prepared dataset export format: '{export_format}'.")

    meta_path = target_dir / f"{stem}_metadata.json"
    meta_path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False, default=str), encoding="utf-8"
    )
    exported["metadata"] = str(meta_path)
    return exported


class SplitSafePreparationPipeline:
    """Executes PreparationPlan steps with strict train-fit / eval-transform isolation."""

    @classmethod
    def execute(
        cls,
        *,
        train_data: Any,
        eval_data: Any | None,
        train_target: Any | None,
        eval_target: Any | None,
        config: PreparationConfig,
        plan: PreparationPlan,
        dq_result: DataQualityResult,
        feature_names: list[str] | None = None,
        split_role: str = "train",
    ) -> dict[str, Any]:
        """Run planned preparation steps on copies and return prepared artifacts + provenance."""
        target_col = (
            config.target_column
            or plan.detected_target_column
            or ("target" if train_target is not None or eval_target is not None else None)
        )

        # Deep copy inputs into isolated table representations.
        train_cols, train_rows, train_kind = _table_from_input(
            train_data,
            target=train_target,
            feature_names=feature_names,
            target_column_name=target_col,
        )
        has_eval = eval_data is not None
        if has_eval:
            eval_cols, eval_rows, eval_kind = _table_from_input(
                eval_data,
                target=eval_target,
                feature_names=feature_names,
                target_column_name=target_col,
            )
        else:
            eval_cols, eval_rows, eval_kind = [], [], train_kind

        approved_set = set(config.approved_step_ids)
        rejected_set = set(config.rejected_step_ids)
        explicit_approval_flags = _explicit_config_approvals(config)

        operations: list[AppliedPreparationOperation] = []
        pending_steps: list[PreparationStepSpec] = []
        blocked_ops: list[AppliedPreparationOperation] = []
        fitted_params: dict[str, Any] = {}
        warnings: list[str] = list(plan.warnings)
        class_weight_rec: dict[str, float] | None = None

        # Always apply explicit exclude_columns if user passed them cleanly (excluding target).
        if config.exclude_columns:
            cols_to_drop = [
                c for c in config.exclude_columns if c != target_col and c in train_cols
            ]
            if cols_to_drop:
                train_cols, train_rows = _drop_columns(train_cols, train_rows, cols_to_drop)
                if has_eval:
                    eval_cols, eval_rows = _drop_columns(eval_cols, eval_rows, cols_to_drop)

        for spec in plan.steps:
            decision = _decide_step_execution(
                spec=spec,
                mode=config.mode,
                approved_set=approved_set,
                rejected_set=rejected_set,
                explicit_flags=explicit_approval_flags,
                allow_destructive=config.allow_destructive_in_automatic,
                split_role=split_role,
                has_eval_split=has_eval,
            )
            if decision == "blocked":
                op = AppliedPreparationOperation(
                    step_id=spec.step_id,
                    operation=spec.operation,
                    status="blocked",
                    safety=spec.safety,
                    affected_columns=spec.target_columns,
                    details=spec.side_effect_warning or spec.reason,
                    fit_on_split=split_role,
                )
                operations.append(op)
                blocked_ops.append(op)
                continue
            if decision == "rejected":
                operations.append(
                    AppliedPreparationOperation(
                        step_id=spec.step_id,
                        operation=spec.operation,
                        status="rejected",
                        safety=spec.safety,
                        affected_columns=spec.target_columns,
                        details="Explicitly rejected by user.",
                        fit_on_split=split_role,
                    )
                )
                continue
            if decision == "awaiting_approval":
                pending_steps.append(spec)
                operations.append(
                    AppliedPreparationOperation(
                        step_id=spec.step_id,
                        operation=spec.operation,
                        status="skipped_awaiting_approval",
                        safety=spec.safety,
                        affected_columns=spec.target_columns,
                        details="Requires explicit user approval before execution.",
                        fit_on_split=split_role,
                    )
                )
                continue

            # Fit strictly on train_rows and transform train_rows (+ eval_rows if present).
            step_rows_affected = 0
            step_details = ""

            if spec.operation == "clean_string_tokens":
                step_rows_affected = _clean_string_tokens(
                    train_rows,
                    spec.target_columns,
                    trim=config.trim_whitespace,
                    normalize_missing=config.normalize_missing_tokens,
                )
                if has_eval:
                    _clean_string_tokens(
                        eval_rows,
                        spec.target_columns,
                        trim=config.trim_whitespace,
                        normalize_missing=config.normalize_missing_tokens,
                    )
                step_details = (
                    "Trimmed whitespace & normalized missing tokens "
                    f"({step_rows_affected} cell(s))."
                )

            elif spec.operation == "convert_infinite_to_nan":
                step_rows_affected = _replace_inf_with_none(train_rows, spec.target_columns)
                if has_eval:
                    _replace_inf_with_none(eval_rows, spec.target_columns)
                step_details = f"Replaced {step_rows_affected} +/-inf value(s) with NaN."

            elif spec.operation == "coerce_types":
                step_rows_affected, coerced_params = _coerce_types_fit_apply(
                    train_rows=train_rows,
                    eval_rows=eval_rows if has_eval else None,
                    target_columns=spec.target_columns,
                    coerce_bool=config.coerce_boolean_strings,
                    coerce_num=config.coerce_numeric_strings,
                )
                fitted_params["coerced_columns"] = coerced_params
                step_details = (
                    f"Coerced numeric/boolean strings cleanly ({step_rows_affected} cell(s))."
                )

            elif spec.operation == "sort_by_timestamp":
                time_col = (
                    spec.target_columns[0] if spec.target_columns else plan.detected_time_column
                )
                if time_col and time_col in train_cols:
                    train_rows.sort(key=lambda r: _try_parse_datetime_key(r.get(time_col)))
                    if has_eval and time_col in eval_cols:
                        eval_rows.sort(key=lambda r: _try_parse_datetime_key(r.get(time_col)))
                    step_rows_affected = len(train_rows)
                    step_details = f"Sorted records chronologically by '{time_col}'."

            elif spec.operation == "impute_numeric_missing":
                if config.numeric_missing_strategy == MissingNumericStrategy.DROP_ROWS:
                    before_len = len(train_rows)
                    train_rows = [
                        r
                        for r in train_rows
                        if not any(
                            _is_missing_cell(r.get(c))
                            for c in spec.target_columns
                            if c in train_cols
                        )
                    ]
                    step_rows_affected = before_len - len(train_rows)
                    if has_eval:
                        eval_rows = [
                            r
                            for r in eval_rows
                            if not any(
                                _is_missing_cell(r.get(c))
                                for c in spec.target_columns
                                if c in eval_cols
                            )
                        ]
                    step_details = (
                        f"Dropped {step_rows_affected} row(s) with missing numeric features."
                    )
                else:
                    step_rows_affected, fill_stats = _impute_numeric_fit_apply(
                        train_cols=train_cols,
                        train_rows=train_rows,
                        eval_rows=eval_rows if has_eval else None,
                        target_columns=spec.target_columns,
                        strategy=config.numeric_missing_strategy,
                        constant_fill=config.numeric_constant_fill,
                        add_indicators=config.add_missing_indicators,
                    )
                    if config.add_missing_indicators:
                        for c in spec.target_columns:
                            ind_col = f"{c}__was_missing"
                            if ind_col not in train_cols:
                                train_cols.append(ind_col)
                            if has_eval and ind_col not in eval_cols:
                                eval_cols.append(ind_col)
                    fitted_params["numeric_imputers"] = fill_stats
                    step_details = (
                        f"Imputed {step_rows_affected} numeric cell(s) using "
                        f"{config.numeric_missing_strategy.value} fitted on train split."
                    )

            elif spec.operation == "impute_categorical_missing":
                if config.categorical_missing_strategy == MissingCategoricalStrategy.DROP_ROWS:
                    before_len = len(train_rows)
                    train_rows = [
                        r
                        for r in train_rows
                        if not any(
                            _is_missing_cell(r.get(c))
                            for c in spec.target_columns
                            if c in train_cols
                        )
                    ]
                    step_rows_affected = before_len - len(train_rows)
                    if has_eval:
                        eval_rows = [
                            r
                            for r in eval_rows
                            if not any(
                                _is_missing_cell(r.get(c))
                                for c in spec.target_columns
                                if c in eval_cols
                            )
                        ]
                    step_details = (
                        f"Dropped {step_rows_affected} row(s) with missing categorical features."
                    )
                else:
                    step_rows_affected, cat_stats = _impute_categorical_fit_apply(
                        train_rows=train_rows,
                        eval_rows=eval_rows if has_eval else None,
                        target_columns=spec.target_columns,
                        strategy=config.categorical_missing_strategy,
                        constant_fill=config.categorical_constant_fill,
                    )
                    fitted_params["categorical_imputers"] = cat_stats
                    step_details = (
                        f"Filled {step_rows_affected} categorical cell(s) using "
                        f"{config.categorical_missing_strategy.value} fitted on train split."
                    )

            elif spec.operation == "align_feature_order":
                ordered_features = [c for c in spec.target_columns if c in train_cols]
                extra_non_feature = [c for c in train_cols if c not in ordered_features]
                train_cols = ordered_features + extra_non_feature
                if has_eval:
                    eval_ordered = [c for c in spec.target_columns if c in eval_cols]
                    eval_extra = [c for c in eval_cols if c not in eval_ordered]
                    eval_cols = eval_ordered + eval_extra
                step_details = f"Aligned feature order to match model schema ({ordered_features})."

            elif spec.operation == "drop_exact_duplicates":
                before_n = len(train_rows)
                train_rows = _deduplicate_rows(train_cols, train_rows)
                step_rows_affected = before_n - len(train_rows)
                step_details = (
                    f"Removed {step_rows_affected} exact duplicate row(s) from training set."
                )

            elif spec.operation in {
                "drop_constant_columns",
                "drop_high_missing_columns",
                "drop_id_columns",
                "drop_leakage_columns",
            }:
                drop_cols = [c for c in spec.target_columns if c != target_col and c in train_cols]
                if drop_cols:
                    train_cols, train_rows = _drop_columns(train_cols, train_rows, drop_cols)
                    if has_eval:
                        eval_cols, eval_rows = _drop_columns(eval_cols, eval_rows, drop_cols)
                    step_rows_affected = len(drop_cols)
                    step_details = f"Excluded approved column(s): {drop_cols}."

            elif spec.operation == "handle_outliers":
                active_out_strategy = (
                    config.outlier_strategy
                    if config.outlier_strategy != OutlierStrategy.NONE
                    else OutlierStrategy.WINSORIZE
                )
                step_rows_affected, train_rows, eval_rows, out_bounds = _outliers_fit_apply(
                    train_cols=train_cols,
                    train_rows=train_rows,
                    eval_rows=eval_rows if has_eval else None,
                    target_columns=[
                        c for c in spec.target_columns if c in train_cols and c != target_col
                    ],
                    strategy=active_out_strategy,
                    threshold=config.outlier_threshold,
                )
                fitted_params["outlier_bounds"] = out_bounds
                step_details = (
                    f"Applied outlier strategy {active_out_strategy.value} "
                    f"({step_rows_affected} updates)."
                )

            elif spec.operation == "scale_numeric_features":
                active_scale = (
                    config.scaling_strategy
                    if config.scaling_strategy != ScalingStrategy.NONE
                    else ScalingStrategy.STANDARD
                )
                scale_cols = _filter_numeric_columns(
                    train_cols, train_rows, spec.target_columns, target_col
                )
                step_rows_affected, scale_stats = _scale_fit_apply(
                    train_rows=train_rows,
                    eval_rows=eval_rows if has_eval else None,
                    target_columns=scale_cols,
                    strategy=active_scale,
                )
                fitted_params["scalers"] = scale_stats
                step_details = (
                    f"Scaled {len(scale_cols)} numeric column(s) with {active_scale.value} "
                    "on train split."
                )

            elif spec.operation == "encode_categorical_features":
                active_enc = (
                    config.encoding_strategy
                    if config.encoding_strategy != EncodingStrategy.NONE
                    else EncodingStrategy.ONEHOT
                )
                enc_cols = [c for c in spec.target_columns if c in train_cols and c != target_col]
                if enc_cols:
                    train_cols, train_rows, eval_cols, eval_rows, enc_meta = _encode_fit_apply(
                        train_cols=train_cols,
                        train_rows=train_rows,
                        eval_cols=eval_cols if has_eval else None,
                        eval_rows=eval_rows if has_eval else None,
                        target_columns=enc_cols,
                        strategy=active_enc,
                        max_onehot=config.max_onehot_cardinality,
                    )
                    fitted_params["encoders"] = enc_meta
                    step_rows_affected = len(train_rows)
                    step_details = (
                        f"Encoded {len(enc_cols)} categorical column(s) with {active_enc.value} "
                        "(unknown-safe)."
                    )

            elif spec.operation == "compute_class_weight_hint":
                if target_col and target_col in train_cols:
                    class_weight_rec = _compute_class_weights(train_rows, target_col)
                    step_details = f"Computed balanced class weights: {class_weight_rec}."

            elif spec.operation == "rebalance_train_classes":
                if not target_col or target_col not in train_cols:
                    warnings.append("Cannot rebalance classes without a valid target column.")
                    continue
                if split_role == "eval" and not has_eval:
                    op = AppliedPreparationOperation(
                        step_id=spec.step_id,
                        operation=spec.operation,
                        status="blocked",
                        safety=TransformationSafety.UNSAFE,
                        affected_columns=[target_col],
                        details=("Blocked: resampling/SMOTE is forbidden on evaluation/test data."),
                        fit_on_split="eval",
                    )
                    operations.append(op)
                    blocked_ops.append(op)
                    continue
                before_n = len(train_rows)
                train_rows, resample_note = _rebalance_train_only(
                    train_cols=train_cols,
                    train_rows=train_rows,
                    target_col=target_col,
                    strategy=config.imbalance_strategy,
                    seed=config.random_seed,
                )
                step_rows_affected = abs(len(train_rows) - before_n)
                step_details = f"{resample_note} Eval/test split left untouched."

            operations.append(
                AppliedPreparationOperation(
                    step_id=spec.step_id,
                    operation=spec.operation,
                    status="applied",
                    safety=spec.safety,
                    affected_columns=spec.target_columns,
                    rows_affected=step_rows_affected,
                    details=step_details or f"Executed {spec.operation}.",
                    fit_on_split="train",
                )
            )

        # Build prepared outputs preserving caller's requested format without mutating originals.
        train_prepared = _rows_to_output(train_cols, train_rows, kind=train_kind)
        eval_prepared = _rows_to_output(eval_cols, eval_rows, kind=eval_kind) if has_eval else None
        train_x, train_y, feat_cols = _split_features_and_target(
            train_cols, train_rows, target_col=target_col, output_kind=train_kind
        )
        eval_x, eval_y, _ = (
            _split_features_and_target(
                eval_cols, eval_rows, target_col=target_col, output_kind=eval_kind
            )
            if has_eval
            else (None, None, feat_cols)
        )

        return {
            "train_cols": train_cols,
            "train_rows": train_rows,
            "eval_cols": eval_cols,
            "eval_rows": eval_rows,
            "train_prepared": train_prepared,
            "eval_prepared": eval_prepared,
            "train_features": train_x,
            "train_target": train_y,
            "eval_features": eval_x,
            "eval_target": eval_y,
            "feature_columns": feat_cols,
            "target_column": target_col,
            "operations": operations,
            "pending_steps": pending_steps,
            "blocked_ops": blocked_ops,
            "fitted_params": fitted_params,
            "class_weight_recommendation": class_weight_rec,
            "warnings": warnings,
            "dq_source": dq_result,
        }

    @classmethod
    def export(
        cls,
        *,
        cols: list[str],
        rows: list[dict[str, Any]],
        export_dir: str,
        stem: str,
        export_format: str,
        metadata: dict[str, Any],
    ) -> dict[str, str]:
        """Persist prepared dataset cleanly into a new file without overwriting source data."""
        return _export_table(
            cols,
            rows,
            export_dir=export_dir,
            stem=stem,
            export_format=export_format,
            metadata=metadata,
        )


def _explicit_config_approvals(config: PreparationConfig) -> set[str]:
    approved: set[str] = set()
    if config.drop_exact_duplicates:
        approved.add("drop_exact_duplicates")
    if config.drop_constant_columns:
        approved.add("drop_constant_columns")
    if config.drop_high_missing_columns:
        approved.add("drop_high_missing_columns")
    if config.id_columns:
        approved.add("drop_id_columns")
    if config.drop_leakage_columns:
        approved.add("drop_leakage_columns")
    if config.outlier_strategy != OutlierStrategy.NONE:
        approved.add("handle_outliers")
    if config.scaling_strategy != ScalingStrategy.NONE:
        approved.add("scale_numeric_features")
    if config.encoding_strategy != EncodingStrategy.NONE:
        approved.add("encode_categorical_features")
    if config.imbalance_strategy in {
        ImbalanceStrategy.RANDOM_OVERSAMPLE,
        ImbalanceStrategy.RANDOM_UNDERSAMPLE,
        ImbalanceStrategy.SMOTE,
    }:
        approved.add("rebalance_train_classes")
    return approved


def _decide_step_execution(
    *,
    spec: PreparationStepSpec,
    mode: PreparationMode,
    approved_set: set[str],
    rejected_set: set[str],
    explicit_flags: set[str],
    allow_destructive: bool,
    split_role: str,
    has_eval_split: bool,
) -> str:
    if spec.step_id in rejected_set:
        return "rejected"
    if spec.safety == TransformationSafety.UNSAFE:
        return "blocked"
    if spec.blocked_in_eval_split and split_role == "eval" and not has_eval_split:
        return "blocked"

    is_explicitly_approved = spec.step_id in approved_set or spec.step_id in explicit_flags
    if mode == PreparationMode.MANUAL:
        return "apply" if is_explicitly_approved else "awaiting_approval"
    if mode == PreparationMode.ASSISTED:
        if spec.safety == TransformationSafety.SAFE and spec.default_enabled_in_assisted:
            return "apply"
        return "apply" if is_explicitly_approved else "awaiting_approval"
    # AUTOMATIC runs SAFE steps automatically; approval-required steps need approval.
    if spec.safety == TransformationSafety.SAFE:
        return "apply"
    if is_explicitly_approved or allow_destructive:
        return "apply"
    return "awaiting_approval"


def _drop_columns(
    cols: list[str], rows: list[dict[str, Any]], drop_cols: list[str]
) -> tuple[list[str], list[dict[str, Any]]]:
    drop_set = set(drop_cols)
    new_cols = [c for c in cols if c not in drop_set]
    new_rows = [{c: row.get(c) for c in new_cols} for row in rows]
    return new_cols, new_rows


def _clean_string_tokens(
    rows: list[dict[str, Any]],
    target_columns: list[str],
    *,
    trim: bool,
    normalize_missing: bool,
) -> int:
    changed = 0
    for row in rows:
        for col in target_columns:
            if col not in row:
                continue
            val = row[col]
            if isinstance(val, str):
                cleaned = val.strip() if trim else val
                if normalize_missing and cleaned.lower() in _MISSING_STRING_TOKENS:
                    row[col] = None
                    changed += 1
                elif cleaned != val:
                    row[col] = cleaned
                    changed += 1
    return changed


def _replace_inf_with_none(rows: list[dict[str, Any]], target_columns: list[str]) -> int:
    changed = 0
    for row in rows:
        for col in target_columns:
            if col not in row:
                continue
            val = row[col]
            if _is_inf_cell(val) or (
                isinstance(val, str) and val.strip().lower() in _INF_STRING_TOKENS
            ):
                row[col] = None
                changed += 1
    return changed


def _coerce_types_fit_apply(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]] | None,
    target_columns: list[str],
    coerce_bool: bool,
    coerce_num: bool,
) -> tuple[int, dict[str, str]]:
    modes: dict[str, str] = {}
    for col in target_columns:
        non_null = [r.get(col) for r in train_rows if not _is_missing_cell(r.get(col))]
        if not non_null:
            continue
        str_vals = [str(v).strip().lower() for v in non_null if isinstance(v, str)]
        if coerce_bool and str_vals and all(s in (_TRUE_TOKENS | _FALSE_TOKENS) for s in str_vals):
            modes[col] = "boolean"
            continue
        if coerce_num:
            num_count = sum(1 for v in non_null if _try_parse_float(v) is not None)
            if num_count >= max(1, int(0.5 * len(non_null))) and any(
                isinstance(v, str) for v in non_null
            ):
                modes[col] = "numeric"

    changed = 0
    datasets = [train_rows] + ([eval_rows] if eval_rows is not None else [])
    for col, col_mode in modes.items():
        for ds in datasets:
            for row in ds:
                if col not in row or _is_missing_cell(row[col]):
                    continue
                val = row[col]
                if col_mode == "boolean":
                    if isinstance(val, bool):
                        continue
                    low = str(val).strip().lower()
                    if low in _TRUE_TOKENS:
                        row[col] = 1
                        changed += 1
                    elif low in _FALSE_TOKENS:
                        row[col] = 0
                        changed += 1
                    else:
                        row[col] = None
                        changed += 1
                elif col_mode == "numeric":
                    parsed = _try_parse_float(val)
                    if parsed is not None and math.isfinite(parsed):
                        if not isinstance(val, float) or val != parsed:
                            row[col] = parsed
                            changed += 1
                    else:
                        row[col] = None
                        changed += 1
    return changed, modes


def _impute_numeric_fit_apply(
    *,
    train_cols: list[str],
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]] | None,
    target_columns: list[str],
    strategy: MissingNumericStrategy,
    constant_fill: float,
    add_indicators: bool,
) -> tuple[int, dict[str, Any]]:
    fill_values: dict[str, float] = {}
    for col in target_columns:
        if col not in train_cols:
            continue
        nums = [
            float(v)
            for v in (r.get(col) for r in train_rows)
            if not _is_missing_cell(v)
            and isinstance(v, (int, float, np.number))
            and not isinstance(v, bool)
            and math.isfinite(float(v))
        ]
        if not nums:
            parsed_nums = [
                f
                for f in (_try_parse_float(r.get(col)) for r in train_rows)
                if f is not None and math.isfinite(f)
            ]
            nums = parsed_nums
        if strategy == MissingNumericStrategy.MEAN:
            fill_values[col] = float(np.mean(nums)) if nums else 0.0
        elif strategy == MissingNumericStrategy.ZERO:
            fill_values[col] = 0.0
        elif strategy == MissingNumericStrategy.CONSTANT:
            fill_values[col] = float(constant_fill)
        else:
            fill_values[col] = float(np.median(nums)) if nums else 0.0

    filled_count = 0
    datasets = [train_rows] + ([eval_rows] if eval_rows is not None else [])
    for col, fval in fill_values.items():
        ind_col = f"{col}__was_missing"
        for ds in datasets:
            last_seen = fval
            for row in ds:
                if col not in row:
                    continue
                is_miss = _is_missing_cell(row[col]) or _is_inf_cell(row[col])
                if add_indicators:
                    row[ind_col] = 1 if is_miss else 0
                if is_miss:
                    if strategy == MissingNumericStrategy.FORWARD_FILL:
                        row[col] = last_seen
                    elif strategy == MissingNumericStrategy.BACKWARD_FILL:
                        row[col] = fval
                    else:
                        row[col] = fval
                    filled_count += 1
                else:
                    parsed = _try_parse_float(row[col])
                    if parsed is not None and math.isfinite(parsed):
                        last_seen = parsed
    return filled_count, {k: finite_or_none(v) for k, v in fill_values.items()}


def _impute_categorical_fit_apply(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]] | None,
    target_columns: list[str],
    strategy: MissingCategoricalStrategy,
    constant_fill: str,
) -> tuple[int, dict[str, Any]]:
    fill_values: dict[str, Any] = {}
    for col in target_columns:
        if strategy == MissingCategoricalStrategy.MODE:
            non_null = [r.get(col) for r in train_rows if not _is_missing_cell(r.get(col))]
            if non_null:
                counts = Counter(non_null)
                fill_values[col] = counts.most_common(1)[0][0]
            else:
                fill_values[col] = constant_fill
        elif strategy == MissingCategoricalStrategy.CONSTANT:
            fill_values[col] = constant_fill
        else:
            fill_values[col] = "__missing__"

    filled = 0
    for col, fill_val in fill_values.items():
        for ds in [train_rows] + ([eval_rows] if eval_rows is not None else []):
            for row in ds:
                if col in row and _is_missing_cell(row[col]):
                    row[col] = fill_val
                    filled += 1
    return filled, {k: str(v) for k, v in fill_values.items()}


def _deduplicate_rows(cols: list[str], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[tuple[int, Any], ...]] = set()
    kept: list[dict[str, Any]] = []
    for row in rows:
        sig = tuple(_canonical_cell(row.get(c)) for c in cols)
        if sig in seen:
            continue
        seen.add(sig)
        kept.append(row)
    return kept


def _outliers_fit_apply(
    *,
    train_cols: list[str],
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]] | None,
    target_columns: list[str],
    strategy: OutlierStrategy,
    threshold: float,
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    bounds: dict[str, tuple[float, float]] = {}
    for col in target_columns:
        if col not in train_cols:
            continue
        vals = np.asarray(
            [
                f
                for f in (_try_parse_float(r.get(col)) for r in train_rows)
                if f is not None and math.isfinite(f)
            ],
            dtype=float,
        )
        if len(vals) < 4:
            continue
        if strategy in {
            OutlierStrategy.WINSORIZE,
            OutlierStrategy.CLIP_IQR,
            OutlierStrategy.REMOVE_ROWS,
        }:
            q1 = float(np.quantile(vals, 0.25))
            q3 = float(np.quantile(vals, 0.75))
            iqr = q3 - q1
            if iqr == 0.0:
                continue
            bounds[col] = (q1 - threshold * iqr, q3 + threshold * iqr)
        elif strategy == OutlierStrategy.CLIP_ZSCORE:
            mean = float(np.mean(vals))
            std = float(np.std(vals))
            if std == 0.0:
                continue
            z_k = max(threshold, 2.5) if threshold == 1.5 else threshold
            bounds[col] = (mean - z_k * std, mean + z_k * std)
        elif strategy == OutlierStrategy.CLIP_MAD:
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            if mad == 0.0:
                continue
            k = max(threshold, 3.0) if threshold == 1.5 else threshold
            bounds[col] = (med - k * 1.4826 * mad, med + k * 1.4826 * mad)

    updated = 0
    eval_out = eval_rows if eval_rows is not None else []
    if strategy == OutlierStrategy.REMOVE_ROWS:
        kept: list[dict[str, Any]] = []
        for row in train_rows:
            is_out = False
            for col, (lo, hi) in bounds.items():
                val = _try_parse_float(row.get(col))
                if val is not None and (val < lo or val > hi):
                    is_out = True
                    break
            if is_out:
                updated += 1
            else:
                kept.append(row)
        return (
            updated,
            kept,
            eval_out,
            {c: {"low": lo, "high": hi} for c, (lo, hi) in bounds.items()},
        )

    for col, (lo, hi) in bounds.items():
        for ds in [train_rows] + ([eval_out] if eval_rows is not None else []):
            for row in ds:
                val = _try_parse_float(row.get(col))
                if val is None or not math.isfinite(val):
                    continue
                if val < lo:
                    row[col] = lo
                    updated += 1
                elif val > hi:
                    row[col] = hi
                    updated += 1
    return (
        updated,
        train_rows,
        eval_out,
        {c: {"low": lo, "high": hi} for c, (lo, hi) in bounds.items()},
    )


def _filter_numeric_columns(
    cols: list[str],
    rows: list[dict[str, Any]],
    candidates: list[str],
    target_col: str | None,
) -> list[str]:
    result: list[str] = []
    for col in candidates:
        if col == target_col or col not in cols:
            continue
        non_null = [r.get(col) for r in rows if not _is_missing_cell(r.get(col))]
        if non_null and all(_try_parse_float(v) is not None for v in non_null):
            result.append(col)
    return result


def _scale_fit_apply(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]] | None,
    target_columns: list[str],
    strategy: ScalingStrategy,
) -> tuple[int, dict[str, Any]]:
    stats: dict[str, tuple[float, float]] = {}
    for col in target_columns:
        vals = np.asarray(
            [
                f
                for f in (_try_parse_float(r.get(col)) for r in train_rows)
                if f is not None and math.isfinite(f)
            ],
            dtype=float,
        )
        if len(vals) == 0:
            continue
        if strategy == ScalingStrategy.MINMAX:
            lo = float(np.min(vals))
            span = float(np.max(vals)) - lo
            stats[col] = (lo, span if span > 0 else 1.0)
        elif strategy == ScalingStrategy.ROBUST:
            med = float(np.median(vals))
            iqr = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))
            stats[col] = (med, iqr if iqr > 0 else 1.0)
        else:
            mean = float(np.mean(vals))
            std = float(np.std(vals))
            stats[col] = (mean, std if std > 0 else 1.0)

    updated = 0
    for col, (center, scale) in stats.items():
        for ds in [train_rows] + ([eval_rows] if eval_rows is not None else []):
            for row in ds:
                val = _try_parse_float(row.get(col))
                if val is not None and math.isfinite(val):
                    row[col] = float((val - center) / scale)
                    updated += 1
    return updated, {
        c: {"center": finite_or_none(a), "scale": finite_or_none(b), "strategy": strategy.value}
        for c, (a, b) in stats.items()
    }


def _encode_fit_apply(
    *,
    train_cols: list[str],
    train_rows: list[dict[str, Any]],
    eval_cols: list[str] | None,
    eval_rows: list[dict[str, Any]] | None,
    target_columns: list[str],
    strategy: EncodingStrategy,
    max_onehot: int,
) -> tuple[list[str], list[dict[str, Any]], list[str], list[dict[str, Any]], dict[str, Any]]:
    enc_meta: dict[str, Any] = {}
    eval_cols_out = list(eval_cols) if eval_cols is not None else []
    eval_rows_out = list(eval_rows) if eval_rows is not None else []
    train_cols_out = list(train_cols)
    train_rows_out = copy.deepcopy(train_rows)

    for col in target_columns:
        if col not in train_cols_out:
            continue
        categories = sorted(
            {str(r.get(col)) for r in train_rows_out if not _is_missing_cell(r.get(col))}
        )
        effective_strategy = strategy
        if strategy == EncodingStrategy.ONEHOT and len(categories) > max_onehot:
            effective_strategy = EncodingStrategy.ORDINAL

        if effective_strategy == EncodingStrategy.ORDINAL:
            mapping = {cat: idx for idx, cat in enumerate(categories)}
            enc_meta[col] = {"strategy": "ordinal", "mapping": mapping}
            for row in train_rows_out:
                v = row.get(col)
                row[col] = -1 if _is_missing_cell(v) else mapping.get(str(v), -1)
            for row in eval_rows_out:
                if col in row:
                    v = row.get(col)
                    row[col] = -1 if _is_missing_cell(v) else mapping.get(str(v), -1)
        else:
            new_dummy_cols = [f"{col}__{cat}" for cat in categories]
            enc_meta[col] = {
                "strategy": "onehot",
                "categories": categories,
                "columns": new_dummy_cols,
            }
            insert_idx = train_cols_out.index(col)
            train_cols_out = (
                train_cols_out[:insert_idx] + new_dummy_cols + train_cols_out[insert_idx + 1 :]
            )
            for row in train_rows_out:
                val = row.pop(col, None)
                sval = None if _is_missing_cell(val) else str(val)
                for cat, dcol in zip(categories, new_dummy_cols, strict=True):
                    row[dcol] = 1.0 if sval == cat else 0.0

            if col in eval_cols_out:
                e_idx = eval_cols_out.index(col)
                eval_cols_out = eval_cols_out[:e_idx] + new_dummy_cols + eval_cols_out[e_idx + 1 :]
                for row in eval_rows_out:
                    val = row.pop(col, None)
                    sval = None if _is_missing_cell(val) else str(val)
                    for cat, dcol in zip(categories, new_dummy_cols, strict=True):
                        row[dcol] = 1.0 if sval == cat else 0.0

    return train_cols_out, train_rows_out, eval_cols_out, eval_rows_out, enc_meta


def _compute_class_weights(rows: list[dict[str, Any]], target_col: str) -> dict[str, float]:
    labels = [r.get(target_col) for r in rows if not _is_missing_cell(r.get(target_col))]
    if not labels:
        return {}
    counts = Counter(str(lbl) for lbl in labels)
    n_samples = len(labels)
    n_classes = len(counts)
    return {
        lbl: round(float(n_samples / (n_classes * cnt)), 4) for lbl, cnt in sorted(counts.items())
    }


def _rebalance_train_only(
    *,
    train_cols: list[str],
    train_rows: list[dict[str, Any]],
    target_col: str,
    strategy: ImbalanceStrategy,
    seed: int,
) -> tuple[list[dict[str, Any]], str]:
    rng = np.random.default_rng(seed)
    by_class: dict[Any, list[dict[str, Any]]] = {}
    for row in train_rows:
        lbl = row.get(target_col)
        if _is_missing_cell(lbl):
            continue
        by_class.setdefault(lbl, []).append(row)

    if len(by_class) < 2:
        return train_rows, "Skipped rebalancing: fewer than 2 target classes present."

    counts = {lbl: len(grp) for lbl, grp in by_class.items()}
    if strategy == ImbalanceStrategy.RANDOM_UNDERSAMPLE:
        target_n = min(counts.values())
        out: list[dict[str, Any]] = []
        for _lbl, grp in by_class.items():
            chosen_idx = rng.choice(len(grp), size=target_n, replace=False)
            out.extend(copy.deepcopy(grp[int(i)]) for i in chosen_idx)
        return out, f"Randomly undersampled training classes to {target_n} per class."

    if strategy == ImbalanceStrategy.SMOTE:
        feat_cols = [c for c in train_cols if c != target_col]
        all_num = all(
            _try_parse_float(r.get(c)) is not None
            for r in train_rows
            for c in feat_cols
            if not _is_missing_cell(r.get(c))
        )
        if all_num and feat_cols:
            max_n = max(counts.values())
            synthesized: list[dict[str, Any]] = copy.deepcopy(train_rows)
            for lbl, grp in by_class.items():
                needed = max_n - len(grp)
                if needed <= 0:
                    continue
                if len(grp) == 1:
                    for _ in range(needed):
                        synthesized.append(copy.deepcopy(grp[0]))
                    continue
                mat = np.asarray(
                    [[_try_parse_float(r.get(c)) or 0.0 for c in feat_cols] for r in grp],
                    dtype=float,
                )
                for _ in range(needed):
                    i = int(rng.integers(0, len(grp)))
                    j = int(rng.integers(0, len(grp)))
                    if i == j:
                        j = (i + 1) % len(grp)
                    alpha = float(rng.random())
                    vec = mat[i] + alpha * (mat[j] - mat[i])
                    new_row = {feat_cols[k]: float(vec[k]) for k in range(len(feat_cols))}
                    new_row[target_col] = lbl
                    synthesized.append(new_row)
            return (
                synthesized,
                f"Applied seeded SMOTE ({len(train_rows)}->{len(synthesized)} rows).",
            )

    # Random oversampling fallback
    max_n = max(counts.values())
    out = []
    for _lbl, grp in by_class.items():
        if len(grp) == max_n:
            out.extend(copy.deepcopy(grp))
        else:
            extra_idx = rng.choice(len(grp), size=max_n - len(grp), replace=True)
            out.extend(copy.deepcopy(grp))
            out.extend(copy.deepcopy(grp[int(i)]) for i in extra_idx)
    return out, f"Randomly oversampled minority classes on training split to {max_n} per class."


__all__ = ["SplitSafePreparationPipeline", "is_pandas_dataframe"]
