"""Primary DataPreparationEngine coordinating profiling, compatibility, planning, and execution."""

from __future__ import annotations

import csv
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from metriva.data_quality import DataQualityConfig, DataQualityEngine, DataQualityResult
from metriva.preparation.compatibility import ModelCompatibilityAnalyzer
from metriva.preparation.config import PreparationConfig, PreparationMode
from metriva.preparation.errors import ErrorRecoveryTranslator
from metriva.preparation.pipeline import SplitSafePreparationPipeline, is_pandas_dataframe
from metriva.preparation.recommender import PreparationPlanner
from metriva.preparation.results import (
    ActionableErrorDetail,
    DatasetSnapshotSummary,
    ModelCompatibilityReport,
    PreparationInspectionResult,
    PreparationOutcome,
    PreparedDatasetBundle,
    finite_or_none,
)


def _snapshot_from_dq(dq: DataQualityResult) -> DatasetSnapshotSummary:
    profile = dq.profile
    return DatasetSnapshotSummary(
        row_count=profile.row_count,
        column_count=profile.column_count,
        columns=[c.name for c in profile.columns],
        dtypes={c.name: c.inferred_dtype.value for c in profile.columns},
        missing_cell_count=dq.missing_values.total_missing_cells,
        missing_pct=float(finite_or_none(dq.missing_values.overall_missing_pct) or 0.0),
        duplicate_row_count=profile.duplicate_row_count,
        infinite_value_count=profile.infinite_value_count,
        invalid_numeric_count=profile.invalid_numeric_count,
        data_quality_score=finite_or_none(dq.score.overall_score),
    )


def _split_dataset_chronological_or_random(
    cols: list[str],
    rows: list[dict[str, Any]],
    *,
    domain: str,
    time_column: str | None,
    eval_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n = len(rows)
    if n < 2:
        return rows, []
    split_idx = max(1, min(n - 1, round(n * (1.0 - eval_fraction))))
    if domain == "time_series" or (time_column and time_column in cols):
        ordered = list(rows)
        return ordered[:split_idx], ordered[split_idx:]
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    train_idx = indices[:split_idx]
    eval_idx = indices[split_idx:]
    return [rows[int(i)] for i in train_idx], [rows[int(i)] for i in eval_idx]


def load_tabular_file_raw(file_path: str | Path) -> dict[str, Any]:
    """Load CSV, JSON, Parquet, NPY, or NPZ from disk cleanly without mutating the source file."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if suffix == ".csv":
        try:
            pd = importlib.import_module("pandas")
            return {"data": pd.read_csv(path), "format": "csv"}
        except ImportError:
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                records = list(reader)
            return {"data": records, "format": "csv"}

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, (list, dict)):
            return {"data": payload, "format": "json"}
        raise ValueError("JSON dataset must be a list of record objects or column dictionary.")

    if suffix == ".parquet":
        try:
            pd = importlib.import_module("pandas")
            importlib.import_module("pyarrow")
            return {"data": pd.read_parquet(path), "format": "parquet"}
        except ImportError as exc:
            raise ImportError(f"No module named '{exc.name or 'pyarrow'}'") from exc

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        return {"data": arr, "format": "npy"}

    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            keys = list(archive.files)
            if "X" in keys:
                return {
                    "data": archive["X"],
                    "target": archive["y"] if "y" in keys else None,
                    "format": "npz",
                }
            if len(keys) >= 2:
                return {
                    "data": archive[keys[0]],
                    "target": archive[keys[1]],
                    "format": "npz",
                }
            if len(keys) == 1:
                return {"data": archive[keys[0]], "format": "npz"}
            raise ValueError("Empty NPZ archive contains no arrays.")

    raise ValueError(f"Unsupported dataset format '{suffix}'.")


class DataPreparationEngine:
    """Orchestrates profiling, compatibility checks, planning, and split-safe prep."""

    def __init__(self, *, dq_config: DataQualityConfig | None = None) -> None:
        self._dq_config = dq_config or DataQualityConfig()

    def _build_combined_input_for_dq(
        self,
        data: Any,
        *,
        target: Any = None,
        feature_names: list[str] | None = None,
        target_column: str | None = None,
    ) -> Any:
        if is_pandas_dataframe(data):
            df_copy = data.copy(deep=True)
            tcol = target_column or "target"
            if target is not None and tcol not in df_copy.columns:
                df_copy[tcol] = list(target)
            return df_copy
        if isinstance(data, dict):
            cols_d = [str(k) for k in data]
            n_rows = max((len(v) for v in data.values()), default=0)
            records = [
                {c: (data[c][i] if i < len(data[c]) else None) for c in cols_d}
                for i in range(n_rows)
            ]
            if target is not None:
                tcol = target_column or "target"
                t_vals = target.tolist() if isinstance(target, np.ndarray) else list(target)
                for i, rec in enumerate(records):
                    if tcol not in rec:
                        rec[tcol] = t_vals[i] if i < len(t_vals) else None
            return records
        if isinstance(data, list) and (not data or isinstance(data[0], dict)):
            records = [dict(rec) for rec in data]
            if target is not None:
                tcol = target_column or "target"
                t_vals = target.tolist() if isinstance(target, np.ndarray) else list(target)
                for i, rec in enumerate(records):
                    if tcol not in rec:
                        rec[tcol] = t_vals[i] if i < len(t_vals) else None
            return records
        arr = np.asarray(data)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        n_cols = arr.shape[1] if arr.ndim >= 2 else 0
        cols_list = (
            list(feature_names)
            if feature_names and len(feature_names) == n_cols
            else [f"feature_{i}" for i in range(n_cols)]
        )
        t_vals_arr = (
            (target.tolist() if isinstance(target, np.ndarray) else list(target))
            if target is not None
            else None
        )
        tcol = target_column or "target"
        records = []
        for i in range(arr.shape[0]):
            row_rec: dict[str, Any] = {
                cols_list[j]: arr[i, j].item() if hasattr(arr[i, j], "item") else arr[i, j]
                for j in range(n_cols)
            }
            if t_vals_arr is not None and tcol not in row_rec:
                row_rec[tcol] = t_vals_arr[i] if i < len(t_vals_arr) else None
            records.append(row_rec)
        return records

    def inspect(
        self,
        data: Any,
        *,
        target: Any = None,
        feature_names: list[str] | None = None,
        config: PreparationConfig | None = None,
        model: Any = None,
        model_metadata: dict[str, Any] | None = None,
    ) -> PreparationInspectionResult:
        """Inspect messy dataset problems, model compatibility, and safe vs gated repair steps."""
        cfg = config or PreparationConfig()
        errors: list[ActionableErrorDetail] = []
        dq_input = self._build_combined_input_for_dq(
            data,
            target=target,
            feature_names=feature_names,
            target_column=cfg.target_column,
        )
        dq_engine = DataQualityEngine()
        dq_cfg = (
            self._dq_config.model_copy(update={"target_column": cfg.target_column})
            if cfg.target_column is not None
            else self._dq_config
        )
        dq_result = dq_engine.audit(
            dq_input,
            feature_names=feature_names,
            config=dq_cfg,
            metadata={"dataset_name": "dataset"},
        )
        if cfg.target_column is None and dq_result.profile.potential_target_column:
            inferred_target = dq_result.profile.potential_target_column
            cfg = cfg.model_copy(update={"target_column": inferred_target})

        compat: ModelCompatibilityReport | None = None
        if model is not None or model_metadata is not None:
            try:
                compat = ModelCompatibilityAnalyzer.analyze(
                    data_quality=dq_result,
                    config=cfg,
                    model=model,
                    model_metadata=model_metadata,
                )
            except Exception as exc:
                errors.append(ErrorRecoveryTranslator.translate(exc))

        plan = PreparationPlanner.build_plan(
            data_quality=dq_result,
            config=cfg,
            compatibility=compat,
        )
        detected_issues = []
        if compat is not None:
            detected_issues.extend(compat.model_compatibility_issues)
            detected_issues.extend(compat.data_quality_issues)
            detected_issues.extend(compat.model_limitations)

        return PreparationInspectionResult(
            domain=cfg.domain,
            mode=cfg.mode,
            original_summary=_snapshot_from_dq(dq_result),
            data_quality=dq_result,
            compatibility=compat,
            plan=plan,
            detected_issues=detected_issues,
            errors=errors,
        )

    def check_compatibility(
        self,
        *,
        data: Any,
        model: Any = None,
        model_metadata: dict[str, Any] | None = None,
        target: Any = None,
        feature_names: list[str] | None = None,
        config: PreparationConfig | None = None,
    ) -> ModelCompatibilityReport:
        """Run pre-prediction compatibility validation separating A/B/C causes."""
        inspection = self.inspect(
            data,
            target=target,
            feature_names=feature_names,
            config=config,
            model=model,
            model_metadata=model_metadata,
        )
        if inspection.compatibility is None:
            raise ValueError("Model or model_metadata must be provided for compatibility analysis.")
        return inspection.compatibility

    def prepare(
        self,
        data: Any,
        *,
        eval_data: Any | None = None,
        target: Any = None,
        eval_target: Any | None = None,
        feature_names: list[str] | None = None,
        config: PreparationConfig | None = None,
        model: Any = None,
        model_metadata: dict[str, Any] | None = None,
        eval_fraction: float | None = None,
        split_role: str = "train",
        export_stem: str | None = None,
    ) -> PreparedDatasetBundle:
        """Execute split-safe data preparation without mutating caller inputs."""
        cfg = config or PreparationConfig()

        # Optional deterministic train/eval split BEFORE computing any statistics!
        if eval_data is None and eval_fraction is not None and 0.0 < eval_fraction < 1.0:
            from metriva.preparation.pipeline import _rows_to_output, _table_from_input

            cols, rows, kind = _table_from_input(
                data,
                target=target,
                feature_names=feature_names,
                target_column_name=cfg.target_column or "target",
            )
            tr_rows, ev_rows = _split_dataset_chronological_or_random(
                cols,
                rows,
                domain=cfg.domain,
                time_column=cfg.time_column,
                eval_fraction=eval_fraction,
                seed=cfg.random_seed,
            )
            data = _rows_to_output(cols, tr_rows, kind=kind)
            eval_data = _rows_to_output(cols, ev_rows, kind=kind)
            target = None
            eval_target = None

        inspection = self.inspect(
            data,
            target=target,
            feature_names=feature_names,
            config=cfg,
            model=model,
            model_metadata=model_metadata,
        )

        # In AUTOMATIC or ASSISTED mode without explicit target, sync auto-detected target cleanly.
        effective_cfg = cfg
        if effective_cfg.target_column is None and inspection.plan.detected_target_column:
            effective_cfg = cfg.model_copy(
                update={"target_column": inspection.plan.detected_target_column}
            )

        exec_result = SplitSafePreparationPipeline.execute(
            train_data=data,
            eval_data=eval_data,
            train_target=target,
            eval_target=eval_target,
            config=effective_cfg,
            plan=inspection.plan,
            dq_result=inspection.data_quality,
            feature_names=feature_names,
            split_role=split_role,
        )

        # Re-profile prepared train data for accurate before/after comparison.
        dq_engine = DataQualityEngine()
        prepared_rows = exec_result["train_rows"]
        t_col_after = (
            exec_result["target_column"]
            if prepared_rows and exec_result["target_column"] in exec_result["train_cols"]
            else None
        )
        prepared_dq_cfg = (
            self._dq_config.model_copy(update={"target_column": t_col_after})
            if t_col_after is not None
            else self._dq_config
        )
        prepared_dq = dq_engine.audit(
            prepared_rows,
            feature_names=exec_result["train_cols"],
            config=prepared_dq_cfg,
            metadata={"dataset_name": "prepared_dataset"},
        )
        prepared_summary = _snapshot_from_dq(prepared_dq)

        compat_after: ModelCompatibilityReport | None = None
        if model is not None or model_metadata is not None:
            compat_after = ModelCompatibilityAnalyzer.analyze(
                data_quality=prepared_dq,
                config=effective_cfg.model_copy(
                    update={"target_column": exec_result["target_column"]}
                ),
                model=model,
                model_metadata=model_metadata,
            )

        applied_ids = [op.step_id for op in exec_result["operations"] if op.status == "applied"]
        rejected_ids = [op.step_id for op in exec_result["operations"] if op.status == "rejected"]

        exported_paths: dict[str, str] = {}
        if effective_cfg.export_format and effective_cfg.export_dir:
            stem = (
                export_stem or f"prepared_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            )
            provenance_meta = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "mode": effective_cfg.mode.value,
                "domain": effective_cfg.domain,
                "random_seed": effective_cfg.random_seed,
                "target_column": exec_result["target_column"],
                "applied_step_ids": applied_ids,
                "rejected_step_ids": rejected_ids,
                "fitted_parameters": exec_result["fitted_params"],
            }
            exported_paths = SplitSafePreparationPipeline.export(
                cols=exec_result["train_cols"],
                rows=exec_result["train_rows"],
                export_dir=effective_cfg.export_dir,
                stem=stem,
                export_format=effective_cfg.export_format,
                metadata=provenance_meta,
            )
            if eval_data is not None and exec_result["eval_rows"]:
                eval_export = SplitSafePreparationPipeline.export(
                    cols=exec_result["eval_cols"],
                    rows=exec_result["eval_rows"],
                    export_dir=effective_cfg.export_dir,
                    stem=f"{stem}_eval",
                    export_format=effective_cfg.export_format,
                    metadata=provenance_meta,
                )
                exported_paths["eval_dataset"] = eval_export.get("dataset", "")

        outcome = PreparationOutcome(
            config=effective_cfg,
            original_summary=inspection.original_summary,
            prepared_summary=prepared_summary,
            compatibility_before=inspection.compatibility,
            compatibility_after=compat_after,
            plan=inspection.plan,
            operations=exec_result["operations"],
            approved_step_ids=applied_ids,
            rejected_step_ids=rejected_ids,
            pending_approval_steps=exec_result["pending_steps"],
            blocked_operations=exec_result["blocked_ops"],
            fitted_parameters=exec_result["fitted_params"],
            exported_paths=exported_paths,
            random_seed=effective_cfg.random_seed,
            class_weight_recommendation=exec_result["class_weight_recommendation"],
            warnings=exec_result["warnings"],
        )

        return PreparedDatasetBundle(
            outcome=outcome,
            train_data=exec_result["train_prepared"],
            eval_data=exec_result["eval_prepared"],
            train_features=exec_result["train_features"],
            train_target=exec_result["train_target"],
            eval_features=exec_result["eval_features"],
            eval_target=exec_result["eval_target"],
            feature_columns=exec_result["feature_columns"],
            target_column=exec_result["target_column"],
        )


def infer_effective_mode(mode: str | PreparationMode | None) -> PreparationMode:
    """Parse string or PreparationMode safely defaulting to ASSISTED."""
    if isinstance(mode, PreparationMode):
        return mode
    if isinstance(mode, str):
        return PreparationMode(mode.lower().strip())
    return PreparationMode.ASSISTED


__all__ = [
    "DataPreparationEngine",
    "infer_effective_mode",
    "load_tabular_file_raw",
]
