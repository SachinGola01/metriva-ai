"""Computer Vision evaluation, object detection IoU/mAP, image quality, and robustness."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import io
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from metriva.adapters.base import BaseModelAdapter
from metriva.adapters.data import (
    DetectionAnnotation,
    VisionInputContract,
    normalize_vision_inputs,
)
from metriva.evaluation.metrics import OptimizationDirection
from metriva.universal.config import TestRegime, VisionAuditConfig
from metriva.universal.results import (
    DomainPerturbationScenarioResult,
    ImageDataQualityReport,
    ObjectDetectionClassMetrics,
    ObjectDetectionEvaluationReport,
)

SUPPORTED_IMAGE_STRATEGIES: tuple[str, ...] = (
    "brightness",
    "contrast",
    "gaussian_noise",
    "blur",
    "resize_variation",
    "compression_artifacts",
    "rotation",
    "cropping",
)


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Union for [x1, y1, x2, y2] boxes."""
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, inter / union)))


def _coerce_annotation(item: Any) -> DetectionAnnotation:
    if isinstance(item, DetectionAnnotation):
        return item
    if isinstance(item, dict):
        return DetectionAnnotation(
            boxes=[[float(c) for c in b] for b in (item.get("boxes") or [])],
            labels=list(item.get("labels") or []),
            scores=[float(s) for s in item["scores"]] if item.get("scores") is not None else None,
        )
    return DetectionAnnotation()


def _compute_ap(recalls: list[float], precisions: list[float]) -> float:
    """Compute continuous precision-envelope Average Precision (all-point interpolation)."""
    if not recalls or not precisions:
        return 0.0
    mrec = np.asarray([0.0, *recalls, 1.0], dtype=float)
    mpre = np.asarray([0.0, *precisions, 0.0], dtype=float)
    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])
    changes = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1]))
    return float(min(1.0, max(0.0, ap)))


def _eval_detection_at_threshold(
    gt_list: list[DetectionAnnotation],
    pred_list: list[DetectionAnnotation],
    *,
    iou_threshold: float,
) -> tuple[
    float,
    float | None,
    float,
    float,
    float,
    int,
    int,
    int,
    int,
    list[float],
    dict[str, ObjectDetectionClassMetrics],
]:
    all_classes: set[str] = set()
    for gt in gt_list:
        for lbl in gt.labels:
            all_classes.add(str(lbl))
    for pr in pred_list:
        for lbl in pr.labels:
            all_classes.add(str(lbl))

    per_class: dict[str, ObjectDetectionClassMetrics] = {}
    aps: list[float] = []
    matched_ious: list[float] = []
    all_confs: list[float] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    high_conf_fp = 0

    for cls_name in sorted(all_classes):
        gt_by_img: dict[int, list[tuple[list[float], bool]]] = {}
        gt_count = 0
        preds_flat: list[tuple[int, float, list[float]]] = []

        for img_idx, (gt, pr) in enumerate(zip(gt_list, pred_list, strict=True)):
            cls_boxes = [
                list(box)
                for box, lbl in zip(gt.boxes, gt.labels, strict=False)
                if str(lbl) == cls_name
            ]
            gt_by_img[img_idx] = [(b, False) for b in cls_boxes]
            gt_count += len(cls_boxes)

            pr_scores = pr.scores if pr.scores is not None else [1.0] * len(pr.boxes)
            for box, lbl, sc in zip(pr.boxes, pr.labels, pr_scores, strict=False):
                if str(lbl) == cls_name:
                    conf = float(min(1.0, max(0.0, sc)))
                    preds_flat.append((img_idx, conf, list(box)))
                    all_confs.append(conf)

        preds_flat.sort(key=lambda row: row[1], reverse=True)
        tp_flags: list[int] = []
        fp_flags: list[int] = []
        cls_tp = 0
        cls_fp = 0

        for img_idx, conf, p_box in preds_flat:
            candidates = gt_by_img.get(img_idx, [])
            best_iou = 0.0
            best_gt_idx = -1
            for g_idx, (g_box, used) in enumerate(candidates):
                if used:
                    continue
                iou = compute_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx
            if best_gt_idx >= 0 and best_iou >= iou_threshold:
                candidates[best_gt_idx] = (candidates[best_gt_idx][0], True)
                tp_flags.append(1)
                fp_flags.append(0)
                cls_tp += 1
                matched_ious.append(best_iou)
            else:
                tp_flags.append(0)
                fp_flags.append(1)
                cls_fp += 1
                if conf >= 0.7:
                    high_conf_fp += 1

        cls_fn = max(0, gt_count - cls_tp)
        cum_tp = np.cumsum(tp_flags, dtype=float)
        cum_fp = np.cumsum(fp_flags, dtype=float)
        precs = [float(tp / max(1.0, tp + fp)) for tp, fp in zip(cum_tp, cum_fp, strict=False)]
        recs = [float(tp / gt_count) if gt_count > 0 else 0.0 for tp in cum_tp]
        ap = _compute_ap(recs, precs) if gt_count > 0 else 0.0

        cls_prec = float(cls_tp / (cls_tp + cls_fp)) if (cls_tp + cls_fp) > 0 else 0.0
        cls_rec = float(cls_tp / gt_count) if gt_count > 0 else 0.0
        if gt_count > 0:
            aps.append(ap)

        per_class[cls_name] = ObjectDetectionClassMetrics(
            class_label=cls_name,
            ground_truth_count=gt_count,
            prediction_count=len(preds_flat),
            true_positives=cls_tp,
            false_positives=cls_fp,
            false_negatives=cls_fn,
            precision=round(cls_prec, 6),
            recall=round(cls_rec, 6),
            average_precision=round(ap, 6),
        )
        total_tp += cls_tp
        total_fp += cls_fp
        total_fn += cls_fn

    m_ap = float(np.mean(aps)) if aps else 0.0
    prec = float(total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    rec = float(total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else None
    return (
        m_ap,
        mean_iou,
        prec,
        rec,
        f1,
        total_tp,
        total_fp,
        total_fn,
        high_conf_fp,
        all_confs,
        per_class,
    )


def evaluate_object_detection(
    y_true_annotations: Sequence[Any],
    y_pred_annotations: Sequence[Any],
    *,
    iou_threshold: float = 0.5,
) -> ObjectDetectionEvaluationReport:
    """Evaluate object detection predictions using IoU, Precision, Recall, AP, and mAP."""
    gt_list = [_coerce_annotation(item) for item in y_true_annotations]
    pred_list = [_coerce_annotation(item) for item in y_pred_annotations]
    if len(gt_list) != len(pred_list):
        raise ValueError(
            f"Ground truth image count ({len(gt_list)}) != predictions ({len(pred_list)})."
        )

    (
        m_ap,
        mean_iou,
        prec,
        rec,
        f1,
        tp,
        fp,
        fn,
        hc_fp,
        all_confs,
        per_class,
    ) = _eval_detection_at_threshold(gt_list, pred_list, iou_threshold=iou_threshold)

    map_50 = (
        m_ap
        if abs(iou_threshold - 0.5) < 1e-6
        else _eval_detection_at_threshold(gt_list, pred_list, iou_threshold=0.5)[0]
    )
    map_75 = _eval_detection_at_threshold(gt_list, pred_list, iou_threshold=0.75)[0]

    return ObjectDetectionEvaluationReport(
        image_count=len(gt_list),
        iou_threshold=iou_threshold,
        map=round(m_ap, 6),
        map_50=round(map_50, 6),
        map_75=round(map_75, 6),
        mean_iou=round(mean_iou, 6) if mean_iou is not None else None,
        precision=round(prec, 6),
        recall=round(rec, 6),
        f1=round(f1, 6),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        mean_confidence=round(float(np.mean(all_confs)), 6) if all_confs else None,
        high_confidence_fp_count=hc_fp,
        per_class=per_class,
    )


def _array_hash(arr: npt.NDArray[Any]) -> str:
    contiguous = np.ascontiguousarray(arr)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def audit_image_data_quality(
    X: Any,
    *,
    y: Any = None,
    annotations: Sequence[Any] | None = None,
    config: VisionAuditConfig | None = None,
) -> tuple[ImageDataQualityReport, VisionInputContract]:
    """Audit CV images, file health, dimensions, channels, duplicates, and bounding boxes."""
    cfg = config or VisionAuditConfig()
    contract, adapted = normalize_vision_inputs(X, load_pixels=False)

    missing_cnt = sum(1 for v in contract.invalid_items.values() if v == "missing_file")
    corrupt_cnt = sum(
        1
        for v in contract.invalid_items.values()
        if v.startswith(("corrupted_image", "unreadable"))
    )
    unsupp_cnt = sum(
        1
        for v in contract.invalid_items.values()
        if v.startswith("unsupported_format") or v == "not_a_file"
    )
    valid_shapes = sorted({s for s in contract.image_shapes if s})
    valid_ch = sorted({c for c in contract.channel_counts if c is not None})
    channel_inconsistent = len(valid_ch) > 1

    dup_count = 0
    seen_hashes: set[str] = set()
    if contract.layout == "FILE_PATHS":
        for idx in contract.valid_indices:
            p = Path(contract.file_paths[idx])
            try:
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                if digest in seen_hashes:
                    dup_count += 1
                else:
                    seen_hashes.add(digest)
            except OSError:
                continue
    elif isinstance(adapted, np.ndarray):
        for idx in contract.valid_indices:
            digest = _array_hash(adapted[idx])
            if digest in seen_hashes:
                dup_count += 1
            else:
                seen_hashes.add(digest)
    elif isinstance(adapted, list):
        for idx in contract.valid_indices:
            if isinstance(adapted[idx], np.ndarray):
                digest = _array_hash(adapted[idx])
                if digest in seen_hashes:
                    dup_count += 1
                else:
                    seen_hashes.add(digest)

    empty_ann = 0
    invalid_bbox = 0
    ann_list = list(annotations) if annotations is not None else []
    if annotations is not None:
        for idx, raw_ann in enumerate(ann_list):
            ann = _coerce_annotation(raw_ann)
            if not ann.boxes:
                empty_ann += 1
            if len(ann.boxes) != len(ann.labels):
                invalid_bbox += 1
            img_shape = contract.image_shapes[idx] if idx < len(contract.image_shapes) else ()
            img_h = float(img_shape[0]) if len(img_shape) >= 2 else None
            img_w = float(img_shape[1]) if len(img_shape) >= 2 else None
            if len(img_shape) == 3 and img_shape[0] in (1, 3, 4) and img_shape[2] not in (1, 3, 4):
                img_h = float(img_shape[1])
                img_w = float(img_shape[2])
            for box in ann.boxes:
                if len(box) != 4:
                    invalid_bbox += 1
                    continue
                x1, y1, x2, y2 = box
                out_of_bounds = (
                    img_w is not None
                    and img_h is not None
                    and (x2 > img_w + 1e-3 or y2 > img_h + 1e-3)
                )
                if x2 <= x1 or y2 <= y1 or x1 < 0.0 or y1 < 0.0 or out_of_bounds:
                    invalid_bbox += 1

    class_dist: dict[str, int] = {}
    imb_ratio: float | None = None
    imb_detected = False
    if y is not None:
        y_arr = np.asarray(y).ravel()
        counts = Counter(str(v) for v in y_arr)
        class_dist = dict(sorted(counts.items()))
        if len(counts) >= 2:
            max_c = max(counts.values())
            min_c = max(1, min(counts.values()))
            imb_ratio = round(float(max_c / min_c), 4)
            imb_detected = imb_ratio >= cfg.imbalance_ratio_threshold

    issues: list[str] = []
    if missing_cnt or corrupt_cnt or unsupp_cnt:
        issues.append(
            f"Detected invalid image entries: missing={missing_cnt}, "
            f"corrupted={corrupt_cnt}, unsupported={unsupp_cnt}."
        )
    if channel_inconsistent:
        issues.append(f"Inconsistent image channel counts found: {valid_ch}.")
    if len(valid_shapes) > 1:
        issues.append(f"Multiple spatial resolutions detected across batch: {valid_shapes[:5]}.")
    if dup_count > 0:
        issues.append(f"Detected {dup_count} duplicate image(s).")
    if invalid_bbox > 0 or empty_ann > 0:
        issues.append(
            f"Annotation issues: empty_annotations={empty_ann}, invalid_bboxes={invalid_bbox}."
        )
    if imb_detected:
        issues.append(f"Class imbalance detected (ratio={imb_ratio}).")

    report = ImageDataQualityReport(
        total_samples=contract.sample_count,
        valid_image_count=len(contract.valid_indices),
        missing_file_count=missing_cnt,
        corrupted_image_count=corrupt_cnt,
        unsupported_format_count=unsupp_cnt,
        unique_shapes=valid_shapes,
        unique_channel_counts=valid_ch,
        channel_inconsistency_detected=channel_inconsistent,
        duplicate_image_count=dup_count,
        empty_annotation_count=empty_ann,
        invalid_bbox_count=invalid_bbox,
        class_distribution=class_dist,
        imbalance_ratio=imb_ratio,
        class_imbalance_detected=imb_detected,
        issues=issues,
        warnings=list(contract.warnings),
    )
    return report, contract


def _transform_numpy_batch(
    arr: npt.NDArray[Any],
    *,
    strategy: str,
    intensity: float,
    seed: int,
    jpeg_quality: int,
) -> tuple[npt.NDArray[Any] | None, dict[str, Any], str | None]:
    """Apply an in-memory, seed-deterministic transformation on a fresh copy of image arrays."""
    out = np.array(arr, copy=True)
    orig_dtype = arr.dtype
    is_uint8 = np.issubdtype(orig_dtype, np.uint8)
    max_val = 255.0 if is_uint8 or float(np.max(out)) > 1.5 else 1.0
    work = out.astype(np.float64, copy=True)
    rng = np.random.default_rng(seed)
    params: dict[str, Any] = {"strategy": strategy, "intensity": intensity, "seed": seed}

    if strategy == "brightness":
        delta = intensity * max_val
        work = np.clip(work + delta, 0.0, max_val)
        params["brightness_delta"] = round(delta, 6)
    elif strategy == "contrast":
        alpha = 1.0 + intensity
        mean_val = float(np.mean(work))
        work = np.clip((work - mean_val) * alpha + mean_val, 0.0, max_val)
        params["contrast_alpha"] = round(alpha, 6)
    elif strategy == "gaussian_noise":
        sigma = intensity * max_val
        noise = rng.normal(loc=0.0, scale=sigma, size=work.shape)
        work = np.clip(work + noise, 0.0, max_val)
        params["sigma"] = round(sigma, 6)
    elif strategy == "blur":
        # Separable 3x3 mean blur across spatial axes (preserving N and C cleanly)
        if work.ndim == 4:
            if work.shape[-1] in (1, 3, 4):  # NHWC
                padded = np.pad(work, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
                acc = np.zeros_like(work)
                for dy in range(3):
                    for dx in range(3):
                        acc += padded[:, dy : dy + work.shape[1], dx : dx + work.shape[2], :]
                work = acc / 9.0
            else:  # NCHW
                padded = np.pad(work, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
                acc = np.zeros_like(work)
                for dy in range(3):
                    for dx in range(3):
                        acc += padded[:, :, dy : dy + work.shape[2], dx : dx + work.shape[3]]
                work = acc / 9.0
        params["kernel_size"] = 3
    elif strategy == "resize_variation":
        # Nearest 2x downsample + upsample degradation (pure NumPy, reversible shape)
        if work.ndim == 4:
            is_nhwc = work.shape[-1] in (1, 3, 4) and work.shape[1] >= 4 and work.shape[2] >= 4
            if is_nhwc:
                down = work[:, ::2, ::2, :]
                up = np.repeat(np.repeat(down, 2, axis=1), 2, axis=2)
                work = up[:, : work.shape[1], : work.shape[2], :]
            elif work.shape[2] >= 4 and work.shape[3] >= 4:
                down = work[:, :, ::2, ::2]
                up = np.repeat(np.repeat(down, 2, axis=2), 2, axis=3)
                work = up[:, :, : work.shape[2], : work.shape[3]]
        params["scale_factor"] = 0.5
    elif strategy == "compression_artifacts":
        if importlib.util.find_spec("PIL") is None:
            return (
                None,
                params,
                "Optional dependency 'pillow' is required for JPEG compression_artifacts.",
            )
        pil_img = importlib.import_module("PIL.Image")
        is_nhwc = work.ndim == 4 and work.shape[-1] in (1, 3)
        if not is_nhwc:
            return (
                None,
                params,
                "compression_artifacts expects NHWC image array with 1 or 3 channels.",
            )
        imgs_out: list[npt.NDArray[Any]] = []
        for idx in range(work.shape[0]):
            u8 = np.clip((work[idx] * (255.0 / max_val)), 0, 255).astype(np.uint8)
            mode = "L" if u8.shape[-1] == 1 else "RGB"
            pil_obj = pil_img.fromarray(u8.squeeze(-1) if mode == "L" else u8, mode=mode)
            buf = io.BytesIO()
            pil_obj.save(buf, format="JPEG", quality=jpeg_quality)
            buf.seek(0)
            decoded = np.asarray(pil_img.open(buf), dtype=np.float64)
            if mode == "L" and decoded.ndim == 2:
                decoded = decoded[..., np.newaxis]
            imgs_out.append(decoded * (max_val / 255.0))
        work = np.stack(imgs_out, axis=0)
        params["jpeg_quality"] = jpeg_quality
    elif strategy == "rotation":
        if work.ndim == 4:
            axes = (1, 2) if work.shape[-1] in (1, 3, 4) else (2, 3)
            work = np.rot90(work, k=1, axes=axes)
        params["angle_degrees"] = 90
    elif strategy == "cropping":
        if work.ndim == 4:
            is_nhwc = work.shape[-1] in (1, 3, 4)
            h = work.shape[1] if is_nhwc else work.shape[2]
            w = work.shape[2] if is_nhwc else work.shape[3]
            margin_h = max(1, round(h * min(0.25, intensity)))
            margin_w = max(1, round(w * min(0.25, intensity)))
            if h - 2 * margin_h >= 2 and w - 2 * margin_w >= 2:
                if is_nhwc:
                    cropped = work[:, margin_h : h - margin_h, margin_w : w - margin_w, :]
                    row_idx = np.linspace(0, cropped.shape[1] - 1, h).astype(int)
                    col_idx = np.linspace(0, cropped.shape[2] - 1, w).astype(int)
                    work = cropped[:, row_idx[:, None], col_idx[None, :], :]
                else:
                    cropped = work[:, :, margin_h : h - margin_h, margin_w : w - margin_w]
                    row_idx = np.linspace(0, cropped.shape[2] - 1, h).astype(int)
                    col_idx = np.linspace(0, cropped.shape[3] - 1, w).astype(int)
                    work = cropped[:, :, row_idx[:, None], col_idx[None, :]]
            params["crop_fraction"] = round(min(0.25, intensity), 4)
    else:
        return None, params, f"Unsupported vision perturbation strategy '{strategy}'."

    if is_uint8:
        return np.clip(np.rint(work), 0, 255).astype(np.uint8), params, None
    out_dtype = orig_dtype if np.issubdtype(orig_dtype, np.floating) else np.float32
    return work.astype(out_dtype), params, None


def apply_image_perturbation(
    X: Any,
    *,
    strategy: str,
    intensity: float = 0.15,
    seed: int = 42,
    jpeg_quality: int = 40,
) -> tuple[Any | None, dict[str, Any], str | None]:
    """Create perturbed copy of image batch without mutating caller arrays or files."""
    if not isinstance(X, np.ndarray) or X.ndim not in (3, 4):
        return (
            None,
            {"strategy": strategy},
            "Image perturbation requires 3D or 4D in-memory NumPy image batch.",
        )
    was_3d = X.ndim == 3
    batch = X[np.newaxis, ...] if was_3d else X
    perturbed, params, err = _transform_numpy_batch(
        batch,
        strategy=strategy,
        intensity=intensity,
        seed=seed,
        jpeg_quality=jpeg_quality,
    )
    if perturbed is None:
        return None, params, err
    return (perturbed[0] if was_3d else perturbed), params, None


def test_image_robustness(
    adapter: BaseModelAdapter,
    X: Any,
    y_true: Any,
    *,
    baseline_metric_value: float,
    baseline_predictions: npt.NDArray[Any],
    metric_fn: Any,
    direction: OptimizationDirection = OptimizationDirection.MAXIMIZE,
    is_object_detection: bool = False,
    config: VisionAuditConfig | None = None,
) -> list[DomainPerturbationScenarioResult]:
    """Run deterministic image robustness tests over copied batches."""
    cfg = config or VisionAuditConfig()
    results: list[DomainPerturbationScenarioResult] = []
    for idx, strategy in enumerate(cfg.robustness_strategies):
        if is_object_detection and strategy in ("rotation", "cropping"):
            results.append(
                DomainPerturbationScenarioResult(
                    strategy=strategy,
                    regime=TestRegime.ORDINARY_ROBUSTNESS,
                    parameters={"strategy": strategy},
                    executed=False,
                    unsupported_reason=(
                        f"'{strategy}' skipped for object detection to preserve "
                        "box-label alignment."
                    ),
                )
            )
            continue

        perturbed_X, params, err = apply_image_perturbation(
            X,
            strategy=strategy,
            intensity=cfg.intensity,
            seed=cfg.random_seed + idx,
            jpeg_quality=cfg.jpeg_quality,
        )
        if perturbed_X is None:
            results.append(
                DomainPerturbationScenarioResult(
                    strategy=strategy,
                    regime=TestRegime.ORDINARY_ROBUSTNESS,
                    parameters=params,
                    executed=False,
                    unsupported_reason=err or "Transformation unavailable.",
                )
            )
            continue

        pert_pred = np.asarray(adapter.predict(perturbed_X))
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


__all__ = [
    "SUPPORTED_IMAGE_STRATEGIES",
    "apply_image_perturbation",
    "audit_image_data_quality",
    "compute_iou",
    "evaluate_object_detection",
    "test_image_robustness",
]
