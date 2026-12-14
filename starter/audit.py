"""CP1 · Kiểm toán hiệu năng theo lát cắt (slice) và chống rò rỉ cảnh video (scene leakage)."""
from __future__ import annotations

import numpy as np
from lib.io import SLICE_NAMES


def optimism_gap(honest_recall: float, leaky_recall: float) -> float:
    """Độ thổi phồng điểm kiểm định khi chia tập sai theo khung thay vì theo cảnh.

    Giá trị dương nghĩa là bản chia sai theo khung (leaky) đang báo điểm ảo cao hơn thực tế.
    Ví dụ: honest_recall = 0.42, leaky_recall = 0.68 -> trả về +0.26.
    """
    return float(leaky_recall) - float(honest_recall)


def _binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "count": int(len(y_true))}


def slice_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    slice_ids: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Tính precision, recall, f1 trên toàn tập và riêng cho từng lát cắt trong SLICE_NAMES."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    slice_ids = np.asarray(slice_ids)

    y_pred = (y_score >= threshold).astype(int)

    # Overall
    overall = _binary_prf(y_true, y_pred)

    # Per-slice
    per_slice = {}
    recalls_for_macro = []

    for sid, name in enumerate(SLICE_NAMES):
        mask = slice_ids == sid
        count = int(np.sum(mask))
        if count == 0:
            per_slice[name] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "count": 0,
            }
        else:
            metrics = _binary_prf(y_true[mask], y_pred[mask])
            per_slice[name] = metrics
            recalls_for_macro.append(metrics["recall"])

    # Macro recall: trung bình recall của các lát cắt có mẫu
    if len(recalls_for_macro) > 0:
        macro_recall = float(np.mean(recalls_for_macro))
    else:
        macro_recall = 0.0

    return {
        "overall": overall,
        "per_slice": per_slice,
        "macro_recall": macro_recall,
    }


def check_scene_leakage(train_scenes: np.ndarray, val_scenes: np.ndarray) -> dict:
    """Kiểm tra rò rỉ cảnh video (scene_id xuất hiện ở cả tập huấn luyện và tập kiểm định)."""
    train_scenes = np.asarray(train_scenes)
    val_scenes = np.asarray(val_scenes)

    train_set = set(train_scenes.tolist())
    val_set = set(val_scenes.tolist())

    shared = train_set & val_set
    shared_scene_count = len(shared)

    # Số khung val thuộc các scene bị trùng
    leaked_val_frames = int(np.sum(np.isin(val_scenes, list(shared))))

    n_val = len(val_scenes)
    leaked_val_ratio = (leaked_val_frames / n_val) if n_val > 0 else 0.0

    return {
        "shared_scene_count": shared_scene_count,
        "leaked_val_frames": leaked_val_frames,
        "leaked_val_ratio": float(leaked_val_ratio),
        "has_leakage": shared_scene_count > 0,
    }


def group_scene_split(scene_ids: np.ndarray, val_ratio: float = 0.25, seed: int = 0) -> np.ndarray:
    """Chia tập kiểm định theo đơn vị cảnh (scene_id) sao cho không cảnh nào bị xẻ đôi."""
    scene_ids = np.asarray(scene_ids)

    unique_scenes = np.unique(scene_ids)  # đã sắp xếp tăng dần
    n_scenes = len(unique_scenes)

    if n_scenes == 0:
        return np.zeros(0, dtype=bool)

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_scenes)

    # Số cảnh dành cho val
    n_val = max(1, int(round(n_scenes * val_ratio)))
    if n_scenes > 1:
        n_val = min(n_val, n_scenes - 1)  # chặn trên để còn ít nhất 1 cảnh train

    val_scenes = set(shuffled[:n_val].tolist())

    val_mask = np.isin(scene_ids, list(val_scenes))
    return val_mask
