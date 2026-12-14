"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    boxes = np.asarray(boxes, dtype=float)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    # B2 fixed: diện tích âm hoặc không hợp lệ → 0.0
    area = w * h
    area = np.where((w > 0) & (h > 0), area, 0.0)
    return area


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4)."""
    boxes_a = np.asarray(boxes_a, dtype=float)
    boxes_b = np.asarray(boxes_b, dtype=float)

    # Diện tích từng hộp
    area_a = box_area(boxes_a)
    area_b = box_area(boxes_b)

    # Tọa độ giao
    x1 = np.maximum(boxes_a[:, 0], boxes_b[:, 0])
    y1 = np.maximum(boxes_a[:, 1], boxes_b[:, 1])
    x2 = np.minimum(boxes_a[:, 2], boxes_b[:, 2])
    y2 = np.minimum(boxes_a[:, 3], boxes_b[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    union = area_a + area_b - inter

    # Tránh chia 0 và trường hợp hộp rỗng
    iou = np.where(union > 0, inter / union, 0.0)
    # Nếu một trong hai hộp diện tích <= 0 thì IoU = 0
    iou = np.where((area_a > 0) & (area_b > 0), iou, 0.0)

    return iou.astype(float)


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier)."""
    n = len(gen_pack["prompt_boxes"])
    keep_mask = np.ones(n, dtype=bool)

    verifier_scores = np.asarray(gen_pack["verifier_scores"], dtype=float)
    verifier_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float)
    prompt_boxes = np.asarray(gen_pack["prompt_boxes"], dtype=float)
    ghost_count = np.asarray(gen_pack["ghost_count"], dtype=int)

    dropped_missing = 0
    dropped_low_iou = 0
    dropped_ghost = 0

    # Tính trước IoU cho tất cả mẫu
    ious = box_iou(prompt_boxes, verifier_boxes)
    areas = box_area(verifier_boxes)

    for i in range(n):
        # 1. Missing object
        if (verifier_scores[i] < min_score) or (areas[i] <= 0):
            keep_mask[i] = False
            dropped_missing += 1
            continue

        # 2. Low IoU
        if ious[i] < min_iou:
            keep_mask[i] = False
            dropped_low_iou += 1
            continue

        # 3. Unlabeled ghost
        if ghost_count[i] > max_ghosts:
            keep_mask[i] = False
            dropped_ghost += 1
            continue

        # 4. Giữ lại
        # keep_mask[i] đã True sẵn

    kept = int(np.sum(keep_mask))
    report = {
        "total": n,
        "kept": kept,
        "retention_rate": float(kept / n) if n > 0 else 0.0,
        "dropped_missing": dropped_missing,
        "dropped_low_iou": dropped_low_iou,
        "dropped_ghost": dropped_ghost,
    }
    return keep_mask, report


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset)."""
    keep_mask = np.asarray(keep_mask, dtype=bool)
    audit_mask = np.asarray(audit_mask, dtype=bool)
    audit_is_clean = np.asarray(audit_is_clean)

    # Chỉ xét các mẫu nằm trong tập audit
    # audit_is_clean có độ dài = số mẫu True trong audit_mask
    audited_keep = keep_mask[audit_mask]          # bool, length M
    is_clean = audit_is_clean.astype(bool)        # length M

    kept_in_audit = int(np.sum(audited_keep))

    # Precision của nhóm được giữ
    if kept_in_audit > 0:
        clean_precision_kept = float(np.sum(audited_keep & is_clean) / kept_in_audit)
    else:
        clean_precision_kept = 0.0

    # Dirty rejection recall: tỷ lệ mẫu bẩn bị loại thành công
    n_dirty = int(np.sum(~is_clean))
    if n_dirty > 0:
        dirty_rejected = int(np.sum((~audited_keep) & (~is_clean)))
        dirty_rejection_recall = float(dirty_rejected / n_dirty)
    else:
        dirty_rejection_recall = 1.0

    residual_noise_rate = 1.0 - clean_precision_kept if kept_in_audit > 0 else 0.0

    return {
        "kept_in_audit": kept_in_audit,
        "clean_precision_kept": clean_precision_kept,
        "dirty_rejection_recall": dirty_rejection_recall,
        "residual_noise_rate": residual_noise_rate,
    }