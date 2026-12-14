"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import numpy as np
import math

def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D)."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    # Chuẩn hóa từng vector
    A_norm = np.linalg.norm(A, axis=1, keepdims=True)
    B_norm = np.linalg.norm(B, axis=1, keepdims=True)

    A_safe = A / np.maximum(A_norm, 1e-12)
    B_safe = B / np.maximum(B_norm, 1e-12)

    # (N, M)
    return A_safe @ B_safe.T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật và khử trùng lặp nội bộ."""
    embs = np.asarray(embs, dtype=float)
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    val_embs = np.asarray(val_embs, dtype=float)

    n = len(embs)
    final_keep = np.zeros(n, dtype=bool)

    cand_indices = np.where(candidate_mask)[0]
    candidates_in = len(cand_indices)

    dropped_val_leak = 0
    dropped_duplicate = 0

    # 1. Decontamination (chống rò rỉ)
    surviving = []
    if len(val_embs) > 0 and candidates_in > 0:
        # max cosine với val
        sim_to_val = cosine_sim_matrix(embs[cand_indices], val_embs)  # (C, V)
        max_sim = sim_to_val.max(axis=1) if sim_to_val.size > 0 else np.zeros(len(cand_indices))

        for idx, i in enumerate(cand_indices):
            if max_sim[idx] >= leak_thresh:
                dropped_val_leak += 1
            else:
                surviving.append(i)
    else:
        surviving = list(cand_indices)

    # 2. Near-dedup tham lam theo thứ tự chỉ số tăng dần
    kept_so_far = []  # danh sách chỉ số đã giữ

    for i in surviving:
        if len(kept_so_far) == 0:
            kept_so_far.append(i)
            final_keep[i] = True
            continue

        # cosine với các mẫu đã giữ
        sim_to_kept = cosine_sim_matrix(embs[[i]], embs[kept_so_far])  # (1, K)
        max_sim_kept = float(sim_to_kept.max()) if sim_to_kept.size > 0 else 0.0

        if max_sim_kept >= dup_thresh:
            dropped_duplicate += 1
        else:
            kept_so_far.append(i)
            final_keep[i] = True

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(np.sum(final_keep)),
    }
    return final_keep, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w)^2 / sum(w^2)."""
    weights = np.asarray(weights, dtype=float)
    if weights.size == 0:
        return 0.0

    s = float(np.sum(weights))
    if s <= 0:
        return 0.0

    s2 = float(np.sum(weights ** 2))
    if s2 <= 0:
        return 0.0

    return (s * s) / s2


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa budget_k mẫu bất định cao nhất, có cân bằng lớp."""
    labels = np.asarray(labels)
    v1_probs = np.asarray(v1_probs, dtype=float)
    keep_mask = np.asarray(keep_mask, dtype=bool)

    n = len(labels)
    selected = np.zeros(n, dtype=bool)

    cand_idx = np.where(keep_mask)[0]
    if len(cand_idx) == 0:
        return selected

    # Nếu số ứng viên <= budget → lấy hết
    if len(cand_idx) <= budget_k:
        selected[cand_idx] = True
        return selected

    # Độ bất định: u = 1 - |2p - 1|
    uncertainty = 1.0 - np.abs(2.0 * v1_probs - 1.0)

    # Tách pos / neg
    pos_idx = [i for i in cand_idx if labels[i] == 1]
    neg_idx = [i for i in cand_idx if labels[i] == 0]

    # Sắp xếp theo uncertainty giảm dần, hòa thì chỉ số nhỏ hơn đứng trước
    def sort_key(i):
        return (-uncertainty[i], i)

    pos_idx = sorted(pos_idx, key=sort_key)
    neg_idx = sorted(neg_idx, key=sort_key)

    # Định mức tối thiểu mỗi lớp
    q = int(math.floor(budget_k * min_class_ratio))

    chosen = []

    # Lấy trước tối đa q mẫu từ mỗi lớp
    take_pos = min(q, len(pos_idx))
    take_neg = min(q, len(neg_idx))

    chosen.extend(pos_idx[:take_pos])
    chosen.extend(neg_idx[:take_neg])

    # Phần còn lại: gộp tất cả chưa chọn, sắp theo uncertainty
    remaining = [i for i in cand_idx if i not in set(chosen)]
    remaining = sorted(remaining, key=sort_key)

    still_need = budget_k - len(chosen)
    chosen.extend(remaining[:still_need])

    selected[chosen] = True
    return selected
