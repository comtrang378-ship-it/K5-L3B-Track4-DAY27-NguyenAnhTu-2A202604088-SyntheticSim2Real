"""CP4 · Đo khoảng cách Sim-to-Real từ log thật chưa gán nhãn và áp dụng Targeted Domain Randomization."""
from __future__ import annotations

import numpy as np


def channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn riêng cho từng kênh đặc trưng (chiều D) của ma trận X (N, D).

    Độ lệch chuẩn mỗi kênh được chặn dưới bởi 1e-6 để tránh chia cho 0.
    """
    X = np.asarray(X, dtype=float)
    # B3 fixed: tính theo từng kênh (axis=0), không phải mean/std toàn cục
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.maximum(std, 1e-6)
    return mean.astype(float), std.astype(float)


def sanitize_sim_pool(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    max_abs: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loại bỏ các khung mô phỏng bị lỗi render (NaN, Inf hoặc |x| > max_abs)."""
    sim_embs = np.asarray(sim_embs, dtype=float)
    sim_labels = np.asarray(sim_labels)

    n = len(sim_embs)
    keep = np.ones(n, dtype=bool)

    dropped_nonfinite = 0
    dropped_outlier = 0

    for i in range(n):
        row = sim_embs[i]
        # Ưu tiên đếm nonfinite trước
        if not np.isfinite(row).all():
            keep[i] = False
            dropped_nonfinite += 1
            continue
        # Sau đó mới kiểm tra outlier
        if np.any(np.abs(row) > max_abs):
            keep[i] = False
            dropped_outlier += 1
            continue

    clean_embs = sim_embs[keep]
    clean_labels = sim_labels[keep]

    stats = {
        "total": n,
        "dropped_nonfinite": dropped_nonfinite,
        "dropped_outlier": dropped_outlier,
        "kept": int(np.sum(keep)),
    }
    return clean_embs, clean_labels, stats


def estimate_real_gap(
    sim_embs: np.ndarray,
    real_unlabeled_embs: np.ndarray,
    zero_tol: float = 1e-6,
) -> dict:
    """Ước lượng thống kê khoảng cách Sim-to-Real."""
    sim_embs = np.asarray(sim_embs, dtype=float)
    real_unlabeled_embs = np.asarray(real_unlabeled_embs, dtype=float)

    # 1. dropout_p
    dropout_p = float(np.mean(np.abs(real_unlabeled_embs) <= zero_tol))

    # 2. sim_mean, sim_std
    sim_mean, sim_std = channel_mean_std(sim_embs)

    # 3. real_active_mean, real_active_std (chỉ trên phần tử chưa rớt)
    D = real_unlabeled_embs.shape[1]
    real_active_mean = np.zeros(D, dtype=float)
    real_active_std = np.ones(D, dtype=float)  # mặc định nếu cả kênh đều rớt

    for j in range(D):
        active = real_unlabeled_embs[:, j]
        mask = np.abs(active) > zero_tol
        if np.any(mask):
            vals = active[mask]
            real_active_mean[j] = float(vals.mean())
            real_active_std[j] = max(float(vals.std()), 1e-6)
        # else giữ 0.0 và 1.0

    # 4. mean_l2_gap
    mean_l2_gap = float(np.linalg.norm(real_active_mean - sim_mean))

    return {
        "dropout_p": dropout_p,
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "real_active_mean": real_active_mean,
        "real_active_std": real_active_std,
        "mean_l2_gap": mean_l2_gap,
    }


def apply_targeted_dr(
    sim_embs: np.ndarray,
    gap_stats: dict,
    seed: int = 0,
    jitter_range: float = 0.15,
) -> np.ndarray:
    """Biến đổi đặc trưng mô phỏng sang miền thật + Targeted Domain Randomization."""
    S = np.asarray(sim_embs, dtype=float)
    rng = np.random.default_rng(seed)

    sim_mean = np.asarray(gap_stats["sim_mean"], dtype=float)
    sim_std = np.asarray(gap_stats["sim_std"], dtype=float)
    real_active_mean = np.asarray(gap_stats["real_active_mean"], dtype=float)
    real_active_std = np.asarray(gap_stats["real_active_std"], dtype=float)
    dropout_p = float(gap_stats["dropout_p"])

    # 1. Chuẩn hoá theo kênh
    Z = (S - sim_mean) / sim_std

    # 2. scale & shift ngẫu nhiên
    scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)
    shift = rng.normal(0.0, jitter_range, size=S.shape) * real_active_std

    # 3. Đưa sang miền thật
    X = Z * (real_active_std * scale) + real_active_mean + shift

    # 4. Giả lập rớt tín hiệu
    drop_mask = rng.random(S.shape) < dropout_p
    X[drop_mask] = 0.0

    return X.astype(float)