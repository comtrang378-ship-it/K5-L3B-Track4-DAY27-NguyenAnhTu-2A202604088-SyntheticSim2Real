"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error)."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        # bin cuối bao gồm cả cạnh phải
        if i == n_bins - 1:
            m = (p >= lo) & (p <= hi)
        else:
            m = (p >= lo) & (p < hi)

        n_b = int(np.sum(m))
        if n_b > 0:
            acc = float(np.mean(y[m]))
            conf = float(np.mean(p[m]))
            # B4 fixed: nhân trọng số n_b / N
            ece += (n_b / n) * abs(acc - conf)

    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng B = len(real_y)."""
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha must be in [0.0, 0.95], got {alpha}")

    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y)
    synth_X = np.asarray(synth_X, dtype=float)
    synth_y = np.asarray(synth_y)

    B = len(real_y)

    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(B, dtype=float)

    # Ghép real + synth
    X = np.concatenate([real_X, synth_X], axis=0)
    y = np.concatenate([real_y, synth_y], axis=0)

    # Tổng trọng số real = (1 - alpha) * B
    # Tổng trọng số synth = alpha * B
    n_real = len(real_y)
    n_synth = len(synth_y)

    w_real = np.full(n_real, (1.0 - alpha) * B / n_real, dtype=float)
    w_synth = np.full(n_synth, alpha * B / n_synth, dtype=float)

    weights = np.concatenate([w_real, w_synth])
    return X, y, weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn alpha tối ưu với ràng buộc bảo vệ day_clear."""
    if not sweep_rows:
        raise ValueError("sweep_rows is empty")

    # 1. Baseline = dòng có alpha nhỏ nhất
    sorted_rows = sorted(sweep_rows, key=lambda r: r["alpha"])
    baseline = sorted_rows[0]
    base_alpha = baseline["alpha"]

    # Chỉ số bảo vệ
    def get_guard(row):
        return row.get("day_clear_f1", row["day_clear_recall"])

    base_guard = get_guard(baseline)
    base_day_recall = baseline["day_clear_recall"]

    min_allowed_guard = base_guard - max_day_drop

    eligible = []
    rejected = []

    for row in sweep_rows:
        guard = get_guard(row)
        day_rec = row["day_clear_recall"]

        # Điều kiện: guard không tụt quá max_day_drop VÀ day_clear_recall cũng không
        ok_guard = (guard + 1e-12) >= min_allowed_guard
        ok_rec = (day_rec + 1e-12) >= (base_day_recall - max_day_drop)

        if ok_guard and ok_rec:
            eligible.append(row)
        else:
            rejected.append(row["alpha"])

    if not eligible:
        # fallback: lấy baseline
        chosen = baseline
    else:
        # Chọn night_rain_recall lớn nhất; hòa thì alpha nhỏ hơn
        eligible_sorted = sorted(
            eligible,
            key=lambda r: (-r["night_rain_recall"], r["alpha"]),
        )
        chosen = eligible_sorted[0]

    return {
        "selected_alpha": float(chosen["alpha"]),
        "baseline_day_clear_f1": float(get_guard(baseline)),
        "min_allowed_day_clear_f1": float(min_allowed_guard),
        "selected_night_rain_recall": float(chosen["night_rain_recall"]),
        "selected_day_clear_f1": float(get_guard(chosen)),
        "selected_day_clear_recall": float(chosen["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(a) for a in rejected],
    }

def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng tối ưu trên lưới [0.15, 0.85] bước 0.05."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    slice_ids = np.asarray(slice_ids)

    thresholds = np.arange(0.15, 0.85 + 1e-9, 0.05)

    day_mask = slice_ids == 0          # day_clear
    night_mask = slice_ids == 3        # night_rain

    best = None
    best_key = None  # (-night_f1, abs(th-0.5), day_fpr)

    for th in thresholds:
        pred = (y_prob >= th).astype(int)

        # night_rain F1 & recall
        yt_n = y_true[night_mask]
        yp_n = pred[night_mask]
        if len(yt_n) == 0:
            n_f1, n_rec = 0.0, 0.0
        else:
            tp = np.sum((yt_n == 1) & (yp_n == 1))
            fp = np.sum((yt_n == 0) & (yp_n == 1))
            fn = np.sum((yt_n == 1) & (yp_n == 0))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            n_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            n_rec = float(rec)

        # day_clear FPR
        yt_d = y_true[day_mask]
        yp_d = pred[day_mask]
        if len(yt_d) == 0:
            day_fpr = 0.0
        else:
            fp_d = np.sum((yt_d == 0) & (yp_d == 1))
            tn_d = np.sum((yt_d == 0) & (yp_d == 0))
            day_fpr = fp_d / (fp_d + tn_d) if (fp_d + tn_d) > 0 else 0.0

        candidate = {
            "threshold": float(th),
            "night_rain_f1": float(n_f1),
            "night_rain_recall": float(n_rec),
            "day_clear_fpr": float(day_fpr),
        }

        # Ưu tiên: thỏa max_day_fpr, sau đó night_f1 cao, hòa thì gần 0.5
        satisfies = day_fpr <= max_day_fpr + 1e-12

        key = (
            0 if satisfies else 1,                    # thỏa trước
            -n_f1,                                    # F1 đêm cao
            abs(th - 0.50),                           # gần 0.5
            day_fpr,                                  # FPR thấp nếu không thỏa
        )

        if best is None or key < best_key:
            best = candidate
            best_key = key

    return best

def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ] Pipeline tự động xây det-v2."""
    from lib.model import train_detector_head
    from starter.label_trust import filter_label_trust
    from starter.curation import (
        dedup_and_decontaminate,
        select_informative_budget,
    )
    from starter.sim_adapt import (
        sanitize_sim_pool,
        estimate_real_gap,
        apply_targeted_dr,
    )
    from starter.mixing import (
        make_same_budget_mix,
        calibrate_decision_threshold,
    )

    # -------------------------------------------------
    # 1. Làm sạch dữ liệu AI sinh (Label Trust)
    # -------------------------------------------------
    keep_gen, _ = filter_label_trust(
        gen_pack,
        min_iou=0.55,      # hơi nới hơn default để giữ thêm mẫu
        min_score=0.50,
        max_ghosts=0,
    )
    gen_embs = np.asarray(gen_pack["emb"])[keep_gen]
    gen_labels = np.asarray(gen_pack["label"])[keep_gen]

    # -------------------------------------------------
    # 2. Decontaminate + near-dedup so với val
    # -------------------------------------------------
    if len(gen_embs) > 0:
        cand_mask = np.ones(len(gen_embs), dtype=bool)
        keep_clean, _ = dedup_and_decontaminate(
            gen_embs,
            cand_mask,
            real_val_X,
            dup_thresh=0.97,
            leak_thresh=0.97,
        )
        gen_embs = gen_embs[keep_clean]
        gen_labels = gen_labels[keep_clean]

    # -------------------------------------------------
    # 3. Chọn mẫu hữu ích (uncertainty sampling)
    # -------------------------------------------------
    if len(gen_embs) > 0:
        # train tạm 1 head trên real để lấy xác suất
        tmp_model = train_detector_head(real_train_X, real_train_y)
        v1_probs = tmp_model.predict_proba(gen_embs)
        keep_budget = select_informative_budget(
            gen_labels,
            v1_probs,
            np.ones(len(gen_labels), dtype=bool),
            budget_k=min(150, len(gen_labels)),
            min_class_ratio=0.35,
        )
        gen_embs = gen_embs[keep_budget]
        gen_labels = gen_labels[keep_budget]

    # -------------------------------------------------
    # 4. Làm sạch + Targeted DR cho sim
    # -------------------------------------------------
    sim_clean_X, sim_clean_y, _ = sanitize_sim_pool(sim_embs, sim_labels, max_abs=25.0)

    if len(sim_clean_X) > 0 and len(real_unlabeled_nr) > 0:
        gap = estimate_real_gap(sim_clean_X, real_unlabeled_nr, zero_tol=1e-5)
        sim_adapted = apply_targeted_dr(sim_clean_X, gap, seed=42, jitter_range=0.12)
        sim_final_X = sim_adapted
        sim_final_y = sim_clean_y
    else:
        sim_final_X = sim_clean_X
        sim_final_y = sim_clean_y

    # -------------------------------------------------
    # 5. Gộp synth = gen + sim đã adapt
    # -------------------------------------------------
    if len(gen_embs) > 0 and len(sim_final_X) > 0:
        synth_X = np.concatenate([gen_embs, sim_final_X], axis=0)
        synth_y = np.concatenate([gen_labels, sim_final_y], axis=0)
    elif len(gen_embs) > 0:
        synth_X, synth_y = gen_embs, gen_labels
    else:
        synth_X, synth_y = sim_final_X, sim_final_y

    # -------------------------------------------------
    # 6. Trộn cùng ngân sách với alpha vừa phải
    # -------------------------------------------------
    # alpha ≈ 0.25–0.40 thường cân bằng tốt giữa night gain và day protection
    baseline = train_detector_head(real_train_X, real_train_y)
    base_val_prob = baseline.predict_proba(real_val_X)
    day_mask = np.asarray(real_val_slices) == 0
    nr_mask = np.asarray(real_val_slices) == 3

    def f1(y_true, y_pred):
        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        return 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

    base_day_f1 = f1(real_val_y[day_mask], base_val_prob[day_mask] >= 0.5)
    alphas = [0.0, 0.10, 0.20, 0.30, 0.45] if len(synth_X) else [0.0]
    candidates = []
    for alpha in alphas:
        mix_X, mix_y, mix_w = make_same_budget_mix(
            real_train_X, real_train_y, synth_X, synth_y, alpha=alpha
        )
        model_i = train_detector_head(mix_X, mix_y, sample_weight=mix_w)
        probs_i = model_i.predict_proba(real_val_X)
        cal_i = calibrate_decision_threshold(
            real_val_y, probs_i, real_val_slices, max_day_fpr=0.04
        )
        pred_i = probs_i >= cal_i["threshold"]
        day_f1 = f1(real_val_y[day_mask], pred_i[day_mask])
        nr_f1 = f1(real_val_y[nr_mask], pred_i[nr_mask])
        candidates.append((model_i, cal_i, nr_f1, day_f1, alpha))

    eligible = [c for c in candidates if c[3] >= base_day_f1 - 0.025]
    if eligible:
        model, cal, _, _, _ = max(eligible, key=lambda c: (c[2], -c[4]))
    else:
        model = baseline
        cal = calibrate_decision_threshold(
            real_val_y, base_val_prob, real_val_slices, max_day_fpr=0.04
        )

    return {
        "w": np.asarray(model.w, dtype=float),
        "b": float(model.b),
        "threshold": float(cal["threshold"]),
    }