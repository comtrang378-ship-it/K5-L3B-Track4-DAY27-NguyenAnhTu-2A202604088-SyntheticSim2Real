"""Shared data and metric helpers for the optional Day 27 stretch tasks."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)


def data_arg(description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "my_data")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def load_context(path: Path):
    from lib.io import load_pack
    from lib.model import train_detector_head

    pack = load_pack(path)
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]
    return pack, R, G, S, X_tr, y_tr, X_va, y_va, sl_va, train_detector_head


def curated_gen(G, X_va, min_iou=0.60, min_score=0.55, max_ghosts=0):
    from starter.label_trust import filter_label_trust
    from starter.curation import dedup_and_decontaminate

    trusted, _ = filter_label_trust(
        G, min_iou=min_iou, min_score=min_score, max_ghosts=max_ghosts
    )
    keep, stats = dedup_and_decontaminate(G["emb"], trusted, X_va)
    return keep, stats


def adapted_sim(R, S):
    from starter.sim_adapt import sanitize_sim_pool, estimate_real_gap, apply_targeted_dr

    sx, sy, _ = sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gap = estimate_real_gap(sx, R["unlabeled_night_rain_emb"])
    return apply_targeted_dr(sx, gap, seed=12), sy


def score_mix_curve(X_tr, y_tr, X_va, y_va, sl_va, gen_X, gen_y, sim_X, sim_y):
    from lib.model import train_detector_head
    from starter.audit import slice_metrics
    from starter.mixing import make_same_budget_mix, select_mix_ratio

    synth_X = np.vstack([gen_X, sim_X]) if len(gen_X) else sim_X.copy()
    synth_y = np.concatenate([gen_y, sim_y]) if len(gen_y) else sim_y.copy()
    rows = []
    for alpha in ALPHAS:
        Xm, ym, weights = make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, alpha)
        model = train_detector_head(Xm, ym, weights)
        metrics = slice_metrics(y_va, model.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": float(alpha),
            "night_rain_recall": metrics["per_slice"]["night_rain"]["recall"],
            "day_clear_f1": metrics["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": metrics["per_slice"]["day_clear"]["recall"],
            "macro_recall": metrics["macro_recall"],
        })
    selection = select_mix_ratio(rows, max_day_drop=0.04)
    return rows, selection


def write_json(path: Path, payload: dict):
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
