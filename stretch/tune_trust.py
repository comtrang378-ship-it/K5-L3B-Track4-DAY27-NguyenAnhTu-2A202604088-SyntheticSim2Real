"""Tune Label Trust thresholds on the 60 hand-audited examples."""
from __future__ import annotations

import numpy as np

from _common import adapted_sim, curated_gen, data_arg, load_context, write_json


def audit_keep_mask(G, min_iou, min_score, max_ghosts):
    from starter.label_trust import box_area, box_iou

    iou = box_iou(G["prompt_boxes"], G["verifier_boxes"])
    valid_box = box_area(G["verifier_boxes"]) > 0
    return (
        (np.asarray(G["verifier_scores"]) >= min_score)
        & valid_box
        & (iou >= min_iou)
        & (np.asarray(G["ghost_count"]) <= max_ghosts)
    )


def tune(G):
    audit = np.asarray(G["audit_mask"], dtype=bool)
    clean = np.asarray(G["audit_is_clean"], dtype=bool)
    audit_idx = np.flatnonzero(audit)
    if len(audit_idx) != len(clean):
        raise ValueError("audit_is_clean length must equal the number of audit_mask entries")

    choices = []
    # Dense enough to cover useful operating points, while remaining interpretable.
    iou_grid = np.round(np.linspace(0.30, 0.95, 14), 4)
    score_grid = np.round(np.linspace(0.30, 0.95, 14), 4)
    for min_iou in iou_grid:
        for min_score in score_grid:
            for max_ghosts in (0, 1):
                keep_audit = audit_keep_mask(G, min_iou, min_score, max_ghosts)[audit_idx]
                n_kept = int(keep_audit.sum())
                precision = (
                    float(np.sum(keep_audit & clean) / n_kept) if n_kept else 1.0
                )
                if n_kept and precision >= 0.98:
                    choices.append((n_kept, precision, min_iou, min_score, max_ghosts))
    if not choices:
        raise RuntimeError("No threshold combination meets clean_precision_kept >= 0.98")

    # Retain the most audited examples; break ties by precision then stricter gates.
    n_kept, precision, min_iou, min_score, max_ghosts = max(
        choices, key=lambda c: (c[0], c[1], c[2], c[3], -c[4])
    )
    return {
        "min_iou": float(min_iou),
        "min_score": float(min_score),
        "max_ghosts": int(max_ghosts),
        "audit_kept": n_kept,
        "audit_total": len(clean),
        "clean_precision_kept": precision,
        "grid_combinations": len(iou_grid) * len(score_grid) * 2,
    }


def main():
    args = data_arg(__doc__).parse_args()
    (pack, R, G, S, X_tr, y_tr, X_va, y_va, sl_va,
     train_detector_head) = load_context(args.data)
    from starter.audit import slice_metrics
    from starter.label_trust import filter_label_trust
    from starter.mixing import make_same_budget_mix

    tuned = tune(G)
    results = {}
    for label, params in (
        ("default", {"min_iou": 0.60, "min_score": 0.55, "max_ghosts": 0}),
        ("tuned", tuned),
    ):
        trust_params = {
            "min_iou": params["min_iou"],
            "min_score": params["min_score"],
            "max_ghosts": params["max_ghosts"],
        }
        keep, report = filter_label_trust(G, **trust_params)
        # Match CP5: decontaminate trusted generation data, then append the same DR simulator pool.
        curated, dedup_stats = curated_gen(
            G, X_va, params["min_iou"], params["min_score"], params["max_ghosts"]
        )
        sim_X, sim_y = adapted_sim(R, S)
        synth_X = np.vstack([G["emb"][curated], sim_X])
        synth_y = np.concatenate([G["label"][curated], sim_y])
        X_mix, y_mix, weights = make_same_budget_mix(
            X_tr, y_tr, synth_X, synth_y, alpha=0.20
        )
        model = train_detector_head(X_mix, y_mix, weights)
        metrics = slice_metrics(y_va, model.predict_proba(X_va), sl_va)
        results[label] = {
            "trust_kept": int(keep.sum()),
            "trust_report": report,
            "curated_after_decontam": int(curated.sum()),
            "dedup_stats": dedup_stats,
            "night_rain_recall": metrics["per_slice"]["night_rain"]["recall"],
            "day_clear_f1": metrics["per_slice"]["day_clear"]["f1"],
        }

    payload = {
        "task": "ST1",
        "data": str(pack.path),
        "tuning": tuned,
        "comparison_alpha": 0.20,
        "results": results,
        "night_rain_recall_delta_tuned_minus_default": (
            results["tuned"]["night_rain_recall"] - results["default"]["night_rain_recall"]
        ),
    }
    out = args.out or pack.path.parent.parent / "results" / "stretch_st1.json"
    write_json(out, payload)
    print(f"ST1 thresholds: IoU>={tuned['min_iou']:.2f}, score>={tuned['min_score']:.2f}, ghosts<={tuned['max_ghosts']}")
    print(f"Audit precision={tuned['clean_precision_kept']:.3f}; kept={tuned['audit_kept']}/{tuned['audit_total']}")
    print(f"Night-rain Recall alpha=0.20: {results['default']['night_rain_recall']:.3f} -> {results['tuned']['night_rain_recall']:.3f} (delta {payload['night_rain_recall_delta_tuned_minus_default']:+.3f})")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
