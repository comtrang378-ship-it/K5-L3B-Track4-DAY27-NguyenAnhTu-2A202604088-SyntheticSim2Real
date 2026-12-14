"""Compare random and uncertainty-based 50% mining under equal mix budgets."""
from __future__ import annotations

import numpy as np

from _common import adapted_sim, curated_gen, data_arg, load_context, score_mix_curve, write_json


def main():
    args = data_arg(__doc__).parse_args()
    (pack, R, G, S, X_tr, y_tr, X_va, y_va, sl_va,
     train_detector_head) = load_context(args.data)

    clean_mask, dedup_stats = curated_gen(G, X_va)
    clean_idx = np.flatnonzero(clean_mask)
    if len(clean_idx) < 2:
        raise RuntimeError("Need at least two clean synthetic examples for 50% selection")
    budget = len(clean_idx) // 2

    v1 = train_detector_head(X_tr, y_tr)
    probabilities = v1.predict_proba(G["emb"][clean_idx])
    uncertainty = np.abs(probabilities - 0.5)
    hard_local = np.argsort(uncertainty, kind="stable")[:budget]
    hard_idx = clean_idx[hard_local]
    random_local = np.random.default_rng(42).choice(len(clean_idx), size=budget, replace=False)
    random_idx = np.sort(clean_idx[random_local])

    sim_X, sim_y = adapted_sim(R, S)
    curves = {}
    selections = {}
    for name, indices in (("random_50pct", random_idx), ("hard_mining_50pct", hard_idx)):
        rows, selection = score_mix_curve(
            X_tr, y_tr, X_va, y_va, sl_va,
            G["emb"][indices], G["label"][indices], sim_X, sim_y,
        )
        curves[name] = rows
        selections[name] = selection

    payload = {
        "task": "ST2",
        "data": str(pack.path),
        "clean_gen_count": int(len(clean_idx)),
        "selected_gen_count_each": int(budget),
        "dedup_stats": dedup_stats,
        "random_seed": 42,
        "hard_selection_mean_abs_p_minus_0_5": float(np.mean(uncertainty[hard_local])),
        "random_selection_mean_abs_p_minus_0_5": float(np.mean(np.abs(v1.predict_proba(G["emb"][random_idx]) - 0.5))),
        "curves": curves,
        "selection": selections,
    }
    out = args.out or pack.path.parent.parent / "results" / "stretch_st2.json"
    write_json(out, payload)
    for name in ("random_50pct", "hard_mining_50pct"):
        sel = selections[name]
        selected_row = next(row for row in curves[name] if row["alpha"] == sel["selected_alpha"])
        print(
            f"{name}: alpha*={sel['selected_alpha']:.2f}, "
            f"NR recall={selected_row['night_rain_recall']:.3f}, "
            f"day F1={selected_row['day_clear_f1']:.3f}"
        )
    print(f"Selected {budget}/{len(clean_idx)} cleaned gen samples per method; wrote {out}")


if __name__ == "__main__":
    main()
