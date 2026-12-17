"""
Step 1: build the stale-belief REGRET dataset and train a regret scorer.

Regret for an intersection at time t = the pressure gap |P_NS - P_EW| given up
when the action chosen from the stale belief differs from the action chosen
from the true (fresh) queues; 0 when the two actions agree.

Run from the repository root:
    python -m src.ml.train_regret_scorer

To reproduce without touching the committed outputs, use a new directory:
    python -m src.ml.train_regret_scorer --output-dir results/processed/ml/reproduction

Outputs (existing files are never overwritten):
    <output-dir>/regret_scorer_dataset.csv
    <output-dir>/regret_scorer_capture.csv
    <output-dir>/regret_scorer_hgb.joblib
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

RAW_DIR = Path("results/raw")
OUT_DIR = Path("results/processed/ml")
FRESH_DATASET = OUT_DIR / "learned_cvo_fresh_queue_dataset.csv"
REGRET_DATASET = OUT_DIR / "regret_scorer_dataset.csv"
CAPTURE_PATH = OUT_DIR / "regret_scorer_capture.csv"
MODEL_PATH = OUT_DIR / "regret_scorer_hgb.joblib"

# NOTE: "scenario" is deliberately NOT a feature, so the model must generalise
# across low / medium / high demand.
FEATURES = [
    "current_north_queue", "current_south_queue",
    "current_east_queue", "current_west_queue",
    "current_north_waiting", "current_south_waiting",
    "current_east_waiting", "current_west_waiting",
    "current_current_phase", "current_vehicle_count",
    "belief_age", "decision_margin", "iid",
    "others_q", "others_age",
]
AGE_ONLY = ["belief_age", "bq"]
BUDGETS = (1, 2, 3)          # observations per step out of 5 intersections


def refuse_overwrite(*paths):
    for p in paths:
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {p}")


def build_dataset(fresh_dataset=FRESH_DATASET):
    fresh = pd.read_csv(fresh_dataset)
    parts = []
    for run_id, g in fresh.groupby("run_id"):
        traffic = pd.read_csv(RAW_DIR / run_id / "traffic.csv")[
            ["time", "intersection_id", "north_queue", "south_queue",
             "east_queue", "west_queue"]
        ]
        cvo = pd.read_csv(RAW_DIR / run_id / "cvo.csv")[
            ["time", "intersection_id", "cvo"]
        ]
        parts.append(
            g.merge(traffic, on=["time", "intersection_id"])
             .merge(cvo, on=["time", "intersection_id"])
        )
    d = pd.concat(parts).reset_index(drop=True)

    fresh_ns = d.north_queue + d.south_queue
    fresh_ew = d.east_queue + d.west_queue
    d["fresh_gap"] = (fresh_ns - fresh_ew).abs()
    d["regret"] = np.where(
        d.current_action != d.fresh_queue_action, d.fresh_gap, 0.0
    )

    d["bq"] = d[["current_north_queue", "current_south_queue",
                 "current_east_queue", "current_west_queue"]].sum(axis=1)
    d["iid"] = d.intersection_id.str[1:].astype(int)
    grp = d.groupby(["run_id", "time"])
    d["others_q"] = (grp.bq.transform("sum") - d.bq) / 4
    d["others_age"] = (grp.belief_age.transform("sum") - d.belief_age) / 4
    return d


def capture(df, score, k, rng):
    """Share of total regret sitting at the k intersections a policy picks."""
    ranked = df.assign(s=score + rng.uniform(0, 1e-6, len(df)))
    ranked["rk"] = ranked.groupby(["run_id", "time"]).s.rank(
        ascending=False, method="first"
    )
    return ranked[ranked.rk <= k].regret.sum() / df.regret.sum()


def make_model(depth=4, iters=200, lr=0.05):
    return HistGradientBoostingRegressor(
        max_iter=iters, learning_rate=lr, max_depth=depth, random_state=0
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the stale-belief regret scorer without overwriting existing artifacts."
    )
    parser.add_argument(
        "--fresh-dataset", type=Path, default=FRESH_DATASET,
        help="input dataset generated from the original CVO runs",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUT_DIR,
        help=("directory for the generated dataset, capture report, and model; "
              "existing files are never overwritten"),
    )
    args = parser.parse_args(argv)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    regret_dataset = output_dir / REGRET_DATASET.name
    capture_path = output_dir / CAPTURE_PATH.name
    model_path = output_dir / MODEL_PATH.name
    refuse_overwrite(regret_dataset, capture_path, model_path)
    rng = np.random.default_rng(0)

    d = build_dataset(args.fresh_dataset)
    d.to_csv(regret_dataset, index=False)

    n_pos = int((d.regret > 0).sum())
    print(f"rows: {len(d)}  runs: {d.run_id.nunique()}  seeds: "
          f"{sorted(d.seed.unique())}")
    print(f"rows with regret>0: {n_pos} ({n_pos / len(d) * 100:.1f}%)  "
          f"max regret: {d.regret.max():.0f}  "
          f"total regret: {d.regret.sum():.0f}")

    records = []
    for k in BUDGETS:
        for hold in sorted(d.seed.unique()):
            tr, te = d[d.seed != hold], d[d.seed == hold]
            full = make_model().fit(tr[FEATURES], tr.regret)
            small = make_model(depth=2, iters=100, lr=0.1).fit(
                tr[AGE_ONLY], tr.regret
            )
            scores = {
                "random": np.zeros(len(te)),
                "AoI (age only)": te.belief_age.values,
                "original CVO": te.cvo.values * 1000 - te.decision_margin.values,
                "learned: age+queue": small.predict(te[AGE_ONLY]),
                "learned: full": full.predict(te[FEATURES]),
                "oracle": te.regret.values,
            }
            for name, s in scores.items():
                records.append({
                    "budget_k": k, "held_out_seed": hold, "policy": name,
                    "capture_pct": 100 * capture(te, s, k, rng),
                })

    cap = pd.DataFrame(records)
    cap.to_csv(capture_path, index=False)

    summary = (cap.groupby(["budget_k", "policy"]).capture_pct
                  .agg(["mean", "std"]).round(1).reset_index())
    order = ["random", "original CVO", "AoI (age only)",
             "learned: age+queue", "learned: full", "oracle"]
    for k in BUDGETS:
        print(f"\nCapture@{k} of 5 (% of total regret, mean/std over "
              f"leave-one-seed-out folds):")
        s = summary[summary.budget_k == k].set_index("policy").loc[order]
        print(s[["mean", "std"]].to_string())

    # Final model on all seeds, saved for the planner integration (next step).
    final = make_model().fit(d[FEATURES], d.regret)
    joblib.dump({"model": final, "features": FEATURES, "target": "regret"},
                model_path)
    print(f"\nsaved: {regret_dataset}\nsaved: {capture_path}\n"
          f"saved: {model_path}")


if __name__ == "__main__":
    main()