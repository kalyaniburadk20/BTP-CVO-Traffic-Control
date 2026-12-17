"""
Model card for the stale-belief REGRET scorer (AI/ML portfolio piece).

Evaluation protocol: leave-one-seed-out (grouped by simulation seed, so no
leakage between train and test). Decision-relevant metric:
    capture@k = share of total regret located at the k intersections the model
                would refresh (k of 5 per time step)
plus standard ML metrics: ROC-AUC for detecting regret > 0, and MAE.

Sections produced
    1. model comparison (rules, ridge, random forest, gradient boosting, xgboost if installed)
    2. cumulative feature-group ablation
    3. permutation importance (drop in capture@2)
    4. learning curve (1 vs 2 training seeds)
    5. per-scenario breakdown

Run from the repository root (needs results/processed/ml/regret_scorer_dataset.csv
from `python -m src.ml.train_regret_scorer`):
    python scripts/make_model_card.py
    python scripts/make_model_card.py --overwrite

Outputs (new files; refuses to overwrite without --overwrite):
    docs/MODEL_CARD_regret_scorer.md
    results/processed/ml/model_card_metrics.csv
    results/processed/ml/model_card.png
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import (HistGradientBoostingRegressor,  # noqa: E402
                              RandomForestRegressor)
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.train_regret_scorer import FEATURES, capture  # noqa: E402

DATASET = PROJECT_ROOT / "results" / "processed" / "ml" / "regret_scorer_dataset.csv"
OUT_MD = PROJECT_ROOT / "docs" / "MODEL_CARD_regret_scorer.md"
OUT_CSV = PROJECT_ROOT / "results" / "processed" / "ml" / "model_card_metrics.csv"
OUT_PNG = PROJECT_ROOT / "results" / "processed" / "ml" / "model_card.png"

BUDGETS = (1, 2, 3)
GROUPS = [
    ("age", ["belief_age"]),
    ("+ queues/waiting/vehicles", [
        "current_north_queue", "current_south_queue", "current_east_queue",
        "current_west_queue", "current_north_waiting", "current_south_waiting",
        "current_east_waiting", "current_west_waiting", "current_vehicle_count"]),
    ("+ signal phase/margin", ["current_current_phase", "decision_margin"]),
    ("+ intersection id", ["iid"]),
    ("+ network context", ["others_q", "others_age"]),
]


def hgb():
    return HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_depth=4, random_state=0)


def model_zoo():
    zoo = {
        "Ridge (linear)": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random forest": lambda: RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0),
        "Gradient boosting (used)": hgb,
    }
    try:
        from xgboost import XGBRegressor
        zoo["XGBoost"] = lambda: XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            random_state=0, n_jobs=-1, verbosity=0)
    except Exception:
        pass
    return zoo


def scores_for(te, score, rng):
    out = {f"capture@{k}": 100 * capture(te, score, k, rng) for k in BUDGETS}
    out["roc_auc"] = roc_auc_score(te.regret > 0, score + rng.uniform(0, 1e-9, len(te)))
    return out


def agg(rows):
    df = pd.DataFrame(rows)
    return df.mean(numeric_only=True), df.std(numeric_only=True)


def fmt(m, s, key, digits=1):
    return f"{m[key]:.{digits}f} ± {s[key]:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for p in (OUT_MD, OUT_CSV, OUT_PNG):
        if p.exists() and not args.overwrite:
            sys.exit(f"{p} exists; pass --overwrite to replace it.")
    if not DATASET.is_file():
        sys.exit(f"Missing {DATASET}. Run: python -m src.ml.train_regret_scorer")

    rng = np.random.default_rng(0)
    d = pd.read_csv(DATASET)
    seeds = sorted(d.seed.unique())
    n_pos = int((d.regret > 0).sum())
    print(f"rows={len(d)} runs={d.run_id.nunique()} seeds={seeds} "
          f"regret>0: {n_pos} ({100 * n_pos / len(d):.1f}%) max={d.regret.max():.0f}")

    tidy = []  # section, name, metric, mean, sd

    def record(section, name, m, s):
        for key in m.index:
            tidy.append((section, name, key, float(m[key]), float(s[key])))

    # ---------------- 1. model comparison ----------------
    print("\n[1/5] model comparison (leave-one-seed-out)...")
    comparison = {}
    rule_scores = {
        "Random": lambda te: np.zeros(len(te)),
        "Age only (oldest first)": lambda te: te.belief_age.values,
        "Original CVO (flag, margin)":
            lambda te: te.cvo.values * 1000 - te.decision_margin.values,
    }
    for name, fn in rule_scores.items():
        rows = [scores_for(d[d.seed == h], fn(d[d.seed == h]), rng) for h in seeds]
        for r, h in zip(rows, seeds):
            r["mae"] = float("nan")
        comparison[name] = agg(rows)
    pooled = {}
    for name, make in model_zoo().items():
        rows = []
        for h in seeds:
            tr, te = d[d.seed != h], d[d.seed == h]
            model = make().fit(tr[FEATURES], tr.regret)
            pred = np.clip(model.predict(te[FEATURES]), 0, None)
            r = scores_for(te, pred, rng)
            r["mae"] = mean_absolute_error(te.regret, pred)
            rows.append(r)
            if name == "Gradient boosting (used)":
                pooled.setdefault("preds", []).append(te.assign(pred=pred))
        comparison[name] = agg(rows)
        print(f"   {name}: capture@2 = {fmt(*comparison[name], 'capture@2')}")
    oracle_rows = [scores_for(d[d.seed == h], d[d.seed == h].regret.values, rng)
                   for h in seeds]
    for r in oracle_rows:
        r["mae"] = 0.0
    comparison["Oracle (hindsight)"] = agg(oracle_rows)
    for name, (m, s) in comparison.items():
        record("model_comparison", name, m, s)

    # ---------------- 2. ablation ----------------
    print("[2/5] cumulative feature-group ablation...")
    ablation, cols = {}, []
    for label, group in GROUPS:
        cols = cols + group
        rows = []
        for h in seeds:
            tr, te = d[d.seed != h], d[d.seed == h]
            model = hgb().fit(tr[cols], tr.regret)
            pred = np.clip(model.predict(te[cols]), 0, None)
            rows.append(scores_for(te, pred, rng))
        ablation[label] = agg(rows)
        record("ablation", label, *ablation[label])

    # ---------------- 3. permutation importance ----------------
    print("[3/5] permutation importance (drop in capture@2)...")
    importance = {f: [] for f in FEATURES}
    for h in seeds:
        tr, te = d[d.seed != h], d[d.seed == h].copy()
        model = hgb().fit(tr[FEATURES], tr.regret)
        base = capture(te, np.clip(model.predict(te[FEATURES]), 0, None), 2, rng)
        for f in FEATURES:
            drops = []
            for _ in range(5):
                shuffled = te[FEATURES].copy()
                shuffled[f] = rng.permutation(shuffled[f].values)
                perm = capture(te, np.clip(model.predict(shuffled), 0, None), 2, rng)
                drops.append(100 * (base - perm))
            importance[f].append(np.mean(drops))
    imp = pd.Series({f: np.mean(v) for f, v in importance.items()}).sort_values(
        ascending=False)
    imp_sd = pd.Series({f: np.std(v) for f, v in importance.items()})
    for f in imp.index:
        tidy.append(("permutation_importance", f, "capture@2_drop_pts",
                     float(imp[f]), float(imp_sd[f])))

    # ---------------- 4. learning curve ----------------
    print("[4/5] learning curve...")
    curve = {}
    for n_train in (1, 2):
        rows = []
        for h in seeds:
            others = [s for s in seeds if s != h]
            subsets = [[s] for s in others] if n_train == 1 else [others]
            for sub in subsets:
                tr, te = d[d.seed.isin(sub)], d[d.seed == h]
                model = hgb().fit(tr[FEATURES], tr.regret)
                pred = np.clip(model.predict(te[FEATURES]), 0, None)
                rows.append(scores_for(te, pred, rng))
        curve[n_train] = agg(rows)
        record("learning_curve", f"{n_train} training seed(s)", *curve[n_train])

    # ---------------- 5. per scenario ----------------
    print("[5/5] per-scenario breakdown...")
    pooled_df = pd.concat(pooled["preds"])
    per_scenario = {}
    for sc, g in pooled_df.groupby("scenario"):
        per_scenario[sc] = {
            "Random": 100 * capture(g, np.zeros(len(g)), 2, rng),
            "Age only": 100 * capture(g, g.belief_age.values, 2, rng),
            "Gradient boosting": 100 * capture(g, g.pred.values, 2, rng),
            "Oracle": 100 * capture(g, g.regret.values, 2, rng)}
        for k, v in per_scenario[sc].items():
            tidy.append(("per_scenario", f"{sc}/{k}", "capture@2", float(v), float("nan")))

    pd.DataFrame(tidy, columns=["section", "name", "metric", "mean", "sd"]).to_csv(
        OUT_CSV, index=False)

    # ---------------- figure ----------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    names = list(comparison)
    means = [comparison[n][0]["capture@2"] for n in names]
    sds = [comparison[n][1]["capture@2"] for n in names]
    axes[0].barh(names, means, xerr=sds, color="#1f77b4", capsize=3)
    axes[0].set_xlabel("Regret captured at budget 2 of 5 (%)")
    axes[0].set_title("Model comparison (leave-one-seed-out)")
    axes[0].invert_yaxis()
    top = imp.head(10)[::-1]
    axes[1].barh(top.index, top.values, color="#2ca02c")
    axes[1].set_xlabel("Drop in capture@2 when shuffled (percentage points)")
    axes[1].set_title("Permutation importance (top 10)")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)

    # ---------------- markdown ----------------
    def table(header, rows):
        out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
        return "\n".join(out)

    comp_rows = [[n, fmt(*comparison[n], "capture@1"), fmt(*comparison[n], "capture@2"),
                  fmt(*comparison[n], "capture@3"),
                  fmt(*comparison[n], "roc_auc", 3)] for n in comparison]
    abl_rows = [[n, fmt(*ablation[n], "capture@1"), fmt(*ablation[n], "capture@2"),
                 fmt(*ablation[n], "roc_auc", 3)] for n in ablation]
    imp_rows = [[f, f"{imp[f]:.2f} ± {imp_sd[f]:.2f}"] for f in imp.index]
    lc_rows = [[f"{n}", fmt(*curve[n], "capture@2"), fmt(*curve[n], "roc_auc", 3)]
               for n in curve]
    sc_rows = [[sc] + [f"{v:.1f}" for v in vals.values()]
               for sc, vals in per_scenario.items()]

    md = f"""# Model card: stale-belief regret scorer

## Purpose
For each intersection at each time step, predict the *regret* of acting on a stale belief:
the queue pressure the controller gives up when the action chosen from the stale belief
differs from the action it would choose from the true queues (0 if they agree).
The scorer ranks intersections so that the planner can refresh the top k of 5.

## Data
- {len(d):,} decision points from {d.run_id.nunique()} simulation runs (seeds {seeds}), logged under the original CVO policy.
- Target: regret in vehicles; {100 * n_pos / len(d):.1f}% of rows have regret > 0 (zero-inflated); maximum {d.regret.max():.0f}.
- Features ({len(FEATURES)}): belief queues/waiting/vehicle count, signal phase, belief age, decision margin, intersection id, and mean queue/age of the other intersections. The scenario name is deliberately NOT a feature.

## Evaluation protocol
Leave-one-seed-out cross-validation (train on two seeds, test on the third), so no run is split across train and test.
`capture@k` = share of total regret at the k intersections the model would refresh. `roc_auc` = ability to detect regret > 0. Values are mean ± sd over folds.

## 1. Model comparison
{table(["Model / rule", "capture@1 (%)", "capture@2 (%)", "capture@3 (%)", "ROC-AUC"], comp_rows)}

![model card figure](../results/processed/ml/model_card.png)

## 2. Cumulative feature ablation (gradient boosting)
{table(["Features", "capture@1 (%)", "capture@2 (%)", "ROC-AUC"], abl_rows)}

## 3. Permutation importance (drop in capture@2, percentage points)
{table(["Feature", "drop"], imp_rows)}

## 4. Learning curve
{table(["Training seeds", "capture@2 (%)", "ROC-AUC"], lc_rows)}

## 5. Per-scenario capture@2 (%), pooled held-out predictions
{table(["Scenario", "Random", "Age only", "Gradient boosting", "Oracle"], sc_rows)}

## Closed-loop outcome (important)
In SUMO on 10 unseen seeds (7-16), the scorer did **not** significantly beat round-robin at equal observation budget
(paired queue difference +1.1%, +2.0%, +3.8% in low, medium, high demand at budget 2 of 5; waiting time in low demand
was significantly worse at budget 1 of 5). The offline gain therefore did not transfer to closed-loop control.
Likely reasons (hypotheses, not all tested): the target is one-step action divergence rather than long-run delay;
training data came from a different (CVO) policy, so belief ages differ from those seen under the scorer; and stale beliefs
are small in error in these scenarios, leaving little headroom.

## Limitations
- Only three training seeds and one hyperparameter setting per model (not tuned).
- Synthetic five-intersection SUMO network, three fixed demand levels, 600 s runs.
- Offline capture is a one-step counterfactual metric, not a traffic result.

## Intended and not-intended use
Intended: research on observation scheduling, as a baseline to beat. Not intended: deployment in a real signal system.
"""
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"\nsaved {OUT_MD}\nsaved {OUT_CSV}\nsaved {OUT_PNG}\n")
    print("=== model comparison (capture@2, mean ± sd) ===")
    for n in comparison:
        print(f"  {n:<30} {fmt(*comparison[n], 'capture@2'):>14}   "
              f"AUC {fmt(*comparison[n], 'roc_auc', 3)}")
    print("=== top permutation importances (drop in capture@2, pts) ===")
    for f in imp.head(6).index:
        print(f"  {f:<24} {imp[f]:.2f}")
    print("=== learning curve capture@2 ===")
    for n in curve:
        print(f"  {n} training seed(s): {fmt(*curve[n], 'capture@2')}")


if __name__ == "__main__":
    main()