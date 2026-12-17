"""
Step 2: live regret scorer for the network observation planner.

Given the current beliefs of all intersections, predict for each one the
expected "stale-belief regret" (pressure given up if we keep acting on the
belief instead of refreshing it). The planner can then refresh the
intersections with the highest predicted regret.

The feature construction here MUST match src/ml/train_regret_scorer.py.
Run the self-test (parity check against the offline dataset):

    python -m src.acquisition.regret_scorer
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path("results/processed/ml/regret_scorer_hgb.joblib")

# Planner expects scores in [0, 1]; predicted regret (in vehicles) is divided
# by this scale and clipped. Keep it larger than any realistic regret.
REGRET_SCALE = 10.0


def _intersection_number(intersection_id):
    """'J3' -> 3 (same as the 'iid' training feature)."""
    return int(str(intersection_id)[1:])


class RegretScorer:
    def __init__(self, model_path=MODEL_PATH, scale=REGRET_SCALE):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.features = list(bundle["features"])
        self.scale = float(scale)

    # ----------------------------------------------------------
    def _rows(self, beliefs, current_time):
        """Build one feature row per intersection (None if no belief yet)."""
        base = {}
        for iid, belief in beliefs.items():
            state = belief.state
            age = belief.get_age(current_time)
            if state is None or age is None:
                base[iid] = None
                continue
            ns = state.north_queue + state.south_queue
            ew = state.east_queue + state.west_queue
            base[iid] = {
                "current_north_queue": state.north_queue,
                "current_south_queue": state.south_queue,
                "current_east_queue": state.east_queue,
                "current_west_queue": state.west_queue,
                "current_north_waiting": state.north_waiting,
                "current_south_waiting": state.south_waiting,
                "current_east_waiting": state.east_waiting,
                "current_west_waiting": state.west_waiting,
                "current_current_phase": state.current_phase,
                "current_vehicle_count": state.vehicle_count,
                "belief_age": float(age),
                "decision_margin": abs(ns - ew),
                "iid": _intersection_number(iid),
                "_bq": (state.north_queue + state.south_queue
                        + state.east_queue + state.west_queue),
            }

        known = [iid for iid, r in base.items() if r is not None]
        n_total = len(beliefs)
        sum_q = sum(base[i]["_bq"] for i in known)
        sum_age = sum(base[i]["belief_age"] for i in known)
        for iid in known:
            # Same definition as training: mean over the OTHER intersections.
            base[iid]["others_q"] = (sum_q - base[iid]["_bq"]) / (n_total - 1)
            base[iid]["others_age"] = (
                sum_age - base[iid]["belief_age"]
            ) / (n_total - 1)
        return base, known

    # ----------------------------------------------------------
    def score(self, beliefs, current_time):
        """
        Predicted regret (in vehicles, >= 0) for every intersection.
        An intersection with no belief yet gets the maximum score so that
        it is observed first.
        """
        base, known = self._rows(beliefs, current_time)
        out = {iid: self.scale for iid in beliefs}
        if known:
            frame = pd.DataFrame([base[i] for i in known])[self.features]
            preds = np.clip(self.model.predict(frame), 0.0, None)
            for iid, p in zip(known, preds):
                out[iid] = float(p)
        return out

    def score_normalized(self, beliefs, current_time):
        """Scores scaled into [0, 1] for NetworkObservationPlanner."""
        return {
            iid: float(min(max(v / self.scale, 0.0), 1.0))
            for iid, v in self.score(beliefs, current_time).items()
        }


# ----------------------------------------------------------------------
# SELF-TEST: replay logged beliefs and compare with offline predictions
# ----------------------------------------------------------------------
def _self_test(
    model_path=MODEL_PATH,
    dataset_path=Path("results/processed/ml/regret_scorer_dataset.csv"),
):
    import json
    import time
    from types import SimpleNamespace

    from src.perception.belief import Belief

    dataset = pd.read_csv(dataset_path)
    scorer = RegretScorer(model_path=model_path)

    run_ids = (
        dataset.drop_duplicates("scenario")
        .run_id.tolist()
    )  # one run per scenario
    max_diff, top2_same, steps, elapsed = 0.0, 0, 0, 0.0

    for run_id in run_ids:
        cvo = pd.read_csv(Path("results/raw") / run_id / "cvo.csv")
        offline = dataset[dataset.run_id == run_id].copy()
        offline["offline_pred"] = np.clip(
            scorer.model.predict(offline[scorer.features]), 0.0, None
        )
        offline = offline.set_index(["time", "intersection_id"]).offline_pred

        for t, grp in cvo.groupby("time"):
            beliefs = {}
            for _, row in grp.iterrows():
                b = json.loads(row.current_belief)
                last = b.pop("last_observation_time")
                beliefs[row.intersection_id] = Belief(
                    state=SimpleNamespace(**b), last_observation_time=last
                )
            t0 = time.perf_counter()
            live = scorer.score(beliefs, t)
            elapsed += time.perf_counter() - t0
            steps += 1

            off = {i: offline[(t, i)] for i in beliefs}
            max_diff = max(
                max_diff, max(abs(live[i] - off[i]) for i in beliefs)
            )
            # Compare the identities selected by the top-two ranking.
            live_top2 = set(sorted(live, key=live.get, reverse=True)[:2])
            offline_top2 = set(sorted(off, key=off.get, reverse=True)[:2])
            top2_same += int(live_top2 == offline_top2)

    print(f"runs replayed        : {run_ids}")
    print(f"timesteps compared   : {steps}")
    print(f"max |live - offline| : {max_diff:.3e}")
    print(f"top-2 score agreement: {top2_same}/{steps}")
    print(f"scoring time per step: {1000 * elapsed / steps:.2f} ms "
          f"(5 intersections)")
    print("PARITY OK" if max_diff < 1e-9 else "PARITY MISMATCH - do not proceed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replay the logged beliefs and verify live/offline regret-score parity."
    )
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument(
        "--dataset-path", type=Path,
        default=Path("results/processed/ml/regret_scorer_dataset.csv"),
    )
    args = parser.parse_args()
    _self_test(model_path=args.model_path, dataset_path=args.dataset_path)
