"""Build a leakage-safe dataset for correcting stale traffic beliefs.

For each skipped observation at time t:
- Features come only from the most recent one or two ACQUIRE records.
- Targets come from the traffic state logged at time t.
- Rows without a previous actual observation, and age-zero rows, are excluded.

Signal phase is intentionally excluded: the network runner logs traffic after
signal execution, so the logged phase may differ from the phase in the belief
at acquisition time. This builder does not change the live controller, the
original 10-second temporal model, or any existing experiment outputs.
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "results" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "results" / "processed" / "ml"
OUTPUT_FILE = OUTPUT_DIR / "belief_correction_dataset_v2.csv"

INTERSECTIONS = ["J1", "J2", "J3", "J4", "J5"]
DIRECTIONS = ["north", "south", "east", "west"]

RUN_PATTERN = re.compile(
    r"^network__(low|medium|high)__"
    r"(always|periodic|state_change|aoi|cvo)__seed0([1-3])$"
)

BASE_FEATURES = (
    [f"observed_{direction}_queue" for direction in DIRECTIONS]
    + [f"observed_{direction}_waiting" for direction in DIRECTIONS]
    + ["observed_vehicle_count"]
)

DELTA_FEATURES = (
    [f"queue_change_{direction}_per_second" for direction in DIRECTIONS]
    + [f"waiting_change_{direction}_per_second" for direction in DIRECTIONS]
)

AGE_FEATURES = [
    "observation_age",
    "previous_observation_interval",
    "has_previous_observation",
]

FEATURES = BASE_FEATURES + DELTA_FEATURES + AGE_FEATURES
TARGETS = [f"target_{direction}_queue" for direction in DIRECTIONS]

METADATA = [
    "run_id",
    "scenario",
    "strategy",
    "seed",
    "intersection_id",
    "time",
    "last_observation_time",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required run log not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _time_key(value: Any) -> float:
    return round(float(value), 6)


def _number(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {key}: {row.get(key)!r}") from exc
    return value


def _make_features(
    last_observation: dict[str, str],
    previous_observation: dict[str, str] | None,
    last_observation_time: float,
    previous_observation_time: float | None,
    current_time: float,
) -> dict[str, Any]:
    age = current_time - last_observation_time
    if age <= 0:
        raise ValueError("Belief-correction samples must have positive age.")

    has_previous = previous_observation is not None
    interval = (
        last_observation_time - previous_observation_time
        if has_previous and previous_observation_time is not None
        else 0.0
    )
    safe_interval = max(interval, 1.0)

    output: dict[str, Any] = {
        "observation_age": age,
        "previous_observation_interval": interval,
        "has_previous_observation": int(has_previous),
        "observed_vehicle_count": _number(last_observation, "vehicle_count"),
    }

    for direction in DIRECTIONS:
        current_queue = _number(last_observation, f"{direction}_queue")
        current_waiting = _number(last_observation, f"{direction}_waiting")

        output[f"observed_{direction}_queue"] = current_queue
        output[f"observed_{direction}_waiting"] = current_waiting

        if has_previous and previous_observation is not None:
            previous_queue = _number(previous_observation, f"{direction}_queue")
            previous_waiting = _number(previous_observation, f"{direction}_waiting")
            queue_delta = (current_queue - previous_queue) / safe_interval
            waiting_delta = (current_waiting - previous_waiting) / safe_interval
        else:
            queue_delta = 0.0
            waiting_delta = 0.0

        output[f"queue_change_{direction}_per_second"] = queue_delta
        output[f"waiting_change_{direction}_per_second"] = waiting_delta

    return output


def _build_run_rows(
    run_dir: Path,
    scenario: str,
    strategy: str,
    seed: int,
) -> tuple[list[dict[str, Any]], Counter]:
    traffic_rows = _read_csv(run_dir / "traffic.csv")
    acquisition_rows = _read_csv(run_dir / "acquisition.csv")

    states: dict[str, dict[float, dict[str, str]]] = {
        intersection: {} for intersection in INTERSECTIONS
    }
    decisions: dict[tuple[str, float], str] = {}

    for row in traffic_rows:
        intersection = row["intersection_id"]
        if intersection not in states:
            raise ValueError(f"{run_dir.name}: unknown intersection {intersection}")
        timestamp = _time_key(row["time"])
        if timestamp in states[intersection]:
            raise ValueError(
                f"{run_dir.name}: duplicate traffic row for {intersection} at {timestamp}"
            )
        states[intersection][timestamp] = row

    for row in acquisition_rows:
        intersection = row["intersection_id"]
        timestamp = _time_key(row["time"])
        key = (intersection, timestamp)
        if key in decisions:
            raise ValueError(
                f"{run_dir.name}: duplicate acquisition record for {key}"
            )
        if intersection not in states:
            raise ValueError(f"{run_dir.name}: unknown acquisition intersection {intersection}")
        decision = row["decision"].strip().upper()
        if decision not in {"ACQUIRE", "SKIP"}:
            raise ValueError(f"{run_dir.name}: unexpected decision {decision!r}")
        decisions[key] = decision

    traffic_keys = {
        (intersection, timestamp)
        for intersection, records in states.items()
        for timestamp in records
    }
    if traffic_keys != set(decisions):
        missing = traffic_keys - set(decisions)
        extra = set(decisions) - traffic_keys
        raise ValueError(
            f"{run_dir.name}: traffic/acquisition keys mismatch; "
            f"missing decisions={len(missing)}, extra decisions={len(extra)}"
        )

    output_rows: list[dict[str, Any]] = []
    run_stats = Counter()

    for intersection in INTERSECTIONS:
        previous_observation: dict[str, str] | None = None
        previous_observation_time: float | None = None
        last_observation: dict[str, str] | None = None
        last_observation_time: float | None = None

        timeline = states[intersection]
        for timestamp in sorted(timeline):
            true_state_at_time = timeline[timestamp]
            decision = decisions[(intersection, timestamp)]

            # Update history only when the system actually acquired data.
            if decision == "ACQUIRE":
                previous_observation = last_observation
                previous_observation_time = last_observation_time
                last_observation = true_state_at_time
                last_observation_time = timestamp
                run_stats["acquire_rows"] += 1
                continue

            run_stats["skip_rows"] += 1

            # The model cannot correct a belief until at least one actual
            # observation exists for this intersection.
            if last_observation is None or last_observation_time is None:
                run_stats["skipped_without_history"] += 1
                continue

            age = timestamp - last_observation_time
            if age <= 0:
                run_stats["skipped_nonpositive_age"] += 1
                continue

            features = _make_features(
                last_observation=last_observation,
                previous_observation=previous_observation,
                last_observation_time=last_observation_time,
                previous_observation_time=previous_observation_time,
                current_time=timestamp,
            )

            output: dict[str, Any] = {
                "run_id": run_dir.name,
                "scenario": scenario,
                "strategy": strategy,
                "seed": seed,
                "intersection_id": intersection,
                "time": timestamp,
                "last_observation_time": last_observation_time,
            }
            output.update(features)

            # Ground truth is used only as the supervised target, never as
            # an input feature. These rows correspond only to SKIP decisions.
            for direction in DIRECTIONS:
                output[f"target_{direction}_queue"] = _number(
                    true_state_at_time, f"{direction}_queue"
                )

            output_rows.append(output)
            run_stats["training_rows"] += 1
            run_stats[f"age_{int(age)}"] += 1

    return output_rows, run_stats


def main() -> None:
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing dataset: {OUTPUT_FILE}"
        )

    run_dirs: list[tuple[Path, re.Match[str]]] = []
    for directory in sorted(RAW_DIR.glob("network__*__seed0*")):
        match = RUN_PATTERN.fullmatch(directory.name)
        if match:
            run_dirs.append((directory, match))

    if len(run_dirs) != 45:
        raise ValueError(f"Expected 45 original network runs, found {len(run_dirs)}")

    all_rows: list[dict[str, Any]] = []
    total_stats = Counter()
    strategy_stats: dict[str, Counter] = defaultdict(Counter)

    for run_dir, match in run_dirs:
        scenario, strategy, seed_text = match.groups()
        rows, stats = _build_run_rows(
            run_dir=run_dir,
            scenario=scenario,
            strategy=strategy,
            seed=int(seed_text),
        )
        all_rows.extend(rows)
        total_stats.update(stats)
        strategy_stats[strategy].update(stats)

    if not all_rows:
        raise ValueError("No stale-belief training samples were generated.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    columns = METADATA + FEATURES + TARGETS

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_rows)

    print("=" * 72)
    print("STALE-BELIEF CORRECTION DATASET CREATED")
    print("=" * 72)
    print("Runs processed:", len(run_dirs))
    print("Rows:", len(all_rows))
    print("Input features:", len(FEATURES))
    print("Queue targets:", len(TARGETS))
    print("Only SKIP decisions with an existing actual observation are included.")
    print("Current SUMO traffic values are used only as targets.")
    print("\nRows by acquisition strategy:")
    for strategy in sorted(strategy_stats):
        stats = strategy_stats[strategy]
        print(
            f"  {strategy:12s} rows={stats['training_rows']:7d} "
            f"skip={stats['skip_rows']:7d} "
            f"without_history={stats['skipped_without_history']:5d}"
        )
    print("\nObservation-age counts:")
    age_counts = Counter()
    for row in all_rows:
        age_counts[int(row["observation_age"])] += 1
    for age in sorted(age_counts):
        print(f"  age={age:2d}: {age_counts[age]:7d}")
    print("\nSaved:", OUTPUT_FILE)
    print("No original experiment logs, models, or datasets were modified.")


if __name__ == "__main__":
    main()
