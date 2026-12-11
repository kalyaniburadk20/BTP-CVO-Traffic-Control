"""Build a held-out dataset from independent SUMO seeds 4, 5, and 6.

Uses the same leakage-safe row construction as the original v2 builder, but
writes to a separate validation dataset and accepts only new seed-04..06 run
folders. Original seed-01..03 logs and datasets are not read or modified.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.build_belief_correction_dataset import (  # noqa: E402
    FEATURES,
    METADATA,
    OUTPUT_DIR,
    TARGETS,
    _build_run_rows,
)


RAW_DIR = PROJECT_ROOT / "results" / "raw"
OUTPUT_FILE = OUTPUT_DIR / "belief_correction_validation_dataset_seed04_06.csv"
VALIDATION_SEEDS = {4, 5, 6}
EXPECTED_RUNS = 3 * 5 * 3

RUN_PATTERN = re.compile(
    r"^network__(low|medium|high)__"
    r"(always|periodic|state_change|aoi|cvo)__seed0([4-6])$"
)


def main() -> None:
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing validation dataset: {OUTPUT_FILE}"
        )

    run_dirs: list[tuple[Path, re.Match[str]]] = []
    for directory in sorted(RAW_DIR.glob("network__*__seed0[456]")):
        match = RUN_PATTERN.fullmatch(directory.name)
        if match:
            run_dirs.append((directory, match))

    if len(run_dirs) != EXPECTED_RUNS:
        raise ValueError(
            f"Expected {EXPECTED_RUNS} independent validation runs for seeds "
            f"4, 5, and 6; found {len(run_dirs)}."
        )

    all_rows: list[dict[str, object]] = []
    total_stats = Counter()
    strategy_stats: dict[str, Counter] = defaultdict(Counter)
    found_seeds: set[int] = set()

    for run_dir, match in run_dirs:
        scenario, strategy, seed_text = match.groups()
        seed = int(seed_text)
        found_seeds.add(seed)

        rows, stats = _build_run_rows(
            run_dir=run_dir,
            scenario=scenario,
            strategy=strategy,
            seed=seed,
        )
        all_rows.extend(rows)
        total_stats.update(stats)
        strategy_stats[strategy].update(stats)

    if found_seeds != VALIDATION_SEEDS:
        raise ValueError(
            f"Expected validation seeds {sorted(VALIDATION_SEEDS)}, "
            f"found {sorted(found_seeds)}."
        )
    if not all_rows:
        raise ValueError("No independent stale-belief validation samples were created.")

    sample_keys = [
        (row["run_id"], row["intersection_id"], row["time"])
        for row in all_rows
    ]
    if len(sample_keys) != len(set(sample_keys)):
        raise ValueError("Duplicate validation samples detected.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    columns = METADATA + FEATURES + TARGETS
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_rows)

    print("=" * 72)
    print("INDEPENDENT STALE-BELIEF VALIDATION DATASET CREATED")
    print("=" * 72)
    print("Runs processed:", len(run_dirs))
    print("Seeds:", sorted(found_seeds))
    print("Rows:", len(all_rows))
    print("Input features:", len(FEATURES))
    print("Queue targets:", len(TARGETS))
    print("Only SKIP decisions with an existing actual observation are included.")
    print("Ground-truth traffic values are used only as supervised targets.")
    print("\nRows by acquisition strategy:")
    for strategy in sorted(strategy_stats):
        stats = strategy_stats[strategy]
        print(
            f"  {strategy:12s} rows={stats['training_rows']:7d} "
            f"skip={stats['skip_rows']:7d} "
            f"without_history={stats['skipped_without_history']:5d}"
        )

    print("\nObservation-age counts:")
    age_counts = Counter(int(row["observation_age"]) for row in all_rows)
    for age in sorted(age_counts):
        print(f"  age={age:2d}: {age_counts[age]:7d}")

    print("\nSaved:", OUTPUT_FILE)
    print("Original seed-01..03 datasets, models, and logs were not modified.")


if __name__ == "__main__":
    main()
