"""Run isolated SUMO validation experiments with unseen seeds 4, 5, and 6.

The original network_master.yaml is not edited. This script overrides only
the in-memory seed allow-list used by network_runner, then runs the existing
network experiment implementation for the 3 scenarios x 5 strategies x 3 new
seeds (45 runs).

Default mode is preflight only. Pass --run to start simulations.
Existing complete validation run folders are skipped. Existing incomplete
folders cause a hard stop rather than being overwritten.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import network_runner  # noqa: E402


VALIDATION_SEEDS = (4, 5, 6)
SCENARIOS = ("low", "medium", "high")
STRATEGIES = ("always", "periodic", "state_change", "aoi", "cvo")
EXPECTED_ROWS_PER_LOG = 5 * 599

PROJECT_ROOT = Path(network_runner.PROJECT_ROOT)
RAW_DIR = PROJECT_ROOT / "results" / "raw"


def _load_validation_config() -> dict:
    """Load the existing config and expand only its in-memory seed allow-list."""
    config = _original_load_network_config()
    config["random"]["seeds"] = list(VALIDATION_SEEDS)
    return config


def _csv_data_rows(path: Path) -> int:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _is_complete_run(run_directory: Path) -> bool:
    """Check the two logs required by the validation dataset builder."""
    traffic_file = run_directory / "traffic.csv"
    acquisition_file = run_directory / "acquisition.csv"
    if not traffic_file.is_file() or not acquisition_file.is_file():
        return False
    return (
        _csv_data_rows(traffic_file) == EXPECTED_ROWS_PER_LOG
        and _csv_data_rows(acquisition_file) == EXPECTED_ROWS_PER_LOG
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preflight or run independent SUMO belief-validation seeds 4-6."
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute missing validation simulations. Without this flag, only preflight is performed.",
    )
    args = parser.parse_args()

    planned_runs = [
        (scenario, strategy, seed)
        for scenario in SCENARIOS
        for strategy in STRATEGIES
        for seed in VALIDATION_SEEDS
    ]

    pending: list[tuple[str, str, int]] = []
    completed_before: list[tuple[str, str, int]] = []

    for scenario, strategy, seed in planned_runs:
        run_id = network_runner.create_network_run_id(
            scenario=scenario,
            strategy=strategy,
            seed=seed,
        )
        run_directory = RAW_DIR / run_id

        if run_directory.exists():
            if _is_complete_run(run_directory):
                completed_before.append((scenario, strategy, seed))
                continue
            raise RuntimeError(
                "Found an existing incomplete validation run directory. "
                "Refusing to overwrite it: "
                f"{run_directory}"
            )
        pending.append((scenario, strategy, seed))

    print("=" * 72)
    print("INDEPENDENT BELIEF-VALIDATION SIMULATIONS: PREFLIGHT")
    print("=" * 72)
    print("New SUMO seeds:", list(VALIDATION_SEEDS))
    print("Scenarios:", list(SCENARIOS))
    print("Strategies:", list(STRATEGIES))
    print("Expected total validation runs:", len(planned_runs))
    print("Runs still to execute:", len(pending))
    print("Already complete and safely skipped:", len(completed_before))
    print("Original network_master.yaml remains unchanged.")

    if not args.run:
        print()
        print("PREFLIGHT ONLY: no SUMO simulations were started.")
        print("Use the same script with --run to execute the missing runs.")
        return

    global _original_load_network_config
    _original_load_network_config = network_runner.load_network_config
    network_runner.load_network_config = _load_validation_config

    print()
    for index, (scenario, strategy, seed) in enumerate(pending, start=1):
        run_id = network_runner.create_network_run_id(
            scenario=scenario,
            strategy=strategy,
            seed=seed,
        )
        print(
            f"[{index}/{len(pending)}] Running "
            f"scenario={scenario}, strategy={strategy}, seed={seed} "
            f"({run_id})",
            flush=True,
        )
        network_runner.run_network_experiment(
            scenario=scenario,
            strategy=strategy,
            seed=seed,
        )

        run_directory = RAW_DIR / run_id
        if not _is_complete_run(run_directory):
            raise RuntimeError(
                "The simulation returned, but its traffic/acquisition logs "
                f"do not contain the expected {EXPECTED_ROWS_PER_LOG} rows: "
                f"{run_directory}"
            )

    incomplete = []
    for scenario, strategy, seed in planned_runs:
        run_id = network_runner.create_network_run_id(
            scenario=scenario,
            strategy=strategy,
            seed=seed,
        )
        if not _is_complete_run(RAW_DIR / run_id):
            incomplete.append(run_id)

    if incomplete:
        raise RuntimeError(f"Validation run set is incomplete: {incomplete}")

    print()
    print("INDEPENDENT VALIDATION RUNS COMPLETE")
    print("Total complete runs:", len(planned_runs))
    print("Seeds 1-3 and their original run folders were not modified.")


if __name__ == "__main__":
    main()
