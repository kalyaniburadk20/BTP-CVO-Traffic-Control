"""Safely run the predictive-belief control-only network ablation.

Compares the existing CVO acquisition strategy with signal control driven by
the frozen stale-belief correction model. The original network config is
patched in memory only to allow unseen validation seeds 4, 5, and 6.

Default mode performs preflight only. Pass --run to execute missing runs.
Existing complete runs are skipped; incomplete output folders stop the run
rather than being overwritten.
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
from src.ml.belief_corrector import DEFAULT_MODEL_PATH  # noqa: E402


VALIDATION_SEEDS = (4, 5, 6)
SCENARIOS = ("low", "medium", "high")
STRATEGY = "cvo"
DEFAULT_BELIEF_CORRECTION_MODE = "predictive_control"
SUPPORTED_RUN_MODES = (
    "predictive_control",
    "predictive_control_rounded",
)
EXPECTED_ROWS_PER_LOG = 5 * 599
REQUIRED_PREDICTIVE_LOGS = (
    "traffic.csv",
    "acquisition.csv",
    "cvo.csv",
    "decision.csv",
    "belief_correction.csv",
)
REQUIRED_BASELINE_LOGS = (
    "traffic.csv",
    "acquisition.csv",
    "cvo.csv",
    "decision.csv",
)

PROJECT_ROOT = Path(network_runner.PROJECT_ROOT)
RAW_DIR = PROJECT_ROOT / "results" / "raw"


def _load_validation_config() -> dict:
    """Expand only the in-memory seed allow-list."""
    config = _original_load_network_config()
    config["random"]["seeds"] = list(VALIDATION_SEEDS)
    return config


def _csv_data_rows(path: Path) -> int:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _is_complete_run(run_directory: Path, required_logs) -> bool:
    for filename in required_logs:
        path = run_directory / filename
        if not path.is_file():
            return False
        if _csv_data_rows(path) != EXPECTED_ROWS_PER_LOG:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preflight or run predictive-belief control-only ablations."
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute missing SUMO experiments. Without this flag, only preflight runs.",
    )
    parser.add_argument(
        "--mode",
        choices=SUPPORTED_RUN_MODES,
        default=DEFAULT_BELIEF_CORRECTION_MODE,
        help=(
            "Control mode to execute. predictive_control uses raw model "
            "outputs; predictive_control_rounded rounds queue predictions "
            "to integer vehicle counts."
        ),
    )
    args = parser.parse_args()

    mode = args.mode

    if not DEFAULT_MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Frozen belief-correction model is missing: "
            f"{DEFAULT_MODEL_PATH}"
        )

    planned_runs = [
        (scenario, seed)
        for scenario in SCENARIOS
        for seed in VALIDATION_SEEDS
    ]

    completed_baselines = []
    missing_baselines = []
    completed_predictive = []
    pending_predictive = []

    for scenario, seed in planned_runs:
        baseline_id = network_runner.create_network_run_id(
            scenario=scenario,
            strategy=STRATEGY,
            seed=seed,
        )
        baseline_directory = RAW_DIR / baseline_id

        if _is_complete_run(baseline_directory, REQUIRED_BASELINE_LOGS):
            completed_baselines.append((scenario, seed))
        else:
            missing_baselines.append((scenario, seed))

        predictive_id = network_runner.create_network_run_id(
            scenario=scenario,
            strategy=STRATEGY,
            seed=seed,
            belief_correction_mode=mode,
        )
        predictive_directory = RAW_DIR / predictive_id

        if predictive_directory.exists():
            if _is_complete_run(
                predictive_directory,
                REQUIRED_PREDICTIVE_LOGS,
            ):
                completed_predictive.append((scenario, seed))
                continue
            raise RuntimeError(
                "Found an existing incomplete predictive run directory. "
                "Refusing to overwrite it: "
                f"{predictive_directory}"
            )
        pending_predictive.append((scenario, seed))

    print("=" * 72)
    print("PREDICTIVE-BELIEF CONTROL-ONLY ABLATION: PREFLIGHT")
    print("=" * 72)
    print("Mode:", mode)
    print("Acquisition strategy:", STRATEGY)
    print("Scenarios:", list(SCENARIOS))
    print("Unseen seeds:", list(VALIDATION_SEEDS))
    print("Expected predictive runs:", len(planned_runs))
    print("Complete original CVO baselines:", len(completed_baselines))
    print("Complete predictive runs:", len(completed_predictive))
    print("Predictive runs still to execute:", len(pending_predictive))
    print("Frozen model:", DEFAULT_MODEL_PATH)
    print("Original network_master.yaml remains unchanged.")

    if missing_baselines:
        missing_text = [
            f"{scenario}/seed{seed:02d}"
            for scenario, seed in missing_baselines
        ]
        raise RuntimeError(
            "The paired original CVO baseline set is incomplete: "
            f"{missing_text}. Run scripts/run_belief_validation_seeds_04_06.py "
            "--run first; this script will not silently create or substitute baselines."
        )

    if not args.run:
        print()
        print("PREFLIGHT ONLY: no SUMO simulations were started.")
        print("Use the same script with --run to execute missing predictive runs.")
        return

    global _original_load_network_config
    _original_load_network_config = network_runner.load_network_config
    network_runner.load_network_config = _load_validation_config

    print()
    for index, (scenario, seed) in enumerate(pending_predictive, start=1):
        run_id = network_runner.create_network_run_id(
            scenario=scenario,
            strategy=STRATEGY,
            seed=seed,
            belief_correction_mode=mode,
        )
        print(
            f"[{index}/{len(pending_predictive)}] Running "
            f"scenario={scenario}, strategy={STRATEGY}, seed={seed} "
            f"({run_id})",
            flush=True,
        )

        network_runner.run_network_experiment(
            scenario=scenario,
            strategy=STRATEGY,
            seed=seed,
            belief_correction_mode=mode,
        )

        run_directory = RAW_DIR / run_id
        if not _is_complete_run(run_directory, REQUIRED_PREDICTIVE_LOGS):
            raise RuntimeError(
                "Simulation returned, but one or more expected logs are "
                f"incomplete: {run_directory}"
            )

    print()
    print("PREDICTIVE-BELIEF CONTROL-ONLY RUNS COMPLETE")
    print("Total complete predictive runs:", len(planned_runs))
    print("Original CVO baseline folders were not modified.")
    print("Predictive diagnostics are in belief_correction.csv.")


if __name__ == "__main__":
    main()
