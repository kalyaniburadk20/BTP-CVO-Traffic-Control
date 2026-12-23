"""
Run network experiments on held-out seeds (v2: any strategies, any seeds).

* The regret scorer was trained on seeds 1-3 only, and seeds 4-6 were already
  used to look at results (development seeds). For clean confirmation use NEW
  seeds such as 7-16.
* The original network_master.yaml is NOT edited; only the in-memory seed
  allow-list is expanded.
* Default mode is preflight only. Pass --run to start simulations.
* Existing complete run folders are skipped; incomplete ones stop the script
  (delete that folder yourself to redo it). Nothing is overwritten.

Examples (from the repository root):
    python scripts/run_regret_experiment.py                      # preflight
    python scripts/run_regret_experiment.py --run                # regret, high, seed 4
    python scripts/run_regret_experiment.py --run --strategies always regret --scenarios low medium high --seeds 7 8 9 10 11 12 13 14 15 16
    python scripts/run_regret_experiment.py --run --budget 1 --strategies always regret --scenarios low medium high --seeds 7 8 9 10 11 12 13 14 15 16
    python scripts/run_regret_experiment.py --run --budget 1 --strategies regret --belief-correction predictive_control --scenarios low medium high --seeds 7 8 9 10 11 12 13 14 15 16
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import network_runner  # noqa: E402

SCENARIOS = ("low", "medium", "high", "uneven", "bursty", "incident")
ALL_STRATEGIES = ("always", "periodic", "state_change", "aoi", "age_only", "cvo", "regret", "expected_regret")
TRAIN_SEEDS = {1, 2, 3}
MEASUREMENT_START, MEASUREMENT_END = 60, 600
EXPECTED_ROWS = 5 * 599            # full log: 5 intersections x 599 steps
EXPECTED_WINDOW_ROWS = 5 * 540     # rows with 60 <= t < 600
MAX_TABLE_PAIRS = 9                # print per-run tables only for small plans

RAW_DIR = Path(network_runner.PROJECT_ROOT) / "results" / "raw"
MODEL_PATH = PROJECT_ROOT / "results" / "processed" / "ml" / \
    "regret_scorer_hgb.joblib"


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


_MODE = {"value": "none"}   # belief-correction mode used by run_dir()


def run_dir(scenario, strategy, seed) -> Path:
    return RAW_DIR / network_runner.create_network_run_id(
        scenario=scenario, strategy=strategy, seed=seed,
        belief_correction_mode=_MODE["value"])


def is_complete(directory: Path, strategy=None, belief_correction_mode="none") -> bool:
    """Return True only when every log required by this run is complete.

    Baseline runs require traffic/acquisition logs. CVO-family runs also
    require CVO/decision logs; predictive-control runs require their
    belief-correction log as well. Row counts are checked without requiring
    a particular CSV schema, so already-completed legacy results remain valid.
    """
    required_files = ["traffic.csv", "acquisition.csv"]

    if strategy in ("cvo", "regret"):
        required_files.extend(("cvo.csv", "decision.csv"))
        if belief_correction_mode in (
            "predictive_control",
            "predictive_control_rounded",
        ):
            required_files.append("belief_correction.csv")
    elif strategy in ("expected_regret", "age_only"):
        required_files.append("decision.csv")

    for filename in required_files:
        path = directory / filename
        if not path.is_file():
            return False
        try:
            row_count = len(read_csv(path))
        except (OSError, csv.Error, UnicodeError, ValueError):
            return False
        if row_count != EXPECTED_ROWS:
            return False

    return True


def metrics(directory: Path):
    """Same definitions as src/experiments/network_result_statistics.py."""
    acq = [r for r in read_csv(directory / "acquisition.csv")
           if MEASUREMENT_START <= float(r["time"]) < MEASUREMENT_END]
    traffic = [r for r in read_csv(directory / "traffic.csv")
               if MEASUREMENT_START <= float(r["time"]) < MEASUREMENT_END]
    if len(acq) != EXPECTED_WINDOW_ROWS or len(traffic) != EXPECTED_WINDOW_ROWS:
        return None
    dirs = ("north", "south", "east", "west")
    arrivals = {}
    for r in traffic:
        arrivals.setdefault(float(r["time"]), float(r["arrived_this_step"]))
    return {
        "acq": 100.0 * sum(r["decision"] == "ACQUIRE" for r in acq) / len(acq),
        "queue": statistics.mean(
            sum(float(r[f"{d}_queue"]) for d in dirs) for r in traffic),
        "wait": statistics.mean(
            sum(float(r[f"{d}_waiting"]) for d in dirs) for r in traffic),
        "thru": sum(arrivals.values()),
    }


def print_comparison(scenario, seed, focus):
    print(f"\n  scenario={scenario}  seed={seed}  "
          f"(measurement window {MEASUREMENT_START}-{MEASUREMENT_END} s)")
    print(f"  {'strategy':<14}{'acq %':>8}{'avg queue':>12}"
          f"{'avg wait':>11}{'throughput':>12}")
    for strategy in ALL_STRATEGIES:
        directory = run_dir(scenario, strategy, seed)
        if not directory.is_dir() or not is_complete(directory, strategy, _MODE["value"]):
            continue
        m = metrics(directory)
        if m is None:
            continue
        tag = "   <-- new" if strategy == focus else ""
        print(f"  {strategy:<14}{m['acq']:>8.2f}{m['queue']:>12.4f}"
              f"{m['wait']:>11.4f}{m['thru']:>12.0f}{tag}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--strategies", nargs="+", default=["regret"],
                        choices=ALL_STRATEGIES)
    parser.add_argument("--scenarios", nargs="+", default=["high"],
                        choices=SCENARIOS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[4])
    parser.add_argument("--budget", type=int, default=2,
                        help="observations allowed per step out of 5 "
                             "intersections (default 2 = original setting).\n"
                             "Runs with a non-default budget are stored in "
                             "folders whose name ends in __k<budget>.")
    parser.add_argument("--run-tag", default="v2",
                        help="isolated result-folder suffix; defaults to v2 so "
                             "new policy runs never reuse historical result folders.")
    parser.add_argument("--queue-noise-std", type=float, default=0.0,
                        help="Gaussian standard deviation for measured directional queues.")
    parser.add_argument("--waiting-noise-std", type=float, default=0.0,
                        help="Gaussian standard deviation for measured waiting times.")
    parser.add_argument("--observation-delay-seconds", type=float, default=0.0,
                        help="Observation delivery delay in simulation seconds.")
    parser.add_argument(
        "--topk-max-belief-age",
        type=float,
        default=None,
        help="Optional stale-belief refresh threshold in seconds for age_only, "
             "regret, and expected_regret. Omit to preserve ranking-only behavior.",
    )
    parser.add_argument("--belief-correction", default="none",
                        choices=("none", "predictive_control",
                                 "predictive_control_rounded"),
                        help="drive signal control with the ML belief "
                             "corrector (only for cvo / regret strategies).")
    parser.add_argument("--run", action="store_true",
                        help="actually start SUMO simulations")
    parser.add_argument("--allow-train-seeds", action="store_true",
                        help="permit seeds 1-3 (in-sample for the scorer)")
    args = parser.parse_args()

    if "regret" in args.strategies and not MODEL_PATH.is_file():
        sys.exit(f"Missing {MODEL_PATH}. Run Step 1 first.")
    if "expected_regret" in args.strategies:
        temporal_model = PROJECT_ROOT / "results" / "processed" / "ml" / "traffic_prediction_temporal_rf.joblib"
        residuals = PROJECT_ROOT / "results" / "processed" / "ml" / "traffic_prediction_residuals_seed3_by_strategy.csv"
        if not temporal_model.is_file():
            sys.exit(f"Missing {temporal_model}. Train the temporal traffic model first.")
        if not residuals.is_file():
            sys.exit(
                f"Missing {residuals}. Run "
                "python scripts/build_traffic_prediction_residuals.py first."
            )
    if set(args.seeds) & TRAIN_SEEDS and not args.allow_train_seeds:
        sys.exit("Seeds 1-3 were used to train the scorer (in-sample). "
                 "Use seeds 4+, or pass --allow-train-seeds knowingly.")

    if not 1 <= args.budget <= 5:
        sys.exit("--budget must be between 1 and 5.")
    if not args.run_tag or any(
        not (character.isalnum() or character in ("-", "_"))
        for character in args.run_tag
    ):
        sys.exit("--run-tag must contain only letters, numbers, hyphens, or underscores.")
    if args.queue_noise_std < 0 or args.waiting_noise_std < 0:
        sys.exit("Sensor noise standard deviations must be non-negative.")
    if args.observation_delay_seconds < 0:
        sys.exit("Observation delay must be non-negative.")
    if args.topk_max_belief_age is not None:
        if args.topk_max_belief_age <= 0:
            sys.exit("--topk-max-belief-age must be greater than zero.")
        if not set(args.strategies) & {"age_only", "regret", "expected_regret"}:
            sys.exit(
                "--topk-max-belief-age requires at least one ranking-based "
                "strategy: age_only, regret, or expected_regret."
            )
    if args.belief_correction != "none" and \
            any(st not in ("cvo", "regret") for st in args.strategies):
        sys.exit("--belief-correction currently supports only the cvo and "
                 "regret strategies.")
    _MODE["value"] = args.belief_correction

    # Keep original run ids for the default budget; tag all others so
    # different budgets never share (or overwrite) a run folder.
    original_run_id = network_runner.create_network_run_id

    def tagged_run_id(scenario, strategy, seed, belief_correction_mode="none"):
        run_id = original_run_id(
            scenario=scenario, strategy=strategy, seed=seed,
            belief_correction_mode=belief_correction_mode)
        suffix = f"__{args.run_tag}"
        if args.budget != 2:
            suffix += f"__k{args.budget}"
        if args.queue_noise_std > 0:
            suffix += f"__qn{args.queue_noise_std:g}".replace(".", "p")
        if args.waiting_noise_std > 0:
            suffix += f"__wn{args.waiting_noise_std:g}".replace(".", "p")
        if args.observation_delay_seconds > 0:
            suffix += f"__d{args.observation_delay_seconds:g}".replace(".", "p")
        if args.topk_max_belief_age is not None:
            suffix += f"__agecap{args.topk_max_belief_age:g}".replace(".", "p")
        return f"{run_id}{suffix}"

    network_runner.create_network_run_id = tagged_run_id

    plan = [(sc, st, seed) for sc in args.scenarios
            for st in args.strategies for seed in args.seeds]
    pending, done = [], []
    for scenario, strategy, seed in plan:
        directory = run_dir(scenario, strategy, seed)
        if directory.exists():
            if is_complete(directory, strategy, _MODE["value"]):
                done.append((scenario, strategy, seed))
                continue
            sys.exit(
                f"Incomplete run folder found (a required log is missing or truncated): {directory}\n"
                "Nothing was changed. Preserve this folder and inspect or back it up "
                "before deciding how to recover."
            )
        pending.append((scenario, strategy, seed))

    print("=" * 72)
    print("NETWORK EXPERIMENTS - HELD-OUT SEEDS")
    print("=" * 72)
    print(f"strategies={args.strategies}  scenarios={args.scenarios}  "
          f"seeds={args.seeds}  budget={args.budget} of 5 per step "
          f"({20 * args.budget}% max acquisition)  "
          f"belief_correction={args.belief_correction}")
    print(f"result tag: __{args.run_tag} (historical run folders are not reused)")
    print(f"planned runs: {len(plan)} | to run: {len(pending)} | "
          f"already complete (skipped): {len(done)}")
    print(
        f"sensor noise std: queue={args.queue_noise_std}, "
        f"waiting={args.waiting_noise_std}; "
        f"observation delay={args.observation_delay_seconds}s"
    )
    age_cap_label = (
        "disabled" if args.topk_max_belief_age is None
        else f"{args.topk_max_belief_age:g}s"
    )
    print(f"top-k stale-belief refresh threshold: {age_cap_label}")

    if args.run and pending:
        original_loader = network_runner.load_network_config

        def loader():
            config = original_loader()
            config["random"]["seeds"] = sorted(
                set(config["random"]["seeds"]) | set(args.seeds))
            config["network"]["observation_budget"] = args.budget
            config.setdefault("observation", {})
            config["observation"]["noise"] = {
                "queue_stddev": args.queue_noise_std,
                "waiting_stddev": args.waiting_noise_std,
            }
            config["observation"]["delay_seconds"] = (
                args.observation_delay_seconds
            )
            if args.topk_max_belief_age is not None:
                # Apply the same stale-belief safeguard to all ranking-based
                # strategies; the original CVO threshold remains independent.
                config["network"]["topk_max_belief_age"] = (
                    args.topk_max_belief_age
                )
            return config

        network_runner.load_network_config = loader
        started_all = time.perf_counter()

        for index, (scenario, strategy, seed) in enumerate(pending, start=1):
            elapsed = (time.perf_counter() - started_all) / 60
            print(f"\n[{index}/{len(pending)}] {strategy}: scenario={scenario}"
                  f" seed={seed}   (elapsed {elapsed:.1f} min)", flush=True)
            network_runner.run_network_experiment(
                scenario=scenario, strategy=strategy, seed=seed,
                belief_correction_mode=args.belief_correction)
            directory = run_dir(scenario, strategy, seed)
            if not is_complete(directory, strategy, _MODE["value"]):
                sys.exit(f"Run finished but logs are incomplete: {directory}")
        print(f"\nAll {len(pending)} runs finished in "
              f"{(time.perf_counter() - started_all) / 60:.1f} min.")
    elif not args.run:
        print("\nPREFLIGHT ONLY: no simulation started. Add --run to execute.")

    pairs = sorted({(sc, seed) for sc, _, seed in plan})
    focus = "regret" if "regret" in args.strategies else args.strategies[-1]
    if len(pairs) <= MAX_TABLE_PAIRS:
        print("\n" + "=" * 72)
        print("COMPARISON (same scenario + seed; single runs are noisy)")
        print("=" * 72)
        for scenario, seed in pairs:
            print_comparison(scenario, seed, focus)
    else:
        seeds = " ".join(str(s) for s in args.seeds)
        print("\nMany runs: per-run tables skipped. Aggregate with:\n"
              f"  python scripts/analyze_regret_results.py --seeds {seeds}")


if __name__ == "__main__":
    main()