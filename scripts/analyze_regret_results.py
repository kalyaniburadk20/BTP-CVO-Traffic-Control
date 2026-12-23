"""
Aggregate held-out network runs and compare strategies using paired seeds.

Metric definitions match src/experiments/network_result_statistics.py:
measurement window 60 <= t < 600.

Legacy defaults remain unchanged. For the Expected-Regret V2 age-cap
experiment, use:

    python scripts/analyze_regret_results.py \
        --scenarios high \
        --strategies always age_only regret expected_regret \
        --seeds 7 8 9 10 11 12 13 14 15 16 \
        --focus expected_regret \
        --run-tag v2 --topk-max-belief-age 10

Negative paired differences for queue/wait mean the focus strategy is better.
The 95% confidence interval uses Student's t with n-1 degrees of freedom.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "results" / "raw"

SCENARIOS = ("low", "medium", "high", "uneven", "bursty", "incident")
DEFAULT_SCENARIOS = ("low", "medium", "high")
LEGACY_STRATEGIES = ("always", "periodic", "state_change", "aoi", "cvo", "regret")
ALL_STRATEGIES = (
    "always", "periodic", "state_change", "aoi", "age_only", "cvo",
    "regret", "expected_regret",
)
MEASUREMENT_START, MEASUREMENT_END = 60, 600
EXPECTED_WINDOW_ROWS = 5 * 540

T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
    14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
    20: 2.086, 25: 2.060, 30: 2.042,
}


def t_crit(df: int) -> float:
    if df in T_CRIT_95:
        return T_CRIT_95[df]
    keys = sorted(T_CRIT_95)
    for k in keys:
        if k >= df:
            return T_CRIT_95[k]
    return 1.96


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def build_run_suffix(
    run_tag: str | None = None,
    budget: int = 2,
    queue_noise_std: float = 0.0,
    waiting_noise_std: float = 0.0,
    observation_delay_seconds: float = 0.0,
    topk_max_belief_age: float | None = None,
) -> str:
    """Build the same isolated folder suffix as run_regret_experiment.py."""
    suffix = ""
    if run_tag:
        suffix += f"__{run_tag}"
    if budget != 2:
        suffix += f"__k{budget}"
    if queue_noise_std > 0:
        suffix += f"__qn{queue_noise_std:g}".replace(".", "p")
    if waiting_noise_std > 0:
        suffix += f"__wn{waiting_noise_std:g}".replace(".", "p")
    if observation_delay_seconds > 0:
        suffix += f"__d{observation_delay_seconds:g}".replace(".", "p")
    if topk_max_belief_age is not None:
        suffix += f"__agecap{topk_max_belief_age:g}".replace(".", "p")
    return suffix


def run_metrics(
    scenario: str,
    strategy: str,
    seed: int,
    run_suffix: str = "",
):
    run_dir = RAW_DIR / (
        f"network__{scenario}__{strategy}__seed{seed:02d}{run_suffix}"
    )
    if not (run_dir / "traffic.csv").is_file() or \
            not (run_dir / "acquisition.csv").is_file():
        return None

    acq = [
        r for r in read_csv(run_dir / "acquisition.csv")
        if MEASUREMENT_START <= float(r["time"]) < MEASUREMENT_END
    ]
    traffic = [
        r for r in read_csv(run_dir / "traffic.csv")
        if MEASUREMENT_START <= float(r["time"]) < MEASUREMENT_END
    ]
    if len(acq) != EXPECTED_WINDOW_ROWS or len(traffic) != EXPECTED_WINDOW_ROWS:
        return None

    dirs = ("north", "south", "east", "west")
    arrivals = {}
    for row in traffic:
        arrivals.setdefault(
            float(row["time"]), float(row["arrived_this_step"])
        )
    return {
        "acq": 100.0 * sum(
            row["decision"] == "ACQUIRE" for row in acq
        ) / len(acq),
        "queue": statistics.mean(
            sum(float(row[f"{direction}_queue"]) for direction in dirs)
            for row in traffic
        ),
        "wait": statistics.mean(
            sum(float(row[f"{direction}_waiting"]) for direction in dirs)
            for row in traffic
        ),
        "thru": sum(arrivals.values()),
    }


def mean_sd(values):
    mean = statistics.mean(values)
    deviation = statistics.stdev(values) if len(values) > 1 else float("nan")
    return mean, deviation


def paired(focus_vals, other_vals):
    diffs = [focus - other for focus, other in zip(focus_vals, other_vals)]
    n = len(diffs)
    mean = statistics.mean(diffs)
    if n < 2:
        return mean, float("nan"), float("nan"), 0
    half = t_crit(n - 1) * statistics.stdev(diffs) / n ** 0.5
    wins = sum(focus < other for focus, other in zip(focus_vals, other_vals))
    return mean, mean - half, mean + half, wins


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS,
                        default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--strategies", nargs="+", choices=ALL_STRATEGIES,
                        default=list(LEGACY_STRATEGIES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[4, 5, 6])
    parser.add_argument("--focus", default="regret", choices=ALL_STRATEGIES)
    parser.add_argument("--run-tag", default=None,
                        help="result folder tag, e.g. v2")
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--queue-noise-std", type=float, default=0.0)
    parser.add_argument("--waiting-noise-std", type=float, default=0.0)
    parser.add_argument("--observation-delay-seconds", type=float, default=0.0)
    parser.add_argument("--topk-max-belief-age", type=float, default=None,
                        help="stale-belief threshold used in the experiment")
    parser.add_argument("--out", default=None, help="optional summary CSV")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.budget <= 5:
        parser.error("--budget must be between 1 and 5")
    for name in ("queue_noise_std", "waiting_noise_std",
                 "observation_delay_seconds"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    if args.topk_max_belief_age is not None and args.topk_max_belief_age <= 0:
        parser.error("--topk-max-belief-age must be greater than zero")

    suffix = build_run_suffix(
        run_tag=args.run_tag,
        budget=args.budget,
        queue_noise_std=args.queue_noise_std,
        waiting_noise_std=args.waiting_noise_std,
        observation_delay_seconds=args.observation_delay_seconds,
        topk_max_belief_age=args.topk_max_belief_age,
    )

    data = {}
    for scenario in args.scenarios:
        for strategy in args.strategies:
            for seed in args.seeds:
                metrics = run_metrics(scenario, strategy, seed, suffix)
                if metrics is not None:
                    data.setdefault((scenario, strategy), {})[seed] = metrics

    rows_out = []
    total_runs = 0
    for scenario in args.scenarios:
        print("\\n" + "=" * 86)
        print(f"SCENARIO: {scenario} | seeds={args.seeds} | folder suffix={suffix or '(none)'}")
        print("=" * 86)
        print(f"{'strategy':<18}{'n':>4}{'acq %':>9}"
              f"{'queue (mean ± sd)':>23}{'wait (mean ± sd)':>23}"
              f"{'throughput':>13}")

        for strategy in args.strategies:
            runs = data.get((scenario, strategy), {})
            if not runs:
                print(f"{strategy:<18}{0:>4}   (no complete runs)")
                continue
            total_runs += len(runs)
            acq = mean_sd([row["acq"] for row in runs.values()])[0]
            queue_mean, queue_sd = mean_sd(
                [row["queue"] for row in runs.values()]
            )
            wait_mean, wait_sd = mean_sd(
                [row["wait"] for row in runs.values()]
            )
            throughput = mean_sd(
                [row["thru"] for row in runs.values()]
            )[0]
            mark = "  <-- focus" if strategy == args.focus else ""
            print(
                f"{strategy:<18}{len(runs):>4}{acq:>9.2f}"
                f"{queue_mean:>13.4f} ±{queue_sd:.4f}"
                f"{wait_mean:>13.4f} ±{wait_sd:.4f}"
                f"{throughput:>13.1f}{mark}"
            )
            rows_out.append({
                "scenario": scenario,
                "strategy": strategy,
                "n": len(runs),
                "acq_pct": acq,
                "queue_mean": queue_mean,
                "queue_sd": queue_sd,
                "wait_mean": wait_mean,
                "wait_sd": wait_sd,
                "throughput": throughput,
            })

        focus_runs = data.get((scenario, args.focus), {})
        if not focus_runs:
            print(f"\\nNo complete '{args.focus}' runs for paired comparison.")
            continue

        print(
            f"\\nPaired differences: {args.focus} minus other "
            "(negative queue/wait differences mean focus is better)"
        )
        print(f"{'vs':<18}{'n':>4}{'queue diff':>13}{'queue %':>10}"
              f"{'95% queue CI':>23}{'wins':>9}"
              f"{'wait diff':>13}{'wait %':>10}{'95% wait CI':>23}"
              f"{'wins':>9}")
        for strategy in args.strategies:
            if strategy == args.focus:
                continue
            other_runs = data.get((scenario, strategy), {})
            common = sorted(set(focus_runs) & set(other_runs))
            if not common:
                continue

            f_queue = [focus_runs[seed]["queue"] for seed in common]
            o_queue = [other_runs[seed]["queue"] for seed in common]
            f_wait = [focus_runs[seed]["wait"] for seed in common]
            o_wait = [other_runs[seed]["wait"] for seed in common]
            q_diff, q_low, q_high, q_wins = paired(f_queue, o_queue)
            w_diff, w_low, w_high, w_wins = paired(f_wait, o_wait)
            q_pct = 100 * q_diff / statistics.mean(o_queue)
            w_pct = 100 * w_diff / statistics.mean(o_wait)
            print(
                f"{strategy:<18}{len(common):>4}"
                f"{q_diff:>13.4f}{q_pct:>9.1f}%"
                f"{f'[{q_low:.3f}, {q_high:.3f}]':>23}{q_wins:>4}/{len(common):<4}"
                f"{w_diff:>13.4f}{w_pct:>9.1f}%"
                f"{f'[{w_low:.3f}, {w_high:.3f}]':>23}{w_wins:>4}/{len(common):<4}"
            )

    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        if out.exists() and not args.overwrite:
            sys.exit(f"\\n{out} exists; pass --overwrite to replace it.")
        if not rows_out:
            sys.exit("No completed runs found; summary CSV was not written.")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
            writer.writeheader()
            writer.writerows(rows_out)
        print(f"\\nSaved summary: {out}")

    print(f"\\nTotal complete runs analyzed: {total_runs}")


if __name__ == "__main__":
    main()
