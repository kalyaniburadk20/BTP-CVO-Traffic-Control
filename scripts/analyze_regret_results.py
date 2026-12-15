"""
Step 5: aggregate held-out runs and compare the focus strategy ("regret")
with every other strategy using PAIRED differences (same scenario + seed).

Metric definitions are identical to src/experiments/network_result_statistics.py
(measurement window 60 <= t < 600).

Run from the repository root:
    python scripts/analyze_regret_results.py
    python scripts/analyze_regret_results.py --seeds 4 5 6 --out results/processed/regret_eval_summary.csv

Notes on reading the output
---------------------------
* Negative "diff" for queue / wait means the focus strategy is BETTER.
* "wins" = number of seeds where the focus strategy had the lower value.
* The 95% CI uses Student's t with n-1 degrees of freedom. With n = 3 seeds the
  interval is very wide; treat it as a warning light, not proof.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "results" / "raw"

SCENARIOS = ("low", "medium", "high")
ALL_STRATEGIES = ("always", "periodic", "state_change", "aoi", "cvo", "regret")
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


def run_metrics(scenario: str, strategy: str, seed: int):
    run_dir = RAW_DIR / f"network__{scenario}__{strategy}__seed{seed:02d}"
    if not (run_dir / "traffic.csv").is_file() or \
            not (run_dir / "acquisition.csv").is_file():
        return None
    acq = [r for r in read_csv(run_dir / "acquisition.csv")
           if MEASUREMENT_START <= float(r["time"]) < MEASUREMENT_END]
    traffic = [r for r in read_csv(run_dir / "traffic.csv")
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


def mean_sd(values):
    m = statistics.mean(values)
    return m, (statistics.stdev(values) if len(values) > 1 else float("nan"))


def paired(focus_vals, other_vals):
    diffs = [f - o for f, o in zip(focus_vals, other_vals)]
    n = len(diffs)
    mean = statistics.mean(diffs)
    if n < 2:
        return mean, float("nan"), float("nan"), 0
    half = t_crit(n - 1) * statistics.stdev(diffs) / n ** 0.5
    wins = sum(f < o for f, o in zip(focus_vals, other_vals))
    return mean, mean - half, mean + half, wins


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=[4, 5, 6])
    parser.add_argument("--focus", default="regret", choices=ALL_STRATEGIES)
    parser.add_argument("--out", default=None, help="optional summary CSV")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data = {}   # (scenario, strategy) -> {seed: metrics}
    for scenario in SCENARIOS:
        for strategy in ALL_STRATEGIES:
            for seed in args.seeds:
                m = run_metrics(scenario, strategy, seed)
                if m is not None:
                    data.setdefault((scenario, strategy), {})[seed] = m

    rows_out = []
    for scenario in SCENARIOS:
        print("\n" + "=" * 78)
        print(f"SCENARIO: {scenario}   (seeds {args.seeds})")
        print("=" * 78)
        print(f"{'strategy':<14}{'n':>3}{'acq %':>8}{'queue (mean±sd)':>20}"
              f"{'wait (mean±sd)':>20}{'throughput':>12}")
        for strategy in ALL_STRATEGIES:
            runs = data.get((scenario, strategy), {})
            if not runs:
                print(f"{strategy:<14}{0:>3}   (no complete runs)")
                continue
            acq = mean_sd([r["acq"] for r in runs.values()])[0]
            q = mean_sd([r["queue"] for r in runs.values()])
            w = mean_sd([r["wait"] for r in runs.values()])
            t = mean_sd([r["thru"] for r in runs.values()])[0]
            mark = "  <-- focus" if strategy == args.focus else ""
            print(f"{strategy:<14}{len(runs):>3}{acq:>8.2f}"
                  f"{q[0]:>13.4f} ±{q[1]:.4f}{w[0]:>13.4f} ±{w[1]:.4f}"
                  f"{t:>12.0f}{mark}")
            rows_out.append({"scenario": scenario, "strategy": strategy,
                             "n": len(runs), "acq_pct": acq,
                             "queue_mean": q[0], "queue_sd": q[1],
                             "wait_mean": w[0], "wait_sd": w[1],
                             "throughput": t})

        focus_runs = data.get((scenario, args.focus), {})
        if not focus_runs:
            print(f"\n(no complete '{args.focus}' runs for paired comparison)")
            continue
        print(f"\nPaired differences: {args.focus} minus other "
              f"(negative = {args.focus} better)")
        print(f"{'vs':<14}{'seeds':>6}{'queue diff':>12}{'(%)':>8}"
              f"{'95% CI':>20}{'wins':>6}{'wait diff':>12}{'(%)':>8}"
              f"{'95% CI':>20}{'wins':>6}")
        for strategy in ALL_STRATEGIES:
            if strategy == args.focus:
                continue
            other_runs = data.get((scenario, strategy), {})
            common = sorted(set(focus_runs) & set(other_runs))
            if not common:
                continue
            line = f"{strategy:<14}{len(common):>6}"
            for key in ("queue", "wait"):
                f_vals = [focus_runs[s][key] for s in common]
                o_vals = [other_runs[s][key] for s in common]
                d, lo, hi, wins = paired(f_vals, o_vals)
                pct = 100 * d / statistics.mean(o_vals)
                line += (f"{d:>12.4f}{pct:>7.1f}%"
                         f"{f'[{lo:.3f}, {hi:.3f}]':>20}"
                         f"{f'{wins}/{len(common)}':>6}")
            print(line)

    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        if out.exists() and not args.overwrite:
            sys.exit(f"\n{out} exists; pass --overwrite to replace it.")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
            writer.writeheader()
            writer.writerows(rows_out)
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()