"""
Step 7: compare round-robin ("always") with the learned "regret" scheduler at
several observation budgets, using paired differences on identical seeds.

Run folders:   budget 2  -> network__<scenario>__<strategy>__seedNN
               budget k  -> network__<scenario>__<strategy>__seedNN__k<k>

Run from the repository root:
    python scripts/analyze_budget_pareto.py --budgets 1 2 --seeds 7 8 9 10 11 12 13 14 15 16
    python scripts/analyze_budget_pareto.py --budgets 1 2 3 --seeds 7 8 9 10 11 12 13 14 15 16 --out results/processed/budget_pareto.csv

Reading the output
------------------
* diff = regret minus always; NEGATIVE means regret is better.
* wins = seeds where regret had the lower value.
* 95% CI is Student's t over seeds. If it contains 0, there is no demonstrated
  difference. With several budgets x scenarios you are making many comparisons
  on the same seeds: treat a lone borderline result with suspicion.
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
MEASUREMENT_START, MEASUREMENT_END = 60, 600
EXPECTED_WINDOW_ROWS = 5 * 540

T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
    14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
    20: 2.086, 25: 2.060, 30: 2.042,
}


def t_crit(df: int) -> float:
    for k in sorted(T_CRIT_95):
        if k >= df:
            return T_CRIT_95[k]
    return 1.96


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def run_metrics(scenario, strategy, seed, budget):
    run_id = f"network__{scenario}__{strategy}__seed{seed:02d}"
    if budget != 2:
        run_id += f"__k{budget}"
    run_dir = RAW_DIR / run_id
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
    return {
        "acq": 100.0 * sum(r["decision"] == "ACQUIRE" for r in acq) / len(acq),
        "queue": statistics.mean(
            sum(float(r[f"{d}_queue"]) for d in dirs) for r in traffic),
        "wait": statistics.mean(
            sum(float(r[f"{d}_waiting"]) for d in dirs) for r in traffic),
    }


def mean_sd(values):
    return (statistics.mean(values),
            statistics.stdev(values) if len(values) > 1 else float("nan"))


def paired(a_vals, b_vals):
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    mean = statistics.mean(diffs)
    if n < 2:
        return mean, float("nan"), float("nan"), 0
    half = t_crit(n - 1) * statistics.stdev(diffs) / n ** 0.5
    wins = sum(a < b for a, b in zip(a_vals, b_vals))
    return mean, mean - half, mean + half, wins


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--budgets", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(7, 17)))
    parser.add_argument("--out", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary_rows = []
    for scenario in SCENARIOS:
        print("\n" + "=" * 86)
        print(f"SCENARIO: {scenario}   seeds={args.seeds}")
        print("=" * 86)
        print(f"{'budget':>6}{'strategy':>9}{'n':>3}{'acq %':>8}"
              f"{'queue (mean±sd)':>20}{'wait (mean±sd)':>20}")
        cache = {}
        for budget in args.budgets:
            for strategy in ("always", "regret"):
                runs = {}
                for seed in args.seeds:
                    m = run_metrics(scenario, strategy, seed, budget)
                    if m is not None:
                        runs[seed] = m
                cache[(budget, strategy)] = runs
                if not runs:
                    print(f"{budget:>6}{strategy:>9}{0:>3}   (no complete runs)")
                    continue
                acq = mean_sd([r["acq"] for r in runs.values()])[0]
                q = mean_sd([r["queue"] for r in runs.values()])
                w = mean_sd([r["wait"] for r in runs.values()])
                print(f"{budget:>6}{strategy:>9}{len(runs):>3}{acq:>8.2f}"
                      f"{q[0]:>13.4f} ±{q[1]:.4f}{w[0]:>13.4f} ±{w[1]:.4f}")
                summary_rows.append({
                    "scenario": scenario, "budget": budget,
                    "strategy": strategy, "n": len(runs), "acq_pct": acq,
                    "queue_mean": q[0], "queue_sd": q[1],
                    "wait_mean": w[0], "wait_sd": w[1]})

        print("\nPaired: regret minus always (negative = regret better)")
        print(f"{'budget':>6}{'n':>4}{'queue diff':>12}{'(%)':>8}"
              f"{'95% CI':>20}{'wins':>7}{'wait diff':>12}{'(%)':>8}"
              f"{'95% CI':>20}{'wins':>7}")
        for budget in args.budgets:
            reg = cache.get((budget, "regret"), {})
            alw = cache.get((budget, "always"), {})
            common = sorted(set(reg) & set(alw))
            if len(common) < 2:
                continue
            line = f"{budget:>6}{len(common):>4}"
            for key in ("queue", "wait"):
                r_vals = [reg[s][key] for s in common]
                a_vals = [alw[s][key] for s in common]
                d, lo, hi, wins = paired(r_vals, a_vals)
                pct = 100 * d / statistics.mean(a_vals)
                line += (f"{d:>12.4f}{pct:>7.1f}%"
                         f"{f'[{lo:.3f}, {hi:.3f}]':>20}"
                         f"{f'{wins}/{len(common)}':>7}")
            print(line)

    if args.out and summary_rows:
        out = Path(args.out)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        if out.exists() and not args.overwrite:
            sys.exit(f"\n{out} exists; pass --overwrite to replace it.")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()