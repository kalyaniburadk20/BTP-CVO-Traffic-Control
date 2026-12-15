"""
Step 8: does ML belief correction (predictive control) let us observe LESS?

Variants (same seeds, paired):
    A@k   round-robin "always", stale beliefs, budget k
    R@k   learned "regret" scheduler, stale beliefs, budget k
    P@k   learned "regret" scheduler + ML belief corrector driving the signals

Comparisons printed for every scenario:
    1. P@k  - R@k    value of the ML corrector with the SAME observations
    2. P@k  - A@k    vs round-robin at the same budget
    3. P@k  - A@ref  vs round-robin with MORE observations (headline test:
                     can prediction at 20% acquisition match round-robin at 40%?)

Run folders:
    network__<sc>__always__seedNN[__k<k>]
    network__<sc>__regret__seedNN[__k<k>]
    network__<sc>__regret__predictive_control__seedNN[__k<k>]

Run from the repository root:
    python scripts/analyze_predictive.py --budget 1 --ref-budget 2 --seeds 7 8 9 10 11 12 13 14 15 16
    python scripts/analyze_predictive.py --out results/processed/predictive_vs_stale.csv

Negative difference = first variant is BETTER (lower queue / wait).
95% CI is Student's t across seeds; if it contains 0 there is no demonstrated
difference. A difference counts as "equivalent" only if the CI is narrow around 0.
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


def t_crit(df):
    for k in sorted(T_CRIT_95):
        if k >= df:
            return T_CRIT_95[k]
    return 1.96


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def run_id(scenario, strategy, mode, seed, budget):
    middle = f"__{mode}" if mode != "none" else ""
    suffix = f"__k{budget}" if budget != 2 else ""
    return f"network__{scenario}__{strategy}{middle}__seed{seed:02d}{suffix}"


def metrics(scenario, strategy, mode, seed, budget):
    directory = RAW_DIR / run_id(scenario, strategy, mode, seed, budget)
    if not (directory / "traffic.csv").is_file() or \
            not (directory / "acquisition.csv").is_file():
        return None
    acq = [r for r in read_csv(directory / "acquisition.csv")
           if MEASUREMENT_START <= float(r["time"]) < MEASUREMENT_END]
    traffic = [r for r in read_csv(directory / "traffic.csv")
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


def paired(a_vals, b_vals):
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    mean = statistics.mean(diffs)
    if n < 2:
        return mean, float("nan"), float("nan"), 0
    half = t_crit(n - 1) * statistics.stdev(diffs) / n ** 0.5
    return mean, mean - half, mean + half, sum(a < b for a, b in zip(a_vals, b_vals))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--ref-budget", type=int, default=2)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(7, 17)))
    parser.add_argument("--out", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    k, ref = args.budget, args.ref_budget

    variants = {
        f"A@{k}": ("always", "none", k),
        f"R@{k}": ("regret", "none", k),
        f"P@{k}": ("regret", "predictive_control", k),
        f"A@{ref}": ("always", "none", ref),
    }
    comparisons = [
        (f"P@{k}", f"R@{k}", "same observations: ML corrector vs stale"),
        (f"P@{k}", f"A@{k}", "same budget: vs round-robin"),
        (f"P@{k}", f"A@{ref}", f"fewer observations: vs round-robin at "
                               f"budget {ref}"),
    ]

    rows_out = []
    for scenario in SCENARIOS:
        data = {}
        print("\n" + "=" * 92)
        print(f"SCENARIO: {scenario}   seeds={args.seeds}")
        print("=" * 92)
        print(f"{'variant':<8}{'n':>3}{'acq %':>8}{'queue (mean±sd)':>22}"
              f"{'wait (mean±sd)':>22}")
        for name, (strategy, mode, budget) in variants.items():
            runs = {}
            for seed in args.seeds:
                m = metrics(scenario, strategy, mode, seed, budget)
                if m is not None:
                    runs[seed] = m
            data[name] = runs
            if not runs:
                print(f"{name:<8}{0:>3}   (no complete runs)")
                continue
            q = [r["queue"] for r in runs.values()]
            w = [r["wait"] for r in runs.values()]
            a = statistics.mean(r["acq"] for r in runs.values())
            sd = lambda v: statistics.stdev(v) if len(v) > 1 else float("nan")
            print(f"{name:<8}{len(runs):>3}{a:>8.2f}"
                  f"{statistics.mean(q):>15.4f} ±{sd(q):.4f}"
                  f"{statistics.mean(w):>15.4f} ±{sd(w):.4f}")

        print("\nPaired differences (first minus second; negative = first better)")
        print(f"{'comparison':<12}{'n':>3}{'queue diff':>11}{'(%)':>8}"
              f"{'95% CI':>19}{'wins':>6}{'wait diff':>11}{'(%)':>8}"
              f"{'95% CI':>19}{'wins':>6}")
        for first, second, note in comparisons:
            common = sorted(set(data.get(first, {})) & set(data.get(second, {})))
            if len(common) < 2:
                continue
            line = f"{first + ' v ' + second:<12}{len(common):>3}"
            row = {"scenario": scenario, "first": first, "second": second,
                   "note": note, "n": len(common)}
            for key in ("queue", "wait"):
                a_vals = [data[first][s][key] for s in common]
                b_vals = [data[second][s][key] for s in common]
                d, lo, hi, wins = paired(a_vals, b_vals)
                pct = 100 * d / statistics.mean(b_vals)
                line += (f"{d:>11.4f}{pct:>7.1f}%"
                         f"{f'[{lo:.3f}, {hi:.3f}]':>19}"
                         f"{f'{wins}/{len(common)}':>6}")
                row.update({f"{key}_diff": d, f"{key}_pct": pct,
                            f"{key}_ci_lo": lo, f"{key}_ci_hi": hi,
                            f"{key}_wins": wins})
            print(line)
            rows_out.append(row)
        print("  (comparisons: " + "; ".join(
            f"{a} v {b} = {n}" for a, b, n in comparisons) + ")")

    if args.out and rows_out:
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