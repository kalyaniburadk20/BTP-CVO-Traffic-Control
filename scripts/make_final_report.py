"""
Step 9: one consolidated table + trade-off figure for the report.

Every variant is evaluated on the SAME seeds (default 7-16). The table gives,
per scenario: acquisition %, average queue and waiting time with 95% CIs, and a
PAIRED comparison with the round-robin baseline "always" at budget 2
(negative = better than that baseline; * = 95% CI excludes 0).

Run from the repository root:
    python scripts/make_final_report.py
    python scripts/make_final_report.py --seeds 7 8 9 10 11 12 13 14 15 16 --overwrite
    python scripts/make_final_report.py --overwrite --reference "Always (k=1)"

Outputs (new files; refuses to overwrite unless --overwrite):
    results/processed/final_summary.csv
    results/processed/final_tradeoff.png
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "results" / "raw"
OUT_CSV = PROJECT_ROOT / "results" / "processed" / "final_summary.csv"
OUT_PNG = PROJECT_ROOT / "results" / "processed" / "final_tradeoff.png"

SCENARIOS = ("low", "medium", "high")
MEASUREMENT_START, MEASUREMENT_END = 60, 600
EXPECTED_WINDOW_ROWS = 5 * 540
REFERENCE = "Always (k=2)"

# label, strategy, belief-correction mode, budget, marker, colour
VARIANTS = [
    ("Always (k=1)",       "always",       "none",               1, "s", "#1f77b4"),
    ("Always (k=2)",       "always",       "none",               2, "s", "#08306b"),
    ("Regret (k=1)",       "regret",       "none",               1, "o", "#ff7f0e"),
    ("Regret (k=2)",       "regret",       "none",               2, "o", "#a63603"),
    ("Regret+ML corr (k=1)", "regret", "predictive_control",     1, "D", "#2ca02c"),
    ("CVO original (k=2)", "cvo",          "none",               2, "^", "#d62728"),
    ("Periodic (k=2)",     "periodic",     "none",               2, "v", "#7f7f7f"),
    ("State-change (k=2)", "state_change", "none",               2, "<", "#8c564b"),
    ("AoI (k=2)",          "aoi",          "none",               2, ">", "#9467bd"),
]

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


def ci_half(values):
    if len(values) < 2:
        return float("nan")
    return t_crit(len(values) - 1) * statistics.stdev(values) / len(values) ** 0.5


def paired_pct(vals, ref_vals):
    """Mean paired % difference vs reference and whether the 95% CI excludes 0."""
    diffs = [a - b for a, b in zip(vals, ref_vals)]
    if len(diffs) < 2:
        return float("nan"), False
    mean = statistics.mean(diffs)
    half = ci_half(diffs)
    pct = 100 * mean / statistics.mean(ref_vals)
    return pct, (mean - half > 0) or (mean + half < 0)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(7, 17)))
    parser.add_argument("--reference", default=REFERENCE,
                        choices=[v[0] for v in VARIANTS],
                        help="variant that the '% vs ref' columns compare "
                             "against (paired by seed)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    reference = args.reference

    for path in (OUT_CSV, OUT_PNG):
        if path.exists() and not args.overwrite:
            sys.exit(f"{path} exists; pass --overwrite to replace it.")

    # data[scenario][label] = {seed: metrics}
    data = {sc: {} for sc in SCENARIOS}
    for sc in SCENARIOS:
        for label, strategy, mode, budget, _, _ in VARIANTS:
            runs = {}
            for seed in args.seeds:
                m = metrics(sc, strategy, mode, seed, budget)
                if m is not None:
                    runs[seed] = m
            data[sc][label] = runs

    rows = []
    for sc in SCENARIOS:
        print("\n" + "=" * 100)
        print(f"SCENARIO: {sc}   (mean over seeds; ± = 95% CI half-width; "
              f"% vs '{reference}' is paired, * = CI excludes 0)")
        print("=" * 100)
        print(f"{'variant':<24}{'n':>3}{'acq %':>8}{'queue':>17}{'vs ref':>10}"
              f"{'wait':>17}{'vs ref':>10}")
        ref_runs = data[sc].get(reference, {})
        for label, *_ in VARIANTS:
            runs = data[sc][label]
            if not runs:
                print(f"{label:<24}{0:>3}   (no complete runs)")
                continue
            q = [r["queue"] for r in runs.values()]
            w = [r["wait"] for r in runs.values()]
            a = statistics.mean(r["acq"] for r in runs.values())
            common = sorted(set(runs) & set(ref_runs))
            if label == reference or len(common) < 2:
                qp = wp = "      -"
                q_pct = w_pct = float("nan")
                q_sig = w_sig = False
            else:
                q_pct, q_sig = paired_pct([runs[s]["queue"] for s in common],
                                          [ref_runs[s]["queue"] for s in common])
                w_pct, w_sig = paired_pct([runs[s]["wait"] for s in common],
                                          [ref_runs[s]["wait"] for s in common])
                qp = f"{q_pct:+6.1f}%{'*' if q_sig else ' '}"
                wp = f"{w_pct:+6.1f}%{'*' if w_sig else ' '}"
            print(f"{label:<24}{len(runs):>3}{a:>8.2f}"
                  f"{statistics.mean(q):>10.4f} ±{ci_half(q):.3f}{qp:>10}"
                  f"{statistics.mean(w):>10.3f} ±{ci_half(w):.2f}{wp:>10}")
            rows.append({
                "scenario": sc, "variant": label, "reference": reference,
                "n": len(runs),
                "acq_pct": a,
                "queue_mean": statistics.mean(q), "queue_ci95": ci_half(q),
                "queue_pct_vs_ref": q_pct, "queue_sig": q_sig,
                "wait_mean": statistics.mean(w), "wait_ci95": ci_half(w),
                "wait_pct_vs_ref": w_pct, "wait_sig": w_sig})

    if not rows:
        sys.exit("No complete runs found for the requested seeds.")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for col, sc in enumerate(SCENARIOS):
        for row, (key, title) in enumerate(
                (("queue", "Average queue (vehicles)"),
                 ("wait", "Average waiting time (s)"))):
            ax = axes[row][col]
            for label, _, _, _, marker, colour in VARIANTS:
                runs = data[sc][label]
                if not runs:
                    continue
                vals = [r[key] for r in runs.values()]
                ax.errorbar(
                    statistics.mean(r["acq"] for r in runs.values()),
                    statistics.mean(vals), yerr=ci_half(vals),
                    fmt=marker, color=colour, capsize=3, markersize=8,
                    label=label)
            ax.set_title(f"{sc} demand" if row == 0 else "")
            ax.set_ylabel(title if col == 0 else "")
            if row == 1:
                ax.set_xlabel("Observation rate (% of intersection-steps)")
            ax.grid(alpha=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(f"Observation rate vs traffic performance "
                 f"(seeds {min(args.seeds)}-{max(args.seeds)}, mean ± 95% CI; "
                 f"lower is better)")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(OUT_PNG, dpi=160)
    print(f"\nsaved {OUT_CSV}\nsaved {OUT_PNG}")


if __name__ == "__main__":
    main()