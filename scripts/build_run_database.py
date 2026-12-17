"""
Build a SQLite database with ONE ROW PER SIMULATION RUN, then run six analysis
queries on it. Good portfolio material for data-analyst and ML roles.

Table: runs(run_id, scenario, strategy, belief_mode, budget, seed,
            acq_pct, avg_queue, avg_wait, throughput)

Metric definitions match src/experiments/network_result_statistics.py
(measurement window 60 <= t < 600). Incomplete run folders are skipped.

Run from the repository root:
    python scripts/build_run_database.py
    python scripts/build_run_database.py --overwrite          # rebuild

Outputs (new files; refuses to overwrite without --overwrite):
    results/processed/btp_runs.sqlite
    sql/analysis_queries.sql
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "results" / "raw"
DB_PATH = PROJECT_ROOT / "results" / "processed" / "btp_runs.sqlite"
SQL_PATH = PROJECT_ROOT / "sql" / "analysis_queries.sql"

RUN_RE = re.compile(
    r"^network__(low|medium|high)__([a-z_]+?)"
    r"(?:__(predictive_control(?:_rounded)?))?__seed(\d+)(?:__k(\d+))?$"
)
MEASURE_START, MEASURE_END = 60, 600
EXPECTED_ROWS = 5 * 599
EXPECTED_WINDOW_ROWS = 5 * 540
DIRS = ("north", "south", "east", "west")

SCHEMA = """
CREATE TABLE runs (
    run_id       TEXT PRIMARY KEY,
    scenario     TEXT NOT NULL,     -- low / medium / high demand
    strategy     TEXT NOT NULL,     -- always, periodic, state_change, aoi, cvo, regret
    belief_mode  TEXT NOT NULL,     -- none / predictive_control / ...
    budget       INTEGER NOT NULL,  -- observations allowed per step (of 5)
    seed         INTEGER NOT NULL,
    acq_pct      REAL NOT NULL,     -- % of intersection-steps observed
    avg_queue    REAL NOT NULL,     -- mean total queue (vehicles)
    avg_wait     REAL NOT NULL,     -- mean total waiting time (s)
    throughput   REAL NOT NULL      -- vehicles arrived in the window
);
"""

QUERIES = [
    ("1_summary_by_strategy",
     "Average performance per scenario, strategy and budget (final seeds).",
     """
SELECT scenario, strategy, belief_mode, budget, COUNT(*) AS n,
       ROUND(AVG(acq_pct), 2)   AS acq_pct,
       ROUND(AVG(avg_queue), 4) AS avg_queue,
       ROUND(AVG(avg_wait), 3)  AS avg_wait
FROM runs
WHERE seed BETWEEN {SMIN} AND {SMAX}
GROUP BY scenario, strategy, belief_mode, budget
ORDER BY scenario, budget, strategy, belief_mode;
"""),
    ("2_paired_vs_always",
     "Paired comparison vs round-robin 'always' on the same scenario, seed and budget.",
     """
SELECT r.scenario, r.strategy, r.belief_mode, r.budget,
       COUNT(*) AS n_pairs,
       ROUND(100.0 * AVG(r.avg_queue - a.avg_queue) / AVG(a.avg_queue), 1) AS queue_pct_vs_always,
       ROUND(100.0 * AVG(r.avg_wait  - a.avg_wait)  / AVG(a.avg_wait), 1)  AS wait_pct_vs_always,
       SUM(r.avg_queue < a.avg_queue) AS seeds_with_lower_queue
FROM runs r
JOIN runs a
  ON a.scenario = r.scenario AND a.seed = r.seed AND a.budget = r.budget
 AND a.strategy = 'always' AND a.belief_mode = 'none'
WHERE r.strategy <> 'always' AND r.seed BETWEEN {SMIN} AND {SMAX}
GROUP BY r.scenario, r.strategy, r.belief_mode, r.budget
ORDER BY r.scenario, r.budget, r.strategy, r.belief_mode;
"""),
    ("3_cost_of_halving_observations",
     "How much worse is round-robin when the observation budget is halved (40% -> 20%)?",
     """
SELECT k1.scenario, COUNT(*) AS n_pairs,
       ROUND(100.0 * AVG(k1.avg_queue - k2.avg_queue) / AVG(k2.avg_queue), 1) AS queue_increase_pct,
       ROUND(100.0 * AVG(k1.avg_wait  - k2.avg_wait)  / AVG(k2.avg_wait), 1)  AS wait_increase_pct
FROM runs k1
JOIN runs k2
  ON k1.scenario = k2.scenario AND k1.seed = k2.seed
 AND k1.strategy = 'always' AND k2.strategy = 'always'
 AND k1.belief_mode = 'none' AND k2.belief_mode = 'none'
 AND k1.budget = 1 AND k2.budget = 2
WHERE k1.seed BETWEEN {SMIN} AND {SMAX}
GROUP BY k1.scenario
ORDER BY k1.scenario;
"""),
    ("4_cvo_savings_vs_cost",
     "Original CVO: observations saved vs queue cost, relative to round-robin at 40%.",
     """
SELECT c.scenario, COUNT(*) AS n_pairs,
       ROUND(100.0 * AVG(a.acq_pct - c.acq_pct) / AVG(a.acq_pct), 1)       AS observations_saved_pct,
       ROUND(100.0 * AVG(c.avg_queue - a.avg_queue) / AVG(a.avg_queue), 1) AS queue_cost_pct
FROM runs c
JOIN runs a
  ON a.scenario = c.scenario AND a.seed = c.seed
 AND a.strategy = 'always' AND a.belief_mode = 'none'
 AND a.budget = 2 AND c.budget = 2
WHERE c.strategy = 'cvo' AND c.belief_mode = 'none'
  AND c.seed BETWEEN {SMIN} AND {SMAX}
GROUP BY c.scenario
ORDER BY c.scenario;
"""),
    ("5_worst_seeds_for_cvo",
     "Three highest-queue seeds per scenario for the original CVO (window function).",
     """
SELECT scenario, seed, ROUND(avg_queue, 4) AS avg_queue, rnk
FROM (
    SELECT scenario, seed, avg_queue,
           RANK() OVER (PARTITION BY scenario ORDER BY avg_queue DESC) AS rnk
    FROM runs
    WHERE strategy = 'cvo' AND belief_mode = 'none' AND budget = 2
      AND seed BETWEEN {SMIN} AND {SMAX}
)
WHERE rnk <= 3
ORDER BY scenario, rnk;
"""),
    ("6_variability_across_seeds",
     "Seed-to-seed spread of queue per strategy (population std via variance formula).",
     """
SELECT scenario, strategy, belief_mode, budget, COUNT(*) AS n,
       ROUND(AVG(avg_queue), 4) AS mean_queue,
       ROUND(SQRT(AVG(avg_queue * avg_queue) - AVG(avg_queue) * AVG(avg_queue)), 4) AS sd_queue,
       ROUND(MIN(avg_queue), 4) AS min_queue,
       ROUND(MAX(avg_queue), 4) AS max_queue
FROM runs
WHERE seed BETWEEN {SMIN} AND {SMAX}
GROUP BY scenario, strategy, belief_mode, budget
ORDER BY scenario, budget, strategy, belief_mode;
"""),
]


def run_metrics(directory: Path):
    traffic = pd.read_csv(directory / "traffic.csv", encoding="utf-8-sig")
    acq = pd.read_csv(directory / "acquisition.csv", encoding="utf-8-sig")
    if len(traffic) != EXPECTED_ROWS or len(acq) != EXPECTED_ROWS:
        return None
    t = traffic[(traffic.time >= MEASURE_START) & (traffic.time < MEASURE_END)]
    a = acq[(acq.time >= MEASURE_START) & (acq.time < MEASURE_END)]
    if len(t) != EXPECTED_WINDOW_ROWS or len(a) != EXPECTED_WINDOW_ROWS:
        return None
    return {
        "acq_pct": 100.0 * (a.decision == "ACQUIRE").mean(),
        "avg_queue": float(sum(t[f"{d}_queue"] for d in DIRS).mean()),
        "avg_wait": float(sum(t[f"{d}_waiting"] for d in DIRS).mean()),
        "throughput": float(t.groupby("time").arrived_this_step.first().sum()),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed-min", type=int, default=7)
    parser.add_argument("--seed-max", type=int, default=16)
    parser.add_argument("--db", default=str(DB_PATH))
    parser.add_argument("--sql-out", default=str(SQL_PATH))
    args = parser.parse_args()
    db_path, sql_path = Path(args.db), Path(args.sql_out)

    for path in (db_path, sql_path):
        if path.exists() and not args.overwrite:
            sys.exit(f"{path} exists; pass --overwrite to rebuild.")
    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    sql_path.parent.mkdir(parents=True, exist_ok=True)

    rows, skipped_name, skipped_incomplete = [], 0, 0
    folders = sorted(d for d in RAW_DIR.iterdir() if d.is_dir())
    for directory in folders:
        match = RUN_RE.match(directory.name)
        if not match:
            skipped_name += 1
            continue
        scenario, strategy, mode, seed, budget = match.groups()
        if not (directory / "traffic.csv").is_file() or \
                not (directory / "acquisition.csv").is_file():
            skipped_incomplete += 1
            continue
        m = run_metrics(directory)
        if m is None:
            skipped_incomplete += 1
            continue
        rows.append((directory.name, scenario, strategy, mode or "none",
                     int(budget) if budget else 2, int(seed),
                     m["acq_pct"], m["avg_queue"], m["avg_wait"],
                     m["throughput"]))

    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    print(f"folders scanned: {len(folders)} | loaded runs: {len(rows)} | "
          f"not a network run: {skipped_name} | incomplete: {skipped_incomplete}")
    print(f"database: {db_path}\n")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    sql_lines = [f"-- BTP analysis queries (seeds {args.seed_min} to "
                 f"{args.seed_max}). Run against results/processed/btp_runs.sqlite\n"]
    for name, description, sql in QUERIES:
        sql = sql.strip().format(SMIN=args.seed_min, SMAX=args.seed_max)
        sql_lines.append(f"-- {name}: {description}\n{sql}\n")
        print("=" * 100)
        print(f"{name}: {description}")
        print("=" * 100)
        print(pd.read_sql_query(sql, con).to_string(index=False))
        print()
    sql_path.write_text("\n".join(sql_lines), encoding="utf-8")
    print(f"saved {sql_path}")
    con.close()


if __name__ == "__main__":
    main()
