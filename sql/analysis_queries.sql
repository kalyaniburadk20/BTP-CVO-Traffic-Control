-- BTP analysis queries (seeds 7 to 16). Run against results/processed/btp_runs.sqlite

-- 1_summary_by_strategy: Average performance per scenario, strategy and budget (final seeds).
SELECT scenario, strategy, belief_mode, budget, COUNT(*) AS n,
       ROUND(AVG(acq_pct), 2)   AS acq_pct,
       ROUND(AVG(avg_queue), 4) AS avg_queue,
       ROUND(AVG(avg_wait), 3)  AS avg_wait
FROM runs
WHERE seed BETWEEN 7 AND 16
GROUP BY scenario, strategy, belief_mode, budget
ORDER BY scenario, budget, strategy, belief_mode;

-- 2_paired_vs_always: Paired comparison vs round-robin 'always' on the same scenario, seed and budget.
SELECT r.scenario, r.strategy, r.belief_mode, r.budget,
       COUNT(*) AS n_pairs,
       ROUND(100.0 * AVG(r.avg_queue - a.avg_queue) / AVG(a.avg_queue), 1) AS queue_pct_vs_always,
       ROUND(100.0 * AVG(r.avg_wait  - a.avg_wait)  / AVG(a.avg_wait), 1)  AS wait_pct_vs_always,
       SUM(r.avg_queue < a.avg_queue) AS seeds_with_lower_queue
FROM runs r
JOIN runs a
  ON a.scenario = r.scenario AND a.seed = r.seed AND a.budget = r.budget
 AND a.strategy = 'always' AND a.belief_mode = 'none'
WHERE r.strategy <> 'always' AND r.seed BETWEEN 7 AND 16
GROUP BY r.scenario, r.strategy, r.belief_mode, r.budget
ORDER BY r.scenario, r.budget, r.strategy, r.belief_mode;

-- 3_cost_of_halving_observations: How much worse is round-robin when the observation budget is halved (40% -> 20%)?
SELECT k1.scenario, COUNT(*) AS n_pairs,
       ROUND(100.0 * AVG(k1.avg_queue - k2.avg_queue) / AVG(k2.avg_queue), 1) AS queue_increase_pct,
       ROUND(100.0 * AVG(k1.avg_wait  - k2.avg_wait)  / AVG(k2.avg_wait), 1)  AS wait_increase_pct
FROM runs k1
JOIN runs k2
  ON k1.scenario = k2.scenario AND k1.seed = k2.seed
 AND k1.strategy = 'always' AND k2.strategy = 'always'
 AND k1.belief_mode = 'none' AND k2.belief_mode = 'none'
 AND k1.budget = 1 AND k2.budget = 2
WHERE k1.seed BETWEEN 7 AND 16
GROUP BY k1.scenario
ORDER BY k1.scenario;

-- 4_cvo_savings_vs_cost: Original CVO: observations saved vs queue cost, relative to round-robin at 40%.
SELECT c.scenario, COUNT(*) AS n_pairs,
       ROUND(100.0 * AVG(a.acq_pct - c.acq_pct) / AVG(a.acq_pct), 1)       AS observations_saved_pct,
       ROUND(100.0 * AVG(c.avg_queue - a.avg_queue) / AVG(a.avg_queue), 1) AS queue_cost_pct
FROM runs c
JOIN runs a
  ON a.scenario = c.scenario AND a.seed = c.seed
 AND a.strategy = 'always' AND a.belief_mode = 'none'
 AND a.budget = 2 AND c.budget = 2
WHERE c.strategy = 'cvo' AND c.belief_mode = 'none'
  AND c.seed BETWEEN 7 AND 16
GROUP BY c.scenario
ORDER BY c.scenario;

-- 5_worst_seeds_for_cvo: Three highest-queue seeds per scenario for the original CVO (window function).
SELECT scenario, seed, ROUND(avg_queue, 4) AS avg_queue, rnk
FROM (
    SELECT scenario, seed, avg_queue,
           RANK() OVER (PARTITION BY scenario ORDER BY avg_queue DESC) AS rnk
    FROM runs
    WHERE strategy = 'cvo' AND belief_mode = 'none' AND budget = 2
      AND seed BETWEEN 7 AND 16
)
WHERE rnk <= 3
ORDER BY scenario, rnk;

-- 6_variability_across_seeds: Seed-to-seed spread of queue per strategy (population std via variance formula).
SELECT scenario, strategy, belief_mode, budget, COUNT(*) AS n,
       ROUND(AVG(avg_queue), 4) AS mean_queue,
       ROUND(SQRT(AVG(avg_queue * avg_queue) - AVG(avg_queue) * AVG(avg_queue)), 4) AS sd_queue,
       ROUND(MIN(avg_queue), 4) AS min_queue,
       ROUND(MAX(avg_queue), 4) AS max_queue
FROM runs
WHERE seed BETWEEN 7 AND 16
GROUP BY scenario, strategy, belief_mode, budget
ORDER BY scenario, budget, strategy, belief_mode;
