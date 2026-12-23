# Expected-Regret v2 and Fair Policy Evaluation

This branch contains an isolated implementation track for the BTP project.
The original CVO strategy and published result files remain unchanged.

## 1. Fair policy comparison

The CVO stale-belief threshold remains controlled by
network.max_belief_age. Baseline freshness is independently controlled by
network.baseline_max_belief_age:

- 10: preserve a common 10-second baseline safety refresh.
- 30: use a weaker 30-second safety refresh.
- null: disable the shared baseline refresh so policy-specific rules are
  evaluated without a common stale-refresh override.

The branch configuration defaults the baseline-only value to null.
Historical result folders are not rewritten. New experiments use new result
folders where a non-default budget is requested.

For a same-budget comparison, four top-k strategies are available:

- always: round-robin selection, fills the configured budget.
- age_only: ranks by belief age and fills the configured budget.
- regret: ranks using the existing live learned-regret scorer.
- expected_regret: ranks using scenario-based expected-regret scores.

The original Periodic, AoI, and State-Change policies remain available as
separate request-driven baselines. They are useful policy comparisons, but
their natural request frequencies do not necessarily fill the full budget.
Do not label them equal-acquisition-rate comparisons unless their measured
acquisition rates actually match.

## 2. State-Change sensing correction

The old network runner obtained a complete TrafficState for every
intersection before deciding whether to acquire an observation. That included
vehicle-ID enumeration, per-vehicle speed reads, and waiting-time reads.

The revised State-Change baseline uses four
getLastStepVehicleNumber calls per intersection to obtain directional
edge-occupancy counts. It compares those counts with the counts recorded at
the last successful full observation. A successful acquisition advances the
reference; a trigger request alone does not.

These probe operations are not free. acquisition.csv records
trigger_probe_calls and trigger_probe_ms separately. Report this monitoring
overhead alongside full-observation acquisition when describing resource
savings.

This is an edge-occupancy-change proxy, not an exact stopped-vehicle queue
change detector.

## 3. Expected-Regret definition

src/cvo/expected_regret.py evaluates a collection of plausible future
directional queue vectors. It compares the controller action from the
currently available belief with the action selected for each sampled future.

For scenario s, the current prototype uses:

    loss(s) = abs(NS_pressure(s) - EW_pressure(s)) if action flips else 0

The score is:

    expected_regret = mean(loss(s))

Equivalently:

    P(action flip) * mean(loss | action flip)

This first loss is a queue-pressure-gap proxy measured in vehicle-count
units. It is not a measured waiting-time, travel-time, throughput, or
counterfactual signal-service loss. A stronger research version should
replace the proxy with a counterfactual SUMO rollout or a calibrated
signal-service loss function.

## 4. Future queue scenario generation

src/cvo/traffic_scenario_sampler.py uses empirical residual bootstrap.
It adds one sampled four-direction residual vector to a 10-second point
forecast. Whole residual vectors are sampled together so the observed
cross-direction error pattern is retained.

Build residuals using the existing temporal model:

    python scripts/build_traffic_prediction_residuals.py

The current temporal model was trained on seeds 1 and 2. Seed 3 is kept
separate as a residual-calibration seed. The builder writes:

    results/processed/ml/traffic_prediction_residuals_seed3.csv

It refuses to overwrite an existing file. Final evaluation seeds should not
overlap either training or residual-calibration seeds.

The live network runner now supports strategy=expected_regret. For each
intersection it:
1. Builds the saved temporal model's feature row from the last two acquired
   observations and current belief age.
2. Predicts the four directional queues ten seconds ahead.
3. Samples configured future queue scenarios using the empirical residuals.
4. Computes action-flip probability and expected queue-pressure regret.
5. Normalizes scores within the current five-intersection decision set.
6. Sends the scores to the network planner, which selects the configured
   top-k budget.

The temporal model was trained with the original strategy categories.
For the new strategy, the feature builder uses strategy=cvo as the closest
existing adaptive-observation category. This is an explicit modeling
assumption and should be validated with additional training data.

## 5. Equal-budget held-out comparison

After building residuals, run a preflight first:

    python scripts/run_regret_experiment.py --strategies always age_only regret expected_regret --scenarios low medium high --seeds 7 8 9 10 11 12 13 14 15 16

Then, only after reviewing the plan, run:

    python scripts/run_regret_experiment.py --run --strategies always age_only regret expected_regret --scenarios low medium high --seeds 7 8 9 10 11 12 13 14 15 16 --budget 2

The top-k strategies are designed to use the same maximum budget (2 of 5)
at each timestep. Validate the resulting acquisition logs before reporting
equal acquisition rates. The script skips complete run folders and refuses
to overwrite incomplete ones. The original result folders are not modified.

For a tighter sensing constraint, a separate run can use --budget 1. Because
the non-default budget receives a __k1 result suffix, it is kept separate
from the original k=2 results.

## 6. Current limitations and verification status

- The expected-regret scorer is wired into the live runner but has not yet
  been executed in SUMO on this branch.
- The pressure-gap proxy is an initial regret definition, not a validated
  traffic-delay loss.
- Residuals are calibrated on seed 3, and final evaluation must use new seeds.
- The temporal feature context uses the existing cvo category as a proxy for
  expected_regret; this should be tested for covariate shift.
- The sampler uses empirical residual vectors and does not yet model
  temporal dependence between sampled future scenarios.
- Sensor noise, observation delivery delay, uneven demand, bursty arrivals,
  and incident scenarios are planned follow-up experiments, not yet added.
- State-Change now uses an occupancy probe, whose overhead is measured
  separately; this trigger is not equivalent to observing stopped queues.
- No SUMO simulation or full integration test has been run as part of these
  branch edits. Run the new unit-test workflow and then execute the staged
  simulation plan before making performance claims.

## 7. Unit tests

The branch GitHub Actions workflow compiles Python modules and runs:

    python -m unittest tests.test_expected_regret tests.test_temporal_feature_history tests.test_network_state_change_policy tests.test_network_planner_topk -v

The checks are limited to the scenario sampler, regret calculation,
feature-history construction, State-Change trigger, and top-k selection.
They do not replace full SUMO integration tests.
