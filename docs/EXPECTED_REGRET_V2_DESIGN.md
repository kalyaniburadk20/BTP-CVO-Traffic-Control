# Expected-Regret v2 and Fair Policy Evaluation

This branch is an isolated improvement track. The original CVO strategy,
published results, and existing models on main remain unchanged.

## 1. Fair policy comparison

The original CVO stale-belief threshold remains controlled by
network.max_belief_age. Baseline freshness is independently controlled by
network.baseline_max_belief_age.

Ranking-only top-k strategies (always, age_only, regret, expected_regret) use
network.topk_max_belief_age. Its default is null, which disables forced
stale-refresh so the top-k policy's own score determines its ranking. Set it
to 10 or 30 to run a separate shared-safety-refresh ablation. The original
CVO strategy retains its 10-second forced-refresh rule.

- 10: preserve a shared 10-second baseline safety refresh.
- 30: use a weaker 30-second safety refresh.
- null: disable the shared baseline refresh so Periodic, AoI, and
  State-Change are evaluated using their own acquisition rules.

The branch defaults this baseline-only override to null. Historical result
folders are not rewritten.

Four top-k strategies support a same-budget comparison with the
shared forced stale-refresh override disabled by default:

- always: round-robin selection; fills the configured budget.
- age_only: ranks by normalized belief age; fills the configured budget.
- regret: ranks using the existing live learned-regret scorer.
- expected_regret: ranks using scenario-based expected-regret scores.

The top-k planner uses belief age only as a secondary tie-break for regret
scores. It does not force old beliefs ahead of a higher-scoring younger
intersection when topk_max_belief_age is null.

The original Periodic, AoI, and State-Change policies remain available as
request-driven baselines. Their natural request frequencies do not necessarily
fill the full budget, so do not call their realized acquisition rates equal
to round-robin unless the acquisition logs confirm that.

The network planner excludes intersections with an observation already in
flight. This prevents a delayed or stale reading from causing repeated
duplicate requests for the same intersection.

## 2. State-Change sensing correction

The old network runner obtained a complete TrafficState for every
intersection before deciding whether to acquire an observation. That included
vehicle-ID enumeration, per-vehicle speed reads, and waiting-time reads.

The revised State-Change baseline uses four
getLastStepVehicleNumber calls per intersection to obtain directional
edge-occupancy counts. It compares those counts with the counts recorded at
the last successful full observation. A successful acquisition advances the
reference; a trigger request alone does not.

These probes are not free. acquisition.csv records trigger_probe_calls and
trigger_probe_ms separately. Include this monitoring overhead in any resource
comparison. This is an edge-occupancy-change proxy, not an exact stopped-queue
change detector. The current lightweight probe is not yet subject to the
queue/waiting-time noise model described below.

## 3. Expected-Regret definition

src/cvo/expected_regret.py evaluates a collection of plausible future
directional queue vectors. It compares the controller action from the
currently available belief with the action selected for each sampled future.

For scenario s, the first prototype uses:

    loss(s) = abs(NS_pressure(s) - EW_pressure(s)) if action flips else 0

The score is:

    expected_regret = mean(loss(s))

Equivalently:

    P(action flip) * mean(loss | action flip)

This loss is a queue-pressure-gap proxy measured in vehicle-count units. It
is not a measured waiting-time, travel-time, throughput, or counterfactual
signal-service loss. A stronger research version should replace the proxy
with a counterfactual SUMO rollout or a calibrated signal-service loss.

## 4. Future queue scenario generation

src/cvo/traffic_scenario_sampler.py uses empirical residual bootstrap. It
adds a sampled four-direction residual vector to a 10-second point forecast.
Whole vectors are sampled together to preserve observed cross-direction error
patterns.

Build residuals using the existing temporal model:

    python scripts/build_traffic_prediction_residuals.py

The temporal model was trained on seeds 1 and 2. Seed 3 is held out for
residual calibration. The builder writes:

    results/processed/ml/traffic_prediction_residuals_seed3_by_strategy.csv

The residual file retains the source observation strategy. At runtime,
Expected-Regret filters calibration vectors to the configured
`reference_strategy` (default `cvo`) instead of mixing residuals from
always, periodic, state-change, AoI, and CVO observation schedules. This
aligns the residual distribution with the strategy category used to build
the temporal model's live feature row. Existing unfiltered residual files
are preserved; the builder writes a separate strategy-aware file. Final
evaluation seeds must not overlap model-training or residual-calibration
seeds.

The live network runner supports strategy=expected_regret. For each
intersection it:
1. Builds the temporal model feature row from the last two delivered
   observations and current belief age.
2. Predicts the four directional queues ten seconds ahead.
3. Samples future queue scenarios using empirical residual vectors.
4. Computes action-flip probability and expected queue-pressure regret.
5. Normalizes scores relative to the maximum score among the five
   intersections.
6. Sends the scores to the network planner, which selects the configured
   top-k budget.

The temporal model was trained with the original strategy categories.
For expected_regret, the feature builder uses strategy=cvo as the closest
existing adaptive-observation category. This is an explicit modelling
assumption and should be validated against future data collected under the
new policy.

For the new stress scenarios, the sampler currently uses the high-demand
seed-3 residual distribution as a proxy. Collecting calibration data under
the new stress patterns is a follow-up improvement.

## 5. Stress traffic scenarios

Three separate SUMO scenarios have been added without replacing the original
low, medium, and high demand route files:

- uneven: 416 vehicles. Routes entering through N1_to_J1, N2_to_J2, and
  N3_to_J3 are replicated so approximately 63.5% of vehicles use those
  north-side approaches.
- bursty: 240 vehicles delivered in four arrival waves of 60 vehicles each,
  in 15-second windows beginning at simulation times 60, 210, 360, and 510.
- incident: high-demand route set with a temporary severe speed restriction
  on J1_to_J2. The edge speed is reduced from 13.89 m/s to 0.5 m/s between
  simulation seconds 180 and 300, then restored.

The incident case is a temporary bottleneck, not a full road closure or
rerouting model. All three stress scenarios use the same five-intersection
network topology.

## 6. Sensor noise and observation delay

src/perception/observation_model.py applies deterministic, repeatable Gaussian
measurement noise to the four directional queue counts and waiting-time
measurements. Noise is keyed by run seed, intersection, measurement time,
and field; therefore the same simulated measurement coordinate receives the
same perturbation across paired policy runs. Ground-truth SUMO states used
for evaluation logging are not modified.

Observation delay is implemented by scheduling the captured noisy reading
for delivery at measurement_time + delay_seconds. The controller continues
using its previous belief until delivery. Pending readings are not requested
again for that intersection. The timestamp stored in the belief remains the
measurement time, so belief age includes the delivery delay.

The startup bootstrap observation is delivered immediately so every
intersection has an initial belief. Configured delay applies to later
observations. The default settings are zero noise and zero delay, preserving
the original perfect/immediate observation behaviour.

Use the experiment launcher flags to create distinct runs:

    --queue-noise-std 0.5
    --waiting-noise-std 1.0
    --observation-delay-seconds 1.5

The launcher adds noise/delay values to result-directory suffixes, preventing
those runs from overwriting existing baseline results.

## 7. Equal-budget held-out comparison

Build residuals and run a preflight:

    python scripts/build_traffic_prediction_residuals.py

    python scripts/run_regret_experiment.py --strategies always age_only regret expected_regret --scenarios low medium high uneven bursty incident --seeds 7 8 9 10 11 12 13 14 15 16 --budget 2

Then execute only after reviewing the preflight output:

    python scripts/run_regret_experiment.py --run --strategies always age_only regret expected_regret --scenarios low medium high uneven bursty incident --seeds 7 8 9 10 11 12 13 14 15 16 --budget 2

The top-k policies are designed to use the same maximum budget (2 of 5)
at each timestep. Confirm realized acquisition percentages in the output logs
before reporting equal acquisition rates. The launcher appends __v2 by
default (configurable through --run-tag) and additional budget/noise/delay
suffixes, so it does not reuse historical raw run folders. The script skips
complete folders with the same experiment tag and refuses to overwrite
incomplete runs. Original result folders remain untouched.

For the tighter budget:

    python scripts/run_regret_experiment.py --run --strategies always age_only regret expected_regret --scenarios high uneven bursty incident --seeds 7 8 9 10 11 12 13 14 15 16 --budget 1

For noisy, delayed observations, use a separate run:

    python scripts/run_regret_experiment.py --run --strategies always age_only regret expected_regret --scenarios high uneven bursty incident --seeds 7 8 9 10 11 12 13 14 15 16 --budget 2 --queue-noise-std 0.5 --waiting-noise-std 1.0 --observation-delay-seconds 1.5

These are planned experiment commands, not reported results.

## 8. Current limitations and verification status

- Expected-Regret v2 is wired into the live runner but has not yet been run in
  SUMO on this branch.
- The pressure-gap regret is an initial proxy, not validated traffic-delay
  loss.
- Stress scenarios are synthetic SUMO demand patterns; they are not calibrated
  against city traffic data.
- Stress-scene regret sampling currently reuses high-demand residuals.
- The temporal feature context uses strategy=cvo as a proxy for the new policy.
- The sampler does not yet model temporal dependence between consecutive
  future scenarios.
- Sensor noise applies to queue and waiting-time readings; the current
  State-Change edge-occupancy probe is separately measured and is not noisy.
- Incident simulation restricts one edge's speed; it does not simulate a
  vehicle crash, emergency response, lane closure, or dynamic rerouting.
- Startup bootstrap observation is immediate even when subsequent readings
  have nonzero delay.
- No full SUMO evaluation has been run as part of these branch edits. Do not
  make performance claims until the held-out simulations and paired analyses
  complete.

## 9. Unit tests

The branch GitHub Actions workflow compiles Python modules and runs:

    python -m unittest tests.test_expected_regret tests.test_temporal_feature_history tests.test_network_state_change_policy tests.test_network_planner_topk tests.test_observation_model tests.test_stress_scenario_files -v

The tests validate the regret calculation, residual sampler, feature history,
State-Change trigger, top-k selection, sensor noise, and stress scenario XML.
They do not replace full SUMO integration tests.

## 10. Stale-belief refresh ablation for ranking policies

The ranking-only strategies (age_only, regret, expected_regret) disable forced
stale refresh by default so that their ranking behavior can be measured in
isolation. The planner already supports forced refresh through
`network.topk_max_belief_age`; the experiment launcher exposes this as
`--topk-max-belief-age`.

Example comparison using the same held-out seeds, scenario, and acquisition
budget:

    python scripts/run_regret_experiment.py --run \
        --strategies always age_only regret expected_regret \
        --scenarios high --seeds 7 8 --budget 2 \
        --topk-max-belief-age 10

The threshold applies equally to age_only, regret, and expected_regret.
Original CVO continues using its separate `network.max_belief_age` setting.
A distinct `__agecap10` suffix is added to result folders so that this
ablation cannot overwrite the earlier no-cap runs.

The threshold is a forced-refresh trigger, not a mathematical guarantee that
every belief age stays below 10 seconds: when multiple intersections are
stale or observations are pending, the fixed network budget can make that
impossible. The planner serves the oldest available stale beliefs first and
uses remaining budget slots for the policy's normal ranking. Pending
observations are excluded to prevent duplicate requests.
