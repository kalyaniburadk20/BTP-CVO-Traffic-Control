# Expected-Regret v2 and Fair Policy Evaluation

This branch introduces the first implementation pieces for a more realistic
observation-value scheduler. It preserves the original fixed east-queue
perturbation and previously published results on the main branch.

## 1. Baseline freshness is independent

The CVO planner continues to use network.max_belief_age. Baseline policies now
use the separate network.baseline_max_belief_age setting:

- 10: preserve the previous shared 10-second stale-refresh behavior.
- 30: use a weaker 30-second safety refresh.
- null: disable the shared stale-refresh override so Periodic, AoI, and
  State-Change can be compared using their own acquisition rules.

The new configuration defaults this baseline-only override to null.
Existing result folders are not changed; run new experiments into fresh
result IDs before comparing them with historical results.

## 2. State-Change uses a lightweight trigger probe

The old network runner obtained a complete TrafficState for every
intersection before deciding whether to acquire an observation. That included
vehicle-ID enumeration, per-vehicle speed reads, and waiting-time reads.

The revised network baseline uses four getLastStepVehicleNumber calls per
intersection to obtain directional edge-occupancy counts. It compares those
counts with the counts recorded at the last successful full observation.
A successful acquisition advances the reference; a trigger request alone
does not.

These probe operations are not free. acquisition.csv records
trigger_probe_calls and trigger_probe_ms separately. Do not report only the
full-observation acquisition percentage as total sensing cost for
State-Change; include trigger-probe overhead in resource analysis.

This is an edge-occupancy-change proxy, not an exact stopped-vehicle queue
change detector.

## 3. Expected-Regret calculation

src/cvo/expected_regret.py evaluates a set of plausible future directional
queue vectors. It compares the controller action from the current belief with
the action from each future queue scenario.

For scenario s, the initial loss proxy is the absolute difference between
north-south and east-west queue pressure when the preferred action changes,
and zero otherwise.

Expected regret is the mean loss over all sampled scenarios:

    expected_regret = mean(loss(s))

Equivalently:

    P(action flip) * mean(loss | action flip)

The result is in queue-pressure-gap units (vehicle-count units). It is not
yet a direct estimate of waiting-time, travel-time, or throughput loss. A
future extension should replace this proxy with a counterfactual SUMO rollout
or a calibrated signal-service loss function.

## 4. Stochastic queue scenarios

src/cvo/traffic_scenario_sampler.py adds empirical residual bootstrap. Given
a 10-second point forecast, it adds a sampled four-direction residual vector.
Whole vectors are sampled together to preserve cross-direction error
correlations.

Build residuals using the existing temporal model:

    python scripts/build_traffic_prediction_residuals.py

The temporal model was trained on seeds 1 and 2; the script uses seed 3 as a
held-out calibration seed and writes
results/processed/ml/traffic_prediction_residuals_seed3.csv. It refuses to
overwrite an existing file. Seeds used for residual calibration must not
also be presented as final held-out evaluation seeds.

The sampler and expected-regret calculator are reusable components. They are
not yet wired into the live SUMO runner in this phase. This separation allows
scenario generation and regret semantics to be tested before the live
experiment loop changes.

## 5. Verification commands

Run from the repository root:

    python -m unittest tests.test_expected_regret
    python scripts/build_traffic_prediction_residuals.py

Inspect residual counts by scenario and intersection before connecting the
sampler to the live scheduler. Do not overwrite original run folders or the
original temporal model artifact.
