# Predictive-Belief Control Ablation

## 1. Purpose and experimental isolation

This ablation evaluates whether a frozen Random Forest stale-belief corrector improves the queue estimates supplied to the traffic signal controller.

The design isolates **predictive signal control** from **CVO observation acquisition**:

- The original CVO acquisition planner continues to use the original belief and its existing cost/budget logic.
- The corrected belief is supplied only to the signal controller.
- The original baseline CVO runs are retained unchanged.
- Raw and rounded predictive-control runs use separate run IDs and output folders.

The two predictive modes use the same frozen model:

| Mode | Controller input |
|---|---|
| `predictive_control` | Fractional queue estimates directly from the Random Forest |
| `predictive_control_rounded` | Each predicted directional queue is rounded to the nearest nonnegative integer |

Rounded mode is an output-quantization ablation, not a separately trained model.

## 2. Experimental design

| Parameter | Value |
|---|---|
| Network | 5 intersections (J1–J5) |
| Scenarios | Low, medium, high |
| Seeds | 4, 5, 6 |
| Simulation duration | 600 seconds |
| Warm-up | 60 seconds |
| Measurement window | `60 <= time < 600` |
| Measurement timesteps | 540 per run |
| Intersection-time records | 2,700 per run |
| Acquisition strategy | Original CVO |
| Model | Frozen `belief_correction_random_forest_v2.joblib` |
| Modes | Baseline CVO, raw predictive control, rounded predictive control |
| Total SUMO runs | 27 (9 per mode) |

The 27 runs consist of nine original CVO baselines and 18 additional predictive-control runs. The paired comparisons match scenario and random seed. Because controller actions differ, closed-loop traffic trajectories can diverge, including during the warm-up period; the runs should not be interpreted as identical state trajectories.

The original `network_master.yaml` was not modified for validation seeds. Seeds 4–6 were enabled in memory by the run script. The original baseline output folders were not overwritten.

## 3. Metric definitions

All traffic metrics use the measurement window only.

- **Acquisition percentage:** ACQUIRE decisions divided by all 2,700 intersection-time acquisition decisions in a run.
- **Average queue:** mean of the sum of the four directional queue counts per intersection-time record.
- **Average waiting:** mean of the sum of the four directional waiting-time values per intersection-time record.
- **Throughput:** network-wide arrivals summed once per simulation timestep. SUMO's `arrived_this_step` is repeated in each intersection record, so the analysis validates the repeated values and counts one copy per timestep.
- **Prediction usage:** percentage of diagnostic rows where `prediction_used=1`.
- **Action-change rate:** percentage of prediction-used diagnostic rows where the predictive controller selected a different action from the original-belief controller.
- **Queue MAE/RMSE:** comparison of original-belief and corrected-belief directional queue estimates against the SUMO queue values at the matching time and intersection. Only rows with `prediction_used=1` are included; four directional queue targets are evaluated per included row.

Average queue/waiting and acquisition percentages are averaged across the three seeds in each scenario. Paired traffic deltas are calculated within each matched scenario-seed pair, then averaged across the three seeds. Throughput is reported as the mean total arrivals over the 540-second measurement window.

## 4. Traffic performance

### 4.1 Mean metrics across seeds

| Scenario | Mode | Acquisition (%) | Average queue | Average waiting | Throughput |
|---|---|---:|---:|---:|---:|
| Low | Baseline CVO | 32.78 | 0.2247 | 2.2367 | 51.33 |
| Low | Raw predictive | 35.02 | 0.1690 | 1.6535 | 50.67 |
| Low | Rounded predictive | 32.99 | 0.2296 | 2.4088 | 50.33 |
| Medium | Baseline CVO | 33.80 | 0.4214 | 4.1174 | 102.00 |
| Medium | Raw predictive | 34.90 | 0.3454 | 2.8254 | 100.00 |
| Medium | Rounded predictive | 32.99 | 0.4165 | 4.1279 | 101.00 |
| High | Baseline CVO | 30.21 | 0.9006 | 8.2023 | 204.00 |
| High | Raw predictive | 35.48 | 0.8609 | 7.7506 | 198.00 |
| High | Rounded predictive | 31.20 | 0.9688 | 9.3302 | 200.33 |

### 4.2 Paired deltas versus baseline CVO

Deltas below are predictive mode minus baseline CVO. Acquisition deltas are **percentage points**. Queue and waiting percentages are relative to the baseline mean. Throughput deltas are vehicles during the measurement window.

| Scenario | Mode | Acquisition (pp) | Queue change | Waiting change | Throughput change |
|---|---|---:|---:|---:|---:|
| Low | Raw predictive | +2.25 | -24.78% | -26.07% | -0.67 (-1.30%) |
| Medium | Raw predictive | +1.10 | -18.02% | -31.38% | -2.00 (-1.96%) |
| High | Raw predictive | +5.27 | -4.41% | -5.51% | -6.00 (-2.94%) |
| Low | Rounded predictive | +0.21 | +2.20% | +7.69% | -1.00 (-1.95%) |
| Medium | Rounded predictive | -0.81 | -1.14% | +0.25% | -1.00 (-0.98%) |
| High | Rounded predictive | +0.99 | +7.57% | +13.75% | -3.67 (-1.80%) |

### 4.3 Interpretation

Raw predictive control reduced average queue and waiting metrics in all three scenarios, but it increased acquisition frequency and had slightly lower throughput than baseline in all scenarios.

Rounded predictive control kept acquisition frequency close to baseline. Its queue and waiting outcomes were mixed: medium-demand average queue was marginally lower, while low- and high-demand queue/waiting metrics were higher. Throughput was slightly lower than baseline in all three scenarios.

Therefore, these results do **not** show a consistent traffic-performance improvement from predictive control. The acquisition, queue, waiting, and throughput trade-offs should be reported together.

## 5. Prediction diagnostics

### 5.1 Queue estimation accuracy

The following MAE values are computed only where the corrector's output was actually used by the controller.

| Scenario | Mode | Stale-belief MAE | Corrected-belief MAE | Corrected minus stale |
|---|---|---:|---:|---:|
| Low | Raw predictive | 0.03484 | 0.04951 | +0.01468 |
| Low | Rounded predictive | 0.04034 | 0.03466 | -0.00567 |
| Medium | Raw predictive | 0.06927 | 0.08886 | +0.01959 |
| Medium | Rounded predictive | 0.07443 | 0.06610 | -0.00833 |
| High | Raw predictive | 0.15514 | 0.18490 | +0.02976 |
| High | Rounded predictive | 0.15665 | 0.13967 | -0.01698 |

Rounded predictions have lower queue MAE than the corresponding stale-belief values in all three scenarios. Raw fractional predictions have higher MAE than stale-belief values in all three scenarios.

This is an observed result for these closed-loop runs, not evidence that rounding will improve every traffic network or future dataset. Quantization benefits the MAE metric here but does not guarantee improved traffic performance.

### 5.2 Prediction usage and controller action changes

Action-change percentages are conditional on prediction being used.

| Scenario | Mode | Prediction used (%) | Action changed when used (%) |
|---|---|---:|---:|
| Low | Raw predictive | 64.98 | 37.24 |
| Low | Rounded predictive | 67.01 | 5.82 |
| Medium | Raw predictive | 65.10 | 38.12 |
| Medium | Rounded predictive | 67.01 | 5.40 |
| High | Raw predictive | 64.52 | 34.69 |
| High | Rounded predictive | 68.80 | 3.53 |

Rounding substantially reduced how often the predictive controller selected a different action from the original-belief controller. This is a controller-input diagnostic; the action-change percentage alone is not a measure of traffic improvement.

## 6. Implementation and reproducibility

### Key implementation files

- `src/ml/belief_corrector.py` — frozen-model inference and actual-observation history.
- `src/control/predictive_belief.py` — builds the predictive controller belief and optionally rounds queue values.
- `src/experiments/network_runner.py` — keeps CVO acquisition on the original belief and supplies predictive belief only to signal control.
- `src/experiments/network_predictive_belief_logger.py` — records prediction usage, estimated queues, and action changes.
- `scripts/run_predictive_belief_control_ablation.py` — guarded baseline validation and execution of raw/rounded predictive modes.
- `scripts/analyze_predictive_belief_control_ablation.py` — validates and analyzes the completed 27 runs.

### Analysis outputs

The analysis command writes five files to `results/processed/predictive_belief_control_ablation/`:

| File | Contents |
|---|---|
| `run_metrics.csv` | One row per run (27 rows) |
| `scenario_mode_summary.csv` | Mean and standard deviation by scenario and mode (9 rows) |
| `paired_traffic_comparison.csv` | Paired traffic deltas versus baseline (24 rows) |
| `prediction_accuracy_summary.csv` | Prediction and action diagnostics by scenario/mode (6 rows) |
| `prediction_age_metrics.csv` | Queue error metrics by observation age (162 rows) |

Run the analysis without starting SUMO:

```powershell
python scripts\analyze_predictive_belief_control_ablation.py
```

The script refuses to overwrite its own existing reports unless `--overwrite` is explicitly supplied. It reads the run logs only and does not modify the original experiment outputs.

### Focused tests

The final targeted regression suite for this extension passed **30 tests**:

```powershell
python -m pytest tests\test_predictive_belief.py tests\test_network_predictive_belief_runner.py tests\test_belief_corrector.py tests\test_network_planner.py tests\test_cvo.py tests\test_controller.py tests\test_controller_belief.py tests\test_predictive_belief_control_analysis.py -v
```

The two dedicated analysis tests verify network arrivals are counted once per timestep and prediction MAE is calculated only on rows where prediction was used.

## 7. Limitations

1. Only three seeds (4, 5, and 6) were evaluated per scenario. Results are descriptive and no statistical-significance claim is made.
2. Runs are matched by scenario and seed, but closed-loop control differences can cause their traffic states to diverge, including during warm-up.
3. The corrector's evaluation is conditional on rows where predictions were used; it does not characterize fallback rows as corrected predictions.
4. MAE and RMSE treat queue targets numerically; the high prevalence of zero queues and integer-valued vehicle counts make output rounding influential.
5. Lower prediction MAE does not guarantee better action quality, waiting time, queue length, or throughput.
6. Throughput is slightly lower than baseline in all six predictive scenario/mode comparisons.
7. The experiments are SUMO simulations, not evaluations with live roadside sensors or deployed edge hardware.

## 8. Conclusion

The control-only ablation successfully integrated frozen stale-belief correction into the signal-control path while leaving the original CVO acquisition policy unchanged. Across these 27 simulations, integer rounding improved the measured queue MAE relative to stale-belief persistence in all three scenarios and sharply reduced controller action changes compared with raw fractional predictions.

However, traffic outcomes were mixed, and throughput was lower than baseline for both predictive modes in each scenario. The defensible conclusion is that rounding improves the queue-estimation metric in this experiment and stabilizes controller inputs; it has **not** demonstrated a consistent closed-loop traffic-performance improvement.

This ablation is an additional research extension. It does not replace the original 45-run CVO evaluation or its reported 14–21% acquisition reduction relative to Always-Acquire.
