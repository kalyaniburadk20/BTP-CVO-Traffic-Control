# Model card: stale-belief regret scorer

## Purpose
For each intersection at each time step, predict the *regret* of acting on a stale belief:
the queue pressure the controller gives up when the action chosen from the stale belief
differs from the action it would choose from the true queues (0 if they agree).
The scorer ranks intersections so that the planner can refresh the top k of 5.

## Data
- 26,955 decision points from 9 simulation runs (seeds [np.int64(1), np.int64(2), np.int64(3)]), logged under the original CVO policy.
- Target: regret in vehicles; 6.0% of rows have regret > 0 (zero-inflated); maximum 4.
- Features (15): belief queues/waiting/vehicle count, signal phase, belief age, decision margin, intersection id, and mean queue/age of the other intersections. The scenario name is deliberately NOT a feature.

## Evaluation protocol
Leave-one-seed-out cross-validation (train on two seeds, test on the third), so no run is split across train and test.
`capture@k` = share of total regret at the k intersections the model would refresh. `roc_auc` = ability to detect regret > 0. Values are mean ± sd over folds.

## 1. Model comparison
| Model / rule | capture@1 (%) | capture@2 (%) | capture@3 (%) | ROC-AUC |
|---|---|---|---|---|
| Random | 20.2 ± 0.3 | 39.9 ± 1.2 | 56.6 ± 2.2 | 0.501 ± 0.002 |
| Age only (oldest first) | 40.5 ± 1.2 | 69.5 ± 1.4 | 88.1 ± 0.6 | 0.703 ± 0.014 |
| Original CVO (flag, margin) | 14.5 ± 3.3 | 34.5 ± 0.9 | 60.0 ± 3.1 | 0.497 ± 0.024 |
| Ridge (linear) | 48.1 ± 1.7 | 74.9 ± 2.0 | 89.9 ± 1.3 | 0.754 ± 0.014 |
| Random forest | 52.0 ± 3.0 | 76.8 ± 1.8 | 90.6 ± 0.6 | 0.776 ± 0.021 |
| Gradient boosting (used) | 51.1 ± 2.3 | 78.2 ± 2.9 | 91.1 ± 2.5 | 0.788 ± 0.002 |
| XGBoost | 52.9 ± 4.0 | 78.0 ± 2.8 | 91.4 ± 2.1 | 0.784 ± 0.003 |
| Oracle (hindsight) | 90.1 ± 2.3 | 99.2 ± 0.2 | 100.0 ± 0.1 | 1.000 ± 0.000 |

![model card figure](../results/processed/ml/model_card.png)

## 2. Cumulative feature ablation (gradient boosting)
| Features | capture@1 (%) | capture@2 (%) | ROC-AUC |
|---|---|---|---|
| age | 41.0 ± 1.9 | 69.7 ± 1.2 | 0.701 ± 0.015 |
| + queues/waiting/vehicles | 44.8 ± 1.2 | 73.0 ± 3.1 | 0.746 ± 0.004 |
| + signal phase/margin | 49.3 ± 4.3 | 78.5 ± 2.9 | 0.772 ± 0.009 |
| + intersection id | 51.6 ± 2.4 | 78.4 ± 3.7 | 0.787 ± 0.006 |
| + network context | 51.1 ± 2.3 | 78.2 ± 2.8 | 0.788 ± 0.002 |

## 3. Permutation importance (drop in capture@2, percentage points)
| Feature | drop |
|---|---|
| belief_age | 23.86 ± 1.60 |
| decision_margin | 11.14 ± 1.77 |
| current_vehicle_count | 6.29 ± 2.13 |
| current_current_phase | 4.92 ± 1.98 |
| iid | 3.95 ± 0.95 |
| current_north_queue | 3.79 ± 0.67 |
| current_west_waiting | 3.01 ± 1.10 |
| current_west_queue | 2.12 ± 1.13 |
| current_north_waiting | 1.97 ± 0.70 |
| others_q | 1.04 ± 1.02 |
| current_east_waiting | 0.94 ± 0.07 |
| others_age | 0.32 ± 0.20 |
| current_south_queue | 0.11 ± 0.17 |
| current_south_waiting | 0.08 ± 0.17 |
| current_east_queue | -0.08 ± 0.19 |

## 4. Learning curve
| Training seeds | capture@2 (%) | ROC-AUC |
|---|---|---|
| 1 | 76.3 ± 3.1 | 0.763 ± 0.011 |
| 2 | 78.3 ± 2.8 | 0.788 ± 0.002 |

## 5. Per-scenario capture@2 (%), pooled held-out predictions
| Scenario | Random | Age only | Gradient boosting | Oracle |
|---|---|---|---|---|
| high | 38.3 | 69.8 | 81.0 | 98.8 |
| low | 40.6 | 65.9 | 71.8 | 100.0 |
| medium | 39.8 | 72.2 | 77.1 | 99.4 |

## Closed-loop outcome (important)
In SUMO on 10 unseen seeds (7-16), the scorer did **not** significantly beat round-robin at equal observation budget
(paired queue difference +1.1%, +2.0%, +3.8% in low, medium, high demand at budget 2 of 5; waiting time in low demand
was significantly worse at budget 1 of 5). The offline gain therefore did not transfer to closed-loop control.
Likely reasons (hypotheses, not all tested): the target is one-step action divergence rather than long-run delay;
training data came from a different (CVO) policy, so belief ages differ from those seen under the scorer; and stale beliefs
are small in error in these scenarios, leaving little headroom.

## Limitations
- Only three training seeds and one hyperparameter setting per model (not tuned).
- Synthetic five-intersection SUMO network, three fixed demand levels, 600 s runs.
- Offline capture is a one-step counterfactual metric, not a traffic result.

## Intended and not-intended use
Intended: research on observation scheduling, as a baseline to beat. Not intended: deployment in a real signal system.
