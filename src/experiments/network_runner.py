import os
import csv
import yaml
import traci
import time
from types import SimpleNamespace

from src.perception.network_traffic_state import get_intersection_vehicle_counts


# --------------------------------------------------
# PROJECT ROOT
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

NETWORK_CONFIG_FILE = os.path.join(
    PROJECT_ROOT,
    "configs",
    "experiments",
    "network_master.yaml"
)


# --------------------------------------------------
# NETWORK INTERSECTIONS
# --------------------------------------------------

INTERSECTIONS = [
    "J1",
    "J2",
    "J3",
    "J4",
    "J5"
]


# --------------------------------------------------
# STRATEGIES
# --------------------------------------------------

STRATEGIES = [
    "always",
    "periodic",
    "state_change",
    "aoi",
    "cvo",
    "regret",
    "expected_regret",
    "age_only"
]

# Strategies that use the CVO-style planner / logging pipeline.
CVO_FAMILY = ("cvo", "regret", "expected_regret", "age_only")

PREDICTIVE_BELIEF_MODES = (
    "predictive_control",
    "predictive_control_rounded",
)

BELIEF_CORRECTION_MODES = ("none",) + PREDICTIVE_BELIEF_MODES


# --------------------------------------------------
# LOAD NETWORK CONFIG
# --------------------------------------------------

def load_network_config():

    if not os.path.exists(
        NETWORK_CONFIG_FILE
    ):
        raise FileNotFoundError(
            f"Network configuration not found: "
            f"{NETWORK_CONFIG_FILE}"
        )

    with open(
        NETWORK_CONFIG_FILE,
        "r",
        encoding="utf-8"
    ) as config_file:

        return yaml.safe_load(
            config_file
        )


# --------------------------------------------------
# SUMO CONFIG
# --------------------------------------------------

def get_network_sumo_config(scenario):

    allowed_scenarios = {
        "low",
        "medium",
        "high",
        "uneven",
        "bursty",
        "incident",
    }

    if scenario not in allowed_scenarios:
        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    config_file = os.path.join(
        PROJECT_ROOT,
        "sumo",
        "configs",
        f"{scenario}_network.sumocfg"
    )

    if not os.path.exists(
        config_file
    ):
        raise FileNotFoundError(
            f"SUMO config not found: "
            f"{config_file}"
        )

    return config_file


# --------------------------------------------------
# RUN ID
# --------------------------------------------------

def create_network_run_id(
    scenario,
    strategy,
    seed,
    belief_correction_mode="none",
):
    """
    Keep original run IDs unchanged unless an ablation mode is active.
    """

    if belief_correction_mode not in BELIEF_CORRECTION_MODES:
        raise ValueError(
            f"Unknown belief-correction mode: {belief_correction_mode}"
        )

    mode_suffix = {
        "none": "",
        "predictive_control": "__predictive_control",
        "predictive_control_rounded": "__predictive_control_rounded",
    }[belief_correction_mode]

    return (
        f"network__"
        f"{scenario}__"
        f"{strategy}"
        f"{mode_suffix}__"
        f"seed{seed:02d}"
    )


# --------------------------------------------------
# RUN DIRECTORY
# --------------------------------------------------

def get_network_run_directory(run_id):

    run_directory = os.path.join(
        PROJECT_ROOT,
        "results",
        "raw",
        run_id
    )

    os.makedirs(
        run_directory,
        exist_ok=True
    )

    return run_directory

# --------------------------------------------------
# BASELINE POLICY CREATION
# --------------------------------------------------

def create_network_baseline_policies(
    strategy,
    config
):
    """
    Create one independent baseline policy
    for every network intersection.
    """

    from src.acquisition.network_policy_factory import (
        create_network_policies
    )

    if strategy not in (
        "always",
        "periodic",
        "state_change",
        "aoi"
    ):
        raise ValueError(
            f"'{strategy}' is not a baseline strategy."
        )

    return create_network_policies(
        strategy=strategy,
        intersection_ids=INTERSECTIONS,
        config=config
    )

# --------------------------------------------------
# CVO COMPONENT CREATION
# --------------------------------------------------

def create_network_cvo_components(
    config,
    belief_correction_mode="none",
    strategy="cvo",
):
    """
    Create the independent CVO/control components
    for all network intersections.
    """

    from src.perception.belief import Belief

    from src.control.network_controller import (
        NetworkSignalController
    )

    from src.control.network_signal_executor import (
        NetworkSignalExecutor
    )

    from src.cvo.hypothetical import (
        HypotheticalObservationGenerator
    )

    from src.cvo.observation_cost import (
        ObservationCost
    )

    from src.acquisition.network_planner import (
        NetworkObservationPlanner
    )

    beliefs = {
        intersection_id: Belief()
        for intersection_id in INTERSECTIONS
    }

    controllers = {
        intersection_id:
            NetworkSignalController(
                intersection_id
            )
        for intersection_id in INTERSECTIONS
    }

    executors = {
        intersection_id:
            NetworkSignalExecutor(
                intersection_id
            )
        for intersection_id in INTERSECTIONS
    }

    hypothetical_generator = (
        HypotheticalObservationGenerator(
            east_queue_delta=config[
                "cvo"
            ][
                "hypothetical_east_queue_delta"
            ]
        )
    )

    cost_model = ObservationCost(
        compute_weight=config[
            "cvo"
        ][
            "cost_weights"
        ][
            "compute"
        ],
        communication_weight=config[
            "cvo"
        ][
            "cost_weights"
        ][
            "communication"
        ],
        latency_weight=config[
            "cvo"
        ][
            "cost_weights"
        ][
            "latency"
        ]
    )

    if strategy == "cvo":
        planner_max_belief_age = config["network"]["max_belief_age"]
        age_priority_on_ties = False
    elif strategy in ("regret", "expected_regret", "age_only"):
        planner_max_belief_age = config["network"].get(
            "topk_max_belief_age"
        )
        age_priority_on_ties = True
    else:
        planner_max_belief_age = config["network"]["max_belief_age"]
        age_priority_on_ties = False

    planner = NetworkObservationPlanner(
        observation_budget=config["network"]["observation_budget"],
        max_belief_age=planner_max_belief_age,
        age_priority_on_ties=age_priority_on_ties,
    )

    belief_corrector = None
    if belief_correction_mode in PREDICTIVE_BELIEF_MODES:
        from src.ml.belief_corrector import StaleBeliefCorrector

        belief_corrector = StaleBeliefCorrector()

    return {
        "beliefs": beliefs,
        "controllers": controllers,
        "executors": executors,
        "hypothetical_generator": (
            hypothetical_generator
        ),
        "cost_model": cost_model,
        "planner": planner,
        "belief_corrector": belief_corrector,
    }

# --------------------------------------------------
# NETWORK BUDGET MANAGER
# --------------------------------------------------

def create_network_budget_manager(
    config
):
    """
    Create the common network-wide observation
    budget manager.
    """

    from src.acquisition.network_budget_manager import (
        NetworkBudgetManager
    )

    return NetworkBudgetManager(
        observation_budget=config[
            "network"
        ][
            "observation_budget"
        ],
        intersection_ids=INTERSECTIONS
    )

def _record_observation_delivery(run_state, item):
    """Make a captured observation available to the controller."""
    from src.perception.observation import Observation

    intersection_id = item["intersection_id"]
    measurement_time = float(item["measurement_time"])
    belief = run_state["beliefs"][intersection_id]
    last_time = belief.last_observation_time
    if last_time is not None and measurement_time <= float(last_time):
        return False

    state = item["traffic_state"]
    belief.update(
        Observation(
            traffic_state=state,
            timestamp=measurement_time,
        )
    )

    expected_state = run_state.get("expected_regret_state")
    if expected_state is not None:
        expected_state["history"].record_observation(
            intersection_id, state, measurement_time
        )

    belief_corrector = run_state.get("belief_corrector")
    if belief_corrector is not None:
        belief_corrector.record_observation(
            intersection_id=intersection_id,
            state=state,
            timestamp=measurement_time,
        )
    return True


def deliver_pending_observations(run_state, current_time):
    """Deliver all sensor readings whose configured latency has elapsed."""
    pending = run_state.get("pending_observations", [])
    ready = [
        item for item in pending
        if float(item["delivery_time"]) <= float(current_time)
    ]
    run_state["pending_observations"] = [
        item for item in pending
        if float(item["delivery_time"]) > float(current_time)
    ]
    ready.sort(
        key=lambda item: (
            float(item["delivery_time"]),
            float(item["measurement_time"]),
            item["intersection_id"],
        )
    )
    delivered = 0
    for item in ready:
        delivered += int(_record_observation_delivery(run_state, item))
    return delivered


def get_pending_intersection_ids(run_state):
    """Return intersections that already have a reading awaiting delivery."""
    return {
        item["intersection_id"]
        for item in run_state.get("pending_observations", [])
    }


def capture_or_schedule_observation(
    run_state,
    intersection_id,
    true_state,
    current_time,
):
    """Apply sensor noise, then deliver now or enqueue for delayed delivery."""
    observed_state = run_state["observation_model"].apply(
        true_state,
        intersection_id=intersection_id,
        timestamp=current_time,
    )
    delay = float(run_state["observation_delay_seconds"])
    item = {
        "intersection_id": intersection_id,
        "measurement_time": float(current_time),
        "delivery_time": float(current_time) + delay,
        "traffic_state": observed_state,
    }
    if delay <= 0:
        _record_observation_delivery(run_state, item)
    else:
        run_state["pending_observations"].append(item)
    return item


def apply_network_scenario_events(scenario, current_time, run_state):
    """Apply deterministic scenario events to the SUMO simulation.

    The incident scenario restricts one three-lane corridor to 0.5 m/s
    between simulation seconds 180 and 300, then restores its nominal speed.
    """
    if scenario != "incident":
        return

    event_state = run_state.setdefault(
        "scenario_event_state",
        {"applied": False, "restored": False},
    )

    if current_time >= 180 and not event_state["applied"]:
        traci.edge.setMaxSpeed("J1_to_J2", 0.5)
        event_state["applied"] = True

    if current_time >= 300 and event_state["applied"] and not event_state["restored"]:
        traci.edge.setMaxSpeed("J1_to_J2", 13.89)
        event_state["restored"] = True


def get_baseline_forced_intersections(beliefs, current_time, config):
    """Return stale intersections forced by the optional baseline safety cap.

    This baseline-only cap is independent of the CVO planner's max_belief_age.
    Set network.baseline_max_belief_age to null to disable shared forced
    refresh during policy-isolation experiments.
    """
    threshold = config["network"].get(
        "baseline_max_belief_age",
        config["network"]["max_belief_age"],
    )
    if threshold is None:
        return []
    threshold = float(threshold)
    if threshold < 0:
        raise ValueError("baseline_max_belief_age cannot be negative.")
    return [
        intersection_id
        for intersection_id, belief in beliefs.items()
        if belief.get_age(current_time) >= threshold
    ]


# --------------------------------------------------
# NETWORK LOGGERS
# --------------------------------------------------

def create_network_loggers(
    run_directory,
    belief_correction_mode="none",
):
    """
    Create all network experiment loggers.
    """

    from src.experiments.network_traffic_logger import (
        NetworkTrafficLogger
    )

    from src.acquisition.network_acquisition_logger import (
        NetworkAcquisitionLogger
    )

    from src.cvo.network_cvo_logger import (
        NetworkCVOLogger
    )

    from src.cvo.network_decision_logger import (
        NetworkDecisionLogger
    )

    traffic_logger = NetworkTrafficLogger(
        os.path.join(
            run_directory,
            "traffic.csv"
        )
    )

    acquisition_logger = NetworkAcquisitionLogger(
        os.path.join(
            run_directory,
            "acquisition.csv"
        )
    )

    cvo_logger = NetworkCVOLogger(
        os.path.join(
            run_directory,
            "cvo.csv"
        )
    )

    decision_logger = NetworkDecisionLogger(
        os.path.join(
            run_directory,
            "decision.csv"
        )
    )

    loggers = {
        "traffic": traffic_logger,
        "acquisition": acquisition_logger,
        "cvo": cvo_logger,
        "decision": decision_logger,
    }

    if belief_correction_mode in PREDICTIVE_BELIEF_MODES:
        from src.experiments.network_predictive_belief_logger import (
            NetworkPredictiveBeliefLogger,
        )

        loggers["belief_correction"] = NetworkPredictiveBeliefLogger(
            os.path.join(run_directory, "belief_correction.csv")
        )

    return loggers

# --------------------------------------------------
# NETWORK RUN INITIALIZATION
# --------------------------------------------------

def initialize_network_run(
    scenario,
    strategy,
    seed,
    belief_correction_mode="none",
):
    """
    Initialize one network experiment run.

    This function prepares:
        - configuration
        - run directory
        - SUMO configuration
        - beliefs
        - controllers
        - executors
        - observation planner
        - budget manager
        - loggers
    """

    config = load_network_config()

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    if scenario not in (
        "low",
        "medium",
        "high",
        "uneven",
        "bursty",
        "incident",
    ):
        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy: {strategy}"
        )

    if belief_correction_mode not in BELIEF_CORRECTION_MODES:
        raise ValueError(
            f"Unknown belief-correction mode: {belief_correction_mode}"
        )

    if (
        belief_correction_mode in PREDICTIVE_BELIEF_MODES
        and strategy not in ("cvo", "regret")
    ):
        raise ValueError(
            "Predictive-control ablation currently supports strategy='cvo' or 'regret'."
        )

    if seed not in config["random"]["seeds"]:
        raise ValueError(
            f"Seed {seed} is not configured."
        )

    # --------------------------------------------------
    # RUN ID / DIRECTORY
    # --------------------------------------------------

    run_id = create_network_run_id(
        scenario=scenario,
        strategy=strategy,
        seed=seed,
        belief_correction_mode=belief_correction_mode,
    )

    run_directory = get_network_run_directory(
        run_id
    )

    # --------------------------------------------------
    # SUMO
    # --------------------------------------------------

    sumo_config = get_network_sumo_config(
        scenario
    )

    sumo_cmd = [
        "sumo",
        "-c",
        sumo_config,
        "--seed",
        str(seed)
    ]

    # --------------------------------------------------
    # CVO / NETWORK COMPONENTS
    # --------------------------------------------------

    cvo_components = (
        create_network_cvo_components(
            config,
            belief_correction_mode=belief_correction_mode,
            strategy=strategy,
        )
    )

    budget_manager = (
        create_network_budget_manager(
            config
        )
    )

    # --------------------------------------------------
    # REGRET SCORER (learned observation scoring)
    # --------------------------------------------------

    regret_scorer = None

    if strategy == "regret":

        from src.acquisition.regret_scorer import RegretScorer

        regret_scorer = RegretScorer()

    # --------------------------------------------------
    # EXPECTED-REGRET V2 COMPONENTS
    # --------------------------------------------------

    expected_regret_state = None

    if strategy == "expected_regret":
        from pathlib import Path

        from src.cvo.traffic_scenario_sampler import (
            ResidualBootstrapScenarioSampler,
        )
        from src.ml.inference import load_traffic_model
        from src.ml.temporal_feature_history import TemporalObservationHistory

        expected_config = config.get("expected_regret", {})
        residual_path = Path(PROJECT_ROOT) / "results" / "processed" / "ml" / (
            "traffic_prediction_residuals_seed3_by_strategy.csv"
        )
        if not residual_path.is_file():
            raise FileNotFoundError(
                "Expected-Regret v2 calibration residuals are missing. "
                "Run scripts/build_traffic_prediction_residuals.py first."
            )

        scenario_samples = int(expected_config.get("scenario_samples", 32))
        random_seed = int(expected_config.get("random_seed", 71))
        reference_strategy = str(expected_config.get("reference_strategy", "cvo"))
        if scenario_samples <= 0:
            raise ValueError(
                "expected_regret scenario_samples must be positive."
            )

        residual_scenario = (
            scenario if scenario in ("low", "medium", "high")
            else str(expected_config.get("stress_residual_reference", "high"))
        )
        residual_samplers = {
            intersection_id: ResidualBootstrapScenarioSampler.from_csv(
                csv_path=str(residual_path),
                scenario=residual_scenario,
                intersection_id=intersection_id,
                random_seed=random_seed + int(intersection_id[1:]),
                strategy=reference_strategy,
            )
            for intersection_id in INTERSECTIONS
        }
        expected_regret_state = {
            "model_artifact": load_traffic_model(),
            "history": TemporalObservationHistory(),
            "samplers": residual_samplers,
            "scenario_samples": scenario_samples,
            "reference_strategy": reference_strategy,
        }

    # --------------------------------------------------
    # BASELINE POLICIES
    # --------------------------------------------------

    baseline_policies = None

    if strategy not in CVO_FAMILY:

        baseline_policies = (
            create_network_baseline_policies(
                strategy=strategy,
                config=config
            )
        )

    # --------------------------------------------------
    # SENSOR OBSERVATION MODEL
    # --------------------------------------------------

    from src.perception.observation_model import SensorObservationModel

    observation_config = config.get("observation", {})
    noise_config = observation_config.get("noise", {})
    queue_noise_std = float(noise_config.get("queue_stddev", 0.0))
    waiting_noise_std = float(noise_config.get("waiting_stddev", 0.0))
    observation_delay_seconds = float(
        observation_config.get("delay_seconds", 0.0)
    )
    if observation_delay_seconds < 0 or not __import__("math").isfinite(
        observation_delay_seconds
    ):
        raise ValueError("observation delay must be finite and non-negative.")

    observation_model = SensorObservationModel(
        seed=seed,
        queue_noise_std=queue_noise_std,
        waiting_noise_std=waiting_noise_std,
    )

    # --------------------------------------------------
    # LOGGERS
    # --------------------------------------------------

    loggers = create_network_loggers(
        run_directory,
        belief_correction_mode=belief_correction_mode,
    )

    return {
        "config": config,
        "strategy": strategy,
        "run_id": run_id,
        "run_directory": run_directory,
        "sumo_cmd": sumo_cmd,
        "scenario": scenario,
        "belief_correction_mode": belief_correction_mode,
        "belief_corrector": cvo_components["belief_corrector"],

        "beliefs":
            cvo_components["beliefs"],

        "controllers":
            cvo_components["controllers"],

        "executors":
            cvo_components["executors"],

        "hypothetical_generator":
            cvo_components[
                "hypothetical_generator"
            ],

        "cost_model":
            cvo_components["cost_model"],

        "planner":
            cvo_components["planner"],

        "budget_manager":
            budget_manager,

        "baseline_policies":
            baseline_policies,

        "regret_scorer":
            regret_scorer,

        "expected_regret_state":
            expected_regret_state,

        "observation_model":
            observation_model,

        "observation_delay_seconds":
            observation_delay_seconds,

        "pending_observations":
            [],

        "loggers":
            loggers
    }

# --------------------------------------------------
# START NETWORK SUMO
# --------------------------------------------------

def start_network_sumo(
    run_state
):
    """
    Start SUMO for one initialized network run
    and acquire the initial observation for all
    five intersections.
    """

    from src.perception.network_traffic_state import (
        get_intersection_traffic_state
    )

    from src.perception.observation import (
        Observation
    )

    traci.start(
        run_state["sumo_cmd"]
    )

    # First simulation step
    traci.simulationStep()

    current_time = traci.simulation.getTime()

    # --------------------------------------------------
    # Bootstrap all intersections
    # --------------------------------------------------

    for intersection_id in INTERSECTIONS:

        state = get_intersection_traffic_state(
            intersection_id
        )

        observed_state = run_state["observation_model"].apply(
            state,
            intersection_id=intersection_id,
            timestamp=current_time,
        )

        run_state["beliefs"][
            intersection_id
        ].update(
            Observation(
                traffic_state=observed_state,
                timestamp=current_time
            )
        )

        expected_state = run_state.get("expected_regret_state")
        if expected_state is not None:
            expected_state["history"].record_observation(
                intersection_id, observed_state, current_time
            )

        # The State-Change policy's reference must be initialized from the
        # same lightweight edge-count probe used during subsequent decisions.
        if run_state.get("strategy") == "state_change":
            run_state["baseline_policies"][intersection_id].record_acquisition(
                get_intersection_vehicle_counts(intersection_id)
            )

        belief_corrector = run_state.get("belief_corrector")
        if belief_corrector is not None:
            belief_corrector.record_observation(
                intersection_id=intersection_id,
                state=observed_state,
                timestamp=current_time,
            )

        # Initialize corresponding signal executor
        run_state["executors"][
            intersection_id
        ].initialize()

    return current_time

# --------------------------------------------------
# 10-STEP NETWORK PILOT
# --------------------------------------------------

def run_network_pilot(
    scenario,
    strategy,
    seed
):
    """
    Run a short 10-step pilot to validate the
    complete network acquisition/control loop.
    """

    from src.perception.network_traffic_state import (
        get_intersection_traffic_state
    )

    from src.perception.observation import (
        Observation
    )

    from src.cvo.cvo import (
        calculate_cvo,
        calculate_decision_margin
    )

    if strategy in ("expected_regret", "age_only"):
        raise ValueError(
            f"{strategy} is supported by run_network_experiment, not the short pilot."
        )

    run_state = initialize_network_run(
        scenario=scenario,
        strategy=strategy,
        seed=seed
    )

    config = run_state["config"]

    try:

        start_network_sumo(
            run_state
        )

        print("=" * 80)
        print("NETWORK PILOT")
        print("=" * 80)
        print(
            f"Scenario: {scenario}"
        )
        print(
            f"Strategy: {strategy}"
        )
        print(
            f"Seed: {seed}"
        )
        print()

        for _ in range(20):

            traci.simulationStep()

            current_time = (
                traci.simulation.getTime()
            )

            deliver_pending_observations(run_state, current_time)

            apply_network_scenario_events(
                scenario=scenario,
                current_time=current_time,
                run_state=run_state,
            )

            cvo_values = {}
            cost_values = {}
            decision_margins = {}

            current_actions = {}
            hypothetical_actions = {}
            cost_results = {}
            # --------------------------------------------------
            # CVO VALUES
            # --------------------------------------------------

            if strategy == "cvo":

                for intersection_id in INTERSECTIONS:

                    belief = run_state[
                        "beliefs"
                    ][intersection_id]

                    hypothetical_belief = (
                        run_state[
                            "hypothetical_generator"
                        ].generate(
                            belief
                        )
                    )

                    controller = run_state[
                        "controllers"
                    ][intersection_id]

                    current_action = controller.choose_action(
                        belief
                    )

                    hypothetical_action = controller.choose_action(
                        hypothetical_belief
                    )

                    cvo = calculate_cvo(
                        current_belief=belief,
                        hypothetical_belief=hypothetical_belief,
                        controller=controller
                    )

                    decision_margin = calculate_decision_margin(
                        belief
                    )

                    cvo_values[intersection_id] = cvo

                    decision_margins[intersection_id] = decision_margin

                    current_actions[intersection_id] = current_action
                    hypothetical_actions[intersection_id] = hypothetical_action
                

                    run_state["loggers"]["cvo"].log(
                        time=current_time,
                        intersection_id=intersection_id,
                        current_belief=belief,
                        hypothetical_belief=hypothetical_belief,
                        current_action=current_action,
                        hypothetical_action=hypothetical_action,
                        decision_margin=decision_margin,
                        cvo=cvo,
                    )

                    cost_result = (
                        run_state[
                            "cost_model"
                        ].calculate(
                            compute_cost=40,
                            communication_cost=2,
                            latency_cost=80,
                            compute_reference=config[
                                "cvo"
                            ][
                                "reference_costs"
                            ][
                                "compute"
                            ],
                            communication_reference=config[
                                "cvo"
                            ][
                                "reference_costs"
                            ][
                                "communication"
                            ],
                            latency_reference=config[
                                "cvo"
                            ][
                                "reference_costs"
                            ][
                                "latency"
                            ]
                        )
                    )

                    cost_values[
                        intersection_id
                    ] = cost_result[
                        "total_cost"
                    ]

                    cost_results[intersection_id] = cost_result

                selected = run_state[
                    "planner"
                ].select_intersections(
                    cvo_values=cvo_values,
                    cost_values=cost_values,
                    decision_margins=decision_margins,
                    belief_ages={
                        i: run_state[
                            "beliefs"
                        ][i].get_age(
                            current_time
                        )
                        for i in INTERSECTIONS
                    },
                    pending_intersections=get_pending_intersection_ids(
                        run_state
                    ),
                )

            else:

                # --------------------------------------------------
                # BASELINE REQUESTS
                # --------------------------------------------------

                requests = {}
                run_state["trigger_probe_states"] = {}
                run_state["trigger_probe_elapsed_ms"] = {}

                for intersection_id in INTERSECTIONS:

                    policy = run_state[
                        "baseline_policies"
                    ][intersection_id]

                    if strategy == "state_change":

                        probe_started = time.perf_counter()
                        probe_state = get_intersection_vehicle_counts(
                            intersection_id
                        )
                        run_state["trigger_probe_states"][intersection_id] = probe_state
                        run_state["trigger_probe_elapsed_ms"][intersection_id] = (
                            time.perf_counter() - probe_started
                        ) * 1000.0

                        temporary_belief = SimpleNamespace(
                            state=probe_state
                        )

                        requests[
                            intersection_id
                        ] = policy.should_acquire(
                            current_time=current_time,
                            belief=temporary_belief,
                            observation_history=[]
                        )

                    else:

                        requests[
                            intersection_id
                        ] = policy.should_acquire(
                            current_time=current_time,
                            belief=run_state[
                                "beliefs"
                            ][intersection_id],
                            observation_history=[]
                        )

                pending_ids = get_pending_intersection_ids(run_state)
                requests = {
                    intersection_id: (
                        request and intersection_id not in pending_ids
                    )
                    for intersection_id, request in requests.items()
                }
                forced_intersections = [
                    intersection_id
                    for intersection_id in get_baseline_forced_intersections(
                        beliefs=run_state["beliefs"],
                        current_time=current_time,
                        config=config,
                    )
                    if intersection_id not in pending_ids
                ]

                selected = (
                    run_state[
                        "budget_manager"
                    ].select_requested(
                        requests=requests,
                        forced_intersections=forced_intersections
                    )
                )

            # --------------------------------------------------
            # ACQUIRE SELECTED OBSERVATIONS
            # --------------------------------------------------

            for intersection_id in selected:

                state = get_intersection_traffic_state(
                    intersection_id
                )

                capture_or_schedule_observation(
                    run_state=run_state,
                    intersection_id=intersection_id,
                    true_state=state,
                    current_time=current_time,
                )

                # State-change reference state must
                # only update after actual acquisition.
                if strategy == "state_change":

                    run_state[
                        "baseline_policies"
                    ][intersection_id].record_acquisition(
                        run_state["trigger_probe_states"][intersection_id]
                    )

        # --------------------------------------------------
            # CONTROL ALL INTERSECTIONS
            # --------------------------------------------------

            for intersection_id in INTERSECTIONS:

                desired_action = (
                    run_state[
                        "controllers"
                    ][intersection_id].choose_action(
                        run_state[
                            "beliefs"
                        ][intersection_id]
                    )
                )

                actual_action = (
                    run_state[
                        "executors"
                    ][intersection_id].apply_action(
                        desired_action
                    )
                )

                run_state[
                    "loggers"
                ]["acquisition"].log(
                    time=current_time,
                    intersection_id=intersection_id,
                    policy=strategy,
                    decision=(
                        intersection_id
                        in selected
                    ),
                    trigger_probe_calls=(
                        4 if strategy == "state_change" else 0
                    ),
                    trigger_probe_ms=run_state.get(
                        "trigger_probe_elapsed_ms", {}
                    ).get(intersection_id, 0.0),
                    observation_delay_seconds=run_state.get(
                        "observation_delay_seconds", 0.0
                    ),
                )

                if strategy == "cvo":
                    run_state["loggers"]["decision"].log(
                        time=current_time,
                        intersection_id=intersection_id,
                        current_action=current_actions[
                            intersection_id
                        ],
                        hypothetical_action=hypothetical_actions[
                            intersection_id
                        ],
                        cvo=cvo_values[
                            intersection_id
                        ],
                        cost_result=cost_results[
                            intersection_id
                        ],
                        decision=(
                            intersection_id
                            in selected
                        )
                    )

                traffic_state = get_intersection_traffic_state(
                    intersection_id
                )

                run_state["loggers"]["traffic"].log(
                    time=current_time,
                    intersection_id=intersection_id,
                    state=traffic_state,
                    arrived_this_step=len(
                        traci.simulation.getArrivedIDList()
                    ),
                )

            print(
                f"t={current_time:.0f}",
                "| Selected=",
                selected,
                "| Ages=",
                {
                    i: round(
                        run_state[
                            "beliefs"
                        ][i].get_age(
                            current_time
                        ),
                        1
                    )
                    for i in INTERSECTIONS
                }
            )

        print()
        print("Network pilot completed.")

    finally:

        traci.close()
        print("SUMO connection closed.")

# --------------------------------------------------
# FULL NETWORK EXPERIMENT
# --------------------------------------------------

def run_network_experiment(
    scenario,
    strategy,
    seed,
    belief_correction_mode="none",
):
    """
    Run one complete network experiment
    using the configured simulation duration.
    """

    from src.perception.network_traffic_state import (
        get_intersection_traffic_state
    )

    from src.perception.observation import (
        Observation
    )

    from src.cvo.cvo import (
        calculate_cvo,
        calculate_decision_margin
    )

    config = load_network_config()

    run_state = initialize_network_run(
        scenario=scenario,
        strategy=strategy,
        seed=seed,
        belief_correction_mode=belief_correction_mode,
    )

    config = run_state["config"]

    try:

        start_network_sumo(run_state)

        print("=" * 80)
        print("FULL NETWORK EXPERIMENT")
        print("=" * 80)

        print(
            f"Scenario: {scenario}"
        )

        print(
            f"Strategy: {strategy}"
        )

        print(
            f"Belief correction mode: {belief_correction_mode}"
        )

        print(
            f"Seed: {seed}"
        )

        print(
            f"Duration: "
            f"{config['simulation']['duration']} s"
        )

        print(
            f"Warm-up: "
            f"{config['simulation']['warmup']} s"
        )

        print(
            f"Measurement: "
            f"{config['simulation']['measurement_start']}"
            f" <= t < "
            f"{config['simulation']['measurement_end']}"
        )

        print()

        print(
            "Full experiment runner initialized."
        )

        for _ in range(
            int(config["simulation"]["duration"]) - 1
        ):

            traci.simulationStep()

            current_time = (
                traci.simulation.getTime()
            )

            deliver_pending_observations(run_state, current_time)

            cvo_values = {}
            binary_cvo_values = {}
            cost_values = {}
            decision_margins = {}

            current_actions = {}
            hypothetical_actions = {}
            cost_results = {}

            expected_regret_results = {}

            # --------------------------------------------------
            # CVO VALUES
            # --------------------------------------------------

            if strategy in CVO_FAMILY:

                regret_scores = None

                if strategy == "regret":
                    regret_scores = run_state[
                        "regret_scorer"
                    ].score_normalized(
                        run_state["beliefs"],
                        current_time
                    )

                for intersection_id in INTERSECTIONS:

                    belief = run_state[
                        "beliefs"
                    ][intersection_id]

                    controller = run_state[
                        "controllers"
                    ][intersection_id]

                    current_action = controller.choose_action(belief)

                    if strategy == "age_only":
                        belief_age = float(belief.get_age(current_time))
                        max_network_age = max(
                            float(run_state["beliefs"][iid].get_age(current_time))
                            for iid in INTERSECTIONS
                        )
                        planner_score = max(
                            belief_age / max(max_network_age, 1.0),
                            1e-9,
                        )
                        hypothetical_action = ""
                        binary_cvo = None
                    elif strategy == "expected_regret":
                        from src.cvo.expected_regret import calculate_expected_regret
                        from src.ml.inference import predict_traffic_queues

                        expected_state = run_state["expected_regret_state"]
                        feature_row = expected_state["history"].build_features(
                            belief=belief,
                            current_time=current_time,
                            scenario=scenario,
                            intersection_id=intersection_id,
                            reference_strategy=expected_state["reference_strategy"],
                        )
                        forecast_frame = predict_traffic_queues(
                            feature_row,
                            expected_state["model_artifact"],
                        )
                        predicted_queues = forecast_frame.iloc[0].to_dict()
                        future_scenarios = expected_state["samplers"][
                            intersection_id
                        ].sample(
                            predicted_queues,
                            n_samples=expected_state["scenario_samples"],
                        )
                        expected_result = calculate_expected_regret(
                            current_belief=belief,
                            future_queue_scenarios=future_scenarios,
                            controller=controller,
                        )
                        expected_result["predicted_queues"] = {
                            direction: float(
                                predicted_queues[f"predicted_{direction}_queue"]
                            )
                            for direction in ("north", "south", "east", "west")
                        }
                        expected_regret_results[intersection_id] = expected_result
                        planner_score = max(
                            expected_result["expected_regret"], 0.0
                        )
                        hypothetical_action = ""
                        binary_cvo = None
                    else:
                        hypothetical_belief = (
                            run_state["hypothetical_generator"].generate(belief)
                        )
                        hypothetical_action = controller.choose_action(
                            hypothetical_belief
                        )
                        binary_cvo = calculate_cvo(
                            current_belief=belief,
                            hypothetical_belief=hypothetical_belief,
                            controller=controller,
                        )
                        planner_score = binary_cvo
                        if strategy == "regret":
                            planner_score = max(
                                regret_scores[intersection_id], 1e-9
                            )

                    decision_margin = calculate_decision_margin(belief)

                    cvo_values[intersection_id] = planner_score
                    binary_cvo_values[intersection_id] = binary_cvo
                    decision_margins[intersection_id] = decision_margin
                    current_actions[intersection_id] = current_action
                    hypothetical_actions[intersection_id] = hypothetical_action

                    if strategy not in ("expected_regret", "age_only"):
                        run_state["loggers"]["cvo"].log(
                            time=current_time,
                            intersection_id=intersection_id,
                            current_belief=belief,
                            hypothetical_belief=hypothetical_belief,
                            current_action=current_action,
                            hypothetical_action=hypothetical_action,
                            decision_margin=decision_margin,
                            cvo=binary_cvo,
                        )

                    cost_result = run_state["cost_model"].calculate(
                        compute_cost=40,
                        communication_cost=2,
                        latency_cost=80,
                        compute_reference=config["cvo"]["reference_costs"]["compute"],
                        communication_reference=config["cvo"]["reference_costs"]["communication"],
                        latency_reference=config["cvo"]["reference_costs"]["latency"],
                    )
                    cost_values[intersection_id] = cost_result["total_cost"]
                    cost_results[intersection_id] = cost_result

                if strategy == "expected_regret":
                    # Normalize by the largest regret in this five-intersection
                    # decision set. This preserves ranking without an arbitrary
                    # global scale and keeps all scores in the planner's [0, 1].
                    max_expected_regret = max(cvo_values.values(), default=0.0)
                    denominator = max(max_expected_regret, 1e-9)
                    cvo_values = {
                        intersection_id: max(score / denominator, 1e-9)
                        for intersection_id, score in cvo_values.items()
                    }

                if strategy == "regret":
                    regret_threshold = config.get(
                        "regret", {}
                    ).get("threshold", 0.0)
                    cost_values = {
                        i: regret_threshold
                        for i in INTERSECTIONS
                    }

                elif strategy == "expected_regret":
                    # Expected regret is ranked in queue-pressure units after
                    # normalization; equal per-observation costs are enforced
                    # by the shared network budget, not by the old 0.40 CVO gate.
                    cost_values = {i: 0.0 for i in INTERSECTIONS}

                elif strategy == "age_only":
                    # Age-only is a top-k ranker, not a cost-threshold policy.
                    cost_values = {i: 0.0 for i in INTERSECTIONS}

                # Capture ages before acquisitions update the beliefs. These
                # values are identical to the ages previously passed inline.
                belief_ages = {
                    i: run_state["beliefs"][i].get_age(current_time)
                    for i in INTERSECTIONS
                }
                planner_age_limit = run_state["planner"].max_belief_age
                forced_refresh_flags = {
                    i: (
                        planner_age_limit is not None
                        and belief_ages[i] >= planner_age_limit
                    )
                    for i in INTERSECTIONS
                }

                selected = (
                    run_state[
                        "planner"
                    ].select_intersections(
                        cvo_values=cvo_values,
                        cost_values=cost_values,
                        decision_margins=decision_margins,
                        belief_ages=belief_ages,
                        pending_intersections=get_pending_intersection_ids(
                            run_state
                        ),
                    )
                )

            else:

                # --------------------------------------------------
                # BASELINE REQUESTS
                # --------------------------------------------------

                requests = {}

                for intersection_id in INTERSECTIONS:

                    policy = run_state[
                        "baseline_policies"
                    ][intersection_id]

                    if strategy == "state_change":

                        probe_started = time.perf_counter()
                        probe_state = get_intersection_vehicle_counts(
                            intersection_id
                        )
                        run_state["trigger_probe_states"][intersection_id] = probe_state
                        run_state["trigger_probe_elapsed_ms"][intersection_id] = (
                            time.perf_counter() - probe_started
                        ) * 1000.0

                        temporary_belief = SimpleNamespace(
                            state=probe_state
                        )

                        requests[
                            intersection_id
                        ] = policy.should_acquire(
                            current_time=current_time,
                            belief=temporary_belief,
                            observation_history=[]
                        )

                    else:

                        requests[
                            intersection_id
                        ] = policy.should_acquire(
                            current_time=current_time,
                            belief=run_state[
                                "beliefs"
                            ][intersection_id],
                            observation_history=[]
                        )

                pending_ids = get_pending_intersection_ids(run_state)
                requests = {
                    intersection_id: (
                        request and intersection_id not in pending_ids
                    )
                    for intersection_id, request in requests.items()
                }
                forced_intersections = [
                    intersection_id
                    for intersection_id in get_baseline_forced_intersections(
                        beliefs=run_state["beliefs"],
                        current_time=current_time,
                        config=config,
                    )
                    if intersection_id not in pending_ids
                ]

                selected = (
                    run_state[
                        "budget_manager"
                    ].select_requested(
                        requests=requests,
                        forced_intersections=forced_intersections
                    )
                )

            # --------------------------------------------------
            # ACQUIRE SELECTED OBSERVATIONS
            # --------------------------------------------------

            for intersection_id in selected:

                state = (
                    get_intersection_traffic_state(
                        intersection_id
                    )
                )

                capture_or_schedule_observation(
                    run_state=run_state,
                    intersection_id=intersection_id,
                    true_state=state,
                    current_time=current_time,
                )

                # State-change reference state must
                # only update after actual acquisition.
                if strategy == "state_change":

                    run_state[
                        "baseline_policies"
                    ][intersection_id].record_acquisition(
                        run_state["trigger_probe_states"][intersection_id]
                    )

            # --------------------------------------------------
            # CONTROL ALL INTERSECTIONS
            # --------------------------------------------------

            for intersection_id in INTERSECTIONS:

                actual_belief = run_state[
                    "beliefs"
                ][intersection_id]
                controller = run_state[
                    "controllers"
                ][intersection_id]

                if belief_correction_mode in PREDICTIVE_BELIEF_MODES:
                    from src.control.predictive_belief import (
                        build_predictive_control_belief,
                    )

                    control_belief = build_predictive_control_belief(
                        actual_belief=actual_belief,
                        corrector=run_state["belief_corrector"],
                        intersection_id=intersection_id,
                        scenario=scenario,
                        current_time=current_time,
                        round_queues=(
                            belief_correction_mode == "predictive_control_rounded"
                        ),
                    )

                    actual_action = controller.choose_action(actual_belief)
                    predictive_action = controller.choose_action(control_belief)

                    run_state["loggers"]["belief_correction"].log(
                        time=current_time,
                        intersection_id=intersection_id,
                        observation_age=actual_belief.get_age(current_time),
                        prediction_used=(control_belief is not actual_belief),
                        actual_state=actual_belief.state,
                        predictive_state=control_belief.state,
                        actual_action=actual_action,
                        predictive_action=predictive_action,
                    )
                    desired_action = predictive_action
                else:
                    desired_action = controller.choose_action(actual_belief)

                actual_action = (
                    run_state[
                        "executors"
                    ][intersection_id].apply_action(
                        desired_action
                    )
                )

                run_state[
                    "loggers"
                ]["acquisition"].log(
                    time=current_time,
                    intersection_id=intersection_id,
                    policy=strategy,
                    decision=(
                        intersection_id in selected
                    ),
                    trigger_probe_calls=(
                        4 if strategy == "state_change" else 0
                    ),
                    trigger_probe_ms=run_state.get(
                        "trigger_probe_elapsed_ms", {}
                    ).get(intersection_id, 0.0),
                )

                if strategy in CVO_FAMILY:

                    run_state[
                        "loggers"
                    ]["decision"].log(
                        time=current_time,
                        intersection_id=intersection_id,
                        current_action=current_actions[
                            intersection_id
                        ],
                        hypothetical_action=hypothetical_actions[
                            intersection_id
                        ],
                        cvo=binary_cvo_values[
                            intersection_id
                        ],
                        cost_result=cost_results[
                            intersection_id
                        ],
                        planner_strategy=strategy,
                        planner_score=cvo_values[intersection_id],
                        planner_threshold=cost_values[intersection_id],
                        belief_age=belief_ages[intersection_id],
                        forced_refresh=forced_refresh_flags[intersection_id],
                        eligible_before_budget=(
                            forced_refresh_flags[intersection_id]
                            or cvo_values[intersection_id] > cost_values[intersection_id]
                        ),
                        expected_regret=(
                            expected_regret_results.get(intersection_id, {}).get("expected_regret")
                        ),
                        flip_probability=(
                            expected_regret_results.get(intersection_id, {}).get("flip_probability")
                        ),
                        mean_regret_if_flip=(
                            expected_regret_results.get(intersection_id, {}).get("mean_regret_if_flip")
                        ),
                        scenario_count=(
                            expected_regret_results.get(intersection_id, {}).get("scenario_count")
                        ),
                        predicted_queues=(
                            expected_regret_results.get(intersection_id, {}).get("predicted_queues")
                        ),
                        decision=(
                            intersection_id in selected
                        )
                    )

                traffic_state = (
                    get_intersection_traffic_state(
                        intersection_id
                    )
                )

                run_state[
                    "loggers"
                ]["traffic"].log(
                    time=current_time,
                    intersection_id=intersection_id,
                    state=traffic_state,
                    arrived_this_step=len(
                        traci.simulation.getArrivedIDList()
                    )
                )

        print()
        print("Full network simulation completed.")

    finally:

        traci.close()
        print("SUMO connection closed.")