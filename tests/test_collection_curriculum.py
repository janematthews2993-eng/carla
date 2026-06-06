# ruff: noqa: E402
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import envparameter as envcfg
from slac.algo import LatentPolicySafetyCriticSlac
from slac.trainer import Trainer
from envparameter import make_collection_curriculum_plan


class _ActionSpace:
    low = np.array([-1.0, -1.0], dtype=np.float32)
    high = np.array([1.0, 1.0], dtype=np.float32)
    shape = (2,)


class _CollectionEnv:
    action_space = _ActionSpace()
    collection_mode = True
    route_guided_collection = True
    collection_route_mix_start = 0.00
    collection_route_mix_end = 1.00
    collection_pure_random_fraction = 0.12
    collection_explore_end_fraction = 0.45
    collection_action_noise_start = 0.34
    collection_action_noise_end = 0.03
    collection_random_burst_prob_start = 0.12
    collection_random_burst_prob_end = 0.0
    collection_strict_route_enabled = True
    collection_strict_route_start_fraction = 0.85
    collection_min_normalized_accel = 0.16
    collection_low_speed_min_normalized_accel = 0.25
    collection_random_steer_limit = 0.65
    collection_safe_random_deviation_m = 2.00
    collection_safe_random_yaw_rad = 0.75
    collection_safe_random_min_speed_mps = 1.00
    collection_safe_random_steer_limit = 0.85
    collection_safe_action_noise_start = 0.38
    collection_safe_random_burst_prob_start = 0.16
    collection_recovery_active = False
    collection_low_speed_no_progress_active = False

    def __init__(self):
        self.collection_progress_fraction = 0.0
        self.collection_safe_random_window_active = False
        self.collection_safety_deviation_m = 0.0
        self.collection_safety_yaw_rad = 0.0
        self.collection_safety_speed_mps = 2.0
        self.collection_safety_progress_delta_m = 0.2
        self.diagnostics = {}

    def sample_route_guided_action(self):
        return np.array([0.25, 0.50], dtype=np.float32)

    def set_collection_curriculum_diagnostics(self, diagnostics):
        self.diagnostics = dict(diagnostics)


def _algo():
    algo = object.__new__(LatentPolicySafetyCriticSlac)
    algo.rng = np.random.default_rng(0)
    algo.action_shape = (2,)
    algo.random_action = np.zeros(2, dtype=np.float32)
    algo.last_collection_curriculum_info = {}
    return algo


class _HighRandomRng:
    def random(self):
        return 0.0

    def uniform(self, low, high, size):
        return np.asarray(high, dtype=np.float32)


class _LowRandomRng:
    def random(self):
        return 0.0

    def uniform(self, low, high, size):
        return np.asarray(low, dtype=np.float32)


def test_collection_curriculum_plan_scales_from_total_steps():
    plan_2000 = make_collection_curriculum_plan(2000)
    plan_40000 = make_collection_curriculum_plan(40000)
    plan_5000 = make_collection_curriculum_plan(5000)

    for total_steps, plan in (
        (2000, plan_2000),
        (40000, plan_40000),
        (5000, plan_5000),
    ):
        assert plan["total_steps"] == total_steps
        assert (
            plan["explore_steps"]
            + plan["mixed_steps"]
            + plan["strict_route_steps"]
        ) == total_steps
        assert plan["strict_start_step"] == (
            plan["explore_steps"] + plan["mixed_steps"]
        )
        assert plan["max_extra_strict_steps"] == 0


def test_collection_curriculum_plan_accepts_explicit_fractions():
    plan = make_collection_curriculum_plan(2000, 0.25, 0.50, 0.25)

    assert plan["explore_steps"] == 500
    assert plan["mixed_steps"] == 1000
    assert plan["strict_route_steps"] == 500
    assert plan["strict_start_step"] == 1500
    assert plan["strict_start_fraction"] == pytest.approx(0.75)


def test_collection_environment_config_lives_in_envparameter():
    import train_env_model

    assert not any(
        name.startswith("USER_COLLECTION_") for name in vars(train_env_model)
    )
    assert not any(
        key.startswith("collection_") for key in train_env_model.USER_RUNTIME_CONFIG
    )
    collection_fraction_sum = (
        envcfg.USER_COLLECTION_EXPLORE_FRACTION
        + envcfg.USER_COLLECTION_MIXED_FRACTION
        + envcfg.USER_COLLECTION_STRICT_ROUTE_FRACTION
    )
    assert collection_fraction_sum == pytest.approx(1.0)
    assert envcfg.USER_COLLECTION_STRICT_ROUTE_START_FRACTION == pytest.approx(
        1.0 - envcfg.USER_COLLECTION_STRICT_ROUTE_FRACTION
    )
    assert envcfg.USER_COLLECTION_ROUTE_COVERAGE_MAX_EXTRA_FRACTION == pytest.approx(
        0.00
    )
    assert envcfg.USER_COLLECTION_ROUTE_COVERAGE_MIN_EXTRA_STEPS == 0
    assert envcfg.USER_COLLECTION_PURE_RANDOM_FRACTION == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_pure_random_fraction"]
    )
    assert envcfg.USER_COLLECTION_ROUTE_MIX_START == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_route_mix_start"]
    )
    assert envcfg.USER_COLLECTION_ACTION_NOISE_START == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_action_noise_start"]
    )
    assert envcfg.USER_COLLECTION_ACTION_NOISE_END == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_action_noise_end"]
    )
    assert envcfg.USER_COLLECTION_RANDOM_BURST_PROB_START == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_random_burst_prob_start"]
    )
    assert envcfg.USER_COLLECTION_SAFE_RANDOM_DEVIATION_M == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_safe_random_deviation_m"]
    )
    assert envcfg.USER_COLLECTION_SAFE_RANDOM_YAW_RAD == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_safe_random_yaw_rad"]
    )
    assert envcfg.USER_COLLECTION_SAFE_RANDOM_MIN_SPEED_MPS == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_safe_random_min_speed_mps"]
    )
    assert envcfg.USER_COLLECTION_SAFE_RANDOM_STEER_LIMIT == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_safe_random_steer_limit"]
    )
    assert envcfg.USER_COLLECTION_SAFE_ACTION_NOISE_START == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_safe_action_noise_start"]
    )
    assert envcfg.USER_COLLECTION_SAFE_RANDOM_BURST_PROB_START == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_safe_random_burst_prob_start"]
    )
    assert envcfg.USER_COLLECTION_ACCEL_NOISE_UNIFORM == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_accel_noise_uniform"]
    )
    assert envcfg.USER_COLLECTION_STEER_NOISE_UNIFORM == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_steer_noise_uniform"]
    )
    assert envcfg.USER_COLLECTION_RECOVERY_ROUTE_DEVIATION_M == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_recovery_route_deviation_m"]
    )
    assert envcfg.USER_COLLECTION_RECOVERY_YAW_RAD == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_recovery_yaw_rad"]
    )
    assert envcfg.USER_COLLECTION_RECOVERY_MIN_SPEED_MPS == pytest.approx(1.20)
    assert envcfg.USER_COLLECTION_RECOVERY_PROGRESS_EPSILON_M == pytest.approx(0.06)
    assert envcfg.USER_COLLECTION_RECOVERY_LATCH_STEPS == (
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_recovery_latch_steps"]
    )
    assert envcfg.USER_COLLECTION_RECOVERY_THROTTLE_FLOOR == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_recovery_throttle_floor"]
    )
    assert envcfg.USER_COLLECTION_STALLED_TERMINAL_GRACE_STEPS == 40
    assert envcfg.USER_COLLECTION_MIN_THROTTLE_WHEN_SLOW == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_min_throttle_when_slow"]
    )
    assert envcfg.USER_COLLECTION_MIN_NORMALIZED_ACCEL == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_min_normalized_accel"]
    )
    assert envcfg.USER_COLLECTION_LOW_SPEED_MIN_NORMALIZED_ACCEL == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_low_speed_min_normalized_accel"]
    )
    assert envcfg.USER_COLLECTION_RANDOM_STEER_LIMIT == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_random_steer_limit"]
    )
    assert envcfg.USER_COLLECTION_ACTION_BRAKE_CAP == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_action_brake_cap"]
    )
    assert envcfg.USER_COLLECTION_PID_NOISE_BRAKE_CAP == pytest.approx(
        envcfg.make_environment_params(
            "env_model", envcfg.make_env_model_runtime_config()
        )["collection_pid_noise_brake_cap"]
    )
    env_params = envcfg.make_environment_params(
        "env_model", envcfg.make_env_model_runtime_config()
    )
    assert envcfg.USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS == (
        env_params["solid_or_offroad_terminal_grace_steps"]
    )
    assert envcfg.USER_OFFROAD_TERMINAL_GRACE_STEPS == (
        env_params["offroad_terminal_grace_steps"]
    )
    assert envcfg.USER_ROUTE_DEVIATION_GRACE_STEPS == (
        env_params["route_deviation_grace_steps"]
    )


def test_train_env_model_environment_params_apply_smooth_collection_overrides():
    import train_env_model

    params = train_env_model.USER_ENVIRONMENT_PARAMS
    expected_collection_steps = train_env_model.USER_INITIAL_COLLECTION_STEPS
    expected_learning_steps = train_env_model.USER_INITIAL_LEARNING_STEPS
    expected_num_steps = expected_collection_steps + expected_learning_steps

    assert expected_collection_steps == envcfg.USER_ENV_MODEL_INITIAL_COLLECTION_STEPS
    assert expected_learning_steps == envcfg.USER_ENV_MODEL_INITIAL_LEARNING_STEPS
    assert train_env_model.USER_NUM_EVAL_EPISODES == 3
    assert (
        train_env_model.USER_TRAIN_STEPS_PER_ITER
        == envcfg.USER_SLAC_TRAIN_STEPS_PER_ITER
    )
    assert (
        train_env_model.USER_ENV_STEPS_PER_TRAIN_STEP
        == envcfg.USER_SLAC_ENV_STEPS_PER_TRAIN_STEP
    )
    assert train_env_model.ENV_MODEL_INTERNAL_PROGRESS_STEPS == expected_num_steps
    assert train_env_model.USER_OUTPUT_ROOT == envcfg.USER_ENV_MODEL_DIR
    assert train_env_model.USER_RUNTIME_LOG_ROOT == os.path.join(
        envcfg.USER_ENV_MODEL_DIR, "runtime_logs"
    )
    assert train_env_model.USER_RUNTIME_CONFIG["output_root"] == envcfg.USER_ENV_MODEL_DIR
    assert train_env_model.USER_RUNTIME_CONFIG["runtime_log_root"] == os.path.join(
        envcfg.USER_ENV_MODEL_DIR, "runtime_logs"
    )
    assert (
        train_env_model.USER_RUNTIME_CONFIG["initial_collection_steps"]
        == expected_collection_steps
    )
    assert (
        train_env_model.USER_RUNTIME_CONFIG["initial_learning_steps"]
        == expected_learning_steps
    )
    assert train_env_model.USER_RUNTIME_CONFIG["num_steps"] == expected_num_steps
    assert (
        train_env_model.USER_ALGORITHM_CONFIG["initial_collection_steps"]
        == expected_collection_steps
    )
    assert (
        train_env_model.USER_ALGORITHM_CONFIG["initial_learning_steps"]
        == expected_learning_steps
    )
    assert train_env_model.USER_ALGORITHM_CONFIG["num_steps"] == expected_num_steps
    assert (
        train_env_model.USER_CLI_DEFAULTS["initial_collection_steps"]
        == expected_collection_steps
    )
    assert (
        train_env_model.USER_CLI_DEFAULTS["initial_learning_steps"]
        == expected_learning_steps
    )
    assert train_env_model.USER_CLI_DEFAULTS["num_steps"] == expected_num_steps
    collection_plan = envcfg.make_collection_curriculum_plan(
        train_env_model.USER_INITIAL_COLLECTION_STEPS
    )
    assert collection_plan["total_steps"] == expected_collection_steps
    assert collection_plan["max_extra_strict_steps"] == 0
    assert (
        params["minimum_spawned_npc_vehicles"]
        == envcfg.USER_MINIMUM_SPAWNED_NPC_VEHICLES
    )
    assert train_env_model.USER_CLI_DEFAULTS["training_phase"] == "env_model"
    assert train_env_model.USER_CLI_DEFAULTS["entrypoint_script"] == "train_env_model.py"
    assert (
        train_env_model.USER_CLI_DEFAULTS["training_start_mode"]
        == "restart_from_collection"
    )
    assert train_env_model.USER_ALGORITHM_CONFIG["collect_with_policy"] is False
    assert (
        train_env_model.USER_ALGORITHM_CONFIG["freeze_latent_during_formal_rl"]
        is False
    )
    assert params["collection_route_coverage_max_extra_fraction"] == pytest.approx(
        0.00
    )
    assert params["collection_route_coverage_min_extra_steps"] == 0
    assert params["collection_route_mix_start"] == pytest.approx(
        envcfg.USER_COLLECTION_ROUTE_MIX_START
    )
    assert params["collection_pure_random_fraction"] == pytest.approx(
        envcfg.USER_COLLECTION_PURE_RANDOM_FRACTION
    )
    assert params["collection_action_noise_start"] == pytest.approx(
        envcfg.USER_COLLECTION_ACTION_NOISE_START
    )
    assert params["collection_action_noise_end"] == pytest.approx(
        envcfg.USER_COLLECTION_ACTION_NOISE_END
    )
    assert params["collection_random_burst_prob_start"] == pytest.approx(
        envcfg.USER_COLLECTION_RANDOM_BURST_PROB_START
    )
    assert params["collection_safe_random_deviation_m"] == pytest.approx(
        envcfg.USER_COLLECTION_SAFE_RANDOM_DEVIATION_M
    )
    assert params["collection_safe_random_yaw_rad"] == pytest.approx(
        envcfg.USER_COLLECTION_SAFE_RANDOM_YAW_RAD
    )
    assert params["collection_safe_random_min_speed_mps"] == pytest.approx(
        envcfg.USER_COLLECTION_SAFE_RANDOM_MIN_SPEED_MPS
    )
    assert params["collection_safe_random_steer_limit"] == pytest.approx(
        envcfg.USER_COLLECTION_SAFE_RANDOM_STEER_LIMIT
    )
    assert params["collection_safe_action_noise_start"] == pytest.approx(
        envcfg.USER_COLLECTION_SAFE_ACTION_NOISE_START
    )
    assert params["collection_safe_random_burst_prob_start"] == pytest.approx(
        envcfg.USER_COLLECTION_SAFE_RANDOM_BURST_PROB_START
    )
    assert params["collection_accel_noise_uniform"] == pytest.approx(
        envcfg.USER_COLLECTION_ACCEL_NOISE_UNIFORM
    )
    assert params["collection_steer_noise_uniform"] == pytest.approx(
        envcfg.USER_COLLECTION_STEER_NOISE_UNIFORM
    )
    assert params["collection_recovery_route_deviation_m"] == pytest.approx(
        envcfg.USER_COLLECTION_RECOVERY_ROUTE_DEVIATION_M
    )
    assert params["collection_recovery_yaw_rad"] == pytest.approx(
        envcfg.USER_COLLECTION_RECOVERY_YAW_RAD
    )
    assert params["collection_recovery_min_speed_mps"] == pytest.approx(
        envcfg.USER_COLLECTION_RECOVERY_MIN_SPEED_MPS
    )
    assert params["collection_recovery_progress_epsilon_m"] == pytest.approx(
        envcfg.USER_COLLECTION_RECOVERY_PROGRESS_EPSILON_M
    )
    assert params["collection_recovery_grace_steps"] == (
        envcfg.USER_COLLECTION_RECOVERY_GRACE_STEPS
    )
    assert params["collection_recovery_latch_steps"] == (
        envcfg.USER_COLLECTION_RECOVERY_LATCH_STEPS
    )
    assert params["collection_recovery_throttle_floor"] == pytest.approx(
        envcfg.USER_COLLECTION_RECOVERY_THROTTLE_FLOOR
    )
    assert params["collection_stalled_terminal_grace_steps"] == (
        envcfg.USER_COLLECTION_STALLED_TERMINAL_GRACE_STEPS
    )
    assert params["collection_min_throttle_when_slow"] == pytest.approx(
        envcfg.USER_COLLECTION_MIN_THROTTLE_WHEN_SLOW
    )
    assert params["collection_min_normalized_accel"] == pytest.approx(
        envcfg.USER_COLLECTION_MIN_NORMALIZED_ACCEL
    )
    assert params["collection_low_speed_min_normalized_accel"] == pytest.approx(
        envcfg.USER_COLLECTION_LOW_SPEED_MIN_NORMALIZED_ACCEL
    )
    assert params["collection_random_steer_limit"] == pytest.approx(
        envcfg.USER_COLLECTION_RANDOM_STEER_LIMIT
    )
    assert params["collection_action_brake_cap"] == pytest.approx(
        envcfg.USER_COLLECTION_ACTION_BRAKE_CAP
    )
    assert params["collection_pid_noise_brake_cap"] == pytest.approx(
        envcfg.USER_COLLECTION_PID_NOISE_BRAKE_CAP
    )
    assert (
        params["solid_or_offroad_terminal_grace_steps"]
        == envcfg.USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS
    )
    assert (
        params["offroad_terminal_grace_steps"]
        == envcfg.USER_OFFROAD_TERMINAL_GRACE_STEPS
    )
    assert params["show_pygame_window"] is envcfg.USER_ENV_MODEL_SHOW_PYGAME_WINDOW


def test_entrypoint_window_params_are_locked_by_phase():
    import train_ego_rl
    import train_env_model

    runtime_window_keys = (
        "show_carla_ue4_window",
        "show_pygame_window",
        "show_opencv_display",
        "show_reward_cost_window",
    )
    envmodel_expected = envcfg.phase_visualization_params("env_model")
    formal_expected = envcfg.phase_visualization_params("formal_rl")

    def assert_same_config_value(left, right):
        if isinstance(right, bool):
            assert left is right
        elif isinstance(right, float):
            assert left == pytest.approx(right)
        else:
            assert left == right

    for key in runtime_window_keys:
        assert key not in train_env_model.USER_RUNTIME_CONFIG
        assert key not in train_ego_rl.USER_RUNTIME_CONFIG

    for key, expected in envmodel_expected.items():
        assert_same_config_value(train_env_model.USER_ENVIRONMENT_PARAMS[key], expected)
    for key in (
        "enable_display",
        "show_opencv_display",
        "show_all_visualization_pages",
        "show_formal_reward_window",
    ):
        assert train_env_model.USER_CLI_DEFAULTS[key] is envmodel_expected[key]
    assert train_env_model.USER_CLI_DEFAULTS["carla_render_offscreen"] is True

    for key, expected in formal_expected.items():
        assert_same_config_value(train_ego_rl.USER_ENVIRONMENT_PARAMS[key], expected)
    for key in (
        "enable_display",
        "show_opencv_display",
        "show_all_visualization_pages",
        "show_formal_reward_window",
    ):
        assert train_ego_rl.USER_CLI_DEFAULTS[key] is formal_expected[key]
    assert train_ego_rl.USER_CLI_DEFAULTS["carla_render_offscreen"] is True


def test_runtime_window_values_cannot_override_phase_lock():
    import train_ego_rl
    import train_env_model

    def assert_same_config_value(left, right):
        if isinstance(right, bool):
            assert left is right
        elif isinstance(right, float):
            assert left == pytest.approx(right)
        else:
            assert left == right

    cases = (
        ("env_model", train_env_model.USER_RUNTIME_CONFIG),
        ("formal_rl", train_ego_rl.USER_RUNTIME_CONFIG),
    )
    for phase, base_runtime_config in cases:
        expected = envcfg.phase_visualization_params(phase)
        runtime_config = dict(
            base_runtime_config,
            show_carla_ue4_window=not expected["show_carla_ue4_window"],
            show_pygame_window=not expected["show_pygame_window"],
            show_opencv_display=not expected["show_opencv_display"],
            show_reward_cost_window=not expected["show_formal_reward_window"],
        )

        env_params = envcfg.make_environment_params(phase, runtime_config)
        cli_defaults = envcfg.make_cli_defaults(phase, runtime_config)

        for key, value in expected.items():
            assert_same_config_value(env_params[key], value)
        for key in (
            "enable_display",
            "show_opencv_display",
            "show_all_visualization_pages",
            "show_formal_reward_window",
        ):
            assert cli_defaults[key] is expected[key]
        assert cli_defaults["carla_render_offscreen"] is (
            not (
                expected["show_carla_ue4_window"]
                or expected["show_all_visualization_pages"]
            )
        )


def test_window_cli_overrides_are_rejected():
    for option in (
        "--show-all-visualization-pages",
        "--enable-display",
        "--show-opencv-display",
        "--show-formal-reward-window",
        "--no-carla-render-offscreen",
    ):
        with pytest.raises(RuntimeError, match="CARLA 环境参数只能在 envparameter.py"):
            envcfg.reject_carla_environment_cli_overrides([option], "train_ego_rl.py")


def test_envmodel_visualization_cli_cannot_override_phase_lock():
    import train_env_model
    import train_safe_common

    parser = train_safe_common.build_parser(
        default_overrides=train_env_model.USER_CLI_DEFAULTS
    )
    args = parser.parse_args(
        [
            "--enable-display",
            "--show-opencv-display",
            "--show-formal-reward-window",
            "--no-carla-render-offscreen",
        ]
    )
    args.training_phase = train_env_model.ENV_MODEL_TRAINING_PHASE
    args.environment_params_overrides = envcfg.clone_config_value(
        train_env_model.USER_ENVIRONMENT_PARAMS
    )

    train_safe_common._apply_visualization_defaults(args)
    env_params = train_safe_common._make_env_params(args, "roundabout")
    expected = envcfg.phase_visualization_params("env_model")

    assert args.enable_display is expected["enable_display"]
    assert args.show_opencv_display is expected["show_opencv_display"]
    assert args.show_all_visualization_pages is expected["show_all_visualization_pages"]
    assert args.show_formal_reward_window is expected["show_formal_reward_window"]
    assert args.carla_render_offscreen is (not expected["show_carla_ue4_window"])
    for key, value in expected.items():
        if isinstance(value, bool):
            assert env_params[key] is value
        elif isinstance(value, float):
            assert env_params[key] == pytest.approx(value)
        else:
            assert env_params[key] == value


def test_train_env_model_rejects_envmodel_step_cli_overrides():
    import train_env_model

    locked_options = [
        "--initial_collection_steps=1",
        "--initial-collection-steps",
        "--initial_learning_steps=1",
        "--initial-learning-steps",
        "--num_steps=1",
        "--num-steps",
    ]
    for option in locked_options:
        with pytest.raises(RuntimeError, match="采集/学习步数只能修改"):
            train_env_model.reject_envmodel_step_cli_overrides([option])


def test_train_env_model_main_never_handoffs_to_formal_rl(monkeypatch):
    import train_env_model

    called = {}

    class NullRuntimeLoggingContext:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    def fake_run(argv=None):
        called["argv"] = list(argv or [])

    monkeypatch.setattr(
        train_env_model,
        "runtime_logging_context",
        NullRuntimeLoggingContext,
    )
    monkeypatch.setattr(train_env_model, "_run", fake_run)

    train_env_model.main([])

    assert called["argv"] == []
    assert not hasattr(train_env_model, "handoff_to_formal_rl_if_envmodel_complete")


def test_train_safe_common_cannot_override_collection_curriculum():
    import train_safe_common

    args = SimpleNamespace(
        environment_params_overrides=None,
        algo_config_overrides={
            "collection_explore_fraction": 0.10,
            "collection_mixed_fraction": 0.10,
            "collection_strict_route_fraction": 0.80,
            "collection_action_noise_start": 0.01,
        },
        initial_collection_steps=2000,
        initial_learning_steps=0,
        num_steps=1,
        eval_interval=1,
        record_interval=1,
        num_eval_episodes=1,
        seed=0,
        buffer_size=100,
        domain_name="carla",
        task_name="roundabout",
        enable_display=False,
        show_opencv_display=False,
        show_all_visualization_pages=False,
        carla_render_offscreen=True,
        show_formal_reward_window=False,
        play=False,
    )

    env_params = train_safe_common._make_env_params(args, "roundabout")
    config = train_safe_common._make_config(args)

    assert (
        env_params["minimum_spawned_npc_vehicles"]
        == envcfg.USER_MINIMUM_SPAWNED_NPC_VEHICLES
    )
    assert env_params["collection_explore_fraction"] == pytest.approx(
        envcfg.USER_COLLECTION_EXPLORE_FRACTION
    )
    assert env_params["collection_mixed_fraction"] == pytest.approx(
        envcfg.USER_COLLECTION_MIXED_FRACTION
    )
    assert env_params["collection_strict_route_fraction"] == pytest.approx(
        envcfg.USER_COLLECTION_STRICT_ROUTE_FRACTION
    )
    assert config["collection_curriculum_plan"]["explore_fraction"] == pytest.approx(
        envcfg.USER_COLLECTION_EXPLORE_FRACTION
    )
    assert "collection_explore_fraction" not in config
    assert "collection_action_noise_start" not in config


def test_envmodel_and_formal_rl_share_carla_signature_and_download_speed():
    import train_ego_rl
    import train_env_model

    envmodel_params = train_env_model.USER_ENVIRONMENT_PARAMS
    formal_params = train_ego_rl.USER_ENVIRONMENT_PARAMS

    assert envmodel_params["download_supervision_reward_cost"] is False
    assert envmodel_params["download_speed_match_mode"] == "physical_equivalent_mps"
    assert envmodel_params["target_speed_mps"] == pytest.approx(
        envcfg.USER_FORMAL_RL_EGO_TARGET_SPEED_MPS
    )
    assert envmodel_params["desired_speed"] == pytest.approx(
        envcfg.USER_FORMAL_RL_EGO_TARGET_SPEED_MPS
    )
    assert envmodel_params["pid_target_speed_mps"] == pytest.approx(
        envcfg.USER_FORMAL_RL_EGO_TARGET_SPEED_MPS
    )
    assert envmodel_params["cost_desired_speed_mps"] == pytest.approx(
        envcfg.USER_FORMAL_RL_COST_DESIRED_SPEED_MPS
    )
    assert envmodel_params["tm_speed_difference"] == pytest.approx(
        envcfg.USER_TM_SPEED_DIFFERENCE
    )
    assert envmodel_params["tm_target_speed_mps"] is None
    assert envmodel_params["tm_npc_ignore_lights_percentage"] == pytest.approx(
        envcfg.USER_TM_NPC_IGNORE_LIGHTS_PERCENTAGE
    )
    assert envmodel_params["tm_distance"] == pytest.approx(envcfg.USER_TM_DISTANCE)
    assert envmodel_params["formal_terminate_on_solid_or_offroad"] is False
    assert envmodel_params["formal_terminate_on_route_deviation"] is True
    assert envmodel_params["terminate_on_route_deviation"] is True
    assert envmodel_params["route_deviation_terminal_distance"] == pytest.approx(6.0)
    envcfg.validate_shared_boundary_terminal_contract(
        envmodel_params, "envmodel_params"
    )
    envcfg.validate_shared_boundary_terminal_contract(formal_params, "formal_params")
    assert envcfg.carla_environment_signature(envmodel_params) == (
        envcfg.carla_environment_signature(formal_params)
    )


def test_environment_model_context_binds_formal_params_to_envmodel_signature():
    import train_env_model

    params = envcfg.clone_config_value(train_env_model.USER_ENVIRONMENT_PARAMS)
    expected_signature = envcfg.carla_environment_signature(params)
    params["number_of_vehicles"] = 99

    envcfg.apply_environment_model_contract(
        params,
        {"environment": {"environment": {"target_speed_mps": 99.0}}},
    )
    envcfg.apply_environment_model_training_context(
        params,
        {"carla_environment_signature": expected_signature},
    )

    assert envcfg.carla_environment_signature(params) == expected_signature


def test_environment_model_context_rejects_stale_boundary_terminal_contract():
    import train_env_model

    params = envcfg.clone_config_value(train_env_model.USER_ENVIRONMENT_PARAMS)
    stale_signature = envcfg.carla_environment_signature(params)
    stale_signature["formal_terminate_on_solid_or_offroad"] = True
    stale_signature["formal_terminate_on_route_deviation"] = False
    stale_signature["route_deviation_terminal_distance"] = 10.0

    with pytest.raises(RuntimeError, match="边界终止配置必须统一来自 envparameter.py"):
        envcfg.apply_environment_model_training_context(
            params,
            {"carla_environment_signature": stale_signature},
        )


def test_collection_curriculum_weights_grow_and_actions_stay_bounded():
    env = _CollectionEnv()
    env.collection_strict_route_enabled = False
    algo = _algo()

    early = algo._sample_collection_action(env)
    early_weight = algo.last_collection_curriculum_info["collection_route_weight"]

    env.collection_progress_fraction = 1.0
    late = algo._sample_collection_action(env)
    late_weight = algo.last_collection_curriculum_info["collection_route_weight"]

    assert early_weight == pytest.approx(0.00)
    assert late_weight == pytest.approx(1.00)
    assert late_weight > early_weight
    assert float(early[0]) >= env.collection_min_normalized_accel - 1e-6
    assert np.all(early >= env.action_space.low)
    assert np.all(early <= env.action_space.high)
    assert np.all(late >= env.action_space.low)
    assert np.all(late <= env.action_space.high)
    assert abs(
        algo.last_collection_curriculum_info["collection_random_action_steer"]
    ) <= env.collection_random_steer_limit + 1e-6
    assert env.diagnostics["collection_random_weight"] == pytest.approx(0.0)


def test_collection_curriculum_piecewise_explore_mixed_strict():
    env = _CollectionEnv()
    env.collection_action_noise_start = 0.20
    env.collection_action_noise_end = 0.04
    env.collection_random_burst_prob_start = 0.04
    env.collection_random_burst_prob_end = 0.00
    algo = _algo()

    env.collection_progress_fraction = 0.0
    algo._sample_collection_action(env)
    assert algo.last_collection_curriculum_info["collection_phase"] == "pure_random"
    assert algo.last_collection_curriculum_info["collection_pure_random_active"] is True
    assert algo.last_collection_curriculum_info["collection_route_weight"] == pytest.approx(0.00)
    assert algo.last_collection_curriculum_info["collection_action_noise_scale"] == pytest.approx(0.20)

    env.collection_progress_fraction = 0.20
    algo._sample_collection_action(env)
    assert algo.last_collection_curriculum_info["collection_phase"] == "explore"
    assert algo.last_collection_curriculum_info["collection_pure_random_active"] is False
    assert algo.last_collection_curriculum_info["collection_route_weight"] > 0.0

    env.collection_progress_fraction = 0.45
    algo._sample_collection_action(env)
    assert algo.last_collection_curriculum_info["collection_phase"] == "mixed"
    assert algo.last_collection_curriculum_info["collection_route_weight"] == pytest.approx(0.20)

    env.collection_progress_fraction = 1.0
    action = algo._sample_collection_action(env)
    assert action == pytest.approx(np.array([0.25, 0.50], dtype=np.float32))
    assert algo.last_collection_curriculum_info["collection_phase"] == "strict_route"


def test_collection_curriculum_clips_random_brake_component():
    env = _CollectionEnv()
    env.collection_strict_route_enabled = False
    env.collection_route_mix_start = 0.0
    env.collection_route_mix_end = 0.0
    env.collection_action_noise_start = 0.0
    env.collection_action_noise_end = 0.0
    env.collection_random_burst_prob_start = 1.0
    env.collection_random_burst_prob_end = 1.0
    algo = _algo()
    algo.rng = _LowRandomRng()

    action = algo._sample_collection_action(env)

    assert action[0] == pytest.approx(env.collection_min_normalized_accel)
    assert action[1] == pytest.approx(-env.collection_random_steer_limit)


def test_collection_safe_window_allows_local_strong_steer():
    env = _CollectionEnv()
    env.collection_strict_route_enabled = False
    env.collection_route_mix_start = 0.0
    env.collection_route_mix_end = 0.0
    env.collection_action_noise_start = 0.0
    env.collection_action_noise_end = 0.0
    env.collection_safe_action_noise_start = 0.0
    env.collection_safe_random_window_active = True
    algo = _algo()
    algo.rng = _HighRandomRng()

    action = algo._sample_collection_action(env)

    assert algo.last_collection_curriculum_info[
        "collection_effective_random_steer_limit"
    ] == pytest.approx(0.85)
    assert algo.last_collection_curriculum_info[
        "collection_random_action_steer"
    ] == pytest.approx(0.85)
    assert action[1] == pytest.approx(0.85)


def test_collection_outside_safe_window_uses_safe_fallback_steer():
    env = _CollectionEnv()
    env.collection_strict_route_enabled = False
    env.collection_route_mix_start = 0.0
    env.collection_route_mix_end = 0.0
    env.collection_action_noise_start = 0.0
    env.collection_action_noise_end = 0.0
    env.collection_random_burst_prob_start = 1.0
    env.collection_random_burst_prob_end = 1.0
    env.collection_safe_random_window_active = False
    algo = _algo()
    algo.rng = _HighRandomRng()

    action = algo._sample_collection_action(env)

    assert algo.last_collection_curriculum_info[
        "collection_effective_random_steer_limit"
    ] == pytest.approx(0.65)
    assert algo.last_collection_curriculum_info[
        "collection_random_action_steer"
    ] == pytest.approx(0.65)
    assert action[1] == pytest.approx(0.65)


def test_collection_low_speed_raises_random_accel_floor():
    env = _CollectionEnv()
    env.collection_strict_route_enabled = False
    env.collection_route_mix_start = 0.0
    env.collection_route_mix_end = 0.0
    env.collection_action_noise_start = 0.0
    env.collection_action_noise_end = 0.0
    env.collection_random_burst_prob_start = 1.0
    env.collection_random_burst_prob_end = 1.0
    env.collection_safety_speed_mps = 0.4
    algo = _algo()
    algo.rng = _LowRandomRng()

    action = algo._sample_collection_action(env)

    assert algo.last_collection_curriculum_info[
        "collection_effective_min_normalized_accel"
    ] == pytest.approx(0.25)
    assert algo.last_collection_curriculum_info[
        "collection_low_speed_min_accel_active"
    ] is True
    assert action[0] == pytest.approx(0.25)


def test_collection_recovery_overrides_pure_random():
    env = _CollectionEnv()
    env.collection_recovery_active = True
    env.collection_progress_fraction = 0.0
    algo = _algo()
    algo.rng = _LowRandomRng()

    action = algo._sample_collection_action(env)

    assert action == pytest.approx(np.array([0.25, 0.50], dtype=np.float32))
    assert algo.last_collection_curriculum_info["collection_phase"] == "recovery"
    assert algo.last_collection_curriculum_info["collection_route_weight"] == pytest.approx(1.0)
    assert algo.last_collection_curriculum_info["collection_random_weight"] == pytest.approx(0.0)
    assert algo.last_collection_curriculum_info["collection_pure_random_active"] is False


def test_collection_curriculum_strict_route_overrides_randomness():
    env = _CollectionEnv()
    env.collection_progress_fraction = 1.0
    algo = _algo()

    action = algo._sample_collection_action(env)

    assert action == pytest.approx(np.array([0.25, 0.50], dtype=np.float32))
    assert algo.last_collection_curriculum_info["collection_phase"] == "strict_route"
    assert algo.last_collection_curriculum_info["collection_route_weight"] == pytest.approx(1.0)
    assert algo.last_collection_curriculum_info["collection_random_weight"] == pytest.approx(0.0)
    assert algo.last_collection_curriculum_info["collection_action_noise_scale"] == pytest.approx(0.0)
    assert algo.last_collection_curriculum_info["collection_strict_route_active"] is True


def test_formal_guard_rejects_collection_recovery_leak():
    with pytest.raises(RuntimeError, match="actor-only"):
        LatentPolicySafetyCriticSlac._assert_formal_collection_guards_disabled(
            {"collection_recovery_active": True}
        )


def test_collection_coverage_success_requires_strict_route_success():
    assert Trainer._strict_route_success_info(
        {"terminal_reason": "success", "collection_strict_route_active": True}
    )
    assert not Trainer._strict_route_success_info(
        {"terminal_reason": "collision", "collection_strict_route_active": True}
    )
    assert not Trainer._strict_route_success_info(
        {"terminal_reason": "success", "collection_phase": "mixed"}
    )
