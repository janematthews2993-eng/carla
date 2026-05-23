# ruff: noqa: E402
import os
import sys

import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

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
    collection_explore_end_fraction = 0.45
    collection_action_noise_start = 0.28
    collection_action_noise_end = 0.03
    collection_random_burst_prob_start = 0.08
    collection_random_burst_prob_end = 0.0
    collection_strict_route_enabled = True
    collection_strict_route_start_fraction = 0.85
    collection_min_normalized_accel = 0.12
    collection_low_speed_min_normalized_accel = 0.18
    collection_random_steer_limit = 0.50
    collection_safe_random_deviation_m = 2.00
    collection_safe_random_yaw_rad = 0.75
    collection_safe_random_min_speed_mps = 1.00
    collection_safe_random_steer_limit = 0.75
    collection_safe_action_noise_start = 0.30
    collection_safe_random_burst_prob_start = 0.10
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

    assert plan_2000["explore_steps"] == 400
    assert plan_2000["mixed_steps"] == 700
    assert plan_2000["strict_route_steps"] == 900
    assert plan_2000["strict_start_step"] == 1100
    assert plan_2000["max_extra_strict_steps"] == 1000

    assert plan_40000["explore_steps"] == 8000
    assert plan_40000["mixed_steps"] == 14000
    assert plan_40000["strict_route_steps"] == 18000
    assert plan_40000["strict_start_step"] == 22000
    assert plan_40000["max_extra_strict_steps"] == 4000

    assert plan_5000["explore_steps"] == 1000
    assert plan_5000["mixed_steps"] == 1750
    assert plan_5000["strict_route_steps"] == 2250
    assert plan_5000["strict_start_step"] == 2750
    assert plan_5000["max_extra_strict_steps"] == 1000


def test_collection_curriculum_plan_accepts_entrypoint_fractions():
    plan = make_collection_curriculum_plan(2000, 0.25, 0.50, 0.25)

    assert plan["explore_steps"] == 500
    assert plan["mixed_steps"] == 1000
    assert plan["strict_route_steps"] == 500
    assert plan["strict_start_step"] == 1500
    assert plan["strict_start_fraction"] == pytest.approx(0.75)


def test_train_env_model_exposes_collection_fraction_config():
    import train_env_model

    assert train_env_model.USER_COLLECTION_EXPLORE_FRACTION == pytest.approx(0.45)
    assert train_env_model.USER_COLLECTION_MIXED_FRACTION == pytest.approx(0.40)
    assert train_env_model.USER_COLLECTION_STRICT_ROUTE_FRACTION == pytest.approx(0.15)
    assert train_env_model.USER_RUNTIME_CONFIG["collection_explore_fraction"] == pytest.approx(
        0.45
    )
    assert train_env_model.USER_RUNTIME_CONFIG["collection_mixed_fraction"] == pytest.approx(
        0.40
    )
    assert train_env_model.USER_RUNTIME_CONFIG[
        "collection_strict_route_fraction"
    ] == pytest.approx(0.15)
    assert train_env_model.USER_COLLECTION_ROUTE_MIX_START == pytest.approx(0.00)
    assert train_env_model.USER_COLLECTION_ACTION_NOISE_START == pytest.approx(0.28)
    assert train_env_model.USER_COLLECTION_ACTION_NOISE_END == pytest.approx(0.03)
    assert train_env_model.USER_COLLECTION_RANDOM_BURST_PROB_START == pytest.approx(0.08)
    assert train_env_model.USER_COLLECTION_SAFE_RANDOM_DEVIATION_M == pytest.approx(2.00)
    assert train_env_model.USER_COLLECTION_SAFE_RANDOM_YAW_RAD == pytest.approx(0.75)
    assert train_env_model.USER_COLLECTION_SAFE_RANDOM_MIN_SPEED_MPS == pytest.approx(1.00)
    assert train_env_model.USER_COLLECTION_SAFE_RANDOM_STEER_LIMIT == pytest.approx(0.75)
    assert train_env_model.USER_COLLECTION_SAFE_ACTION_NOISE_START == pytest.approx(0.30)
    assert train_env_model.USER_COLLECTION_SAFE_RANDOM_BURST_PROB_START == pytest.approx(0.10)
    assert train_env_model.USER_COLLECTION_ACCEL_NOISE_UNIFORM == pytest.approx(0.16)
    assert train_env_model.USER_COLLECTION_STEER_NOISE_UNIFORM == pytest.approx(0.12)
    assert train_env_model.USER_COLLECTION_RECOVERY_ROUTE_DEVIATION_M == pytest.approx(2.20)
    assert train_env_model.USER_COLLECTION_RECOVERY_YAW_RAD == pytest.approx(0.75)
    assert train_env_model.USER_COLLECTION_RECOVERY_MIN_SPEED_MPS == pytest.approx(1.20)
    assert train_env_model.USER_COLLECTION_RECOVERY_PROGRESS_EPSILON_M == pytest.approx(0.06)
    assert train_env_model.USER_COLLECTION_RECOVERY_LATCH_STEPS == 12
    assert train_env_model.USER_COLLECTION_RECOVERY_THROTTLE_FLOOR == pytest.approx(0.55)
    assert train_env_model.USER_COLLECTION_STALLED_TERMINAL_GRACE_STEPS == 80
    assert train_env_model.USER_COLLECTION_MIN_THROTTLE_WHEN_SLOW == pytest.approx(0.52)
    assert train_env_model.USER_COLLECTION_MIN_NORMALIZED_ACCEL == pytest.approx(0.12)
    assert train_env_model.USER_COLLECTION_LOW_SPEED_MIN_NORMALIZED_ACCEL == pytest.approx(0.18)
    assert train_env_model.USER_COLLECTION_RANDOM_STEER_LIMIT == pytest.approx(0.50)
    assert train_env_model.USER_COLLECTION_ACTION_BRAKE_CAP == pytest.approx(0.03)
    assert train_env_model.USER_COLLECTION_PID_NOISE_BRAKE_CAP == pytest.approx(0.03)


def test_train_env_model_environment_params_apply_smooth_collection_overrides():
    import train_env_model

    params = train_env_model.USER_ENVIRONMENT_PARAMS

    assert params["collection_route_mix_start"] == pytest.approx(0.00)
    assert params["collection_action_noise_start"] == pytest.approx(0.28)
    assert params["collection_action_noise_end"] == pytest.approx(0.03)
    assert params["collection_random_burst_prob_start"] == pytest.approx(0.08)
    assert params["collection_safe_random_deviation_m"] == pytest.approx(2.00)
    assert params["collection_safe_random_yaw_rad"] == pytest.approx(0.75)
    assert params["collection_safe_random_min_speed_mps"] == pytest.approx(1.00)
    assert params["collection_safe_random_steer_limit"] == pytest.approx(0.75)
    assert params["collection_safe_action_noise_start"] == pytest.approx(0.30)
    assert params["collection_safe_random_burst_prob_start"] == pytest.approx(0.10)
    assert params["collection_accel_noise_uniform"] == pytest.approx(0.16)
    assert params["collection_steer_noise_uniform"] == pytest.approx(0.12)
    assert params["collection_recovery_route_deviation_m"] == pytest.approx(2.20)
    assert params["collection_recovery_yaw_rad"] == pytest.approx(0.75)
    assert params["collection_recovery_min_speed_mps"] == pytest.approx(1.20)
    assert params["collection_recovery_progress_epsilon_m"] == pytest.approx(0.06)
    assert params["collection_recovery_grace_steps"] == 0
    assert params["collection_recovery_latch_steps"] == 12
    assert params["collection_recovery_throttle_floor"] == pytest.approx(0.55)
    assert params["collection_stalled_terminal_grace_steps"] == 80
    assert params["collection_min_throttle_when_slow"] == pytest.approx(0.52)
    assert params["collection_min_normalized_accel"] == pytest.approx(0.12)
    assert params["collection_low_speed_min_normalized_accel"] == pytest.approx(0.18)
    assert params["collection_random_steer_limit"] == pytest.approx(0.50)
    assert params["collection_action_brake_cap"] == pytest.approx(0.03)
    assert params["collection_pid_noise_brake_cap"] == pytest.approx(0.03)
    assert params["show_pygame_window"] is False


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
    assert algo.last_collection_curriculum_info["collection_phase"] == "explore"
    assert algo.last_collection_curriculum_info["collection_route_weight"] == pytest.approx(0.00)
    assert algo.last_collection_curriculum_info["collection_action_noise_scale"] == pytest.approx(0.20)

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
    ] == pytest.approx(0.75)
    assert algo.last_collection_curriculum_info[
        "collection_random_action_steer"
    ] == pytest.approx(0.75)
    assert action[1] == pytest.approx(0.75)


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
    ] == pytest.approx(0.50)
    assert algo.last_collection_curriculum_info[
        "collection_random_action_steer"
    ] == pytest.approx(0.50)
    assert action[1] == pytest.approx(0.50)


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
    ] == pytest.approx(0.18)
    assert algo.last_collection_curriculum_info[
        "collection_low_speed_min_accel_active"
    ] is True
    assert action[0] == pytest.approx(0.18)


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
