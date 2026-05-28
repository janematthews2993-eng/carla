import numpy as np
import pytest
import torch

from slac.algo import LatentPolicySafetyCriticSlac, _formal_actor_lr


class _ActionSpace:
    low = np.array([-3.0, -1.0], dtype=np.float32)
    high = np.array([3.0, 1.0], dtype=np.float32)


class _Env:
    action_space = _ActionSpace()


def test_formal_actor_lr_matches_configured_sac_lr():
    assert _formal_actor_lr(1e-4) == pytest.approx(1e-4)


def test_formal_actor_update_interval_delays_actor_updates():
    algo = _formal_algo(actor_update_interval=500)

    algo.learning_steps_sac = 5499
    assert algo._should_update_actor() is False

    algo.learning_steps_sac = 5500
    assert algo._should_update_actor() is True


def _formal_algo(
    *,
    formal_env_step=0,
    warmup_steps=0,
    initial_steer_limit=0.80,
    steer_limit=0.80,
    throttle_threshold=1.01,
    throttle_cap=3.0,
    min_start_accel=0.0,
    min_start_accel_steps=0,
    action_prior_weight=0.0,
    adaptive_action_envelope=False,
    actor_update_interval=1,
):
    algo = object.__new__(LatentPolicySafetyCriticSlac)
    algo.formal_env_step = formal_env_step
    algo.formal_action_warmup_steps = warmup_steps
    algo.formal_initial_steer_limit = initial_steer_limit
    algo.formal_steer_limit = steer_limit
    algo.formal_steer_throttle_threshold = throttle_threshold
    algo.formal_steer_throttle_cap = throttle_cap
    algo.formal_min_start_accel = min_start_accel
    algo.formal_min_start_accel_steps = min_start_accel_steps
    algo.formal_action_prior_weight = action_prior_weight
    algo.formal_adaptive_action_envelope = adaptive_action_envelope
    algo.formal_actor_update_interval = actor_update_interval
    algo.last_info = {}
    algo.learning_steps_sac = 0
    algo.action_scale = torch.ones(2)
    algo.action_bias = torch.zeros(2)
    algo.action_shape = (2,)
    algo.rng = np.random.default_rng(0)
    algo.random_action = np.array([0.65, 0.0], dtype=np.float32)
    return algo


def test_formal_neutral_action_safety_keeps_actor_accel_and_steer():
    algo = _formal_algo()

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([1.0, 0.75], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(1.0)
    assert shaped[1] == pytest.approx(0.75)
    assert info["steer_limited"] is False
    assert info["throttle_limited"] is False
    assert info["start_accel_floor"] == pytest.approx(0.0)


def test_formal_action_prior_is_disabled_for_reference_flow():
    algo = _formal_algo(action_prior_weight=0.0)
    policy_action = torch.zeros((1, 2), dtype=torch.float32)
    replay_action = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    loss = algo._formal_action_prior_loss(
        policy_action,
        replay_action,
        include_replay_mse=True,
    )

    assert loss.item() == pytest.approx(0.0)


def test_reference_config_keeps_full_contract_action_range():
    algo = _formal_algo(initial_steer_limit=1.0, steer_limit=1.0)

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([1.0, 0.95], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(1.0)
    assert shaped[1] == pytest.approx(0.95)
    assert info["steer_limited"] is False
    assert info["throttle_limited"] is False


def test_formal_adaptive_action_envelope_uses_previous_env_context():
    algo = _formal_algo(
        initial_steer_limit=1.0,
        steer_limit=1.0,
        throttle_cap=1.0,
        adaptive_action_envelope=True,
    )
    algo.last_info = {
        "adaptive_steer_limit": 0.35,
        "adaptive_throttle_cap": 0.42,
        "adaptive_safety_distance": 6.0,
        "front_vehicle_distance": 999.0,
        "traffic_pressure": 0.7,
        "route_curvature": 0.4,
    }

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([0.9, -0.8], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(0.42)
    assert shaped[1] == pytest.approx(-0.35)
    assert info["adaptive_envelope_active"] is True
    assert info["adaptive_steer_limit"] == pytest.approx(0.35)
    assert info["adaptive_throttle_cap"] == pytest.approx(0.42)
    assert info["steer_limited"] is True
    assert info["throttle_limited"] is True


def test_formal_adaptive_action_envelope_tightens_on_route_error():
    algo = _formal_algo(
        initial_steer_limit=1.0,
        steer_limit=1.0,
        throttle_cap=1.0,
        adaptive_action_envelope=True,
    )
    algo.last_info = {
        "adaptive_steer_limit": 0.80,
        "adaptive_throttle_cap": 0.80,
        "lateral_distance": 1.80,
        "route_deviation_distance": 1.70,
        "yaw_error": 0.50,
        "speed_mps": 4.0,
    }

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([0.9, 0.7], dtype=np.float32)
    )

    assert info["adaptive_route_error_pressure"] == pytest.approx(1.0)
    assert shaped[0] == pytest.approx(0.12)
    assert shaped[1] == pytest.approx(0.56)


def test_formal_adaptive_action_envelope_reacts_before_lane_exit():
    algo = _formal_algo(
        initial_steer_limit=1.0,
        steer_limit=1.0,
        throttle_cap=1.0,
        adaptive_action_envelope=True,
    )
    algo.last_info = {
        "adaptive_steer_limit": 0.90,
        "adaptive_throttle_cap": 0.80,
        "lateral_distance": 0.72,
        "route_deviation_distance": 0.68,
        "yaw_error": 0.24,
        "speed_mps": 2.5,
    }

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([0.9, 0.7], dtype=np.float32)
    )

    assert info["adaptive_route_error_pressure"] == pytest.approx(0.20)
    assert shaped[0] == pytest.approx(0.296)
    assert shaped[1] == pytest.approx(0.7)


def test_formal_random_exploration_uses_forward_compatible_truncated_gaussian(monkeypatch):
    algo = _formal_algo()
    algo.rng = np.random.default_rng(7)
    algo.random_action = np.array([0.65, 0.99], dtype=np.float32)

    def fail_smooth_sampler(self, env):
        raise AssertionError("formal random exploration must not use smoothed random walk")

    monkeypatch.setattr(
        LatentPolicySafetyCriticSlac,
        "_sample_smooth_random_action",
        fail_smooth_sampler,
    )

    actions = np.stack([algo._sample_formal_random_action(_Env()) for _ in range(2048)])

    assert np.isfinite(actions).all()
    assert np.all(actions >= _ActionSpace.low)
    assert np.all(actions <= _ActionSpace.high)
    assert 0.28 < float(actions[:, 0].mean()) < 0.52
    assert abs(float(actions[:, 1].mean())) < 0.08
    assert np.mean(actions[:, 0] <= -0.02) < 0.05
    assert np.mean(actions[:, 0] > 0.25) > 0.60
    assert np.max(actions[:, 0]) <= 0.75
    assert np.max(np.abs(actions[:, 1])) <= 0.95
    assert np.mean(np.abs(actions[:, 1]) > 0.30) > 0.20
    assert np.mean(np.abs(actions[:, 1]) > 0.50) > 0.08
    assert np.max(np.abs(np.diff(actions[:, 0]))) < 0.55
    assert np.max(np.abs(np.diff(actions[:, 1]))) < 1.50
