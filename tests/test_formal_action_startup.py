import numpy as np
import pytest
import torch

from slac.algo import LatentPolicySafetyCriticSlac


def _formal_algo(
    *,
    formal_env_step=0,
    warmup_steps=30000,
    initial_steer_limit=0.30,
    steer_limit=0.80,
    throttle_threshold=0.30,
    throttle_cap=0.42,
    min_start_accel=0.16,
    min_start_accel_steps=15000,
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
    algo.formal_action_prior_weight = 0.35
    algo.action_scale = torch.ones(2)
    algo.action_bias = torch.zeros(2)
    return algo


def test_formal_startup_cap_allows_moving_throttle():
    algo = _formal_algo()

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([1.0, 0.95], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(0.35)
    assert shaped[0] >= 0.30
    assert shaped[1] == pytest.approx(0.30)
    assert info["start_accel_cap"] == pytest.approx(0.42)


def test_formal_turn_throttle_uses_shaped_steer_for_startup_cap():
    algo = _formal_algo(throttle_threshold=0.19)

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([1.0, 0.95], dtype=np.float32)
    )

    assert info["steer_for_throttle"] == pytest.approx(0.30)
    assert shaped[0] == pytest.approx(0.35)


def test_formal_turn_throttle_caps_only_when_shaped_steer_is_high():
    algo = _formal_algo(initial_steer_limit=0.20, throttle_threshold=0.19)

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([1.0, 0.95], dtype=np.float32)
    )

    assert info["steer_for_throttle"] == pytest.approx(0.20)
    assert shaped[0] == pytest.approx(0.35)


def test_formal_startup_floor_prevents_dead_negative_accel():
    algo = _formal_algo()

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([-0.75, 0.10], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(0.16)
    assert info["start_accel_floor"] == pytest.approx(0.16)
    assert info["start_accel_floor_applied"] is True


def test_formal_startup_floor_decays_to_zero():
    algo = _formal_algo(formal_env_step=15000)

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([-0.75, 0.10], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(-0.75)
    assert info["start_accel_floor"] == pytest.approx(0.0)
    assert info["start_accel_floor_applied"] is False


def test_formal_online_prior_can_ignore_replay_zero_action_trap():
    algo = _formal_algo()
    policy_action = torch.zeros((1, 2), dtype=torch.float32)
    replay_action = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    without_replay = algo._formal_action_prior_loss(
        policy_action,
        replay_action,
        include_replay_mse=False,
    )
    without_replay_arg = algo._formal_action_prior_loss(policy_action, None)
    with_replay = algo._formal_action_prior_loss(
        policy_action,
        replay_action,
        include_replay_mse=True,
    )

    assert without_replay.item() == pytest.approx(without_replay_arg.item())
    assert with_replay.item() > without_replay.item()
