import numpy as np
import pytest
import torch

from slac.algo import LatentPolicySafetyCriticSlac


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
    algo.action_scale = torch.ones(2)
    algo.action_bias = torch.zeros(2)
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


def test_formal_action_warmup_forces_start_accel_then_decays():
    algo = _formal_algo(
        formal_env_step=0,
        warmup_steps=30000,
        initial_steer_limit=0.12,
        min_start_accel=0.25,
        min_start_accel_steps=30000,
    )

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([-0.75, 0.50], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(0.25)
    assert shaped[1] == pytest.approx(0.12)
    assert info["start_accel_floor_applied"] is True
    assert info["steer_limited"] is True

    algo.formal_env_step = 30000
    shaped, info = algo._apply_formal_action_safety_np(
        np.array([-0.75, 0.50], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(-0.75)
    assert shaped[1] == pytest.approx(0.50)
    assert info["start_accel_floor_applied"] is False


def test_formal_start_accel_floor_uses_environment_action_units():
    algo = _formal_algo(
        formal_env_step=0,
        min_start_accel=0.45,
        min_start_accel_steps=30000,
    )
    algo.action_scale = torch.tensor([3.0, 1.0])
    algo.action_bias = torch.tensor([0.0, 0.0])

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([-0.75, 0.0], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(0.15)
    assert info["start_accel_floor"] == pytest.approx(0.45)
    assert info["start_accel_floor_raw"] == pytest.approx(0.15)
    assert info["start_accel_floor_applied"] is True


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


def test_formal_action_prior_uses_replay_when_enabled():
    algo = _formal_algo(action_prior_weight=0.05)
    policy_action = torch.zeros((1, 2), dtype=torch.float32)
    replay_action = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    loss = algo._formal_action_prior_loss(
        policy_action,
        replay_action,
        include_replay_mse=True,
    )

    assert loss.item() > 0.0


def test_formal_steer_still_respects_contract_bound():
    algo = _formal_algo()

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([1.0, 0.95], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(1.0)
    assert shaped[1] == pytest.approx(0.80)
    assert info["steer_limited"] is True
    assert info["throttle_limited"] is False
