import numpy as np
import pytest

from slac.algo import LatentPolicySafetyCriticSlac


def _formal_algo(
    *,
    formal_env_step=0,
    warmup_steps=30000,
    initial_steer_limit=0.30,
    steer_limit=0.80,
    throttle_threshold=0.30,
    throttle_cap=0.42,
):
    algo = object.__new__(LatentPolicySafetyCriticSlac)
    algo.formal_env_step = formal_env_step
    algo.formal_action_warmup_steps = warmup_steps
    algo.formal_initial_steer_limit = initial_steer_limit
    algo.formal_steer_limit = steer_limit
    algo.formal_steer_throttle_threshold = throttle_threshold
    algo.formal_steer_throttle_cap = throttle_cap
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
