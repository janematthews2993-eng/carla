import numpy as np
import pytest
import torch

from slac.algo import (
    LatentPolicySafetyCriticSlac,
    _formal_actor_lr,
    _formal_max_lagrange,
)
from slac.network.sac import (
    POLICY_LOG_STD_INIT,
    POLICY_LOG_STD_MAX,
    POLICY_LOG_STD_MIN,
    LatentGaussianPolicy,
)


class _ActionSpace:
    low = np.array([-1.0, -1.0], dtype=np.float32)
    high = np.array([1.0, 1.0], dtype=np.float32)


class _Env:
    action_space = _ActionSpace()


def test_formal_actor_lr_is_stable_fraction_of_critic_lr():
    assert _formal_actor_lr(5e-5) == pytest.approx(5e-5)


def test_formal_lagrange_cap_is_lower_for_formal_actor_path():
    assert _formal_max_lagrange(0.0, False) == pytest.approx(20.0)
    assert _formal_max_lagrange(0.45, False) == pytest.approx(4.0)
    assert _formal_max_lagrange(0.0, True) == pytest.approx(4.0)


def test_formal_policy_initial_exploration_std_is_not_collapsed():
    torch.manual_seed(0)
    policy = LatentGaussianPolicy((2,), 2, 3, hidden_units=(16,))
    feature = torch.zeros((4096, 5), dtype=torch.float32)

    with torch.no_grad():
        actions, _ = policy.sample(feature)

    assert POLICY_LOG_STD_MIN == pytest.approx(-2.00)
    assert POLICY_LOG_STD_MAX == pytest.approx(0.50)
    assert POLICY_LOG_STD_INIT == pytest.approx(-0.50)
    assert 0.35 < float(actions[:, 0].std()) < 0.60
    assert 0.35 < float(actions[:, 1].std()) < 0.60
    assert float(actions[:, 0].min()) < -0.30
    assert float(actions[:, 0].max()) > 0.30
    assert float(actions[:, 1].min()) < -0.30
    assert float(actions[:, 1].max()) > 0.30


def test_formal_actor_update_interval_delays_actor_updates():
    algo = _formal_algo(actor_update_start_steps=5000, actor_update_interval=500)

    algo.learning_steps_sac = 4999
    assert algo._should_update_actor() is False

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
    actor_update_start_steps=0,
    actor_update_interval=1,
    random_min_accel=-1.0,
    random_max_accel=1.0,
    random_steer_limit=1.0,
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
    algo.formal_action_prior_decay_start_steps = 0
    algo.formal_action_prior_decay_steps = 12000
    algo.formal_action_prior_retention_floor = 0.10
    algo.formal_action_prior_early_boost = 0.80
    algo.formal_action_prior_guard_boost = 1.00
    algo.formal_action_prior_bc_scale = 0.08
    algo.formal_replay_action_prior_early_boost = 0.50
    algo.formal_replay_action_prior_steer_weight = 0.65
    algo.formal_replay_action_prior_steer_center_weight = 0.00
    algo.formal_actor_cost_ramp_start_steps = 0
    algo.formal_actor_cost_ramp_steps = 8000
    algo.formal_actor_early_lagrange_cap = 0.75
    algo.formal_actor_final_lagrange_cap = 2.00
    algo.formal_actor_guard_lagrange_cap = 0.25
    algo.formal_adaptive_action_envelope = adaptive_action_envelope
    algo.formal_actor_update_start_steps = actor_update_start_steps
    algo.formal_actor_update_interval = actor_update_interval
    algo.formal_random_min_normalized_accel = random_min_accel
    algo.formal_random_max_normalized_accel = random_max_accel
    algo.formal_random_steer_limit = random_steer_limit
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


def test_formal_action_prior_decays_without_dominating_late_formal_updates():
    algo = _formal_algo(action_prior_weight=0.05)
    algo.formal_replay_action_prior_mse_weight = 0.12
    policy_action = torch.tensor([[0.95, 0.90]], dtype=torch.float32)
    replay_action = torch.tensor([[0.35, 0.05]], dtype=torch.float32)

    algo.learning_steps_sac = 1000
    early_loss = algo._formal_action_prior_loss(
        policy_action,
        replay_action,
        include_replay_mse=True,
    )
    algo.learning_steps_sac = 80000
    late_loss = algo._formal_action_prior_loss(
        policy_action,
        replay_action,
        include_replay_mse=True,
    )

    assert early_loss.item() > late_loss.item()
    assert early_loss.item() < late_loss.item() * 25.0


def test_formal_action_prior_uses_weak_schedule_for_bc_warmup():
    algo = _formal_algo(action_prior_weight=0.05)
    algo.formal_replay_action_prior_mse_weight = 0.12
    algo.learning_steps_sac = 1000
    policy_action = torch.tensor([[0.95, 0.90]], dtype=torch.float32)
    replay_action = torch.tensor([[0.35, 0.05]], dtype=torch.float32)

    online_loss = algo._formal_action_prior_loss(
        policy_action,
        replay_action,
        include_replay_mse=True,
        online_schedule=True,
    )
    bc_loss = algo._formal_action_prior_loss(
        policy_action,
        replay_action,
        include_replay_mse=True,
        online_schedule=False,
    )

    assert online_loss.item() > bc_loss.item()
    assert bc_loss.item() < online_loss.item() * 0.20


def test_formal_action_prior_prefers_replay_turn_over_zero_steer():
    algo = _formal_algo(action_prior_weight=0.45, steer_limit=1.0)
    algo.formal_replay_action_prior_mse_weight = 4.0
    algo.learning_steps_sac = 1000
    replay_action = torch.tensor([[0.35, 0.35]], dtype=torch.float32)
    route_turn = torch.tensor([[0.35, 0.35]], dtype=torch.float32)
    straight = torch.tensor([[0.35, 0.0]], dtype=torch.float32)

    turn_loss = algo._formal_action_prior_loss(
        route_turn,
        replay_action,
        include_replay_mse=True,
    )
    straight_loss = algo._formal_action_prior_loss(
        straight,
        replay_action,
        include_replay_mse=True,
    )

    assert turn_loss.item() < straight_loss.item()


def test_formal_action_prior_soft_penalizes_high_throttle_turn_without_clamping():
    algo = _formal_algo(action_prior_weight=0.45, steer_limit=1.0)
    algo.formal_replay_action_prior_mse_weight = 0.0
    algo.learning_steps_sac = 1000
    straight = torch.tensor([[0.35, 0.05]], dtype=torch.float32)
    high_throttle_turn = torch.tensor([[0.95, 0.90]], dtype=torch.float32)

    straight_loss = algo._formal_action_prior_loss(straight, None)
    high_turn_loss = algo._formal_action_prior_loss(high_throttle_turn, None)

    assert high_turn_loss.item() > straight_loss.item()
    shaped, info = algo._apply_formal_action_safety_np(
        np.array([0.95, 0.90], dtype=np.float32)
    )
    assert shaped[0] == pytest.approx(0.95)
    assert shaped[1] == pytest.approx(0.90)
    assert info["steer_limited"] is False
    assert info["throttle_limited"] is False


def test_formal_actor_cost_penalty_is_soft_capped_early():
    algo = _formal_algo(action_prior_weight=0.45)
    algo.cost_training_enabled = True
    algo.max_lagrange = 20.0
    algo.budget_undiscounted = 80.0
    algo.lagrange = torch.tensor([6.0])
    algo.learning_steps_sac = 1000
    c1 = torch.tensor([[500.0]], requires_grad=True)
    c2 = torch.tensor([[600.0]], requires_grad=True)

    penalty = algo._actor_cost_penalty(c1, c2)

    expected_lagrange = 0.75 + (2.00 - 0.75) * (1000 / 8000)
    assert penalty.item() == pytest.approx(expected_lagrange * 120.0)
    assert algo.last_actor_effective_lagrange == pytest.approx(expected_lagrange)
    assert algo.last_actor_cost_value == pytest.approx(120.0)


def test_formal_actor_cost_penalty_tightens_during_guard():
    algo = _formal_algo(action_prior_weight=0.45)
    algo.cost_training_enabled = True
    algo.max_lagrange = 20.0
    algo.budget_undiscounted = 80.0
    algo.lagrange = torch.tensor([6.0])
    algo.learning_steps_sac = 1000
    algo.formal_actor_health_guard_active = True
    c1 = torch.tensor([[500.0]], requires_grad=True)
    c2 = torch.tensor([[600.0]], requires_grad=True)

    penalty = algo._actor_cost_penalty(c1, c2)

    assert penalty.item() == pytest.approx(0.25 * 120.0)
    assert algo.last_actor_effective_lagrange == pytest.approx(0.25)


def test_reference_config_keeps_full_contract_action_range():
    algo = _formal_algo(initial_steer_limit=1.0, steer_limit=1.0)

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([1.0, 0.95], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(1.0)
    assert shaped[1] == pytest.approx(0.95)
    assert info["steer_limited"] is False
    assert info["throttle_limited"] is False


def test_turn_prior_threshold_does_not_limit_action_when_cap_is_full():
    algo = _formal_algo(
        initial_steer_limit=1.0,
        steer_limit=1.0,
        throttle_threshold=0.55,
        throttle_cap=1.0,
    )

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([1.0, 0.95], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(1.0)
    assert shaped[1] == pytest.approx(0.95)
    assert info["steer_limited"] is False
    assert info["throttle_limited"] is False


def test_formal_policy_action_safety_clips_actor_output_during_warmup():
    algo = _formal_algo(
        formal_env_step=0,
        warmup_steps=1000,
        initial_steer_limit=0.20,
        steer_limit=0.20,
        throttle_threshold=0.10,
        throttle_cap=0.10,
        min_start_accel=0.0,
        min_start_accel_steps=1000,
    )

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([1.0, -0.95], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(0.10)
    assert shaped[1] == pytest.approx(-0.20)
    assert info["steer_limited"] is True
    assert info["throttle_limited"] is True
    assert info["start_accel_floor_applied"] is False


def test_formal_turn_accel_cap_limits_actor_output_during_warmup():
    algo = _formal_algo(
        formal_env_step=0,
        warmup_steps=30000,
        initial_steer_limit=0.28,
        steer_limit=0.60,
        throttle_threshold=0.35,
        throttle_cap=0.45,
    )

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([1.0, 0.95], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(0.45)
    assert shaped[1] == pytest.approx(0.28)
    assert info["steer_limited"] is True
    assert info["throttle_limited"] is True


def test_formal_start_accel_floor_applies_during_startup_and_low_speed_stall():
    algo = _formal_algo(
        formal_env_step=0,
        min_start_accel=0.20,
        min_start_accel_steps=12000,
    )
    algo.last_info = {"speed_mps": 0.0, "route_progress_delta": 0.0}

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([-0.5, 0.0], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(0.20)
    assert shaped[1] == pytest.approx(0.0)
    assert info["start_accel_floor"] == pytest.approx(0.20)
    assert info["start_accel_floor_applied"] is True

    algo.last_info = {"speed_mps": 4.0, "route_progress_delta": 0.2}
    shaped, info = algo._apply_formal_action_safety_np(
        np.array([-0.5, 0.0], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(0.20)
    assert info["start_accel_floor_applied"] is True

    algo.formal_env_step = 12000
    shaped, info = algo._apply_formal_action_safety_np(
        np.array([-0.5, 0.0], dtype=np.float32)
    )

    assert shaped[0] == pytest.approx(-0.5)
    assert info["start_accel_floor_applied"] is False


def test_formal_start_accel_floor_is_normalized_raw_for_carla_accel_range():
    algo = _formal_algo(
        formal_env_step=0,
        min_start_accel=0.45,
        min_start_accel_steps=3000,
    )
    algo.action_scale = torch.tensor([3.0, 1.0])
    algo.action_bias = torch.tensor([0.0, 0.0])
    algo.action_low_np = np.array([-3.0, -1.0], dtype=np.float32)
    algo.action_high_np = np.array([3.0, 1.0], dtype=np.float32)
    algo.last_info = {"speed_mps": 0.0, "route_progress_delta": 0.0}

    shaped, info = algo._apply_formal_action_safety_np(
        np.array([-0.90, 0.0], dtype=np.float32)
    )
    scaled = algo._scale_action_np(shaped)

    assert shaped[0] == pytest.approx(0.45)
    assert scaled[0] == pytest.approx(1.35)
    assert info["start_accel_floor_raw"] == pytest.approx(0.45)
    assert info["start_accel_floor_applied"] is True


def test_formal_adaptive_action_envelope_ignores_env_context_even_if_legacy_flag_true():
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

    assert shaped[0] == pytest.approx(0.9)
    assert shaped[1] == pytest.approx(-0.8)
    assert info["adaptive_envelope_active"] is False
    assert info["adaptive_steer_limit"] == pytest.approx(1.0)
    assert info["adaptive_throttle_cap"] == pytest.approx(1.0)
    assert info["adaptive_route_error_pressure"] == pytest.approx(0.0)
    assert info["steer_limited"] is False
    assert info["throttle_limited"] is False


def test_formal_random_exploration_covers_full_action_range_smoothly(monkeypatch):
    algo = _formal_algo()
    algo.rng = np.random.default_rng(7)
    algo.random_action = np.array([0.65, 0.99], dtype=np.float32)

    def fail_smooth_sampler(self, env):
        raise AssertionError("formal random exploration uses its own bounded smoother")

    monkeypatch.setattr(
        LatentPolicySafetyCriticSlac,
        "_sample_smooth_random_action",
        fail_smooth_sampler,
    )

    actions = np.stack([algo._sample_formal_random_action(_Env()) for _ in range(2048)])

    assert np.isfinite(actions).all()
    assert np.all(actions >= _ActionSpace.low)
    assert np.all(actions <= _ActionSpace.high)
    assert float(np.min(actions[:, 0])) < -0.20
    assert float(np.max(actions[:, 0])) > 0.20
    assert float(np.min(actions[:, 1])) < -0.20
    assert float(np.max(actions[:, 1])) > 0.20
    assert float(np.max(np.abs(np.diff(actions[:, 0])))) <= 0.15 * 2 * 1.0 + 1e-6
    assert float(np.max(np.abs(np.diff(actions[:, 1])))) <= 0.15 * 2 * 1.0 + 1e-6
    assert np.std(actions[:, 0]) > 0.10
    assert np.std(actions[:, 1]) > 0.10
