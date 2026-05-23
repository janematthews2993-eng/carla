# ruff: noqa: E402
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import carla

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from gym_carla.envs.carla_env import CarlaEnv


def _base_terminal_env(collection_mode=True):
    env = object.__new__(CarlaEnv)
    env.collision_sensor = SimpleNamespace(history=[])
    env.reset_step = 1
    env.time_step = 5
    env.collection_mode = collection_mode
    env.formal_terminate_on_solid_or_offroad = False
    env._last_solid_or_offroad_active = False
    env.solid_or_offroad_consecutive_steps = 0
    env._effective_solid_or_offroad_terminal_grace_steps = 0
    env._last_route_deviation_active = False
    env.route_deviation_consecutive_steps = 0
    env._effective_route_deviation_grace_steps = 0
    env._last_route_deviation = 6.1
    env._last_offroad_active = False
    env.offroad_consecutive_steps = 0
    env._effective_offroad_terminal_grace_steps = 0
    env.formal_emergency_blocked = False
    env.empty_control_consecutive_steps = 0
    env.progress_stall_consecutive_steps = 0
    env.stuck_consecutive_steps = 0
    env.isStuck = False
    env.isIdleStuck = False
    env.stuck_terminal_grace_steps = 40
    env.dest = None
    env.max_time_episode = 999
    env.isOutOfRoute = False
    env.isOutOfLane = False
    env.isSolidOrOffroad = False
    env.terminal_reason = ""
    env.collection_low_speed_no_progress_active = False
    env.collection_stalled_consecutive_steps = 0
    env.collection_stalled_terminal_grace_steps = 24
    env.collection_solid_or_offroad_grace_steps = 3
    env.collection_offroad_grace_steps = 3
    env.collection_route_deviation_grace_steps = 2
    env.collection_boundary_recovery_hold_steps = 12
    env.collection_boundary_recovery_remaining_steps = 0
    env._last_route_progress_delta = 0.0
    return env


def _base_control_env(collection_mode=True, speed=0.0):
    env = object.__new__(CarlaEnv)
    env.action_space = SimpleNamespace(
        low=np.array([-3.0, -1.0], dtype=np.float32),
        high=np.array([3.0, 1.0], dtype=np.float32),
    )
    env.collection_mode = collection_mode
    env.brake_deadband = 0.05
    env.max_brake = 0.14
    env.applied_control = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    env.anti_stall_forced = False
    env.anti_stall_active = False
    env.min_moving_forced = False
    env.throttle_before_envelope = 0.0
    env.throttle_after_envelope = 0.0
    env.steer_safety_clamped = False
    env.steer_safety_speed_limited = False
    env.collection_low_speed_brake_suppressed = False
    env.low_speed_steps = 0
    env.adaptive_control_enabled = False
    env.front_vehicle = False
    env.anti_stall_speed = 0.65
    env.collection_recovery_min_speed_mps = 1.00
    env.collection_suppress_random_brake_when_slow = True
    env.collection_min_throttle_when_slow = 0.40
    env.collection_action_brake_cap = 0.06
    env.collection_boundary_recovery_remaining_steps = 0
    env.min_moving_throttle = 0.20
    env.anti_stall_throttle = 0.30
    env.formal_rl_disable_anti_stall = True
    env.formal_speed_limit_control_enabled = False
    env.formal_curriculum_enabled = False
    env.max_allowed_speed_mps = 0.0
    env.formal_throttle_cap = 1.0
    env.formal_max_steer = 1.0
    env.route_guided_max_steer = 0.85
    env.max_throttle_delta = 1.0
    env.max_brake_delta = 1.0
    env.max_steer_control_delta = 1.0
    env.formal_max_steer_control_delta = 1.0
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=float(speed), y=0.0, z=0.0)
    )
    env._adaptive_control_context = lambda speed: {"front_vehicle_blocked": False}
    return env


def _base_corridor_env():
    env = object.__new__(CarlaEnv)
    env.collection_mode = True
    env.collection_corridor_exploration = True
    env.collection_strict_route_active = False
    env.collection_recovery_active = False
    env.collection_boundary_recovery_remaining_steps = 0
    env.collection_progress_fraction = 0.0
    env.collection_explore_end_fraction = 0.25
    env.collection_strict_route_start_fraction = 0.70
    env.collection_corridor_lateral_offset_max_m = 1.40
    env.collection_corridor_lateral_offset_lane_fraction = 0.35
    env.collection_corridor_lookahead_jitter_m = 3.0
    env.collection_corridor_target_speed_min_mps = 3.5
    env.collection_corridor_target_speed_max_mps = 7.0
    env.collection_corridor_resample_steps = 8
    env.collection_corridor_offset_unit = 0.0
    env.collection_corridor_lookahead_delta_m = 0.0
    env.collection_corridor_target_speed_mps = 5.0
    env.collection_corridor_lateral_offset_m = 0.0
    env.collection_corridor_scale = 0.0
    env.collection_corridor_last_sample_step = -1
    env.route_guided_target_distance = 6.0
    env.pid_target_speed_mps = 5.0
    env.time_step = 0
    return env


def test_formal_route_deviation_grace_zero_terminates_same_step():
    env = _base_terminal_env(collection_mode=False)

    def refresh_violation_counters():
        env._last_route_deviation_active = True
        env.route_deviation_consecutive_steps = 1
        env._effective_route_deviation_grace_steps = 0

    env._refresh_violation_counters = refresh_violation_counters

    assert env._terminal() is True
    assert env.isOutOfRoute is True
    assert env.terminal_reason == "route_deviation"


def test_collection_route_deviation_uses_collection_grace():
    env = _base_terminal_env(collection_mode=True)

    def refresh_violation_counters():
        env._last_route_deviation_active = True
        env.route_deviation_consecutive_steps = 1
        env._effective_route_deviation_grace_steps = env.collection_route_deviation_grace_steps

    env._refresh_violation_counters = refresh_violation_counters

    assert env._terminal() is False
    assert env.terminal_reason == ""


def test_collection_boundary_sets_collection_grace_and_recovery_hold():
    env = _base_terminal_env(collection_mode=True)
    env.formal_terminate_on_solid_or_offroad = True
    env._route_deviation_exceeded = lambda: False
    env._is_off_drivable_road = lambda: False
    env._solid_or_offroad_boundary_exceeded = lambda: True

    env._refresh_violation_counters()

    assert env.solid_or_offroad_consecutive_steps == 1
    assert env._effective_solid_or_offroad_terminal_grace_steps == 3
    assert env.collection_boundary_recovery_remaining_steps == 12


def test_collection_boundary_recovery_hold_forces_recovery():
    env = _base_terminal_env(collection_mode=True)
    env.route_guided_collection = True
    env.collection_strict_route_enabled = True
    env.collection_strict_route_start_fraction = 0.70
    env.collection_progress_fraction = 0.25
    env.collection_recovery_route_deviation_m = 3.5
    env.collection_recovery_yaw_rad = 0.85
    env.collection_recovery_min_speed_mps = 1.0
    env.collection_recovery_progress_epsilon_m = 0.03
    env.collection_recovery_grace_steps = 0
    env.collection_boundary_recovery_remaining_steps = 2
    env._last_route_progress = 0.0
    env._last_route_deviation = 0.0
    env._route_progress_and_deviation = lambda location, reference_progress: (0.5, 0.2)
    env._get_state = lambda: np.array([0.0, 0.0, 2.0, 0.0], dtype=np.float32)
    env.ego = SimpleNamespace(
        get_location=lambda: SimpleNamespace(),
        get_velocity=lambda: SimpleNamespace(x=2.0, y=0.0, z=0.0),
    )

    assert env._refresh_collection_route_recovery() is True
    assert env.collection_recovery_reason == "boundary_recovery"
    assert env.collection_boundary_recovery_remaining_steps == 1


def test_collection_corridor_exploration_offsets_route_target():
    class FixedRng:
        def __init__(self):
            self.values = iter([1.0, 3.0, 7.0])

        def uniform(self, low, high):
            return next(self.values)

    env = _base_corridor_env()
    env.rng = FixedRng()

    target_distance = env._collection_effective_target_distance()
    target_speed = env._collection_effective_target_speed()
    waypoint = SimpleNamespace(
        transform=carla.Transform(
            carla.Location(x=0.0, y=0.0, z=0.0),
            carla.Rotation(yaw=0.0),
        ),
        lane_width=4.0,
    )
    offset_waypoint = env._collection_offset_route_waypoint(waypoint)

    assert env.collection_corridor_scale == pytest.approx(1.0)
    assert target_distance == pytest.approx(9.0)
    assert target_speed == pytest.approx(7.0)
    assert env.collection_corridor_lateral_offset_m == pytest.approx(1.4)
    assert offset_waypoint.transform.location.y == pytest.approx(1.4)


def test_collection_corridor_exploration_zero_in_strict_route():
    env = _base_corridor_env()
    env.collection_progress_fraction = 0.80
    env.collection_strict_route_active = True

    assert env._collection_effective_target_distance() == pytest.approx(6.0)
    assert env._collection_effective_target_speed() == pytest.approx(5.0)
    assert env.collection_corridor_scale == pytest.approx(0.0)


def test_collection_stalled_terminal_is_collection_only():
    env = _base_terminal_env(collection_mode=True)
    env.collection_low_speed_no_progress_active = True
    env.collection_stalled_consecutive_steps = 3
    env.collection_stalled_terminal_grace_steps = 2
    env._refresh_violation_counters = lambda: None

    assert env._terminal() is True
    assert env.isStuck is True
    assert env.terminal_reason == "collection_stalled"

    formal_env = _base_terminal_env(collection_mode=False)
    formal_env.collection_low_speed_no_progress_active = True
    formal_env.collection_stalled_consecutive_steps = 3
    formal_env.collection_stalled_terminal_grace_steps = 2
    formal_env._refresh_violation_counters = lambda: None

    assert formal_env._terminal() is False
    assert formal_env.terminal_reason == ""


def test_collection_low_speed_random_brake_gets_min_throttle():
    env = _base_control_env(collection_mode=True, speed=0.0)

    control = env._action_to_control(np.array([-3.0, 0.0], dtype=np.float32))

    assert control.brake == 0.0
    assert control.throttle >= env.collection_min_throttle_when_slow
    assert env.collection_low_speed_brake_suppressed is True


def test_collection_random_brake_is_capped_when_moving():
    env = _base_control_env(collection_mode=True, speed=5.0)

    control = env._action_to_control(np.array([-3.0, 0.0], dtype=np.float32))

    assert control.brake <= env.collection_action_brake_cap
    assert env.collection_low_speed_brake_suppressed is False


def test_formal_random_brake_is_not_collection_capped():
    env = _base_control_env(collection_mode=False, speed=5.0)

    control = env._action_to_control(np.array([-3.0, 0.0], dtype=np.float32))

    assert control.brake == pytest.approx(env.max_brake)


def test_collection_pid_noise_brake_is_capped():
    class FixedRng:
        def __init__(self):
            self.values = iter([-1.0, 0.0])

        def uniform(self, low, high):
            return next(self.values)

    env = _base_control_env(collection_mode=True, speed=5.0)
    env.route_guided_collection = True
    env.collection_pid_noise = True
    env.collection_strict_route_active = False
    env.collection_recovery_active = False
    env.collection_steer_noise_std = 0.0
    env.collection_accel_noise_std = 0.0
    env.collection_noise_decay_steps = 0
    env.collection_noise_step = 0
    env.collection_use_uniform_noise = True
    env.collection_accel_noise_uniform = 1.0
    env.collection_steer_noise_uniform = 1.0
    env.collection_route_guard_distance_m = 999.0
    env.collection_route_guard_yaw_rad = 999.0
    env.collection_pid_noise_brake_cap = 0.06
    env.collection_suppress_random_brake_when_slow = False
    env.rng = FixedRng()
    env.ego = SimpleNamespace(
        get_location=lambda: SimpleNamespace(),
        get_velocity=lambda: SimpleNamespace(x=5.0, y=0.0, z=0.0),
    )
    env._last_route_progress = 0.0
    env._route_progress_and_deviation = lambda location, reference_progress: (0.0, 0.0)
    env._get_state = lambda: np.array([0.0, 0.0, 5.0], dtype=np.float32)
    control = SimpleNamespace(throttle=0.4, brake=0.0, steer=0.0)

    result = env._apply_collection_pid_noise(control)

    assert result.brake == env.collection_pid_noise_brake_cap
    assert result.brake <= env.max_brake


def test_collection_pid_noise_low_speed_gets_min_throttle():
    class FixedRng:
        def __init__(self):
            self.values = iter([-1.0, 0.0])

        def uniform(self, low, high):
            return next(self.values)

    env = _base_control_env(collection_mode=True, speed=0.0)
    env.route_guided_collection = True
    env.collection_pid_noise = True
    env.collection_strict_route_active = False
    env.collection_recovery_active = False
    env.collection_steer_noise_std = 0.0
    env.collection_accel_noise_std = 0.0
    env.collection_noise_decay_steps = 0
    env.collection_noise_step = 0
    env.collection_use_uniform_noise = True
    env.collection_accel_noise_uniform = 1.0
    env.collection_steer_noise_uniform = 1.0
    env.collection_route_guard_distance_m = 999.0
    env.collection_route_guard_yaw_rad = 999.0
    env.collection_pid_noise_brake_cap = 0.06
    env.rng = FixedRng()
    env.ego = SimpleNamespace(
        get_location=lambda: SimpleNamespace(),
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
    )
    env._last_route_progress = 0.0
    env._route_progress_and_deviation = lambda location, reference_progress: (0.0, 0.0)
    env._get_state = lambda: np.array([0.0, 0.0, 0.0], dtype=np.float32)
    control = SimpleNamespace(throttle=0.2, brake=0.0, steer=0.0)

    result = env._apply_collection_pid_noise(control)

    assert result.brake == 0.0
    assert result.throttle >= env.collection_min_throttle_when_slow
    assert env.collection_low_speed_brake_suppressed is True
