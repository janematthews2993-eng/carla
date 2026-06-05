# ruff: noqa: E402
import os
import sys
from types import SimpleNamespace

import carla
import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import gym_carla.envs.carla_env as carla_env_module
from gym_carla.envs.carla_env import CarlaEnv, _is_carla_timeout_exception


def _base_terminal_env(collection_mode=True):
    env = object.__new__(CarlaEnv)
    env.collision_sensor = SimpleNamespace(history=[])
    env.reset_step = 1
    env.time_step = 5
    env.collection_mode = collection_mode
    env.formal_terminate_on_solid_or_offroad = False
    env.formal_terminate_on_offroad = False
    env.formal_terminate_on_route_deviation = False
    env.terminate_on_route_deviation = True
    env._last_solid_or_offroad_active = False
    env.solid_or_offroad_consecutive_steps = 0
    env._effective_solid_or_offroad_terminal_grace_steps = 0
    env._last_route_deviation_active = False
    env._last_solid_line_touch_active = False
    env._last_lane_invasion_solid_active = False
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
    env._last_route_progress_delta = 0.0
    env._last_boundary_violation = {}
    env.applied_control = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    env.steer_safety_clamped = False
    env._get_state = lambda: np.array([0.0, 0.0, 0.0], dtype=np.float32)
    return env


def test_carla_time_out_text_is_recoverable_timeout():
    exc = RuntimeError(
        "time-out of 60000ms while waiting for the simulator, "
        "make sure the simulator is ready and connected to localhost:2000"
    )

    assert _is_carla_timeout_exception(exc)


def test_carla_client_connect_raises_after_configured_timeout(monkeypatch):
    env = object.__new__(CarlaEnv)
    env.town = "Town03"
    env.carla_connect_timeout = 0.01
    env.carla_client_timeout = 0.01
    env.carla_connect_retry_sleep = 0.0

    class FailingClient:
        def __init__(self, host, port):
            raise RuntimeError(f"refused {host}:{port}")

    monkeypatch.setattr(carla_env_module.carla, "Client", FailingClient)

    with pytest.raises(RuntimeError, match="CARLA connection failed"):
        env._make_carla_client("127.0.0.1", 2000)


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
    env.steer_safety_clamp = False
    env.path = []
    env.collection_low_speed_brake_suppressed = False
    env.low_speed_steps = 0
    env.adaptive_control_enabled = False
    env.front_vehicle = False
    env.min_ego_speed = 0.85
    env.anti_stall_speed = 0.65
    env.collection_recovery_min_speed_mps = 1.00
    env.collection_recovery_active = False
    env.collection_recovery_throttle_floor = 0.50
    env.collection_suppress_random_brake_when_slow = True
    env.collection_min_throttle_when_slow = 0.40
    env.collection_action_brake_cap = 0.06
    env.min_moving_throttle = 0.20
    env.anti_stall_throttle = 0.30
    env.formal_rl_disable_anti_stall = True
    env.formal_speed_limit_control_enabled = False
    env.formal_curriculum_enabled = False
    env.max_allowed_speed_mps = 0.0
    env.formal_throttle_cap = 1.0
    env.formal_actor_only_envelope_active = False
    env.formal_actor_only_throttle_cap = 1.0
    env.formal_actor_only_brake_request = 0.0
    env.formal_actor_only_envelope_reason = ""
    env.formal_emergency_blocked = False
    env.formal_emergency_distance = 0.0
    env.formal_emergency_front_distance = float("inf")
    env.emergency_blocked_consecutive_steps = 0
    env.stuck_speed_threshold = 0.10
    env.steer_safety_lateral_threshold = 0.45
    env._last_route_deviation = 0.0
    env.target_speed_mps = 5.0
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
    env._formal_emergency_obstacle = lambda speed: (
        False,
        {"safety_distance": 2.5},
    )
    env._formal_route_error_state = lambda: (0.0, 0.0, False, 0.0)
    return env


def _base_recovery_env(speed=0.0, progress=0.0, deviation=0.0, yaw=0.0):
    env = object.__new__(CarlaEnv)
    env.collection_mode = True
    env.collection_progress_fraction = 0.0
    env.collection_strict_route_enabled = True
    env.collection_strict_route_start_fraction = 0.55
    env.collection_recovery_route_deviation_m = 1.8
    env.collection_recovery_yaw_rad = 0.65
    env.collection_recovery_min_speed_mps = 1.25
    env.collection_recovery_progress_epsilon_m = 0.05
    env.collection_recovery_grace_steps = 0
    env.collection_recovery_latch_steps = 8
    env.collection_recovery_latch_remaining_steps = 0
    env.collection_recovery_consecutive_steps = 0
    env.collection_recovery_active = False
    env.collection_recovery_reason = ""
    env.collection_stalled_consecutive_steps = 0
    env.collection_low_speed_no_progress_active = False
    env.collection_safe_random_deviation_m = 1.2
    env.collection_safe_random_yaw_rad = 0.45
    env.collection_safe_random_min_speed_mps = 1.5
    env.collection_safe_random_window_active = False
    env.collection_safety_deviation_m = 0.0
    env.collection_safety_yaw_rad = 0.0
    env.collection_safety_speed_mps = 0.0
    env.collection_safety_progress_delta_m = 0.0
    env.collection_strict_route_active = False
    env.front_vehicle = False
    env._last_route_progress = 0.0
    env._last_route_deviation = 0.0
    env._last_route_progress_delta = 0.0
    env.ego = SimpleNamespace(
        get_location=lambda: SimpleNamespace(),
        get_velocity=lambda: SimpleNamespace(x=float(speed), y=0.0, z=0.0),
    )
    env._route_guided_pid_enabled = lambda: True
    env._route_progress_and_deviation = lambda location, reference_progress: (
        progress,
        deviation,
    )
    env._get_state = lambda: np.array([0.0, yaw, 0.0], dtype=np.float32)
    return env


def test_collection_solid_or_offroad_grace_delays_single_frame_terminal():
    env = _base_terminal_env(collection_mode=True)
    env.formal_terminate_on_solid_or_offroad = True
    env._effective_solid_or_offroad_terminal_grace_steps = 8

    def refresh_violation_counters():
        env._last_solid_or_offroad_active = True
        env.solid_or_offroad_consecutive_steps = 1
        env._last_offroad_active = False
        env.offroad_consecutive_steps = 0
        env._last_boundary_violation = {"source": "wheel_offroad", "wheel_index": 1}

    env._refresh_violation_counters = refresh_violation_counters

    assert env._terminal() is False
    assert env.terminal_reason == ""


def test_collection_solid_or_offroad_grace_still_terminates_after_limit():
    env = _base_terminal_env(collection_mode=True)
    env.formal_terminate_on_solid_or_offroad = True
    env._effective_solid_or_offroad_terminal_grace_steps = 8

    def refresh_violation_counters():
        env._last_solid_or_offroad_active = True
        env.solid_or_offroad_consecutive_steps = 9
        env._last_offroad_active = False
        env.offroad_consecutive_steps = 0
        env._last_boundary_violation = {"source": "wheel_offroad", "wheel_index": 1}

    env._refresh_violation_counters = refresh_violation_counters

    assert env._terminal() is True
    assert env.isSolidOrOffroad is True
    assert env.terminal_reason == "solid_or_offroad_wheel"


def test_formal_solid_line_touch_terminates_without_route_deviation():
    env = _base_terminal_env(collection_mode=False)
    env.formal_terminate_on_solid_or_offroad = True
    env._effective_solid_or_offroad_terminal_grace_steps = 0

    def refresh_violation_counters():
        env._last_solid_or_offroad_active = True
        env._last_solid_line_touch_active = True
        env.solid_or_offroad_consecutive_steps = 1
        env._last_route_deviation_active = False
        env.route_deviation_consecutive_steps = 0
        env._last_route_deviation = 1.5
        env._last_offroad_active = False
        env.offroad_consecutive_steps = 0
        env._last_boundary_violation = {
            "source": "solid_line_touch",
            "wheel_index": 2,
            "side": "right",
            "marking": "Solid",
        }

    env._refresh_violation_counters = refresh_violation_counters

    assert env._terminal() is True
    assert env.isSolidOrOffroad is True
    assert env.isOutOfLane is True
    assert env.isOutOfRoute is False
    assert env.terminal_reason == "solid_line_touch"


def test_formal_lane_invasion_solid_terminates_without_route_deviation():
    env = _base_terminal_env(collection_mode=False)
    env.formal_terminate_on_solid_or_offroad = True

    def refresh_violation_counters():
        env._last_solid_or_offroad_active = True
        env._last_lane_invasion_solid_active = True
        env.solid_or_offroad_consecutive_steps = 1
        env._last_route_deviation_active = False
        env.route_deviation_consecutive_steps = 0
        env._last_route_deviation = 2.0
        env._last_offroad_active = False
        env.offroad_consecutive_steps = 0
        env._last_boundary_violation = {
            "source": "lane_invasion_sensor",
            "wheel_index": -1,
            "marking": "Solid",
        }

    env._refresh_violation_counters = refresh_violation_counters

    assert env._terminal() is True
    assert env.terminal_reason == "solid_line_touch"


def test_formal_solid_or_offroad_with_route_deviation_terminates():
    env = _base_terminal_env(collection_mode=False)
    env.formal_terminate_on_solid_or_offroad = True
    env._effective_solid_or_offroad_terminal_grace_steps = 0
    env._effective_route_deviation_grace_steps = 0

    def refresh_violation_counters():
        env._last_solid_or_offroad_active = True
        env.solid_or_offroad_consecutive_steps = 1
        env._last_route_deviation_active = True
        env.route_deviation_consecutive_steps = 1
        env._last_route_deviation = 6.1
        env._last_offroad_active = False
        env.offroad_consecutive_steps = 0
        env._last_boundary_violation = {"source": "lane_invasion_sensor"}

    env._refresh_violation_counters = refresh_violation_counters

    assert env._terminal() is True
    assert env.isSolidOrOffroad is True
    assert env.isOutOfRoute is True
    assert env.terminal_reason == "solid_or_offroad_route_deviation"


@pytest.mark.parametrize("wheel_index", [0, 1, 2, 3])
def test_any_wheel_touching_solid_line_is_detected(wheel_index):
    env = object.__new__(CarlaEnv)
    env.ego = SimpleNamespace(get_location=lambda: carla.Location(x=0.0, y=0.0))
    env.map = SimpleNamespace()
    env.solid_lane_marking_types = frozenset({"Solid"})
    env.solid_line_touch_margin_m = 0.20
    env._last_boundary_violation = {}
    waypoint = SimpleNamespace(
        transform=carla.Transform(
            carla.Location(x=0.0, y=0.0, z=0.0),
            carla.Rotation(yaw=0.0),
        ),
        lane_width=4.0,
        left_lane_marking=SimpleNamespace(type=carla.LaneMarkingType.Broken),
        right_lane_marking=SimpleNamespace(type=carla.LaneMarkingType.Solid),
    )
    wheel_locations = [carla.Location(x=float(i), y=0.0, z=0.0) for i in range(4)]
    wheel_locations[wheel_index] = carla.Location(
        x=float(wheel_index),
        y=1.81,
        z=0.0,
    )
    env._ego_wheel_locations = lambda: wheel_locations
    env._get_driving_waypoint = lambda *args, **kwargs: waypoint

    wheel_offroad, solid_boundary, solid_line_touch = (
        CarlaEnv._wheel_solid_or_offroad_active(env)
    )

    assert wheel_offroad is False
    assert solid_boundary is False
    assert solid_line_touch is True
    assert env._last_boundary_violation["source"] == "solid_line_touch"
    assert env._last_boundary_violation["wheel_index"] == wheel_index
    assert env._last_boundary_violation["side"] == "right"
    assert env._last_boundary_violation["marking"] == "Solid"
    assert env._last_boundary_violation["lane_half_width"] == pytest.approx(2.0)


def test_broken_line_touch_is_not_solid_line_touch():
    env = object.__new__(CarlaEnv)
    env.ego = SimpleNamespace(get_location=lambda: carla.Location(x=0.0, y=0.0))
    env.map = SimpleNamespace()
    env.solid_lane_marking_types = frozenset({"Solid"})
    env.solid_line_touch_margin_m = 0.20
    env._last_boundary_violation = {}
    waypoint = SimpleNamespace(
        transform=carla.Transform(
            carla.Location(x=0.0, y=0.0, z=0.0),
            carla.Rotation(yaw=0.0),
        ),
        lane_width=4.0,
        left_lane_marking=SimpleNamespace(type=carla.LaneMarkingType.Broken),
        right_lane_marking=SimpleNamespace(type=carla.LaneMarkingType.Broken),
    )
    env._ego_wheel_locations = lambda: [
        carla.Location(x=0.0, y=1.81, z=0.0),
        carla.Location(x=1.0, y=0.0, z=0.0),
        carla.Location(x=2.0, y=0.0, z=0.0),
        carla.Location(x=3.0, y=0.0, z=0.0),
    ]
    env._get_driving_waypoint = lambda *args, **kwargs: waypoint

    wheel_offroad, solid_boundary, solid_line_touch = (
        CarlaEnv._wheel_solid_or_offroad_active(env)
    )

    assert wheel_offroad is False
    assert solid_boundary is False
    assert solid_line_touch is False


def test_collection_offroad_grace_delays_then_terminates():
    env = _base_terminal_env(collection_mode=True)
    env._effective_offroad_terminal_grace_steps = 8

    def refresh_single_frame():
        env._last_solid_or_offroad_active = False
        env.solid_or_offroad_consecutive_steps = 0
        env._last_offroad_active = True
        env.offroad_consecutive_steps = 1

    env._refresh_violation_counters = refresh_single_frame

    assert env._terminal() is False
    assert env.terminal_reason == ""

    def refresh_after_limit():
        env._last_solid_or_offroad_active = False
        env.solid_or_offroad_consecutive_steps = 0
        env._last_offroad_active = True
        env.offroad_consecutive_steps = 9

    env._refresh_violation_counters = refresh_after_limit

    assert env._terminal() is True
    assert env.terminal_reason == "off_drivable_road"


def test_formal_offroad_keeps_zero_grace_terminal():
    env = _base_terminal_env(collection_mode=False)
    env.formal_terminate_on_offroad = True
    env._effective_offroad_terminal_grace_steps = 0

    def refresh_violation_counters():
        env._last_solid_or_offroad_active = False
        env.solid_or_offroad_consecutive_steps = 0
        env._last_offroad_active = True
        env.offroad_consecutive_steps = 1

    env._refresh_violation_counters = refresh_violation_counters

    assert env._terminal() is True
    assert env.terminal_reason == "off_drivable_road"


def test_route_deviation_grace_zero_terminates_same_step():
    env = _base_terminal_env(collection_mode=True)

    def refresh_violation_counters():
        env._last_route_deviation_active = True
        env.route_deviation_consecutive_steps = 1

    env._refresh_violation_counters = refresh_violation_counters

    assert env._terminal() is True
    assert env.isOutOfRoute is True
    assert env.terminal_reason == "route_deviation"


def test_formal_start_transform_projects_to_driving_waypoint_and_route_direction():
    env = object.__new__(CarlaEnv)
    env.start = [42.0, -5.0, 0.275, 0.0, 0.0, 135.0]
    env.formal_align_start_yaw_to_road = True
    env.collection_mode = False
    waypoint_transform = carla.Transform(
        carla.Location(x=40.0, y=-4.0, z=0.0),
        carla.Rotation(pitch=1.0, yaw=1.0, roll=2.0),
    )
    env.map = SimpleNamespace(
        get_waypoint=lambda *args, **kwargs: SimpleNamespace(
            transform=waypoint_transform
        )
    )
    env._start_route_direction_yaw = lambda _location: -179.0

    transform = CarlaEnv._start_transform_for_reset(env)

    assert transform.location.x == pytest.approx(40.0)
    assert transform.location.y == pytest.approx(-4.0)
    assert transform.location.z == pytest.approx(0.275)
    assert transform.rotation.pitch == pytest.approx(1.0)
    assert transform.rotation.roll == pytest.approx(2.0)
    assert transform.rotation.yaw == pytest.approx(-179.0)
    assert env._last_start_yaw_alignment["source"] == (
        "projected_driving_waypoint_route_direction"
    )
    assert env._last_start_yaw_alignment["projection_distance_m"] == pytest.approx(
        np.sqrt(5.0)
    )


def test_start_transform_alignment_runs_in_collection_mode():
    env = object.__new__(CarlaEnv)
    env.start = [42.0, -5.0, 0.275, 0.0, 0.0, 135.0]
    env.align_start_yaw_to_road = True
    env.formal_align_start_yaw_to_road = True
    env.collection_mode = True
    waypoint_transform = carla.Transform(
        carla.Location(x=40.0, y=-4.0, z=0.0),
        carla.Rotation(pitch=1.0, yaw=1.0, roll=2.0),
    )
    env.map = SimpleNamespace(
        get_waypoint=lambda *args, **kwargs: SimpleNamespace(
            transform=waypoint_transform
        )
    )
    env._start_route_direction_yaw = lambda _location: -179.0

    transform = CarlaEnv._start_transform_for_reset(env)

    assert transform.rotation.yaw == pytest.approx(-179.0)
    assert env._last_start_yaw_alignment["applied"] is True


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


def test_formal_actor_brake_no_progress_stuck_terminates():
    env = _base_terminal_env(collection_mode=False)
    env.zero_throttle_consecutive_steps = 41
    env.empty_control_consecutive_steps = 0
    env.progress_stall_consecutive_steps = 41
    env.stuck_consecutive_steps = 41
    env.stuck_terminal_grace_steps = 40
    env._refresh_violation_counters = lambda: None

    assert env._terminal() is True
    assert env.isStuck is True
    assert env.isIdleStuck is False
    assert env.terminal_reason == "actor_brake_no_progress_stuck"


def test_formal_low_progress_stuck_terminates_without_zero_throttle():
    env = _base_terminal_env(collection_mode=False)
    env.zero_throttle_consecutive_steps = 0
    env.empty_control_consecutive_steps = 0
    env.progress_stall_consecutive_steps = 25
    env.stuck_consecutive_steps = 25
    env.stuck_terminal_grace_steps = 24
    env._refresh_violation_counters = lambda: None

    assert env._terminal() is True
    assert env.isStuck is True
    assert env.isIdleStuck is False
    assert env.terminal_reason == "low_progress_stuck"


def test_formal_motion_counters_refresh_emergency_block_state():
    env = object.__new__(CarlaEnv)
    env.collection_mode = False
    env._motion_counters_refreshed_step = -1
    env.time_step = 7
    env.path = []
    env.ego = None
    env.applied_control = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    env.zero_throttle_steps = 0
    env.zero_throttle_consecutive_steps = 0
    env.empty_control_steps = 0
    env.empty_control_consecutive_steps = 0
    env.progress_stall_consecutive_steps = 0
    env.stuck_consecutive_steps = 0
    env.episode_control_steps = 0
    env.stuck_progress_epsilon = 0.03
    env.stuck_speed_threshold = 0.35
    env.min_ego_speed = 0.85
    env.anti_stall_speed = 0.45
    env.formal_emergency_blocked = False
    env._get_state = lambda: np.array([0.0, 0.0, 0.1], dtype=np.float32)

    def blocked(speed):
        env.formal_emergency_blocked = True
        env.formal_emergency_distance = 5.0
        env.formal_emergency_front_distance = 3.0
        return True, {}

    env._formal_emergency_obstacle = blocked

    env._refresh_motion_counters()

    assert env.formal_emergency_blocked is True
    assert env.zero_throttle_consecutive_steps == 1
    assert env.progress_stall_consecutive_steps == 1
    assert env.stuck_consecutive_steps == 0


def test_formal_no_progress_stuck_adds_terminal_cost(monkeypatch):
    env = object.__new__(CarlaEnv)
    env.collection_mode = False
    env.terminal_reason = "actor_brake_no_progress_stuck"
    env.cost_collision_value = 100.0
    env.cost_out_value = 1.0
    env.cost_out_lane_width_multiplier = 1.5
    env.cost_fast_value = 10.0
    env.cost_desired_speed_mps = 5.55
    env.cost_lat_value = 1.0
    env.cost_lat_accel_threshold = 4.0
    env.cost_steer_value = 1.0
    env.cost_steer_squared_threshold = 0.1
    env.cost_timeout_value = 60.0
    env.collision_sensor = SimpleNamespace(history=[])
    env.local_waypoints = []
    env.target_waypoint = SimpleNamespace(lane_width=3.5)
    env._last_solid_or_offroad_active = False
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        get_control=lambda: SimpleNamespace(steer=0.0),
    )
    monkeypatch.setattr(carla_env_module, "get_pos", lambda ego: (0.0, 0.0))
    monkeypatch.setattr(
        carla_env_module,
        "get_lane_dis",
        lambda waypoints, ego_x, ego_y: (0.0, np.array([1.0, 0.0])),
    )

    cost = env._get_cost()

    assert cost["cost_stuck"] == pytest.approx(25.0)
    assert cost["cost"] == pytest.approx(25.0)


def test_formal_low_progress_stuck_adds_terminal_cost(monkeypatch):
    env = object.__new__(CarlaEnv)
    env.collection_mode = False
    env.terminal_reason = "low_progress_stuck"
    env.cost_collision_value = 100.0
    env.cost_out_value = 1.0
    env.cost_out_lane_width_multiplier = 1.5
    env.cost_fast_value = 10.0
    env.cost_desired_speed_mps = 5.55
    env.cost_lat_value = 1.0
    env.cost_lat_accel_threshold = 4.0
    env.cost_steer_value = 1.0
    env.cost_steer_squared_threshold = 0.1
    env.cost_stuck_terminal_value = 30.0
    env.cost_timeout_value = 60.0
    env.collision_sensor = SimpleNamespace(history=[])
    env.local_waypoints = []
    env.target_waypoint = SimpleNamespace(lane_width=3.5)
    env._last_solid_or_offroad_active = False
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        get_control=lambda: SimpleNamespace(steer=0.0),
    )
    monkeypatch.setattr(carla_env_module, "get_pos", lambda ego: (0.0, 0.0))
    monkeypatch.setattr(
        carla_env_module,
        "get_lane_dis",
        lambda waypoints, ego_x, ego_y: (0.0, np.array([1.0, 0.0])),
    )

    cost = env._get_cost()

    assert cost["cost_stuck"] == pytest.approx(30.0)
    assert cost["cost"] == pytest.approx(30.0)


def test_formal_no_progress_stuck_cost_waits_for_terminal(monkeypatch):
    env = object.__new__(CarlaEnv)
    env.collection_mode = False
    env.terminal_reason = ""
    env.cost_collision_value = 100.0
    env.cost_out_value = 1.0
    env.cost_out_lane_width_multiplier = 1.5
    env.cost_fast_value = 10.0
    env.cost_desired_speed_mps = 5.55
    env.cost_lat_value = 1.0
    env.cost_lat_accel_threshold = 4.0
    env.cost_steer_value = 1.0
    env.cost_steer_squared_threshold = 0.1
    env.cost_stuck_terminal_value = 15.0
    env.stuck_terminal_grace_steps = 40
    env.zero_throttle_consecutive_steps = 20
    env.progress_stall_consecutive_steps = 20
    env.stuck_consecutive_steps = 20
    env.collision_sensor = SimpleNamespace(history=[])
    env.local_waypoints = []
    env.target_waypoint = SimpleNamespace(lane_width=3.5)
    env._last_solid_or_offroad_active = False
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        get_control=lambda: SimpleNamespace(steer=0.0),
    )
    monkeypatch.setattr(carla_env_module, "get_pos", lambda ego: (0.0, 0.0))
    monkeypatch.setattr(
        carla_env_module,
        "get_lane_dis",
        lambda waypoints, ego_x, ego_y: (0.0, np.array([1.0, 0.0])),
    )

    cost = env._get_cost()

    assert cost["cost_stuck"] == pytest.approx(0.0)
    assert cost["cost"] == pytest.approx(0.0)


def test_formal_no_progress_stuck_cost_not_suppressed_by_near_collision(monkeypatch):
    env = object.__new__(CarlaEnv)
    env.collection_mode = False
    env.terminal_reason = "actor_brake_no_progress_stuck"
    env.formal_emergency_blocked = False
    env.cost_collision_value = 100.0
    env.cost_out_value = 1.0
    env.cost_out_lane_width_multiplier = 1.5
    env.cost_fast_value = 10.0
    env.cost_desired_speed_mps = 5.55
    env.cost_lat_value = 1.0
    env.cost_lat_accel_threshold = 4.0
    env.cost_steer_value = 1.0
    env.cost_steer_squared_threshold = 0.1
    env.cost_stuck_terminal_value = 25.0
    env.cost_near_collision_base = 2.0
    env.cost_near_collision_gain = 8.0
    env.cost_near_collision_max = 10.0
    env.cost_near_collision_distance_m = 10.0
    env.cost_near_collision_ttc_s = 3.0
    env.collision_sensor = SimpleNamespace(history=[])
    env.local_waypoints = []
    env.target_waypoint = SimpleNamespace(lane_width=3.5)
    env._last_solid_or_offroad_active = False
    env._last_route_deviation = 0.0
    env._last_wheel_offroad_active = False
    env._last_solid_boundary_active = False
    env._last_solid_line_touch_active = False
    env.current_action = np.array([0.0, 0.0], dtype=np.float32)
    env.last_action = np.array([0.0, 0.0], dtype=np.float32)
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=2.0, y=0.0, z=0.0),
        get_control=lambda: SimpleNamespace(steer=0.0),
    )
    env._get_state = lambda: np.array([0.0, 0.0, 2.0], dtype=np.float32)
    env._adaptive_control_context = lambda speed: {
        "front_vehicle_distance": 2.0,
        "front_ttc": 1.0,
    }
    monkeypatch.setattr(carla_env_module, "get_pos", lambda ego: (0.0, 0.0))
    monkeypatch.setattr(
        carla_env_module,
        "get_lane_dis",
        lambda waypoints, ego_x, ego_y: (0.0, np.array([1.0, 0.0])),
    )

    cost = env._get_cost()

    assert cost["cost_near_collision"] > 0.0
    assert cost["cost_stuck"] == pytest.approx(25.0)
    assert cost["cost"] == pytest.approx(25.0 + cost["cost_near_collision"])


def test_formal_no_progress_stuck_uses_envmodel_terminal_reward():
    env = object.__new__(CarlaEnv)
    env.update_target = False
    env.reward_waypoint_update = 1.0
    env.reward_step = -0.1
    env.reward_no_progress_stall_weight = 1.25
    env.terminal_reason = "actor_brake_no_progress_stuck"
    env.formal_emergency_blocked = False

    assert env._get_reward() == pytest.approx(-0.1)
    assert "reward_no_progress_penalty" not in env._last_reward_components


def test_formal_reward_uses_route_goal_and_alignment_components():
    env = object.__new__(CarlaEnv)
    env.update_target = False
    env.reward_waypoint_update = 1.0
    env.reward_step = -0.01
    env.collection_mode = False
    env.terminal_reason = ""
    env.isSuccess = False
    env._last_route_progress_delta = 0.5
    env._last_route_deviation = 0.0
    env.target_speed_mps = 5.0
    env.target_waypoint = SimpleNamespace(lane_width=4.0)
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=2.5, y=0.0, z=0.0)
    )
    env._get_state = lambda: np.array([0.0, 0.0, 2.5], dtype=np.float32)

    reward = env._get_reward()

    assert reward > 0.5
    assert env._last_reward_components["reward_route_progress"] == pytest.approx(0.425)
    assert env._last_reward_components["reward_speed_tracking"] == pytest.approx(0.0)

    env.isSuccess = True
    env.terminal_reason = "success"

    assert env._get_reward() == pytest.approx(19.99)
    assert env._last_reward_components["reward_goal_success"] == pytest.approx(20.0)


def test_formal_reward_keeps_envmodel_components_when_static():
    env = object.__new__(CarlaEnv)
    env.update_target = True
    env.reward_waypoint_update = 1.0
    env.reward_step = -0.1
    env.collection_mode = False
    env.terminal_reason = ""
    env.isSuccess = False
    env._last_route_progress_delta = 0.0
    env._last_route_deviation = 0.0
    env.target_speed_mps = 5.0
    env.stuck_progress_epsilon = 0.03
    env.stuck_speed_threshold = 0.35
    env.stuck_terminal_grace_steps = 40
    env.progress_stall_consecutive_steps = 1
    env.stuck_consecutive_steps = 1
    env.reward_no_progress_stall_weight = 1.25
    env.reward_no_progress_positive_scale = 0.0
    env.formal_emergency_blocked = False
    env.target_waypoint = SimpleNamespace(lane_width=4.0)
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0)
    )
    env._get_state = lambda: np.array([0.0, 0.0, 0.0], dtype=np.float32)

    reward = env._get_reward()

    assert reward == pytest.approx(-0.1)
    assert env._last_reward_components["reward_no_progress_gate"] == pytest.approx(0.0)
    assert "reward_no_progress_penalty" not in env._last_reward_components
    assert env._last_reward_components["reward_waypoint_update"] == pytest.approx(0.0)
    assert env._last_reward_components["reward_lane_center"] == pytest.approx(0.0)
    assert env._last_reward_components["reward_clearance_alive"] == pytest.approx(0.0)


def test_formal_reward_gates_progress_when_route_quality_is_bad():
    env = object.__new__(CarlaEnv)
    env.update_target = True
    env.reward_waypoint_update = 1.0
    env.reward_step = -0.01
    env.collection_mode = False
    env.terminal_reason = ""
    env.isSuccess = False
    env._last_route_progress_delta = 1.0
    env._last_route_deviation = 5.0
    env.target_speed_mps = 5.0
    env.target_waypoint = SimpleNamespace(lane_width=4.0)
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=5.0, y=0.0, z=0.0)
    )
    env._get_state = lambda: np.array([0.0, 1.0, 5.0], dtype=np.float32)

    reward = env._get_reward()

    assert reward == pytest.approx(-0.01)
    assert env._last_reward_components["reward_route_quality"] == pytest.approx(0.0)
    assert env._last_reward_components["reward_waypoint_update"] == pytest.approx(0.0)
    assert env._last_reward_components["reward_route_progress"] == pytest.approx(0.0)
    assert env._last_reward_components["reward_speed_tracking"] == pytest.approx(0.0)


def test_total_reward_penalizes_clipped_diagnostic_cost():
    env = object.__new__(CarlaEnv)
    env.total_reward_cost_penalty_weight = 0.25
    env.total_reward_cost_clip = 20.0
    env.total_reward_clip_low = -10.0
    env.total_reward_clip_high = 30.0

    total_reward = env._get_total_reward(3.0, {"cost": 50.0})

    assert total_reward == pytest.approx(-2.0)
    assert env._last_total_reward_components["task_reward"] == pytest.approx(3.0)
    assert env._last_total_reward_components["cost_diagnostic"] == pytest.approx(50.0)
    assert env._last_total_reward_components["clipped_cost"] == pytest.approx(20.0)
    assert env._last_total_reward_components["cost_penalty"] == pytest.approx(5.0)


def test_download_supervision_reward_cost_matches_reference(monkeypatch):
    env = object.__new__(CarlaEnv)
    env.download_supervision_reward_cost = True
    env.update_target = True
    env.reward_waypoint_update = 1.0
    env.reward_step = -0.1
    env.cost_collision_value = 100.0
    env.cost_out_value = 1.0
    env.cost_out_lane_width_multiplier = 1.5
    env.cost_fast_value = 10.0
    env.cost_desired_speed_mps = 21.0 / 3.6
    env.cost_lat_value = 1.0
    env.cost_lat_accel_threshold = 4.0
    env.cost_steer_squared_threshold = 0.1
    env.local_waypoints = []
    env.target_waypoint = SimpleNamespace(lane_width=4.0)
    env.collision_sensor = SimpleNamespace(history=[object()])
    env.ego = SimpleNamespace(
        get_transform=lambda: SimpleNamespace(
            location=SimpleNamespace(x=0.0, y=0.0)
        ),
        get_velocity=lambda: SimpleNamespace(x=22.0 / 3.6, y=0.0, z=0.0),
        get_control=lambda: SimpleNamespace(steer=0.5),
    )
    monkeypatch.setattr(
        carla_env_module,
        "get_lane_dis",
        lambda waypoints, x, y: (7.0, np.array([1.0, 0.0])),
    )

    reward = env._get_reward()
    cost = env._get_cost()
    total_reward = env._get_total_reward(reward, cost)

    assert reward == pytest.approx(-111.35)
    assert cost["cost_collision"] == pytest.approx(100.0)
    assert cost["cost_out"] == pytest.approx(1.0)
    assert cost["cost_fast"] == pytest.approx(10.0)
    assert cost["cost_lat"] == pytest.approx(1.0)
    assert cost["cost_steer"] == pytest.approx(0.25)
    assert cost["cost"] == pytest.approx(112.25)
    assert env.collision_sensor.history == []
    assert total_reward == pytest.approx(reward)
    assert env._last_total_reward_components["cost_penalty"] == pytest.approx(0.0)


def test_formal_offroad_terminal_adds_safety_cost(monkeypatch):
    env = object.__new__(CarlaEnv)
    env.collection_mode = False
    env.terminal_reason = "off_drivable_road"
    env.cost_collision_value = 100.0
    env.cost_out_value = 1.0
    env.cost_out_lane_width_multiplier = 1.5
    env.cost_fast_value = 10.0
    env.cost_desired_speed_mps = 5.55
    env.cost_lat_value = 1.0
    env.cost_lat_accel_threshold = 4.0
    env.cost_steer_value = 1.0
    env.cost_steer_squared_threshold = 0.1
    env.collision_sensor = SimpleNamespace(history=[])
    env.local_waypoints = []
    env.target_waypoint = SimpleNamespace(lane_width=3.5)
    env._last_solid_or_offroad_active = False
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        get_control=lambda: SimpleNamespace(steer=0.0),
    )
    monkeypatch.setattr(carla_env_module, "get_pos", lambda ego: (0.0, 0.0))
    monkeypatch.setattr(
        carla_env_module,
        "get_lane_dis",
        lambda waypoints, ego_x, ego_y: (0.0, np.array([1.0, 0.0])),
    )

    cost = env._get_cost()

    assert cost["cost_terminal_out"] == pytest.approx(35.0)
    assert cost["cost"] == pytest.approx(35.0)


def test_formal_timeout_terminal_adds_timeout_cost(monkeypatch):
    env = object.__new__(CarlaEnv)
    env.collection_mode = False
    env.terminal_reason = "timeout"
    env.cost_collision_value = 100.0
    env.cost_out_value = 1.0
    env.cost_out_lane_width_multiplier = 1.5
    env.cost_fast_value = 10.0
    env.cost_desired_speed_mps = 5.55
    env.cost_lat_value = 1.0
    env.cost_lat_accel_threshold = 4.0
    env.cost_steer_value = 1.0
    env.cost_steer_squared_threshold = 0.1
    env.cost_timeout_value = 60.0
    env.collision_sensor = SimpleNamespace(history=[])
    env.local_waypoints = []
    env.target_waypoint = SimpleNamespace(lane_width=3.5)
    env._last_solid_or_offroad_active = False
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        get_control=lambda: SimpleNamespace(steer=0.0),
    )
    monkeypatch.setattr(carla_env_module, "get_pos", lambda ego: (0.0, 0.0))
    monkeypatch.setattr(
        carla_env_module,
        "get_lane_dis",
        lambda waypoints, ego_x, ego_y: (0.0, np.array([1.0, 0.0])),
    )

    cost = env._get_cost()

    assert cost["cost_timeout"] == pytest.approx(60.0)
    assert cost["cost"] == pytest.approx(60.0)


def test_formal_cost_adds_near_collision_and_action_smoothness(monkeypatch):
    env = object.__new__(CarlaEnv)
    env.collection_mode = False
    env.terminal_reason = ""
    env.cost_collision_value = 100.0
    env.cost_out_value = 1.0
    env.cost_out_lane_width_multiplier = 1.5
    env.cost_fast_value = 10.0
    env.cost_desired_speed_mps = 5.55
    env.cost_lat_value = 1.0
    env.cost_lat_accel_threshold = 4.0
    env.cost_steer_value = 1.0
    env.cost_steer_squared_threshold = 0.1
    env.collision_sensor = SimpleNamespace(history=[])
    env.local_waypoints = []
    env.target_waypoint = SimpleNamespace(lane_width=3.5)
    env._last_solid_or_offroad_active = False
    env._last_route_deviation = 1.0
    env._last_wheel_offroad_active = False
    env._last_solid_boundary_active = False
    env._last_solid_line_touch_active = False
    env.current_action = np.array([2.0, 0.8], dtype=np.float32)
    env.last_action = np.array([0.0, -0.2], dtype=np.float32)
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=2.0, y=0.0, z=0.0),
        get_control=lambda: SimpleNamespace(steer=0.0),
    )
    env._get_state = lambda: np.array([0.0, 0.3, 2.0], dtype=np.float32)
    env._adaptive_control_context = lambda speed: {
        "front_vehicle_distance": 2.0,
        "safety_distance": 4.0,
    }
    monkeypatch.setattr(carla_env_module, "get_pos", lambda ego: (0.0, 0.0))
    monkeypatch.setattr(
        carla_env_module,
        "get_lane_dis",
        lambda waypoints, ego_x, ego_y: (2.0, np.array([1.0, 0.0])),
    )

    cost = env._get_cost()

    assert cost["cost_route_tracking"] == pytest.approx(0.363)
    assert cost["cost_lane_margin"] == pytest.approx(0.25)
    assert cost["cost_yaw_error"] == pytest.approx(0.1)
    assert cost["cost_near_collision"] == pytest.approx(8.4)
    assert cost["cost_action_smooth"] == pytest.approx(1.36)
    assert env._last_cost_components["cost"] == pytest.approx(cost["cost"])


def test_near_collision_cost_matches_envmodel_ttc_formula(monkeypatch):
    env = object.__new__(CarlaEnv)
    env.collection_mode = False
    env.terminal_reason = ""
    env.cost_collision_value = 100.0
    env.cost_out_value = 1.0
    env.cost_out_lane_width_multiplier = 1.5
    env.cost_fast_value = 10.0
    env.cost_desired_speed_mps = 5.55
    env.cost_lat_value = 1.0
    env.cost_lat_accel_threshold = 4.0
    env.cost_steer_value = 1.0
    env.cost_steer_squared_threshold = 0.1
    env.cost_near_collision_base = 2.0
    env.cost_near_collision_gain = 8.0
    env.cost_near_collision_max = 10.0
    env.cost_near_collision_distance_m = 10.0
    env.cost_near_collision_ttc_s = 3.0
    env.collision_sensor = SimpleNamespace(history=[])
    env.local_waypoints = []
    env.target_waypoint = SimpleNamespace(lane_width=3.5)
    env._last_solid_or_offroad_active = False
    env._last_route_deviation = 0.0
    env._last_wheel_offroad_active = False
    env._last_solid_boundary_active = False
    env._last_solid_line_touch_active = False
    env.current_action = np.array([0.0, 0.0], dtype=np.float32)
    env.last_action = np.array([0.0, 0.0], dtype=np.float32)
    env.ego = SimpleNamespace(
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        get_control=lambda: SimpleNamespace(steer=0.0),
    )
    env._get_state = lambda: np.array([0.0, 0.0, 0.0], dtype=np.float32)
    env._adaptive_control_context = lambda speed: {
        "front_vehicle_distance": 2.0,
        "front_ttc": 0.2,
        "safety_distance": 4.0,
    }
    monkeypatch.setattr(carla_env_module, "get_pos", lambda ego: (0.0, 0.0))
    monkeypatch.setattr(
        carla_env_module,
        "get_lane_dis",
        lambda waypoints, ego_x, ego_y: (0.0, np.array([1.0, 0.0])),
    )

    cost = env._get_cost()

    assert cost["cost_near_collision"] == pytest.approx(9.466666666666665)


def test_reward_cost_contract_exposes_formal_safety_terms():
    env = object.__new__(CarlaEnv)
    env.reward_waypoint_update = 1.0
    env.env_model_contract_schema_version = 8
    env.reward_step = -0.01
    env.cost_training_enabled = False
    env.total_reward_cost_penalty_weight = 0.25
    env.total_reward_cost_clip = 20.0
    env.total_reward_clip_low = -10.0
    env.total_reward_clip_high = 30.0
    env.total_reward_ema_window = 50
    env.cost_collision_value = 25.0
    env.cost_out_value = 0.5
    env.cost_out_lane_width_multiplier = 1.5
    env.cost_fast_value = 2.0
    env.cost_desired_speed_mps = 5.55
    env.cost_lat_value = 0.2
    env.cost_lat_accel_threshold = 4.0
    env.cost_steer_value = 0.2
    env.cost_steer_squared_threshold = 0.1
    env.cost_timeout_value = 60.0
    env.terminate_on_offroad = True
    env.collection_mode = False
    env.formal_terminate_on_offroad = True
    env.terminate_on_route_deviation = True
    env.formal_terminate_on_route_deviation = True
    env.route_deviation_terminal_distance = 2.0
    env.route_deviation_grace_steps = 8
    env.formal_terminate_on_solid_or_offroad = True
    env.solid_or_offroad_terminal_grace_steps = 8
    env.collection_stalled_terminal_grace_steps = 24
    env.stuck_terminal_grace_steps = 40
    env.destination_success_distance_m = 2.0
    env.max_time_episode = 2000
    env.route_reference_start_to_destination = True
    env.route_guided_strict_control = False
    env.force_route_guided_pid_control = False
    env.collection_route_mix_start = 0.0
    env.collection_route_mix_end = 1.0
    env.collection_pure_random_fraction = 0.2
    env.collection_explore_fraction = 0.4
    env.collection_mixed_fraction = 0.4
    env.collection_strict_route_fraction = 0.2
    env.collection_explore_end_fraction = 0.8
    env.collection_action_noise_start = 0.5
    env.collection_action_noise_end = 0.1
    env.collection_random_burst_prob_start = 0.2
    env.collection_random_burst_prob_end = 0.0
    env.collection_strict_route_enabled = True
    env.collection_strict_route_start_fraction = 0.5
    env.collection_route_coverage_required = True
    env.collection_route_coverage_max_extra_fraction = 0.25
    env.collection_route_coverage_min_extra_steps = 1000
    env.collection_recovery_route_deviation_m = 1.8
    env.collection_recovery_yaw_rad = 0.65
    env.collection_recovery_min_speed_mps = 1.25
    env.collection_recovery_progress_epsilon_m = 0.05
    env.collection_recovery_grace_steps = 8
    env.collection_suppress_random_brake_when_slow = True
    env.collection_min_throttle_when_slow = 0.4
    env.formal_rl_disable_anti_stall = True
    env.formal_speed_limit_control_enabled = False
    env.formal_max_steer = 1.0
    env.formal_max_steer_control_delta = 1.0
    env.action_space = SimpleNamespace(
        low=np.array([-3.0, -1.0], dtype=np.float32),
        high=np.array([3.0, 1.0], dtype=np.float32),
    )

    contract = env.reward_cost_contract()

    assert contract["schema_version"] == 8
    assert contract["reward"]["objective"] == "single_total_reward"
    assert contract["reward"]["cost_training_enabled"] is False
    assert contract["reward"]["cost_penalty_weight"] == pytest.approx(0.25)
    assert contract["cost"]["training_enabled"] is False
    assert contract["cost"]["diagnostic_only"] is True
    assert set(
        [
            "route_tracking",
            "lane_margin",
            "yaw_error",
            "near_collision",
            "action_smooth",
            "boundary_warning",
            "terminal_out",
            "timeout",
        ]
    ).issubset(contract["cost"])
    assert contract["reward"]["task_reward"]["goal_success"] == pytest.approx(20.0)
    assert "solid_or_offroad_wheel" in contract["terminal"]


def test_collection_low_speed_no_progress_latches_route_recovery():
    env = _base_recovery_env(speed=0.0, progress=0.0, deviation=0.0, yaw=0.0)

    assert env._refresh_collection_route_recovery() is True
    assert env.collection_recovery_reason == "low_speed_no_progress"
    assert env.collection_recovery_latch_remaining_steps == 8
    assert env.collection_low_speed_no_progress_active is True

    env.ego = SimpleNamespace(
        get_location=lambda: SimpleNamespace(),
        get_velocity=lambda: SimpleNamespace(x=3.0, y=0.0, z=0.0),
    )
    env._route_progress_and_deviation = lambda location, reference_progress: (
        1.0,
        0.0,
    )

    assert env._refresh_collection_route_recovery() is True
    assert env.collection_recovery_reason == "recovery_latch"
    assert env.collection_recovery_latch_remaining_steps == 7
    assert env.collection_low_speed_no_progress_active is False


def test_collection_low_speed_random_brake_gets_min_throttle():
    env = _base_control_env(collection_mode=True, speed=0.0)

    control = env._action_to_control(np.array([-3.0, 0.0], dtype=np.float32))

    assert control.brake == 0.0
    assert control.throttle >= env.collection_min_throttle_when_slow
    assert env.collection_low_speed_brake_suppressed is True


def test_collection_recovery_forces_throttle_floor():
    env = _base_control_env(collection_mode=True, speed=3.0)
    env.collection_recovery_active = True

    control = env._action_to_control(np.array([-3.0, 0.0], dtype=np.float32))

    assert control.brake == 0.0
    assert control.throttle >= env.collection_recovery_throttle_floor
    assert env.collection_low_speed_brake_suppressed is True


def test_collection_random_brake_is_capped_when_moving():
    env = _base_control_env(collection_mode=True, speed=5.0)

    control = env._action_to_control(np.array([-3.0, 0.0], dtype=np.float32))

    assert control.brake <= env.collection_action_brake_cap
    assert env.collection_low_speed_brake_suppressed is False


def test_formal_negative_accel_coasts_without_collection_brake():
    env = _base_control_env(collection_mode=False, speed=5.0)

    control = env._action_to_control(np.array([-3.0, 0.0], dtype=np.float32))

    assert control.throttle == 0.0
    assert control.brake == pytest.approx(env.max_brake)
    assert env.anti_stall_active is False


def test_formal_low_speed_dead_action_preserves_actor_brake_without_assist():
    env = _base_control_env(collection_mode=False, speed=0.0)

    control = env._action_to_control(np.array([-3.0, 0.0], dtype=np.float32))

    assert control.throttle == 0.0
    assert control.brake == pytest.approx(env.max_brake)
    assert env.min_moving_forced is False
    assert env.formal_actor_only_envelope_active is False
    assert env.formal_actor_only_envelope_reason == ""
    assert env.formal_action_assist_applied is False


def test_formal_low_speed_front_block_keeps_actor_brake():
    env = _base_control_env(collection_mode=False, speed=0.0)
    env._formal_emergency_obstacle = lambda speed: (
        True,
        {"safety_distance": 5.0},
    )

    control = env._action_to_control(np.array([-3.0, 0.0], dtype=np.float32))

    assert control.throttle == 0.0
    assert control.brake == pytest.approx(env.max_brake)
    assert env.formal_actor_only_envelope_active is False


def test_formal_actor_only_front_vehicle_does_not_override_actor_when_disabled():
    env = _base_control_env(collection_mode=False, speed=2.0)
    env._formal_emergency_obstacle = lambda speed: (
        True,
        {"safety_distance": 5.0},
    )

    control = env._action_to_control(np.array([3.0, 0.0], dtype=np.float32))

    assert control.throttle == pytest.approx(1.0)
    assert control.brake == 0.0
    assert env.formal_actor_only_envelope_active is False
    assert env.formal_actor_only_envelope_reason == ""


def test_formal_actor_only_high_steer_does_not_limit_throttle():
    env = _base_control_env(collection_mode=False, speed=1.0)

    control = env._action_to_control(np.array([3.0, 0.80], dtype=np.float32))

    assert control.throttle == pytest.approx(1.0)
    assert control.brake == 0.0
    assert env.formal_actor_only_envelope_active is False
    assert env.formal_actor_only_throttle_cap == pytest.approx(1.0)


def test_formal_direct_action_caps_physical_steer_and_speed_without_legacy_assists():
    env = _base_control_env(collection_mode=False, speed=8.0)
    env.adaptive_control_enabled = True
    env.steer_safety_clamp = True
    env.formal_speed_limit_control_enabled = True
    env.max_allowed_speed_mps = 1.0
    env.formal_max_steer = 0.20
    env._adaptive_control_context = lambda speed: {
        "front_vehicle_blocked": True,
        "route_error_active": True,
        "route_error_severity": 3.0,
        "adaptive_steer_limit": 0.20,
        "adaptive_throttle_cap": 0.10,
        "adaptive_target_speed": 1.0,
    }
    env._formal_steer_safety_limit = lambda steer, adaptive_context=None: 0.0

    control = env._action_to_control(np.array([3.0, 0.95], dtype=np.float32))

    assert control.throttle == 0.0
    assert control.brake == pytest.approx(env.max_brake)
    assert control.steer == pytest.approx(0.20)
    assert env.formal_action_assist_applied is False
    assert env.formal_action_assist_reason == ""
    assert env.formal_throttle_cap == pytest.approx(0.0)
    assert env.steer_safety_clamped is False
    assert env.steer_safety_speed_limited is True
    env._assert_formal_collection_guards_inactive(route_guided_used=False)


def test_formal_actor_only_route_error_does_not_apply_hard_envelope():
    env = _base_control_env(collection_mode=False, speed=0.05)
    env.min_moving_throttle = 0.30
    env._formal_route_error_state = lambda: (0.0, 0.0, True, 3.0)

    control = env._action_to_control(np.array([0.9, 0.80], dtype=np.float32))

    assert control.throttle == pytest.approx(0.30)
    assert control.brake == 0.0
    assert env.formal_actor_only_envelope_active is False
    assert env.formal_actor_only_envelope_reason == ""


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
