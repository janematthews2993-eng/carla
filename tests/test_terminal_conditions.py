# ruff: noqa: E402
import os
import sys
from types import SimpleNamespace

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from gym_carla.envs.carla_env import CarlaEnv


def test_route_deviation_grace_zero_terminates_same_step():
    env = object.__new__(CarlaEnv)
    env.collision_sensor = SimpleNamespace(history=[])
    env.reset_step = 1
    env.time_step = 5
    env.collection_mode = True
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
    env.stuck_terminal_grace_steps = 40
    env.dest = None
    env.max_time_episode = 999
    env.isOutOfRoute = False
    env.terminal_reason = ""

    def refresh_violation_counters():
        env._last_route_deviation_active = True
        env.route_deviation_consecutive_steps = 1

    env._refresh_violation_counters = refresh_violation_counters

    assert env._terminal() is True
    assert env.isOutOfRoute is True
    assert env.terminal_reason == "route_deviation"
