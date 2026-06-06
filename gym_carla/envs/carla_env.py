#!/usr/bin/env python
# ruff: noqa: E402,E711,E722,F403,F405,F841

# Copyright (c) 2023: Changmeng Hou (houchangmeng@gmail.edu).
#
# This file is modified from <https://github.com/cjy1992/gym-carla>:
# Copyright (c) 2019:
# author: Jianyu Chen (jianyuchen@berkeley.edu)
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

from __future__ import division

import copy
import math
import numpy as np
import random
import sys
import time

np.bool8 = np.bool_  # type: ignore[attr-defined]

import carla
from gym_compat import gym, spaces

class _MissingCarlaTimeoutException(Exception):
    pass


CARLA_TIMEOUT_EXCEPTION_TYPES = tuple(
    exc_type
    for exc_type in (getattr(carla, "TimeoutException", None),)
    if isinstance(exc_type, type)
) or (_MissingCarlaTimeoutException,)


def _is_carla_timeout_exception(exc):
    text = f"{exc.__class__.__name__}: {exc}".lower()
    timeout_markers = (
        "timeout",
        "time-out",
        "timed out",
        "waiting for the simulator",
    )
    return isinstance(exc, CARLA_TIMEOUT_EXCEPTION_TYPES) or any(
        marker in text for marker in timeout_markers
    )


from gym_carla.envs.misc import (
    carla_control2vec,
    carla_transform2vec,
    get_lane_dis,
    get_pos,
    get_preview_lane_dis,
    get_speed,
    vec2carla_transform,
)
from gym_carla.envs.sensors_manger import (
    DisplayManager,
    CameraManager,
    Cameras,
    CollisionSensor,
    LaneInvasionSensor,
    safe_stop_sensor,
)
from gym_carla.envs.bev_render import BirdeyeRender
from gym_carla.envs.global_route_planner import GlobalRoutePlanner
from gym_carla.envs.local_route_planner import LocalRoutePlanner
from gym_carla.envs.controller import VehiclePIDController
from runtime_logging import current_run_logger

class CarlaEnv(gym.Env):
    """
    An OpenAI gym wrapper for CARLA simulator.
    """
    def __init__(self, params):
        super().__init__()
        # Parameters.
        self.rl_dt = params['dt']
        self.physics_ticks_per_step = max(1, int(params['physics_ticks_per_step']))
        self.dt = self.rl_dt / self.physics_ticks_per_step
        self.port = params['port']
        self.traffic_manager_port = int(params['traffic_manager_port'])
        self.carla_connect_timeout = float(
            params.get(
                "carla_connect_timeout",
                max(30.0, params["carla_client_timeout"]),
            )
        )
        self.carla_client_timeout = float(params['carla_client_timeout'])
        self.carla_destroy_timeout = float(params['carla_destroy_timeout'])
        self.formal_runtime_client_timeout = max(self.carla_client_timeout, 60.0)
        self.carla_connect_retry_sleep = float(params['carla_connect_retry_sleep'])
        self.env_step_error_sleep = float(params['env_step_error_sleep'])
        self.town = params['town']
        self.max_time_episode = params['max_time_episode']
        self.max_past_step = params['max_past_step']
        self.obs_range = params['obs_range']
        self.d_behind = params['d_behind']
        self.obs_size = params['obs_size']
        self.grid_size = params['grid_size']
        self.enable_physics_substepping = bool(params['enable_physics_substepping'])
        self.max_substep_delta_time = float(params['max_substep_delta_time'])
        self.reset_max_retries = max(1, int(params['reset_max_retries']))
        self.ego_spawn_retry_sleep = max(0.0, float(params['ego_spawn_retry_sleep']))
        self.global_route_sampling_resolution = float(params['global_route_sampling_resolution'])
        self.local_route_buffer_size = int(params['local_route_buffer_size'])
        self.camera_left_transform = list(params['camera_left_transform'])
        self.camera_mid_transform = list(params['camera_mid_transform'])
        self.camera_right_transform = list(params['camera_right_transform'])
        self.lidar_transform = list(params['lidar_transform'])
        self.spawn_display_side_cameras = bool(
            params.get("spawn_display_side_cameras", True)
        )
        self.pid_lateral_city_args = dict(params['pid_lateral_city_args'])
        self.pid_longitudinal_city_args = dict(params['pid_longitudinal_city_args'])
        self.download_supervision_reward_cost = bool(
            params.get("download_supervision_reward_cost", False)
        )
        self.reward_waypoint_update = float(params['reward_waypoint_update'])
        self.env_model_contract_schema_version = int(
            params.get("env_model_contract_schema_version", 5)
        )
        self.reward_step = float(params['reward_step'])
        self.reward_route_progress_weight = float(params['reward_route_progress_weight'])
        self.reward_lane_center_weight = float(params['reward_lane_center_weight'])
        self.reward_lane_center_width_fraction = float(params['reward_lane_center_width_fraction'])
        self.reward_yaw_align_weight = float(params['reward_yaw_align_weight'])
        self.reward_yaw_align_limit = float(params['reward_yaw_align_limit'])
        self.reward_clearance_alive_weight = float(params['reward_clearance_alive_weight'])
        self.reward_clearance_distance_m = float(params['reward_clearance_distance_m'])
        self.reward_no_progress_stall_weight = float(params['reward_no_progress_stall_weight'])
        self.reward_no_progress_positive_scale = float(
            params['reward_no_progress_positive_scale']
        )
        self.reward_goal_success = float(params['reward_goal_success'])
        self.dense_reward_clip_low = float(params['dense_reward_clip_low'])
        self.dense_reward_clip_high = float(params['dense_reward_clip_high'])
        self.cost_training_enabled = bool(params.get('cost_training_enabled', False))
        self.total_reward_cost_penalty_weight = float(
            params['total_reward_cost_penalty_weight']
        )
        self.total_reward_cost_clip = float(params['total_reward_cost_clip'])
        self.total_reward_clip_low = float(params['total_reward_clip_low'])
        self.total_reward_clip_high = float(params['total_reward_clip_high'])
        self.total_reward_ema_window = int(params['total_reward_ema_window'])
        self.cost_collision_value = float(params['cost_collision_value'])
        self.cost_out_value = float(params['cost_out_value'])
        self.cost_out_lane_width_multiplier = float(params['cost_out_lane_width_multiplier'])
        self.cost_fast_value = float(params['cost_fast_value'])
        self.cost_speed_gain = float(params['cost_speed_gain'])
        self.cost_lat_value = float(params['cost_lat_value'])
        self.cost_lat_gain = float(params['cost_lat_gain'])
        self.cost_lat_accel_threshold = float(params['cost_lat_accel_threshold'])
        self.cost_steer_value = float(params['cost_steer_value'])
        self.cost_steer_squared_threshold = float(params['cost_steer_squared_threshold'])
        self.cost_terminal_out_value = float(params['cost_terminal_out_value'])
        self.cost_timeout_value = float(params['cost_timeout_value'])
        self.cost_boundary_warning_value = float(params['cost_boundary_warning_value'])
        self.cost_route_tracking_max = float(params['cost_route_tracking_max'])
        self.cost_route_tracking_gain = float(params['cost_route_tracking_gain'])
        self.cost_route_tracking_margin_m = float(params['cost_route_tracking_margin_m'])
        self.cost_lane_margin_max = float(params['cost_lane_margin_max'])
        self.cost_lane_margin_width_fraction = float(params['cost_lane_margin_width_fraction'])
        self.cost_yaw_error_max = float(params['cost_yaw_error_max'])
        self.cost_yaw_error_gain = float(params['cost_yaw_error_gain'])
        self.cost_yaw_error_threshold_rad = float(params['cost_yaw_error_threshold_rad'])
        self.cost_near_collision_base = float(params['cost_near_collision_base'])
        self.cost_near_collision_gain = float(params['cost_near_collision_gain'])
        self.cost_near_collision_max = float(params['cost_near_collision_max'])
        self.cost_near_collision_distance_m = float(params['cost_near_collision_distance_m'])
        self.cost_near_collision_ttc_s = float(params['cost_near_collision_ttc_s'])
        self.cost_action_smooth_max = float(params['cost_action_smooth_max'])
        self.cost_action_smooth_delta_accel_gain = float(params['cost_action_smooth_delta_accel_gain'])
        self.cost_action_smooth_delta_steer_gain = float(params['cost_action_smooth_delta_steer_gain'])
        self.cost_action_smooth_steer_gain = float(params['cost_action_smooth_steer_gain'])
        self.cost_stuck_terminal_value = float(params['cost_stuck_terminal_value'])
        self.destination_success_distance_m = float(params['destination_success_distance_m'])
        self.solid_lane_marking_types = frozenset(params['solid_lane_marking_types'])
        self.NPC_ROUTE_SPAWN_SPACING_M = float(params['npc_route_spawn_spacing_m'])
        self.NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M = float(params['npc_roundabout_dense_spawn_spacing_m'])
        self.NPC_ROUNDABOUT_MEDIUM_SPAWN_SPACING_M = float(params['npc_roundabout_medium_spawn_spacing_m'])
        self.NPC_ROUNDABOUT_SPARSE_SPAWN_SPACING_M = float(params['npc_roundabout_sparse_spawn_spacing_m'])
        self.NPC_ROUNDABOUT_DENSE_THRESHOLD = int(params['npc_roundabout_dense_threshold'])
        self.NPC_ROUNDABOUT_MEDIUM_THRESHOLD = int(params['npc_roundabout_medium_threshold'])
        self.NPC_ROUNDABOUT_SPARSE_THRESHOLD = int(params['npc_roundabout_sparse_threshold'])
        self.NPC_ROUNDABOUT_INNER_RADIUS_M = float(params['npc_roundabout_inner_radius_m'])
        self.NPC_ROUNDABOUT_OUTER_RADIUS_M = float(params['npc_roundabout_outer_radius_m'])
        self.NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M = float(params['npc_roundabout_supplemental_radius_m'])
        self.NPC_ROUNDABOUT_ANGLE_BINS = int(params['npc_roundabout_angle_bins'])
        self.NPC_MAP_ROUTE_RADIUS_M = float(params['npc_map_route_radius_m'])
        self.npc_route_keep_clear_enabled = bool(
            params.get('npc_route_keep_clear_enabled', False)
        )
        self.npc_route_keep_clear_radius_m = max(
            0.0,
            float(params.get('npc_route_keep_clear_radius_m', 0.0)),
        )
        self.pid_target_speed_mps = float(params['pid_target_speed_mps'])
        self.desired_speed = self.pid_target_speed_mps
        self.cost_desired_speed_mps = float(params['cost_desired_speed_mps'])
        self.target_speed_mps = max(0.0, float(params['target_speed_mps']))
        # 中文说明：0 表示下载目录不存在的额外速度上限控制被禁用。
        self.max_allowed_speed_mps = max(0.0, float(params['max_allowed_speed_mps']))
        self.max_ego_spawn_times = params['max_ego_spawn_times']
        self.ego_bp_filter = params['ego_vehicle_filter']
        self.number_of_walkers = params['number_of_walkers']
        self.base_number_of_vehicles = max(0, int(params['number_of_vehicles']))
        self.number_of_vehicles = self.base_number_of_vehicles
        self.minimum_spawned_npc_vehicles = min(
            self.base_number_of_vehicles,
            max(0, int(params['minimum_spawned_npc_vehicles'])),
        )
        self.distances_from_start = params['distances_from_start']
        self.enable_display = params['enable_display']
        self.pygame_render_mode = str(params.get('pygame_render_mode', 'direct'))
        self.pygame_process_fps = float(params.get('pygame_process_fps', 30.0))
        self.pygame_queue_size = int(params.get('pygame_queue_size', 2))
        self.start = params['start']
        self.destination = params['destination']
        self.align_start_yaw_to_road = bool(
            params.get(
                'align_start_yaw_to_road',
                params.get('formal_align_start_yaw_to_road', False),
            )
        )
        self.formal_align_start_yaw_to_road = self.align_start_yaw_to_road
        self.formal_envmodel_reset_warmup = bool(
            params.get('formal_envmodel_reset_warmup', False)
        )
        self.formal_envmodel_reset_speed_cap_mps = max(
            0.0,
            float(params.get('formal_envmodel_reset_speed_cap_mps', 0.0)),
        )
        self.enable_spectator = bool(params['spectator'])
        self.tm_distance = params['tm_distance']
        self.tm_respawn_dormant_vehicles = bool(params['tm_respawn_dormant_vehicles'])
        self.tm_hybrid_physics = params['tm_hybrid_physics']
        self.tm_hybrid_radius = params['tm_hybrid_radius']
        self.tm_speed_difference = params['tm_speed_difference']
        tm_target_speed_mps = params['tm_target_speed_mps']
        self.tm_target_speed_mps = (
            0.0 if tm_target_speed_mps is None else max(0.0, float(tm_target_speed_mps))
        )
        self.tm_disable_auto_lane_change = params['tm_disable_auto_lane_change']
        self.tm_npc_ignore_lights_percentage = float(params['tm_npc_ignore_lights_percentage'])
        self.tm_npc_ignore_signs_percentage = params['tm_npc_ignore_signs_percentage']
        self.tm_random_seed = int(params['tm_random_seed'])
        self.tm_randomize_seed_per_reset = bool(params['tm_randomize_seed_per_reset'])
        self.npc_spawn_mode = str(params['npc_spawn_mode']).lower()
        self.npc_base1_spawn_radius_m = max(
            1.0,
            float(params['npc_base1_spawn_radius_m']),
        )
        self.control_smoothing_alpha = params['control_smoothing_alpha']
        self.max_accel_delta = params['max_accel_delta']
        self.max_steer_delta = params['max_steer_delta']
        self.brake_deadband = params['brake_deadband']
        self.max_brake = params['max_brake']
        self.max_throttle_delta = params['max_throttle_delta']
        self.max_brake_delta = params['max_brake_delta']
        self.max_steer_control_delta = params['max_steer_control_delta']
        self.formal_max_steer = min(1.0, max(0.0, float(params['formal_max_steer'])))
        self.formal_max_steer_control_delta = min(
            1.0,
            max(0.0, float(params['formal_max_steer_control_delta'])),
        )
        self.min_ego_speed = params['min_ego_speed']
        self.anti_stall_speed = params['anti_stall_speed']
        self.min_moving_throttle = params['min_moving_throttle']
        self.anti_stall_throttle = params['anti_stall_throttle']
        self.formal_rl_disable_anti_stall = bool(params['formal_rl_disable_anti_stall'])
        self.formal_speed_limit_control_enabled = bool(
            params['formal_speed_limit_control_enabled']
        )
        self.formal_pid_forbidden = bool(params['formal_pid_forbidden'])
        self.anti_stall_pid_free = bool(params['anti_stall_pid_free'])
        self.adaptive_control_enabled = bool(params['adaptive_control_enabled'])
        self.adaptive_reference_npc_vehicles = max(
            1,
            int(params['adaptive_reference_npc_vehicles']),
        )
        self.requested_npc_vehicles = max(0, int(self.number_of_vehicles))
        self.spawned_npc_vehicles = 0
        self._last_adaptive_target_speed = max(
            float(self.min_ego_speed),
            float(self.target_speed_mps),
        )
        self._last_nearby_npc_count = 0
        self._last_front_vehicle_distance = float("inf")
        self._last_route_curvature = 0.0
        self._last_adaptive_steer_limit = float(self.formal_max_steer)
        self._last_traffic_pressure = 0.0
        self._last_adaptive_throttle_cap = float(self.min_moving_throttle)
        self._last_adaptive_safety_distance = 0.0
        self.steer_safety_clamp = bool(params['steer_safety_clamp'])
        self.steer_safety_lateral_threshold = max(
            0.0,
            float(params['steer_safety_lateral_threshold']),
        )
        self.steer_safety_yaw_threshold = max(
            0.0,
            float(params['steer_safety_yaw_threshold']),
        )
        self.reset_start_speed = params['reset_start_speed']
        self.sensor_wait_timeout = params['sensor_wait_timeout']
        self.formal_wait_for_display_side_cameras = bool(
            params.get('formal_wait_for_display_side_cameras', False)
        )
        self.stuck_speed_threshold = max(
            0.0,
            float(params['stuck_speed_threshold']),
        )
        self.stuck_progress_epsilon = max(
            0.0,
            float(params['stuck_progress_epsilon']),
        )
        self.stuck_terminal_grace_steps = max(
            0,
            int(params['stuck_terminal_grace_steps']),
        )
        self.emergency_blocked_stuck_grace_steps = max(
            0,
            int(params['emergency_blocked_stuck_grace_steps']),
        )
        self.carla_no_rendering_mode = bool(params['carla_no_rendering_mode'])
        self.npc_spawn_exclusion_radius = max(0.0, float(params['npc_spawn_exclusion_radius']))
        self.npc_start_front_clearance_m = 5.0
        self.npc_start_rear_clearance_m = 5.0
        self.npc_start_lateral_lane_multiplier = 1.5
        self._last_base1_spawn_filter_stats = {}
        self.route_guided_collection = bool(params['route_guided_collection'])
        self.route_guided_lookahead = max(0, int(params['route_guided_lookahead']))
        self.route_guided_target_distance = max(0.0, float(params['route_guided_target_distance']))
        self.route_guided_replan_interval = max(1, int(params['route_guided_replan_interval']))
        self.route_guided_replan_distance = max(0.0, float(params['route_guided_replan_distance']))
        self.route_guided_max_steer = min(1.0, max(0.0, float(params['route_guided_max_steer'])))
        self.route_guided_min_start_throttle = min(1.0, max(0.0, float(params['route_guided_min_start_throttle'])))
        self.route_guided_reset_warmup_ticks = max(0, int(params['route_guided_reset_warmup_ticks']))
        self.route_guided_strict_control = bool(params['route_guided_strict_control'])
        self.force_route_guided_pid_control = bool(params['force_route_guided_pid_control'])
        self.route_reference_start_to_destination = bool(params['route_reference_start_to_destination'])
        self.collection_mode = False
        self._reset_route_guided_pid_active = False
        self._reset_envmodel_warmup_action_active = False
        self._last_reset_route_guided_used = False
        self._last_reset_warmup_ticks = 0
        self._last_reset_route_progress_post_warmup = 0.0
        self._last_reset_route_deviation_post_warmup = 0.0
        self._last_reset_initial_speed_mps = 0.0
        self.collection_pid_noise = bool(params['collection_pid_noise'])
        self.collection_steer_noise_std = max(0.0, float(params['collection_steer_noise_std']))
        self.collection_accel_noise_std = max(0.0, float(params['collection_accel_noise_std']))
        self.collection_noise_decay_steps = max(0, int(params['collection_noise_decay_steps']))
        self.collection_use_uniform_noise = bool(params['collection_use_uniform_noise'])
        self.collection_accel_noise_uniform = max(0.0, float(params['collection_accel_noise_uniform']))
        self.collection_steer_noise_uniform = max(0.0, float(params['collection_steer_noise_uniform']))
        self.collection_route_guard_distance_m = max(0.0, float(params['collection_route_guard_distance_m']))
        self.collection_route_guard_yaw_rad = max(0.0, float(params['collection_route_guard_yaw_rad']))
        self.collection_route_mix_start = float(
            np.clip(params['collection_route_mix_start'], 0.0, 1.0)
        )
        self.collection_route_mix_end = float(
            np.clip(params['collection_route_mix_end'], 0.0, 1.0)
        )
        self.collection_route_mix_warmup_steps = max(
            1,
            int(params['collection_route_mix_warmup_steps']),
        )
        self.collection_pure_random_fraction = float(
            np.clip(params.get('collection_pure_random_fraction', 0.0), 0.0, 1.0)
        )
        self.collection_explore_fraction = float(
            np.clip(params.get('collection_explore_fraction', 0.35), 0.0, 1.0)
        )
        self.collection_mixed_fraction = float(
            np.clip(params.get('collection_mixed_fraction', 0.45), 0.0, 1.0)
        )
        self.collection_strict_route_fraction = float(
            np.clip(params.get('collection_strict_route_fraction', 0.20), 0.0, 1.0)
        )
        self.collection_explore_end_fraction = float(
            np.clip(
                params.get('collection_explore_end_fraction', self.collection_explore_fraction),
                0.0,
                1.0,
            )
        )
        self.collection_action_noise_start = float(
            np.clip(params['collection_action_noise_start'], 0.0, 1.0)
        )
        self.collection_action_noise_end = float(
            np.clip(params['collection_action_noise_end'], 0.0, 1.0)
        )
        self.collection_random_burst_prob_start = float(
            np.clip(params['collection_random_burst_prob_start'], 0.0, 1.0)
        )
        self.collection_random_burst_prob_end = float(
            np.clip(params['collection_random_burst_prob_end'], 0.0, 1.0)
        )
        self.collection_strict_route_enabled = bool(
            params['collection_strict_route_enabled']
        )
        self.collection_strict_route_start_fraction = float(
            np.clip(params['collection_strict_route_start_fraction'], 0.0, 1.0)
        )
        self.collection_route_coverage_required = bool(
            params.get('collection_route_coverage_required', True)
        )
        self.collection_route_coverage_max_extra_fraction = float(
            np.clip(params.get('collection_route_coverage_max_extra_fraction', 0.10), 0.0, 1.0)
        )
        self.collection_route_coverage_min_extra_steps = max(
            0,
            int(params.get('collection_route_coverage_min_extra_steps', 1000)),
        )
        self.collection_recovery_route_deviation_m = max(
            0.0,
            float(params['collection_recovery_route_deviation_m']),
        )
        self.collection_recovery_yaw_rad = max(
            0.0,
            float(params['collection_recovery_yaw_rad']),
        )
        self.collection_recovery_min_speed_mps = max(
            0.0,
            float(params['collection_recovery_min_speed_mps']),
        )
        self.collection_recovery_progress_epsilon_m = max(
            0.0,
            float(params['collection_recovery_progress_epsilon_m']),
        )
        self.collection_recovery_grace_steps = max(
            0,
            int(params['collection_recovery_grace_steps']),
        )
        self.collection_stalled_terminal_grace_steps = max(
            0,
            int(params['collection_stalled_terminal_grace_steps']),
        )
        self.collection_suppress_random_brake_when_slow = bool(
            params['collection_suppress_random_brake_when_slow']
        )
        self.collection_min_throttle_when_slow = float(
            np.clip(params['collection_min_throttle_when_slow'], 0.0, 1.0)
        )
        self.collection_min_normalized_accel = float(
            np.clip(params.get('collection_min_normalized_accel', -0.05), -1.0, 1.0)
        )
        self.collection_low_speed_min_normalized_accel = float(
            np.clip(
                params.get('collection_low_speed_min_normalized_accel', 0.15),
                -1.0,
                1.0,
            )
        )
        self.collection_random_steer_limit = float(
            np.clip(params.get('collection_random_steer_limit', 0.45), 0.0, 1.0)
        )
        self.collection_safe_random_deviation_m = max(
            0.0,
            float(params.get('collection_safe_random_deviation_m', 1.20)),
        )
        self.collection_safe_random_yaw_rad = max(
            0.0,
            float(params.get('collection_safe_random_yaw_rad', 0.45)),
        )
        self.collection_safe_random_min_speed_mps = max(
            0.0,
            float(params.get('collection_safe_random_min_speed_mps', 1.50)),
        )
        self.collection_safe_random_steer_limit = float(
            np.clip(params.get('collection_safe_random_steer_limit', 0.60), 0.0, 1.0)
        )
        self.collection_safe_action_noise_start = float(
            np.clip(params.get('collection_safe_action_noise_start', 0.18), 0.0, 1.0)
        )
        self.collection_safe_random_burst_prob_start = float(
            np.clip(
                params.get('collection_safe_random_burst_prob_start', 0.03),
                0.0,
                1.0,
            )
        )
        self.collection_recovery_latch_steps = max(
            0,
            int(params.get('collection_recovery_latch_steps', 8)),
        )
        self.collection_recovery_throttle_floor = float(
            np.clip(params.get('collection_recovery_throttle_floor', 0.50), 0.0, 1.0)
        )
        self.collection_action_brake_cap = float(
            np.clip(params.get('collection_action_brake_cap', 0.06), 0.0, 1.0)
        )
        self.collection_pid_noise_brake_cap = float(
            np.clip(params.get('collection_pid_noise_brake_cap', 0.06), 0.0, 1.0)
        )
        self.collection_progress_step = 0
        self.collection_progress_total = self.collection_route_mix_warmup_steps
        self.collection_progress_fraction = 0.0
        self.collection_noise_step = 0
        self.rng = np.random.default_rng(int(np.random.get_state()[1][0]))
        self.draw_global_route_blue_line = bool(params['draw_global_route_blue_line'])
        self.global_route_blue_line_life_time = max(0.05, float(params['global_route_blue_line_life_time']))
        self.global_route_blue_line_thickness = max(0.01, float(params['global_route_blue_line_thickness']))
        self.terminate_on_offroad = bool(params['terminate_on_offroad'])
        self.formal_terminate_on_offroad = bool(params['formal_terminate_on_offroad'])
        self.formal_terminate_on_solid_or_offroad = bool(
            params['formal_terminate_on_solid_or_offroad']
        )
        self.formal_terminate_on_route_deviation = bool(
            params['formal_terminate_on_route_deviation']
        )
        self.solid_or_offroad_terminal_grace_steps = max(
            0,
            int(params['solid_or_offroad_terminal_grace_steps']),
        )
        self.collection_solid_or_offroad_terminal_grace_steps = max(
            0,
            int(
                params.get(
                    'collection_solid_or_offroad_terminal_grace_steps',
                    self.solid_or_offroad_terminal_grace_steps,
                )
            ),
        )
        self.terminate_on_route_deviation = bool(params['terminate_on_route_deviation'])
        self.route_deviation_terminal_distance = max(
            0.0,
            float(params['route_deviation_terminal_distance']),
        )
        self.formal_curriculum_enabled = bool(params['formal_curriculum_enabled'])
        self.formal_curriculum_warmup_steps = max(
            1,
            int(params['formal_curriculum_warmup_steps']),
        )
        self.formal_curriculum_initial_grace_multiplier = max(
            1.0,
            float(params['formal_curriculum_initial_grace_multiplier']),
        )
        self.formal_npc_curriculum_enabled = bool(
            params['formal_npc_curriculum_enabled']
        )
        self.formal_npc_curriculum_warmup_steps = max(
            1,
            int(params['formal_npc_curriculum_warmup_steps']),
        )
        self.formal_npc_warmup_vehicles = min(
            self.base_number_of_vehicles,
            max(0, int(params['formal_npc_warmup_vehicles'])),
        )
        self.formal_curriculum_initial_throttle_cap = float(
            np.clip(params['formal_curriculum_initial_throttle_cap'], 0.05, 1.0)
        )
        self.formal_steer_saturation_throttle_cap = float(
            np.clip(params['formal_steer_saturation_throttle_cap'], 0.05, 1.0)
        )
        self.offroad_terminal_grace_steps = max(
            0,
            int(params['offroad_terminal_grace_steps']),
        )
        self.collection_offroad_terminal_grace_steps = max(
            0,
            int(
                params.get(
                    'collection_offroad_terminal_grace_steps',
                    self.offroad_terminal_grace_steps,
                )
            ),
        )
        self.route_deviation_grace_steps = max(
            0,
            int(params['route_deviation_grace_steps']),
        )
        self.formal_curriculum_total_steps = 0
        self.offroad_consecutive_steps = 0
        self.solid_or_offroad_consecutive_steps = 0
        self.route_deviation_consecutive_steps = 0
        self._effective_offroad_terminal_grace_steps = (
            self._active_offroad_terminal_grace_steps()
        )
        self._effective_solid_or_offroad_terminal_grace_steps = (
            self._active_solid_or_offroad_terminal_grace_steps()
        )
        self._effective_route_deviation_grace_steps = self.route_deviation_grace_steps
        self._last_offroad_active = False
        self._last_solid_or_offroad_active = False
        self._last_wheel_offroad_active = False
        self._last_solid_boundary_active = False
        self._last_solid_line_touch_active = False
        self.solid_line_touch_margin_m = 0.20
        self._last_lane_invasion_solid_active = False
        self._last_lane_invasion_history_len = 0
        self._last_boundary_violation = {}
        self._last_route_deviation_active = False
        self.episode_reward_return = 0.0
        self.episode_cost_return = 0.0
        self.reset_fail_count = 0
        self.destroy_timeout_count = 0
        self.carla_timeout_count = 0
        self.episode_token = 0
        self._runtime_logger = current_run_logger()
        self.isStuck = False
        self.isIdleStuck = False
        self.isSolidOrOffroad = False
        self.terminal_reason = ""
        self._motion_counters_refreshed_step = -1
        self._last_collection_curriculum_diagnostics = {}
        self._last_start_yaw_alignment = {
            "enabled": self._start_yaw_alignment_enabled(),
            "applied": False,
            "source": "",
            "contract_yaw_deg": 0.0,
            "runtime_yaw_deg": 0.0,
            "yaw_delta_deg": 0.0,
            "route_yaw_deg": 0.0,
            "lane_yaw_deg": 0.0,
            "contract_x": 0.0,
            "contract_y": 0.0,
            "runtime_x": 0.0,
            "runtime_y": 0.0,
            "projection_distance_m": 0.0,
        }

        # action and observation space
        self.action_space = spaces.Box(
            low=np.array([params['continuous_accel_range'][0],  params['continuous_steer_range'][0]]),
            high=np.array([params['continuous_accel_range'][1], params['continuous_steer_range'][1]]),
            dtype=np.float32)  # acc, steer brake
            
        observation_space_dict = {
        'camera': spaces.Box(low=0, high=255, shape=(self.obs_size, self.obs_size, 3), dtype=np.uint8),
        'lidar': spaces.Box(low=0, high=255, shape=(self.obs_size, self.obs_size, 3), dtype=np.uint8),
        'birdeye': spaces.Box(low=0, high=255, shape=(self.obs_size, self.obs_size, 3), dtype=np.uint8),
        'state': spaces.Box(low =-50.0,high= 50.0,shape=(4,),dtype=np.float32)
        }
        self.observation_space = spaces.Dict(observation_space_dict)

        self.client = None
        self.world = None
        self.map = None
        self.ego = None

        self.collision_sensor = None
        self.lane_invasion_sensor = None
        self.gnss_sensor = None
        self.imu_sensor = None
        self.radar_sensor = None
        self.camera_sensor = None
        
        # Connect to carla server and get client, world ,map
        self._make_carla_client('localhost', self.port)

        # Load routes
        self.path = []
        self._route_segments = []
        self.local_route_planer = None
        self.global_route_planer = GlobalRoutePlanner(
            self.map, sampling_resolution=self.global_route_sampling_resolution)
        self._route_cache_key = None
        self._route_cache = None
        self.reference_route = None
        self.reference_route_start = None
        self.reference_route_destination = None
        self._last_route_replan_step = -1
        self._last_route_replan_location = None
        self._roundabout_spawn_center_cache = None
        self._roundabout_spawn_candidates_cache = None
            
        # Controller
        self.controller = None

        # Get spawn points
        self.vehicle_spawn_points = list(self.map.get_spawn_points())
        self.walker_spawn_points = []
        for _ in range(self.number_of_walkers):
            spawn_point = carla.Transform()
            loc = self.world.get_random_location_from_navigation()
            if (loc != None):
                spawn_point.location = loc
                self.walker_spawn_points.append(spawn_point)

        # Set fixed simulation step for synchronous mode
        self.settings = self.world.get_settings()
        self.settings.fixed_delta_seconds = self.dt
        self.settings.substepping = self.enable_physics_substepping
        self.settings.max_substep_delta_time = self.max_substep_delta_time
        self.settings.max_substeps = max(
            1,
            int(np.ceil(self.dt / max(self.max_substep_delta_time, 1e-6))),
        )

        # Record the time of total steps and resetting steps
        self.time_step = 0
        self.reset_step = 0

        # Action info update
        self.last_action = np.array([0.0, 0.0])
        self.requested_action = np.array([0.0, 0.0])
        self.current_action = np.array([0.0, 0.0])
        self.executed_action = np.array([0.0, 0.0])
        self.applied_action = np.array([0.0, 0.0])
        self.applied_control = np.array([0.0, 0.0, 0.0])
        self.anti_stall_forced = False
        self.anti_stall_active = False
        self.min_moving_forced = False
        self.throttle_before_envelope = 0.0
        self.throttle_after_envelope = 0.0
        self.steer_safety_clamped = False
        self.steer_safety_speed_limited = False
        self.collection_low_speed_brake_suppressed = False
        self.low_speed_steps = 0
        self.stuck_consecutive_steps = 0
        self.progress_stall_consecutive_steps = 0
        self.zero_throttle_consecutive_steps = 0
        self.empty_control_consecutive_steps = 0
        self.collection_recovery_consecutive_steps = 0
        self.collection_recovery_latch_remaining_steps = 0
        self.collection_recovery_active = False
        self.collection_recovery_reason = ""
        self.collection_strict_route_active = False
        self.collection_stalled_consecutive_steps = 0
        self.collection_low_speed_no_progress_active = False
        self.collection_low_speed_brake_suppressed = False
        self.collection_safe_random_window_active = False
        self.collection_safety_deviation_m = 0.0
        self.collection_safety_yaw_rad = 0.0
        self.collection_safety_speed_mps = 0.0
        self.collection_safety_progress_delta_m = 0.0
        self.episode_control_steps = 0
        self.zero_throttle_steps = 0
        self.empty_control_steps = 0
        self.formal_emergency_blocked = False
        self.formal_emergency_distance = 0.0
        self.formal_emergency_front_distance = float("inf")
        self.emergency_blocked_consecutive_steps = 0
        self.formal_throttle_cap = 1.0
        self.formal_actor_only_envelope_active = False
        self.formal_actor_only_throttle_cap = 1.0
        self.formal_actor_only_brake_request = 0.0
        self.formal_actor_only_envelope_reason = ""
        self.formal_action_assist_applied = False
        self.formal_action_assist_reason = ""
        self._last_reward_components = {}
        self._last_cost_components = {}
        self._route_guided_control_pending = None
        self._last_route_guided_diagnostics = {}
        self._last_route_guided_target_index = 0
        self._last_route_guided_target_path_distance = 0.0
        self._last_route_progress = 0.0
        self._last_route_deviation = 0.0
        self._last_route_progress_delta = 0.0

        # A dict used for storing info
        self.info = {}

        # A list stores the ids for each episode
        self.sensor_list = []
        self.vehicle_list = []
        self.walker_list = []
        self.walker_ai_list = []

        # Display Manger
        self._init_display()

        # Traffic Manager
        self.traffic_manager = self.client.get_trafficmanager(
            port=self.traffic_manager_port
        )

        # Spectator
        self.spectator = self.world.get_spectator()

    def set_collection_mode(self, enabled: bool):
        self.collection_mode = bool(enabled)
        self._set_client_timeout(self._active_client_timeout())
        self._effective_offroad_terminal_grace_steps = (
            self._effective_terminal_grace(self._active_offroad_terminal_grace_steps())
        )
        self._effective_solid_or_offroad_terminal_grace_steps = (
            self._effective_terminal_grace(
                self._active_solid_or_offroad_terminal_grace_steps()
            )
        )
        if not self.collection_mode:
            self._route_guided_control_pending = None
            self._last_route_guided_diagnostics = {}
            self.controller = None
            self.collection_recovery_consecutive_steps = 0
            self.collection_recovery_latch_remaining_steps = 0
            self.collection_recovery_active = False
            self.collection_recovery_reason = ""
            self.collection_strict_route_active = False
            self.collection_stalled_consecutive_steps = 0
            self.collection_low_speed_no_progress_active = False
            self.collection_low_speed_brake_suppressed = False
            self.collection_safe_random_window_active = False

    def set_collection_progress(self, step, total_steps=None):
        try:
            step = max(0, int(step))
        except (TypeError, ValueError):
            step = 0
        if total_steps is None:
            total_steps = self.collection_route_mix_warmup_steps
        try:
            total_steps = max(1, int(total_steps))
        except (TypeError, ValueError):
            total_steps = self.collection_route_mix_warmup_steps
        self.collection_progress_step = step
        self.collection_progress_total = total_steps
        self.collection_progress_fraction = float(
            np.clip(float(step) / float(total_steps), 0.0, 1.0)
        )

    def set_collection_curriculum_diagnostics(self, diagnostics):
        if not diagnostics:
            self._last_collection_curriculum_diagnostics = {}
            return
        self._last_collection_curriculum_diagnostics = dict(diagnostics)

    def set_formal_curriculum_step(self, total_steps):
        if self.collection_mode:
            return
        try:
            self.formal_curriculum_total_steps = max(
                int(self.formal_curriculum_total_steps),
                int(total_steps),
            )
        except (TypeError, ValueError):
            pass

    def _current_episode_token(self):
        return self.episode_token

    def _deactivate_sensor_managers(self):
        for sensor_manager in (
            self.collision_sensor,
            self.lane_invasion_sensor,
            getattr(self, "camera_left", None),
            getattr(self, "camera_mid", None),
            getattr(self, "camera_right", None),
            getattr(self, "lidar", None),
        ):
            if sensor_manager is None:
                continue
            deactivate = getattr(sensor_manager, "deactivate", None)
            if deactivate is not None:
                deactivate()

    def _route_guided_pid_enabled(self):
        enabled = bool(
            (self.collection_mode and self.route_guided_collection)
            or getattr(self, "_reset_route_guided_pid_active", False)
        )
        if not enabled:
            self._route_guided_control_pending = None
        return enabled

    def _reset_route_guided_pid_enabled(self):
        return bool(
            self.route_guided_collection
            and self.route_guided_reset_warmup_ticks > 0
            and (
                self.collection_mode
                or (
                    self.formal_envmodel_reset_warmup
                    and not self.formal_align_start_yaw_to_road
                )
            )
        )
    
    def _init_display(self):
        """
        Initialize display manager.
        """
        window_size = [self.obs_size*self.grid_size[1], self.obs_size * self.grid_size[0]]
        self.display_manager = DisplayManager(
            grid_size=self.grid_size, 
            window_size=window_size,
            enable=self.enable_display,
            render_mode=self.pygame_render_mode,
            process_fps=self.pygame_process_fps,
            queue_size=self.pygame_queue_size)
        pixels_per_meter = self.obs_size / self.obs_range
        pixels_ahead_vehicle = (self.obs_range / 2 - self.d_behind) * pixels_per_meter
        self.birdeye_params = {
            'screen_size': self.obs_size,
            'pixels_per_meter': pixels_per_meter,  
            'pixels_ahead_vehicle': pixels_ahead_vehicle,
            'max_past_step':self.max_past_step}

    @staticmethod
    def _sensor_transform(values):
        x, y, z, pitch, yaw, roll = [float(value) for value in values]
        return carla.Transform(
            carla.Location(x=x, y=y, z=z),
            carla.Rotation(pitch=pitch, yaw=yaw, roll=roll),
        )

    @staticmethod
    def _safe_float(value, default=0.0):
        try:
            value = float(value)
        except Exception:
            return default
        if not math.isfinite(value):
            return default
        return value

    @classmethod
    def _vector_dict(cls, value):
        if value is None:
            return None
        return {
            "x": cls._safe_float(getattr(value, "x", 0.0)),
            "y": cls._safe_float(getattr(value, "y", 0.0)),
            "z": cls._safe_float(getattr(value, "z", 0.0)),
        }

    @classmethod
    def _rotation_dict(cls, value):
        if value is None:
            return None
        return {
            "pitch": cls._safe_float(getattr(value, "pitch", 0.0)),
            "yaw": cls._safe_float(getattr(value, "yaw", 0.0)),
            "roll": cls._safe_float(getattr(value, "roll", 0.0)),
        }

    @classmethod
    def _transform_dict(cls, value):
        if value is None:
            return None
        return {
            "location": cls._vector_dict(getattr(value, "location", None)),
            "rotation": cls._rotation_dict(getattr(value, "rotation", None)),
        }

    @classmethod
    def _control_dict(cls, value):
        if value is None:
            return None
        fields = (
            "throttle",
            "steer",
            "brake",
            "hand_brake",
            "reverse",
            "manual_gear_shift",
            "gear",
        )
        return {field: getattr(value, field, None) for field in fields}

    @classmethod
    def _bounding_box_dict(cls, value):
        if value is None:
            return None
        return {
            "location": cls._vector_dict(getattr(value, "location", None)),
            "extent": cls._vector_dict(getattr(value, "extent", None)),
            "rotation": cls._rotation_dict(getattr(value, "rotation", None)),
        }

    @classmethod
    def _vehicle_motion_dict(cls, velocity, acceleration, angular_velocity, control):
        vx = cls._safe_float(getattr(velocity, "x", 0.0))
        vy = cls._safe_float(getattr(velocity, "y", 0.0))
        vz = cls._safe_float(getattr(velocity, "z", 0.0))
        ax = cls._safe_float(getattr(acceleration, "x", 0.0))
        ay = cls._safe_float(getattr(acceleration, "y", 0.0))
        speed_mps = math.sqrt(vx * vx + vy * vy + vz * vz)
        if speed_mps > 0.05:
            longitudinal_accel = (vx * ax + vy * ay) / max(speed_mps, 1e-6)
        else:
            longitudinal_accel = math.sqrt(ax * ax + ay * ay)
        yaw_rate = cls._safe_float(getattr(angular_velocity, "z", 0.0))
        steer = 0.0
        throttle = 0.0
        brake = 0.0
        if control is not None:
            steer = cls._safe_float(getattr(control, "steer", 0.0))
            throttle = cls._safe_float(getattr(control, "throttle", 0.0))
            brake = cls._safe_float(getattr(control, "brake", 0.0))

        if abs(steer) > 0.03:
            turn_state = "right" if steer > 0.0 else "left"
        elif abs(yaw_rate) > 3.0:
            turn_state = "right" if yaw_rate > 0.0 else "left"
        else:
            turn_state = "straight"

        stopped = speed_mps < 0.10
        if brake > 0.05:
            speed_state = "braking"
        elif stopped:
            speed_state = "stopped"
        elif longitudinal_accel > 0.15 or (throttle > 0.05 and brake <= 0.01):
            speed_state = "accelerating"
        elif longitudinal_accel < -0.15:
            speed_state = "decelerating"
        else:
            speed_state = "steady"

        return {
            "turn_state": turn_state,
            "speed_state": speed_state,
            "is_turning_left": turn_state == "left",
            "is_turning_right": turn_state == "right",
            "is_straight": turn_state == "straight",
            "is_accelerating": speed_state == "accelerating",
            "is_decelerating": speed_state == "decelerating",
            "is_braking": speed_state == "braking",
            "is_stopped": stopped,
            "longitudinal_accel_mps2": float(longitudinal_accel),
            "yaw_rate_deg_s": float(yaw_rate),
        }

    @classmethod
    def _vehicle_actor_snapshot(cls, actor, role="npc"):
        transform = actor.get_transform()
        velocity = actor.get_velocity()
        acceleration = actor.get_acceleration()
        angular_velocity = actor.get_angular_velocity()
        try:
            control = actor.get_control()
        except Exception:
            control = None
        return {
            "id": int(getattr(actor, "id", -1)),
            "role": role,
            "type_id": str(getattr(actor, "type_id", "")),
            "is_alive": bool(getattr(actor, "is_alive", True)),
            "transform": cls._transform_dict(transform),
            "velocity": cls._vector_dict(velocity),
            "acceleration": cls._vector_dict(acceleration),
            "angular_velocity": cls._vector_dict(angular_velocity),
            "speed_mps": math.sqrt(
                cls._safe_float(getattr(velocity, "x", 0.0)) ** 2
                + cls._safe_float(getattr(velocity, "y", 0.0)) ** 2
                + cls._safe_float(getattr(velocity, "z", 0.0)) ** 2
            ),
            "control": cls._control_dict(control),
            "motion": cls._vehicle_motion_dict(
                velocity,
                acceleration,
                angular_velocity,
                control,
            ),
            "bounding_box": cls._bounding_box_dict(getattr(actor, "bounding_box", None)),
        }

    def _vehicle_snapshots(self):
        ego_id = getattr(self.ego, "id", None)
        actors = []
        tracked = getattr(self, "vehicle_list", None) or []
        if tracked:
            actors = tracked
        else:
            try:
                actors = list(self.world.get_actors().filter("vehicle.*"))
            except Exception:
                actors = tracked
        snapshots = []
        for actor in actors:
            if actor is None:
                continue
            try:
                role = "ego" if getattr(actor, "id", None) == ego_id else "npc"
                snapshots.append(self._vehicle_actor_snapshot(actor, role=role))
            except Exception as exc:
                snapshots.append(
                    {
                        "id": self._actor_id(actor),
                        "role": "ego" if getattr(actor, "id", None) == ego_id else "npc",
                        "snapshot_error": str(exc),
                    }
                )
        return snapshots

    def _weather_snapshot(self):
        try:
            weather = self.world.get_weather()
        except Exception:
            return {}
        fields = (
            "cloudiness",
            "precipitation",
            "precipitation_deposits",
            "wind_intensity",
            "sun_azimuth_angle",
            "sun_altitude_angle",
            "fog_density",
            "fog_distance",
            "wetness",
        )
        return {field: self._safe_float(getattr(weather, field, 0.0)) for field in fields}

    def _make_carla_tick_record(self, frame, substep, context, route_guided_used=False):
        return {
            "context": str(context),
            "frame": int(frame),
            "episode_index": int(getattr(self, "reset_step", 0)),
            "episode_token": int(getattr(self, "episode_token", 0)),
            "episode_step": int(getattr(self, "time_step", 0)),
            "physics_substep": int(substep),
            "physics_ticks_per_step": int(self.physics_ticks_per_step),
            "collection_mode": bool(getattr(self, "collection_mode", False)),
            "route_guided_used": bool(route_guided_used),
            "town": str(getattr(self, "town", "")),
            "dt": float(getattr(self, "dt", 0.0)),
            "rl_dt": float(getattr(self, "rl_dt", 0.0)),
            "requested_npc_vehicles": int(getattr(self, "requested_npc_vehicles", 0)),
            "spawned_npc_vehicles": int(getattr(self, "spawned_npc_vehicles", 0)),
            "vehicles": self._vehicle_snapshots(),
            "weather": self._weather_snapshot(),
        }

    def _active_runtime_logger(self):
        logger = current_run_logger()
        if logger is not None:
            self._runtime_logger = logger
            return logger
        logger = getattr(self, "_runtime_logger", None)
        if logger is not None and getattr(logger, "is_active", lambda: False)():
            return logger
        self._runtime_logger = None
        return None

    def _write_carla_tick_record(self, record, reward=None, done=None, truncated=False, info=None, error=None):
        logger = self._active_runtime_logger()
        if logger is None:
            return
        payload = dict(record)
        payload["reward"] = None if reward is None else float(reward)
        payload["done"] = None if done is None else bool(done)
        payload["truncated"] = bool(truncated)
        if info:
            payload["summary"] = {
                "cost": info.get("cost"),
                "terminal_reason": info.get("terminal_reason"),
                "is_success": info.get("is_success"),
                "is_collision": info.get("is_collision"),
                "is_timeout": info.get("is_timeout"),
                "is_offroad": info.get("is_offroad"),
                "route_progress": info.get("route_progress"),
                "route_deviation_distance": info.get("route_deviation_distance"),
                "distance_to_destination": info.get("distance_to_destination"),
                "speed_mps": info.get("speed_mps"),
                "raw_policy_action": info.get("raw_policy_action"),
                "smoothed_action": info.get("smoothed_action"),
                "applied_control": info.get("applied_control"),
                "formal_action_assist_applied": info.get(
                    "formal_action_assist_applied"
                ),
                "formal_reward_breakdown": info.get("formal_reward_breakdown"),
                "formal_cost_breakdown": info.get("formal_cost_breakdown"),
            }
        if error is not None:
            payload["error"] = str(error)
        try:
            logger.write_carla_tick(payload)
        except Exception as exc:
            if "closed file" in str(exc).lower():
                self._runtime_logger = None
            print(f"Runtime CARLA tick logging failed: {exc}", file=sys.stderr)

    def _runtime_event(self, event, payload=None):
        logger = self._active_runtime_logger()
        if logger is None:
            return
        try:
            logger.write_event(event, payload or {})
        except Exception as exc:
            if "closed file" in str(exc).lower():
                self._runtime_logger = None
            print(f"Runtime event logging failed: {exc}", file=sys.stderr)

    def reset(self, seed=None, options=None):  # NOSONAR
        # We need the following line to seed self.np_random
        super().reset(seed=seed)
        self._set_client_timeout(self._active_client_timeout())

        max_reset_retries = self.reset_max_retries
        last_reset_error = None

        def reset_stage(stage, reset_attempt, **payload):
            payload.update({
                "stage": stage,
                "reset_attempt": reset_attempt + 1,
                "episode_token": int(self.episode_token),
            })
            self._runtime_event("carla_reset_stage", payload)

        for reset_attempt in range(max_reset_retries):  # NOSONAR
                self._runtime_event(
                    "carla_reset_start",
                    {
                        "reset_attempt": reset_attempt + 1,
                        "max_reset_retries": max_reset_retries,
                        "next_episode_token": int(self.episode_token + 1),
                    },
                )
                self.episode_token += 1
                reset_stage("clear_actors_start", reset_attempt)
                self._deactivate_sensor_managers()
                # Delete NPC
                self._clear_all_actors()
                self.sensor_list.clear()
                self.vehicle_list.clear()
                self.walker_list.clear()
                self.walker_ai_list.clear()
                reset_stage("clear_actors_complete", reset_attempt)

                # Clear local route planer
                self.local_route_planer = None
                self.target_waypoint = None
                self.controller = None
                self._last_route_replan_step = -1
                self._last_route_replan_location = None
                self.reference_route = None
                self.reference_route_start = None
                self.reference_route_destination = None
                self._route_segments = []

                # Clear sensor objects
                self.ego = None
                self.collision_sensor = None
                self.lane_invasion_sensor = None
                self.camera_left = None
                self.camera_mid = None
                self.camera_right = None
                self.lidar = None

                # Action info update
                self.last_action = np.array([0.0, 0.0])
                self.requested_action = np.array([0.0, 0.0])
                self.current_action = np.array([0.0, 0.0])
                self.executed_action = np.array([0.0, 0.0])
                self.applied_action = np.array([0.0, 0.0])
                self.applied_control = np.array([0.0, 0.0, 0.0])
                self.anti_stall_forced = False
                self.anti_stall_active = False
                self.min_moving_forced = False
                self.throttle_before_envelope = 0.0
                self.throttle_after_envelope = 0.0
                self.steer_safety_clamped = False
                self.steer_safety_speed_limited = False
                self.low_speed_steps = 0
                self.stuck_consecutive_steps = 0
                self.progress_stall_consecutive_steps = 0
                self.zero_throttle_consecutive_steps = 0
                self.empty_control_consecutive_steps = 0
                self.collection_recovery_consecutive_steps = 0
                self.collection_recovery_latch_remaining_steps = 0
                self.collection_recovery_active = False
                self.collection_recovery_reason = ""
                self.collection_strict_route_active = False
                self.collection_stalled_consecutive_steps = 0
                self.collection_low_speed_no_progress_active = False
                self.collection_low_speed_brake_suppressed = False
                self.collection_safe_random_window_active = False
                self.collection_safety_deviation_m = 0.0
                self.collection_safety_yaw_rad = 0.0
                self.collection_safety_speed_mps = 0.0
                self.collection_safety_progress_delta_m = 0.0
                self.episode_control_steps = 0
                self.zero_throttle_steps = 0
                self.empty_control_steps = 0
                self.formal_emergency_blocked = False
                self.formal_emergency_distance = 0.0
                self.formal_emergency_front_distance = float("inf")
                self.emergency_blocked_consecutive_steps = 0
                self.formal_throttle_cap = 1.0
                self.formal_actor_only_envelope_active = False
                self.formal_actor_only_throttle_cap = 1.0
                self.formal_actor_only_brake_request = 0.0
                self.formal_actor_only_envelope_reason = ""
                self.formal_action_assist_applied = False
                self.formal_action_assist_reason = ""
                self._last_reward_components = {}
                self._last_cost_components = {}
                self.offroad_consecutive_steps = 0
                self.solid_or_offroad_consecutive_steps = 0
                self.route_deviation_consecutive_steps = 0
                self._effective_offroad_terminal_grace_steps = (
                    self._effective_terminal_grace(
                        self._active_offroad_terminal_grace_steps()
                    )
                )
                self._effective_solid_or_offroad_terminal_grace_steps = (
                    self._effective_terminal_grace(
                        self._active_solid_or_offroad_terminal_grace_steps()
                    )
                )
                self._effective_route_deviation_grace_steps = (
                    self._effective_terminal_grace(self.route_deviation_grace_steps)
                )
                self._last_offroad_active = False
                self._last_solid_or_offroad_active = False
                self._last_wheel_offroad_active = False
                self._last_solid_boundary_active = False
                self._last_solid_line_touch_active = False
                self._last_lane_invasion_solid_active = False
                self._last_lane_invasion_history_len = 0
                self._last_boundary_violation = {}
                self._last_route_deviation_active = False
                self.episode_reward_return = 0.0
                self.episode_cost_return = 0.0
                self._motion_counters_refreshed_step = -1
                self._route_guided_control_pending = None
                self._last_route_guided_diagnostics = {}
                self._last_collection_curriculum_diagnostics = {}
                self._last_route_guided_target_index = 0
                self._last_route_guided_target_path_distance = 0.0
                self._reset_route_guided_pid_active = False
                self._reset_envmodel_warmup_action_active = False
                self._last_reset_route_guided_used = False
                self._last_reset_warmup_ticks = 0
                self._last_reset_route_progress_post_warmup = 0.0
                self._last_reset_route_deviation_post_warmup = 0.0
                self._last_reset_initial_speed_mps = 0.0
                self._last_route_progress = 0.0
                self._last_route_deviation = 0.0
                self._last_route_progress_delta = 0.0
                self.number_of_vehicles = self._effective_npc_vehicle_count()
                self.requested_npc_vehicles = max(0, int(self.number_of_vehicles))
                self.spawned_npc_vehicles = 0
                self._last_adaptive_target_speed = max(
                    float(self.min_ego_speed),
                    float(self.target_speed_mps),
                )
                self._last_nearby_npc_count = 0
                self._last_front_vehicle_distance = float("inf")
                self._last_route_curvature = 0.0
                self._last_adaptive_steer_limit = float(self.formal_max_steer)
                self._last_traffic_pressure = 0.0
                self._last_adaptive_throttle_cap = float(self.min_moving_throttle)
                self._last_adaptive_safety_distance = 0.0
                self._last_base1_spawn_filter_stats = {}
                self.info = {}

                self.time_step = 0
                # Traffic Manager
                reset_stage("traffic_manager_start", reset_attempt)
                try:
                    self._set_synchronous_mode(True)
                    self._set_traffic_manager()
                except Exception as exc:
                    if not _is_carla_timeout_exception(exc):
                        raise
                    self.carla_timeout_count += 1
                    self.reset_fail_count += 1
                    self.terminal_reason = "carla_reset_timeout"
                    last_reset_error = RuntimeError(
                        "CARLA reset traffic-manager setup timed out "
                        f"(attempt {reset_attempt + 1}/{max_reset_retries}): {exc}"
                    )
                    self._print_step_failure_diagnostics(
                        "CARLA reset traffic-manager timeout",
                        exc,
                    )
                    self._runtime_event(
                        "carla_reset_retry",
                        {
                            "reason": str(last_reset_error),
                            "reset_attempt": reset_attempt + 1,
                            "reset_fail_count": int(self.reset_fail_count),
                            "carla_timeout_count": int(self.carla_timeout_count),
                        },
                    )
                    self._clear_all_actors()
                    continue
                reset_stage("traffic_manager_complete", reset_attempt)

                # Spawn the ego vehicle 
    
                ego_spawn_times = 0
                ego_spawned = False
                reset_stage("ego_spawn_start", reset_attempt)
                while ego_spawn_times < self.max_ego_spawn_times:
                    self.start_transform = self._start_transform_for_reset()
                    if self._try_spawn_ego_vehicle_at(self.start_transform):
                        ego_spawned = True
                        break
                    else:
                        print("Spawn vehicle Again!")
                        ego_spawn_times += 1
                        time.sleep(self.ego_spawn_retry_sleep)
                reset_stage(
                    "ego_spawn_complete" if ego_spawned else "ego_spawn_failed",
                    reset_attempt,
                    ego_spawn_attempts=int(ego_spawn_times + (1 if ego_spawned else 0)),
                )
                if not ego_spawned:
                    last_reset_error = RuntimeError(
                        f"Failed to spawn ego after {self.max_ego_spawn_times} tries "
                        f"(reset attempt {reset_attempt + 1}/{max_reset_retries})."
                    )
                    self.reset_fail_count += 1
                    self._runtime_event(
                        "carla_reset_retry",
                        {
                            "reason": str(last_reset_error),
                            "reset_attempt": reset_attempt + 1,
                            "reset_fail_count": int(self.reset_fail_count),
                        },
                    )
                    continue

                # Spawn surrounding vehicles. The configured number is the target
                # NPC count, excluding the ego vehicle.
                reset_stage("npc_spawn_start", reset_attempt)
                self.number_of_vehicles = self._effective_npc_vehicle_count()
                requested_npc_vehicles = max(0, int(self.number_of_vehicles))
                self.requested_npc_vehicles = requested_npc_vehicles
                vehicle_spawn_candidates = self._base1_vehicle_spawn_candidates()
                spawn_filter_stats = dict(self._last_base1_spawn_filter_stats)
                spawned_npc_vehicles = 0
                for spawn_point in vehicle_spawn_candidates:
                    if spawned_npc_vehicles >= requested_npc_vehicles:
                        break
                    if self._try_spawn_random_vehicle_at(
                            spawn_point, number_of_wheels=[4]):
                        spawned_npc_vehicles += 1
                if spawned_npc_vehicles < requested_npc_vehicles:
                    print(
                        "NPC vehicle spawn warning: requested={}, spawned={}, "
                        "available_spawn_points={}.".format(
                            requested_npc_vehicles,
                            spawned_npc_vehicles,
                            len(vehicle_spawn_candidates),
                        ))
                print(
                    "NPC vehicles spawned: requested={}, spawned={}, "
                    "base1_candidates={}, spawn_radius_m={}, "
                    "exclusion_radius_m={}, start_corridor_rejected={}, "
                    "route_keep_clear_rejected={}.".format(
                        requested_npc_vehicles,
                        spawned_npc_vehicles,
                        len(vehicle_spawn_candidates),
                        float(self.npc_base1_spawn_radius_m),
                        float(self.npc_spawn_exclusion_radius),
                        int(spawn_filter_stats.get("excluded_start_corridor", 0)),
                        int(spawn_filter_stats.get("excluded_route_keep_clear", 0)),
                    ))
                self.spawned_npc_vehicles = spawned_npc_vehicles
                reset_stage(
                    "npc_spawn_complete",
                    reset_attempt,
                    requested_npc_vehicles=int(requested_npc_vehicles),
                    spawned_npc_vehicles=int(spawned_npc_vehicles),
                    spawn_candidates=int(len(vehicle_spawn_candidates)),
                    spawn_filter_stats=spawn_filter_stats,
                )
                minimum_spawned = min(
                    requested_npc_vehicles,
                    int(self.minimum_spawned_npc_vehicles),
                )
                if spawned_npc_vehicles < minimum_spawned:
                    last_reset_error = RuntimeError(
                        "NPC vehicle spawn below formal minimum: "
                        f"requested={requested_npc_vehicles}, "
                        f"spawned={spawned_npc_vehicles}, "
                        f"minimum={minimum_spawned}"
                    )
                    self.reset_fail_count += 1
                    self._runtime_event(
                        "carla_reset_retry",
                        {
                            "reason": str(last_reset_error),
                            "reset_attempt": reset_attempt + 1,
                            "reset_fail_count": int(self.reset_fail_count),
                        },
                    )
                    continue

                startup_traffic = self._traffic_context(0.0)
                startup_front_distance = float(
                    startup_traffic["front_vehicle_distance"]
                )
                startup_front_clear = (
                    not math.isfinite(startup_front_distance)
                    or startup_front_distance >= self.npc_start_front_clearance_m
                )
                reset_stage(
                    "npc_start_safety_check",
                    reset_attempt,
                    start_safe=bool(startup_front_clear),
                    front_vehicle_distance_m=startup_front_distance,
                    front_clearance_m=float(self.npc_start_front_clearance_m),
                    nearby_npc_count=int(startup_traffic["nearby_npc_count"]),
                    spawn_filter_stats=spawn_filter_stats,
                )
                if not startup_front_clear:
                    last_reset_error = RuntimeError(
                        "Unsafe NPC start placement: "
                        f"front_vehicle_distance={startup_front_distance:.3f}m "
                        f"clearance={self.npc_start_front_clearance_m:.3f}m"
                    )
                    self.reset_fail_count += 1
                    self._runtime_event(
                        "carla_reset_retry",
                        {
                            "reason": str(last_reset_error),
                            "reset_attempt": reset_attempt + 1,
                            "reset_fail_count": int(self.reset_fail_count),
                            "front_vehicle_distance_m": startup_front_distance,
                            "front_clearance_m": float(
                                self.npc_start_front_clearance_m
                            ),
                        },
                    )
                    self._clear_all_actors()
                    continue

                # Spawn pedestrians
                random.shuffle(self.walker_spawn_points)
                count = self.number_of_walkers
                if count > 0:
                    for spawn_point in self.walker_spawn_points:
                        if self._try_spawn_random_walker_at(spawn_point):
                            count -= 1
                        if count <= 0:
                            break
                while count > 0:
                    if self._try_spawn_random_walker_at(random.choice(self.walker_spawn_points)):
                        count -= 1

                # Reset Display_manager
                self.display_manager.clear()

                # Add sensors
                reset_stage("sensor_setup_start", reset_attempt)
                self.collision_sensor = CollisionSensor(
                    self.ego,
                    episode_token=self.episode_token,
                    episode_token_getter=self._current_episode_token,
                )
                self.sensor_list.append(self.collision_sensor.sensor)
                self.lane_invasion_sensor = LaneInvasionSensor(self.ego)
                if self.lane_invasion_sensor.sensor is not None:
                    self.sensor_list.append(self.lane_invasion_sensor.sensor)

                # Add Road map
                self.global_birdeye_render = BirdeyeRender(
                    self.world,
                    self.birdeye_params, 
                    self.display_manager,
                    display_pos=[1, 0],
                    global_view = True)

                self.local_birdeye_render = BirdeyeRender(
                    self.world,
                    self.birdeye_params,
                    self.display_manager,
                    display_pos=[1, 2])

                self.global_birdeye_render.set_hero(self.ego)
                self.local_birdeye_render.set_hero(self.ego)
                
                self.camera_left = None
                self.camera_right = None

                # Add RGB sensor
                if self.spawn_display_side_cameras:
                    self.camera_left = CameraManager(
                        Cameras['rgb'],
                        self.ego, self._sensor_transform(self.camera_left_transform),
                        self.display_manager,[0, 0],
                        episode_token=self.episode_token,
                        episode_token_getter=self._current_episode_token)
                    self.sensor_list.append(self.camera_left.sensor)

                self.camera_mid = CameraManager(
                    Cameras['rgb'],
                    self.ego, self._sensor_transform(self.camera_mid_transform),
                    self.display_manager,[0, 1],
                    episode_token=self.episode_token,
                    episode_token_getter=self._current_episode_token)
                self.sensor_list.append(self.camera_mid.sensor)

                if self.spawn_display_side_cameras:
                    self.camera_right = CameraManager(
                        Cameras['rgb'],
                        self.ego, self._sensor_transform(self.camera_right_transform),
                        self.display_manager,[0, 2],
                        episode_token=self.episode_token,
                        episode_token_getter=self._current_episode_token)
                    self.sensor_list.append(self.camera_right.sensor)

                # Add Lidar
                self.lidar = CameraManager(
                    Cameras['lidar'],
                    self.ego, self._sensor_transform(self.lidar_transform),
                    self.display_manager, [1, 1],
                    episode_token=self.episode_token,
                    episode_token_getter=self._current_episode_token)
                self.sensor_list.append(self.lidar.sensor)
                reset_stage(
                    "sensor_setup_complete",
                    reset_attempt,
                    sensor_count=int(len(self.sensor_list)),
                )

                # Set destination
                reset_stage("route_setup_start", reset_attempt)
                start_transform = self.ego.get_transform()
    
                self.dest_transform = vec2carla_transform(self.destination)
                self.dest = self.dest_transform
                if start_transform.location.distance(self.dest.location) <= self.distances_from_start:
                    raise ValueError("Destination is too close to the configured start point.")

                # route_planer
                if self.route_reference_start_to_destination:
                    route_start = self._project_to_driving_location(self.start_transform.location)
                else:
                    route_start = self._project_to_driving_location(start_transform.location)
                route_destination = self._project_to_driving_location(self.dest.location)
                route = self._trace_route(route_start, route_destination)
                if not self._set_route_plan(route, route_start, route_destination):
                    raise RuntimeError("Global route planner returned an empty route.")
                self.reference_route = route
                self.reference_route_start = route_start
                self.reference_route_destination = route_destination
                route_progress_pre_warmup, route_deviation_pre_warmup = (
                    self._route_progress_and_deviation(start_transform.location)
                )
                self._last_route_progress = route_progress_pre_warmup
                self._last_route_deviation = route_deviation_pre_warmup
                self._last_route_progress_delta = 0.0
                reset_stage(
                    "route_setup_complete",
                    reset_attempt,
                    route_length=int(len(route)),
                    route_progress_pre_warmup_m=float(route_progress_pre_warmup),
                    route_deviation_pre_warmup_m=float(route_deviation_pre_warmup),
                    route_deviation_m=float(route_deviation_pre_warmup),
                    route_reference_start_to_destination=bool(
                        self.route_reference_start_to_destination
                    ),
                )

                reset_route_guided_used = self._reset_route_guided_pid_enabled()
                self._reset_route_guided_pid_active = reset_route_guided_used
                if reset_route_guided_used:
                    self.controller = VehiclePIDController(
                        vehicle = self.ego,
                        args_lateral=self.pid_lateral_city_args,
                        args_longitudinal=self.pid_longitudinal_city_args,
                        max_throttle=max(0.75, self.route_guided_min_start_throttle),
                        max_brake=self.max_brake,
                        max_steering=self.route_guided_max_steer)
                
                # Update timesteps
                self.time_step = 1
                self.reset_step += 1
                self._last_route_replan_step = 0
                self._last_route_replan_location = carla.Location(
                    x=start_transform.location.x,
                    y=start_transform.location.y,
                    z=start_transform.location.z)

                self.isCollided = False
                self.isTimeOut = False
                self.isSuccess = False
                self.isOutOfLane = False
                self.isOutOfRoute = False
                self.isStuck = False
                self.isIdleStuck = False
                self.isSolidOrOffroad = False
                self.isSpecialSpeed = False
                self.terminal_reason = ""
                if reset_route_guided_used:
                    self._set_ego_forward_speed(self.reset_start_speed)
                warmup_ticks = max(3, self.physics_ticks_per_step)
                if reset_route_guided_used:
                    warmup_ticks = max(warmup_ticks, self.route_guided_reset_warmup_ticks)
                self._last_reset_route_guided_used = bool(reset_route_guided_used)
                self._last_reset_warmup_ticks = int(warmup_ticks)
                reset_stage(
                    "reset_warmup_start",
                    reset_attempt,
                    warmup_ticks=int(warmup_ticks),
                    route_guided_used=bool(reset_route_guided_used),
                    formal_envmodel_reset_warmup=bool(
                        self.formal_envmodel_reset_warmup
                    ),
                )
                reset_warmup_failed = False
                for _ in range(warmup_ticks):
                    try:
                        if reset_route_guided_used:
                            warmup_action = self.route_guided_action()
                            warmup_control = self._consume_route_guided_control(warmup_action)
                            self._reset_envmodel_warmup_action_active = True
                            try:
                                if warmup_control is not None:
                                    self.ego.apply_control(warmup_control)
                                elif warmup_action is not None:
                                    self.ego.apply_control(
                                        self._action_to_control(warmup_action)
                                    )
                            finally:
                                self._reset_envmodel_warmup_action_active = False
                        else:
                            self._set_ego_forward_speed(self.reset_start_speed)
                        frame = self._tick_world()
                        self._set_spectator()
                        self._wait_for_sensor_frame(frame)
                        if (
                            reset_route_guided_used
                            and not self.collection_mode
                            and self.formal_envmodel_reset_speed_cap_mps > 0.0
                            and self.ego is not None
                            and get_speed(self.ego)
                            > self.formal_envmodel_reset_speed_cap_mps
                        ):
                            self._set_ego_forward_speed(
                                self.formal_envmodel_reset_speed_cap_mps
                            )
                        self._write_carla_tick_record(
                            self._make_carla_tick_record(
                                frame,
                                substep=0,
                                context="reset_warmup",
                                route_guided_used=reset_route_guided_used,
                            )
                        )
                    except Exception as exc:
                        if not _is_carla_timeout_exception(exc):
                            raise
                        self.carla_timeout_count += 1
                        self.reset_fail_count += 1
                        self.terminal_reason = "carla_reset_timeout"
                        last_reset_error = RuntimeError(
                            "CARLA reset warmup timed out "
                            f"(attempt {reset_attempt + 1}/{max_reset_retries}): {exc}"
                        )
                        self._print_step_failure_diagnostics(
                            "CARLA reset warmup timeout",
                            exc,
                        )
                        self._runtime_event(
                            "carla_reset_retry",
                            {
                                "reason": str(last_reset_error),
                                "reset_attempt": reset_attempt + 1,
                                "reset_fail_count": int(self.reset_fail_count),
                                "carla_timeout_count": int(self.carla_timeout_count),
                            },
                        )
                        reset_warmup_failed = True
                        break
                self._reset_route_guided_pid_active = False
                self._reset_envmodel_warmup_action_active = False
                self._route_guided_control_pending = None
                if reset_route_guided_used and not self.collection_mode:
                    self.controller = None
                if reset_warmup_failed:
                    self._clear_all_actors()
                    continue
                if self.local_route_planer is not None:
                    self.local_waypoints, _, self.front_vehicle, _ = (
                        self.local_route_planer.run_step()
                    )
                    self.target_waypoint = self._state_reference_waypoint()
                route_progress_post_warmup = self._last_route_progress
                route_deviation_post_warmup = self._last_route_deviation
                reset_initial_speed_mps = 0.0
                if (
                    reset_route_guided_used
                    and not self.collection_mode
                    and self.formal_envmodel_reset_speed_cap_mps > 0.0
                    and self.ego is not None
                    and get_speed(self.ego)
                    > self.formal_envmodel_reset_speed_cap_mps
                ):
                    self._set_ego_forward_speed(
                        self.formal_envmodel_reset_speed_cap_mps
                    )
                if self.ego is not None and len(self.path) >= 2:
                    reset_initial_speed_mps = float(get_speed(self.ego))
                    route_progress_post_warmup, route_deviation_post_warmup = (
                        self._route_progress_and_deviation(self.ego.get_location())
                    )
                    self._last_route_progress = route_progress_post_warmup
                    self._last_route_deviation = route_deviation_post_warmup
                    self._last_route_progress_delta = 0.0
                    self._motion_counters_refreshed_step = -1
                post_warmup_traffic = self._traffic_context(reset_initial_speed_mps)
                post_warmup_front_distance = float(
                    post_warmup_traffic["front_vehicle_distance"]
                )
                post_warmup_front_clear = (
                    not math.isfinite(post_warmup_front_distance)
                    or post_warmup_front_distance >= self.npc_start_front_clearance_m
                )
                if (
                    reset_route_guided_used
                    and not self.collection_mode
                    and not post_warmup_front_clear
                ):
                    last_reset_error = RuntimeError(
                        "Unsafe formal reset after envmodel warmup: "
                        f"front_vehicle_distance={post_warmup_front_distance:.3f}m "
                        f"clearance={self.npc_start_front_clearance_m:.3f}m"
                    )
                    self.reset_fail_count += 1
                    reset_stage(
                        "reset_post_warmup_start_blocked",
                        reset_attempt,
                        front_vehicle_distance_m=post_warmup_front_distance,
                        front_clearance_m=float(self.npc_start_front_clearance_m),
                        nearby_npc_count=int(post_warmup_traffic["nearby_npc_count"]),
                    )
                    self._runtime_event(
                        "carla_reset_retry",
                        {
                            "reason": str(last_reset_error),
                            "reset_attempt": reset_attempt + 1,
                            "reset_fail_count": int(self.reset_fail_count),
                            "front_vehicle_distance_m": post_warmup_front_distance,
                            "front_clearance_m": float(
                                self.npc_start_front_clearance_m
                            ),
                        },
                    )
                    self._clear_all_actors()
                    continue
                self._last_reset_initial_speed_mps = float(reset_initial_speed_mps)
                self._last_reset_route_progress_post_warmup = float(
                    route_progress_post_warmup
                )
                self._last_reset_route_deviation_post_warmup = float(
                    route_deviation_post_warmup
                )
                reset_stage(
                    "reset_warmup_complete",
                    reset_attempt,
                    route_guided_used=bool(reset_route_guided_used),
                    warmup_ticks=int(warmup_ticks),
                    initial_speed_mps=float(reset_initial_speed_mps),
                    route_progress_post_warmup_m=float(route_progress_post_warmup),
                    route_deviation_post_warmup_m=float(route_deviation_post_warmup),
                    route_deviation_m=float(route_deviation_post_warmup),
                )
                if (
                    self.route_reference_start_to_destination
                    and self.terminate_on_route_deviation
                    and self.route_deviation_terminal_distance > 0.0
                    and route_deviation_post_warmup > self.route_deviation_terminal_distance
                ):
                    last_reset_error = RuntimeError(
                        "Fixed start-to-destination route deviation after reset warmup: "
                        f"deviation={route_deviation_post_warmup:.3f}m "
                        f"limit={self.route_deviation_terminal_distance:.3f}m"
                    )
                    self.reset_fail_count += 1
                    self.terminal_reason = "reset_route_deviation"
                    self._runtime_event(
                        "carla_reset_retry",
                        {
                            "reason": str(last_reset_error),
                            "reset_attempt": reset_attempt + 1,
                            "reset_fail_count": int(self.reset_fail_count),
                            "route_progress_post_warmup_m": float(
                                route_progress_post_warmup
                            ),
                            "route_deviation_post_warmup_m": float(
                                route_deviation_post_warmup
                            ),
                            "route_deviation_terminal_distance": float(
                                self.route_deviation_terminal_distance
                            ),
                        },
                    )
                    self._clear_all_actors()
                    continue
                # local birdeye render first in order to have bev data

                reset_stage("obs_build_start", reset_attempt)
                self.local_birdeye_render.render()
                self.lidar.birdeye = self.local_birdeye_render.data
                self.display_manager.render()
                
                obs = self._get_obs()
                self.info.update(self._get_cost())
                self.info.update(self._get_step_info(False))
                reset_stage("obs_build_complete", reset_attempt)
                self._runtime_event(
                    "carla_reset_complete",
                    {
                        "episode_index": int(self.reset_step),
                        "episode_token": int(self.episode_token),
                        "spawned_npc_vehicles": int(self.spawned_npc_vehicles),
                        "requested_npc_vehicles": int(self.requested_npc_vehicles),
                        "info": self.info,
                    },
                )
                
                self._set_spectator()
                
                return obs, copy.deepcopy(self.info)
        self._clear_all_actors()
        if last_reset_error is None:
            last_reset_error = RuntimeError(
                f"CARLA reset failed after {max_reset_retries} attempts."
            )
        self._runtime_event(
            "carla_reset_failed",
            {
                "max_reset_retries": max_reset_retries,
                "reset_fail_count": int(self.reset_fail_count),
                "error": str(last_reset_error),
            },
        )
        raise last_reset_error
                
    def _make_carla_client(self,host,port):
        """
        Get a random carla position on the line between start and dest.
        """
        deadline = time.monotonic() + max(1.0, self.carla_connect_timeout)
        last_error = None
        while time.monotonic() < deadline:
            try:
                print("Connecting to Carla server...")
                self.client = carla.Client(host, port)
                self.client.set_timeout(self.carla_client_timeout)
                # Set map
                self.world = self.client.load_world(self.town)
                self.map = self.world.get_map()
                break
            except Exception as exc:
                last_error = exc
                print(
                    "Fail to connect to carla-server...sleeping for "
                    f"{self.carla_connect_retry_sleep:.1f}"
                )
                time.sleep(
                    min(
                        self.carla_connect_retry_sleep,
                        max(0.0, deadline - time.monotonic()),
                    )
                )
        else:
            raise RuntimeError(
                "CARLA connection failed: "
                f"host={host} port={port} town={self.town} "
                f"connect_timeout={self.carla_connect_timeout:.1f}s "
                f"client_timeout={self.carla_client_timeout:.1f}s "
                f"last_error={last_error}"
            ) from last_error
        print("=====Connecting sucess !!=====")
    
    def _set_traffic_manager(self):
        """
        Set up traffic manager.
        """
        self.traffic_manager.set_synchronous_mode(True)
        self.traffic_manager.set_global_distance_to_leading_vehicle(float(self.tm_distance))
        self.traffic_manager.set_respawn_dormant_vehicles(
            self.tm_respawn_dormant_vehicles
        )
        tm_random_seed = self.tm_random_seed
        if self.tm_randomize_seed_per_reset:
            tm_random_seed = random.randrange(0, 2 ** 31)
        self.traffic_manager.set_random_device_seed(tm_random_seed)
        if self.tm_target_speed_mps > 0.0:
            self.traffic_manager.global_percentage_speed_difference(0.0)
        else:
            self.traffic_manager.global_percentage_speed_difference(float(self.tm_speed_difference))
        self.traffic_manager.set_hybrid_physics_mode(bool(self.tm_hybrid_physics))
        if self.tm_hybrid_physics:
            if hasattr(self.traffic_manager, 'set_hybrid_physics_radius'):
                self.traffic_manager.set_hybrid_physics_radius(float(self.tm_hybrid_radius))
            elif hasattr(self.traffic_manager, 'set_hybrid_mode_radius'):
                self.traffic_manager.set_hybrid_mode_radius(float(self.tm_hybrid_radius))

    def _apply_npc_speed_control(self, vehicle):
        if self.tm_target_speed_mps > 0.0:
            target_speed_mps = float(self.tm_target_speed_mps)
            if hasattr(self.traffic_manager, 'set_desired_speed'):
                # 中文说明：CARLA Traffic Manager API 只接受 km/h，这里是唯一边界转换。
                self.traffic_manager.set_desired_speed(vehicle, target_speed_mps * 3.6)
                return
            # 中文说明：CARLA speed_limit API 返回 km/h，这里转回项目统一的 m/s。
            speed_limit_mps = max(0.1, float(vehicle.get_speed_limit()) / 3.6)
            speed_difference = 100.0 * (1.0 - target_speed_mps / speed_limit_mps)
            self.traffic_manager.vehicle_percentage_speed_difference(vehicle, speed_difference)
            return
        self.traffic_manager.vehicle_percentage_speed_difference(vehicle, float(self.tm_speed_difference))

    def _create_vehicle_bluepprint(self,
                                   actor_filter,
                                   color=None,
                                   number_of_wheels=None):
        """
        Create the blueprint for a specific actor type.
        Args:
            actor_filter: a string indicating the actor type, e.g, 'vehicle.lincoln*'.
        Returns:
            bp: the blueprint object of carla.
        """
        if number_of_wheels is None:
            number_of_wheels = [4]
        blueprints = self.world.get_blueprint_library().filter(actor_filter)
        blueprint_library = []
        for nw in number_of_wheels:
            blueprint_library = blueprint_library + [
                x for x in blueprints
                if int(x.get_attribute('number_of_wheels')) == nw
            ]
        bp = random.choice(blueprint_library)
        if bp.has_attribute('color'):
            if not color:
                color = random.choice(
                    bp.get_attribute('color').recommended_values)
            bp.set_attribute('color', color)
        return bp


    def _set_synchronous_mode(self, synchronous=True):
        """
        Set whether to use the synchronous mode.
        """
        settings = self.world.get_settings()
        needs_apply = settings.synchronous_mode != synchronous
        settings.synchronous_mode = synchronous
        no_rendering_mode = self.carla_no_rendering_mode if synchronous else False
        if bool(settings.no_rendering_mode) != no_rendering_mode:
            needs_apply = True
        settings.no_rendering_mode = no_rendering_mode
        if synchronous:
            fixed = settings.fixed_delta_seconds
            max_substeps = max(
                1,
                int(np.ceil(self.dt / max(self.max_substep_delta_time, 1e-6))),
            )
            if fixed is None or abs(float(fixed) - float(self.dt)) > 1e-9:
                needs_apply = True
            if bool(settings.substepping) != bool(self.enable_physics_substepping):
                needs_apply = True
            if abs(float(settings.max_substep_delta_time) - self.max_substep_delta_time) > 1e-9:
                needs_apply = True
            if int(settings.max_substeps) != max_substeps:
                needs_apply = True
            settings.fixed_delta_seconds = self.dt
            settings.substepping = self.enable_physics_substepping
            settings.max_substep_delta_time = self.max_substep_delta_time
            settings.max_substeps = max_substeps
        elif settings.fixed_delta_seconds is not None:
            settings.fixed_delta_seconds = None
            needs_apply = True
        if needs_apply:
            self.world.apply_settings(settings)
        self.settings = settings
    
    def _set_spectator(self):
        """
        Set spectator view.
        """
        if not self.enable_spectator:
            return
        transform = self.ego.get_transform()
        self.spectator.set_transform(
            carla.Transform(transform.location + 
            carla.Location(z=50),
            carla.Rotation(yaw=180,pitch=-90)))

    def _set_ego_forward_speed(self, speed):
        if self.ego is None or speed <= 0:
            return
        yaw = np.deg2rad(self.ego.get_transform().rotation.yaw)
        velocity = carla.Vector3D(
            x=float(speed * np.cos(yaw)),
            y=float(speed * np.sin(yaw)),
            z=0.0)
        self.ego.set_target_velocity(velocity)
        if self._anti_stall_enabled():
            self.applied_control[0] = max(self.applied_control[0], self.min_moving_throttle)

    def _project_to_driving_location(self, location):
        try:
            waypoint = self.map.get_waypoint(
                location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving)
        except TypeError:
            waypoint = self.map.get_waypoint(location, True, carla.LaneType.Driving)
        if waypoint is None:
            return location
        return waypoint.transform.location

    @staticmethod
    def _normalize_degrees(value):
        return ((float(value) + 180.0) % 360.0) - 180.0

    @staticmethod
    def _yaw_from_locations(start_location, end_location):
        dx = float(end_location.x) - float(start_location.x)
        dy = float(end_location.y) - float(start_location.y)
        if dx * dx + dy * dy <= 1e-6:
            return None
        return math.degrees(math.atan2(dy, dx))

    def _start_route_direction_yaw(self, start_location):
        if self.map is None:
            return None
        destination_location = vec2carla_transform(self.destination).location
        try:
            route_start = self._project_to_driving_location(start_location)
            route_destination = self._project_to_driving_location(destination_location)
            route = self._trace_route(route_start, route_destination)
        except Exception:
            route = []
            route_start = start_location

        for waypoint, _ in route:
            waypoint_location = waypoint.transform.location
            yaw = self._yaw_from_locations(route_start, waypoint_location)
            if yaw is not None:
                return yaw
        return self._yaw_from_locations(route_start, destination_location)

    def _yaw_aligned_to_route_direction(self, lane_yaw, route_yaw):
        if route_yaw is None:
            return float(lane_yaw)
        delta = abs(self._normalize_degrees(float(lane_yaw) - float(route_yaw)))
        if delta > 90.0:
            return self._normalize_degrees(float(lane_yaw) + 180.0)
        return float(lane_yaw)

    def _start_yaw_alignment_enabled(self):
        return bool(
            getattr(
                self,
                'align_start_yaw_to_road',
                getattr(self, 'formal_align_start_yaw_to_road', False),
            )
        )

    def _start_transform_for_reset(self):
        transform = vec2carla_transform(self.start)
        contract_yaw = float(transform.rotation.yaw)
        contract_x = float(transform.location.x)
        contract_y = float(transform.location.y)
        align_start_yaw_to_road = self._start_yaw_alignment_enabled()
        self._last_start_yaw_alignment = {
            "enabled": align_start_yaw_to_road,
            "applied": False,
            "source": "",
            "contract_yaw_deg": contract_yaw,
            "runtime_yaw_deg": contract_yaw,
            "yaw_delta_deg": 0.0,
            "route_yaw_deg": contract_yaw,
            "lane_yaw_deg": contract_yaw,
            "contract_x": contract_x,
            "contract_y": contract_y,
            "runtime_x": contract_x,
            "runtime_y": contract_y,
            "projection_distance_m": 0.0,
        }
        if not align_start_yaw_to_road or self.map is None:
            return transform
        try:
            waypoint = self.map.get_waypoint(
                transform.location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
        except TypeError:
            waypoint = self.map.get_waypoint(
                transform.location,
                True,
                carla.LaneType.Driving,
            )
        if waypoint is None:
            return transform
        lane_yaw = float(waypoint.transform.rotation.yaw)
        route_yaw = self._start_route_direction_yaw(waypoint.transform.location)
        runtime_yaw = self._yaw_aligned_to_route_direction(lane_yaw, route_yaw)
        projected_location = waypoint.transform.location
        projected_z = float(projected_location.z)
        contract_z = float(transform.location.z)
        projection_dx = float(projected_location.x) - contract_x
        projection_dy = float(projected_location.y) - contract_y
        transform.location.x = float(projected_location.x)
        transform.location.y = float(projected_location.y)
        transform.location.z = max(contract_z, projected_z + 0.05)
        transform.rotation.pitch = float(waypoint.transform.rotation.pitch)
        transform.rotation.roll = float(waypoint.transform.rotation.roll)
        transform.rotation.yaw = runtime_yaw
        self._last_start_yaw_alignment = {
            "enabled": True,
            "applied": True,
            "source": "projected_driving_waypoint_route_direction",
            "contract_yaw_deg": contract_yaw,
            "runtime_yaw_deg": runtime_yaw,
            "yaw_delta_deg": self._normalize_degrees(runtime_yaw - contract_yaw),
            "route_yaw_deg": float(runtime_yaw if route_yaw is None else route_yaw),
            "lane_yaw_deg": lane_yaw,
            "contract_x": contract_x,
            "contract_y": contract_y,
            "runtime_x": float(transform.location.x),
            "runtime_y": float(transform.location.y),
            "projection_distance_m": math.sqrt(
                projection_dx * projection_dx + projection_dy * projection_dy
            ),
        }
        return transform

    def _trace_route(self, start_location, dest_location):
        key = (
            round(start_location.x, 3),
            round(start_location.y, 3),
            round(dest_location.x, 3),
            round(dest_location.y, 3))
        if self._route_cache_key != key or self._route_cache is None:
            self._route_cache = self.global_route_planer.trace_route(start_location, dest_location)
            self._route_cache_key = key
        return self._route_cache

    @staticmethod
    def _distance_xy(location, center):
        dx = location.x - center.x
        dy = location.y - center.y
        return math.sqrt(dx * dx + dy * dy)

    def _start_keep_clear_local_position(self, location):
        start_transform = getattr(self, "start_transform", None)
        if start_transform is None:
            start_transform = vec2carla_transform(self.start)
        start_location = start_transform.location
        yaw = math.radians(start_transform.rotation.yaw)
        forward_x = math.cos(yaw)
        forward_y = math.sin(yaw)
        right_x = -math.sin(yaw)
        right_y = math.cos(yaw)
        dx = location.x - start_location.x
        dy = location.y - start_location.y
        longitudinal = dx * forward_x + dy * forward_y
        lateral = dx * right_x + dy * right_y
        return float(longitudinal), float(lateral)

    def _start_keep_clear_lateral_limit(self):
        lane_width = 3.5
        try:
            start_transform = getattr(self, "start_transform", None)
            if start_transform is None:
                start_transform = vec2carla_transform(self.start)
            waypoint = self.map.get_waypoint(
                start_transform.location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if waypoint is not None:
                lane_width = float(getattr(waypoint, "lane_width", lane_width))
        except Exception:
            lane_width = 3.5
        return max(2.5, lane_width * self.npc_start_lateral_lane_multiplier)

    def _in_start_keep_clear_corridor(self, location):
        longitudinal, lateral = self._start_keep_clear_local_position(location)
        return (
            -self.npc_start_rear_clearance_m
            <= longitudinal
            <= self.npc_start_front_clearance_m
            and abs(lateral) <= self._start_keep_clear_lateral_limit()
        )

    def _npc_route_keep_clear_locations(self):
        if (
            not self.npc_route_keep_clear_enabled
            or self.npc_route_keep_clear_radius_m <= 0.0
        ):
            return []
        try:
            route_start = self._project_to_driving_location(self.start_transform.location)
            route_destination = self._project_to_driving_location(
                vec2carla_transform(self.destination).location
            )
            route = self._trace_route(route_start, route_destination)
        except Exception:
            return []
        return [waypoint.transform.location for waypoint, _ in route]

    def _in_npc_route_keep_clear_corridor(self, location):
        if (
            not self.npc_route_keep_clear_enabled
            or self.npc_route_keep_clear_radius_m <= 0.0
        ):
            return False
        return self._is_near_any_location(
            location,
            self._npc_route_keep_clear_locations(),
            self.npc_route_keep_clear_radius_m,
        )

    def _base1_vehicle_spawn_candidates(self):
        # base1规则：优先使用ego起点100m内生成点，不够再用全图随机点补足。
        spawn_points = list(self.vehicle_spawn_points)
        random.shuffle(spawn_points)
        ego_location = self.start_transform.location
        near_start = []
        far_points = []
        excluded_exclusion_radius = 0
        excluded_start_corridor = 0
        excluded_route_keep_clear = 0
        for spawn_point in spawn_points:
            distance = spawn_point.location.distance(ego_location)
            if distance < self.npc_spawn_exclusion_radius:
                excluded_exclusion_radius += 1
                continue
            if self._in_start_keep_clear_corridor(spawn_point.location):
                excluded_start_corridor += 1
                continue
            if self._in_npc_route_keep_clear_corridor(spawn_point.location):
                excluded_route_keep_clear += 1
                continue
            if distance < self.npc_base1_spawn_radius_m:
                near_start.append(spawn_point)
            else:
                far_points.append(spawn_point)
        candidates = self._dedupe_spawn_candidates(near_start + far_points)
        self._last_base1_spawn_filter_stats = {
            "total_spawn_points": int(len(spawn_points)),
            "excluded_exclusion_radius": int(excluded_exclusion_radius),
            "excluded_start_corridor": int(excluded_start_corridor),
            "excluded_route_keep_clear": int(excluded_route_keep_clear),
            "near_start_candidates": int(len(near_start)),
            "far_candidates": int(len(far_points)),
            "deduped_candidates": int(len(candidates)),
            "npc_spawn_exclusion_radius_m": float(self.npc_spawn_exclusion_radius),
            "start_front_clearance_m": float(self.npc_start_front_clearance_m),
            "start_rear_clearance_m": float(self.npc_start_rear_clearance_m),
            "start_lateral_limit_m": float(self._start_keep_clear_lateral_limit()),
            "route_keep_clear_enabled": bool(self.npc_route_keep_clear_enabled),
            "route_keep_clear_radius_m": float(self.npc_route_keep_clear_radius_m),
        }
        return candidates

    def _angle_bucket(self, location, center):
        angle = math.atan2(location.y - center.y, location.x - center.x)
        normalized = (angle + math.pi) / (2.0 * math.pi)
        return int(normalized * self.NPC_ROUNDABOUT_ANGLE_BINS) % (
            self.NPC_ROUNDABOUT_ANGLE_BINS
        )

    def _roundabout_spawn_spacing(self):
        requested_npc_vehicles = max(1, int(self.number_of_vehicles))
        if requested_npc_vehicles >= self.NPC_ROUNDABOUT_DENSE_THRESHOLD:
            return self.NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M
        if requested_npc_vehicles >= self.NPC_ROUNDABOUT_MEDIUM_THRESHOLD:
            return self.NPC_ROUNDABOUT_MEDIUM_SPAWN_SPACING_M
        if requested_npc_vehicles >= self.NPC_ROUNDABOUT_SPARSE_THRESHOLD:
            return self.NPC_ROUNDABOUT_SPARSE_SPAWN_SPACING_M
        return self.NPC_ROUTE_SPAWN_SPACING_M

    def _effective_npc_vehicle_count(self):
        if self.collection_mode or not self.formal_npc_curriculum_enabled:
            return self.base_number_of_vehicles
        progress = float(self.formal_curriculum_total_steps) / float(
            max(1, self.formal_npc_curriculum_warmup_steps)
        )
        progress = float(np.clip(progress, 0.0, 1.0))
        count = int(round(
            self.formal_npc_warmup_vehicles
            + (self.base_number_of_vehicles - self.formal_npc_warmup_vehicles) * progress
        ))
        return max(0, min(self.base_number_of_vehicles, count))

    def _formal_effective_throttle_cap(self, steer):
        if self.collection_mode:
            return 1.0
        if not self.formal_curriculum_enabled:
            return 1.0
        progress = float(self.formal_curriculum_total_steps) / float(
            max(1, self.formal_curriculum_warmup_steps)
        )
        progress = float(np.clip(progress, 0.0, 1.0))
        cap = self.formal_curriculum_initial_throttle_cap + (
            1.0 - self.formal_curriculum_initial_throttle_cap
        ) * progress
        steer_limit = max(1e-6, float(self._actor_max_steer()))
        steer_ratio = abs(float(steer)) / steer_limit
        if steer_ratio >= 0.85:
            cap = min(cap, self.formal_steer_saturation_throttle_cap)
        elif steer_ratio >= 0.65:
            cap = min(cap, max(self.formal_steer_saturation_throttle_cap, 0.50))
        return float(np.clip(cap, 0.05, 1.0))

    def _is_roundabout_supplemental_location(self, location, center):
        if center is None:
            return False
        distance_from_center = self._distance_xy(location, center)
        return (
            self.NPC_ROUNDABOUT_INNER_RADIUS_M
            <= distance_from_center
            <= self.NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M
        )

    def _roundabout_center_score(self, center, waypoints):
        bins = set()
        count = 0
        for waypoint in waypoints:
            if not self._is_driving_waypoint(waypoint):
                continue
            distance = self._distance_xy(waypoint.transform.location, center)
            if (
                    self.NPC_ROUNDABOUT_INNER_RADIUS_M
                    <= distance
                    <= self.NPC_ROUNDABOUT_OUTER_RADIUS_M):
                count += 1
                bins.add(self._angle_bucket(waypoint.transform.location, center))

        start_yaw = math.radians(self.start_transform.rotation.yaw)
        start_heading_x = math.cos(start_yaw)
        start_heading_y = math.sin(start_yaw)
        start_location = self.start_transform.location
        center_dx = center.x - start_location.x
        center_dy = center.y - start_location.y
        center_distance = math.sqrt(center_dx * center_dx + center_dy * center_dy)
        heading_alignment = 0.0
        if center_distance > 1e-6:
            heading_alignment = max(
                0.0,
                (center_dx * start_heading_x + center_dy * start_heading_y)
                / center_distance)
        return heading_alignment, len(bins), count

    def _infer_roundabout_spawn_center(self, waypoints):
        start_location = self.start_transform.location
        destination = vec2carla_transform(self.destination)
        destination_location = destination.location
        center_candidates = [
            carla.Location(
                x=destination_location.x,
                y=start_location.y,
                z=start_location.z),
            carla.Location(
                x=start_location.x,
                y=destination_location.y,
                z=start_location.z),
            carla.Location(
                x=(start_location.x + destination_location.x) * 0.5,
                y=(start_location.y + destination_location.y) * 0.5,
                z=start_location.z),
        ]
        return max(
            center_candidates,
            key=lambda center: self._roundabout_center_score(center, waypoints))

    @staticmethod
    def _spawn_candidate_key(transform, resolution=2.0):
        return (
            round(transform.location.x / resolution),
            round(transform.location.y / resolution),
        )

    def _dedupe_spawn_candidates(self, candidates):
        deduped_candidates = []
        seen_locations = set()
        for candidate in candidates:
            key = self._spawn_candidate_key(candidate)
            if key in seen_locations:
                continue
            seen_locations.add(key)
            deduped_candidates.append(candidate)
        return deduped_candidates

    def _remove_existing_spawn_candidates(self, candidates, existing_candidates):
        existing_keys = {
            self._spawn_candidate_key(candidate)
            for candidate in existing_candidates
        }
        return [
            candidate
            for candidate in candidates
            if self._spawn_candidate_key(candidate) not in existing_keys
        ]

    def _spread_spawn_candidates_by_angle(self, candidates, center):
        if center is None:
            random.shuffle(candidates)
            return candidates

        buckets = [[] for _ in range(self.NPC_ROUNDABOUT_ANGLE_BINS)]
        for candidate in candidates:
            buckets[self._angle_bucket(candidate.location, center)].append(candidate)
        for bucket in buckets:
            random.shuffle(bucket)

        ordered_candidates = []
        start_bucket = random.randrange(self.NPC_ROUNDABOUT_ANGLE_BINS)
        while any(buckets):
            for offset in range(self.NPC_ROUNDABOUT_ANGLE_BINS):
                bucket = buckets[
                    (start_bucket + offset) % self.NPC_ROUNDABOUT_ANGLE_BINS
                ]
                if bucket:
                    ordered_candidates.append(bucket.pop())
        return ordered_candidates

    def _build_roundabout_vehicle_spawn_candidates(self):
        if self._roundabout_spawn_candidates_cache is not None:
            return (
                [
                    self._copy_spawn_transform(spawn_transform)
                    for spawn_transform in self._roundabout_spawn_candidates_cache
                ],
                self._location_copy(self._roundabout_spawn_center_cache),
            )

        spawn_spacing = self._roundabout_spawn_spacing()
        try:
            waypoints = self.map.generate_waypoints(spawn_spacing)
        except Exception as exc:
            print("NPC roundabout spawn warning: {}.".format(exc))
            return [], None

        center = self._infer_roundabout_spawn_center(waypoints)
        candidates = []
        for waypoint in waypoints:
            if not self._is_driving_waypoint(waypoint):
                continue
            location = waypoint.transform.location
            distance_from_center = self._distance_xy(location, center)
            if (
                    distance_from_center < self.NPC_ROUNDABOUT_INNER_RADIUS_M
                    or distance_from_center > self.NPC_ROUNDABOUT_OUTER_RADIUS_M):
                continue
            if (
                    location.distance(self.start_transform.location)
                    < self.npc_spawn_exclusion_radius):
                continue
            candidates.append(
                self._copy_spawn_transform(waypoint.transform, z_offset=0.35)
            )

        candidates = self._dedupe_spawn_candidates(candidates)
        self._roundabout_spawn_center_cache = self._location_copy(center)
        self._roundabout_spawn_candidates_cache = [
            self._copy_spawn_transform(candidate) for candidate in candidates
        ]
        return (
            [self._copy_spawn_transform(candidate) for candidate in candidates],
            self._location_copy(center),
        )

    @staticmethod
    def _copy_spawn_transform(transform, z_offset=0.0):
        location = transform.location
        rotation = transform.rotation
        return carla.Transform(
            carla.Location(
                x=location.x,
                y=location.y,
                z=location.z + z_offset),
            carla.Rotation(
                pitch=rotation.pitch,
                yaw=rotation.yaw,
                roll=rotation.roll))

    @staticmethod
    def _is_near_any_location(location, locations, radius):
        radius_squared = radius * radius
        for candidate in locations:
            dx = location.x - candidate.x
            dy = location.y - candidate.y
            dz = location.z - candidate.z
            if dx * dx + dy * dy + dz * dz <= radius_squared:
                return True
        return False

    @staticmethod
    def _is_driving_waypoint(waypoint):
        return (
            waypoint is not None
            and waypoint.lane_type == carla.LaneType.Driving
        )

    def _route_vehicle_spawn_waypoints(self, waypoint):
        candidate_waypoints = []
        seen_lanes = set()
        for candidate in (waypoint,):
            if not self._is_driving_waypoint(candidate):
                continue
            lane_key = (
                getattr(candidate, 'road_id', 0),
                getattr(candidate, 'section_id', 0),
                getattr(candidate, 'lane_id', 0),
            )
            seen_lanes.add(lane_key)
            candidate_waypoints.append(candidate)

        for getter_name in ('get_left_lane', 'get_right_lane'):
            try:
                candidate = getattr(waypoint, getter_name)()
            except (AttributeError, RuntimeError):
                candidate = None
            if not self._is_driving_waypoint(candidate):
                continue
            lane_key = (
                getattr(candidate, 'road_id', 0),
                getattr(candidate, 'section_id', 0),
                getattr(candidate, 'lane_id', 0),
            )
            if lane_key in seen_lanes:
                continue
            seen_lanes.add(lane_key)
            candidate_waypoints.append(candidate)
        return candidate_waypoints

    def _build_route_vehicle_spawn_candidates(self):
        try:
            route_start = self._project_to_driving_location(
                self.start_transform.location)
            route_destination = self._project_to_driving_location(
                vec2carla_transform(self.destination).location)
            route = self._trace_route(route_start, route_destination)
        except Exception as exc:
            print("NPC route spawn warning: {}.".format(exc))
            return []

        candidates = []
        spawn_spacing = self._roundabout_spawn_spacing()
        last_location_by_lane = {}
        for waypoint, _ in route:
            for candidate in self._route_vehicle_spawn_waypoints(waypoint):
                location = candidate.transform.location
                if (
                        location.distance(self.start_transform.location)
                        < self.npc_spawn_exclusion_radius):
                    continue
                lane_key = (
                    getattr(candidate, 'road_id', 0),
                    getattr(candidate, 'section_id', 0),
                    getattr(candidate, 'lane_id', 0),
                )
                last_location = last_location_by_lane.get(lane_key)
                if (
                        last_location is not None
                        and last_location.distance(location)
                        < spawn_spacing):
                    continue
                candidates.append(
                    self._copy_spawn_transform(candidate.transform, z_offset=0.35)
                )
                last_location_by_lane[lane_key] = self._location_copy(location)
        return candidates

    @staticmethod
    def _location_copy(location):
        return carla.Location(x=location.x, y=location.y, z=location.z)

    def _append_route_point(self, points, location):
        if location is None:
            return
        location = self._location_copy(location)
        if points and points[-1].distance(location) < 0.2:
            return
        points.append(location)

    def _set_route_plan(self, route, reference_start=None, reference_destination=None):
        if not route:
            return False

        self.global_waypoints = []
        self.path = []
        self._append_route_point(self.path, reference_start)
        for waypoint, _ in route:
            self.global_waypoints.append(waypoint)
            self._append_route_point(self.path, waypoint.transform.location)
        self._append_route_point(self.path, reference_destination)
        self._rebuild_route_segments()
        if getattr(self, 'global_birdeye_render', None) is not None:
            self.global_birdeye_render.waypoints = self.global_waypoints

        self.local_route_planer = LocalRoutePlanner(
            self.ego,
            buffer_size=self.local_route_buffer_size,
        )
        self.local_route_planer.set_global_plan(route)
        self.local_waypoints, _, self.front_vehicle, _ = self.local_route_planer.run_step()

        self.current_waypoint = self.map.get_waypoint(self.ego.get_location())
        self.update_target = False
        self.target_waypoint = self._state_reference_waypoint()
        if getattr(self, 'local_birdeye_render', None) is not None:
            self.local_birdeye_render.waypoints = self.local_waypoints
        self._draw_global_route_blue_line()
        return True

    def _rebuild_route_segments(self):
        self._route_segments = []
        accumulated = 0.0
        for index, (start, end) in enumerate(
            zip(self.path[:-1], self.path[1:], strict=True)
        ):
            start_xy = np.array([float(start.x), float(start.y)], dtype=np.float64)
            end_xy = np.array([float(end.x), float(end.y)], dtype=np.float64)
            segment = end_xy - start_xy
            segment_length = float(np.linalg.norm(segment))
            if segment_length <= 1e-6:
                continue
            self._route_segments.append(
                (index, start_xy, end_xy, accumulated, segment_length)
            )
            accumulated += segment_length

    def _draw_global_route_blue_line(self):
        if not self.draw_global_route_blue_line or self.world is None or not self.path:
            return

        color = carla.Color(0, 0, 255)
        z_offset = 0.45
        life_time = self.global_route_blue_line_life_time
        thickness = self.global_route_blue_line_thickness
        route_points = self.path
        for start, end in zip(route_points[:-1], route_points[1:], strict=True):
            if start.distance(end) < 0.2:
                continue
            begin = carla.Location(x=start.x, y=start.y, z=start.z + z_offset)
            finish = carla.Location(x=end.x, y=end.y, z=end.z + z_offset)
            try:
                self.world.debug.draw_line(
                    begin,
                    finish,
                    thickness=thickness,
                    color=color,
                    life_time=life_time,
                    persistent_lines=False)
            except TypeError:
                self.world.debug.draw_line(begin, finish, thickness, color, life_time)

    def _route_progress_and_deviation(self, location, reference_progress=None):
        if location is None or len(self.path) < 2:
            return 0.0, 0.0

        if not getattr(self, "_route_segments", None):
            self._rebuild_route_segments()
        route_segments = getattr(self, "_route_segments", None) or []
        if not route_segments:
            return 0.0, 0.0

        candidates = route_segments
        reference_value = None
        if reference_progress is not None:
            reference_value = float(reference_progress)
            window_start = max(0.0, reference_value - 2.0)
            window_end = reference_value + 60.0
            windowed = [
                segment
                for segment in route_segments
                if segment[3] + segment[4] >= window_start and segment[3] <= window_end
            ]
            if windowed:
                candidates = windowed

        point = np.array([float(location.x), float(location.y)], dtype=np.float64)
        best_distance = float("inf")
        best_progress = 0.0

        for _, start_xy, end_xy, accumulated, segment_length in candidates:
            segment = end_xy - start_xy
            ratio = float(np.clip(np.dot(point - start_xy, segment) / (segment_length ** 2), 0.0, 1.0))
            projection = start_xy + ratio * segment
            projected_progress = accumulated + ratio * segment_length
            if reference_value is not None and projected_progress < reference_value:
                if accumulated <= reference_value <= accumulated + segment_length:
                    ratio = float((reference_value - accumulated) / segment_length)
                    projection = start_xy + ratio * segment
                    projected_progress = reference_value
                else:
                    continue
            distance = float(np.linalg.norm(point - projection))
            if distance < best_distance:
                best_distance = distance
                best_progress = projected_progress

        if best_distance == float("inf"):
            return 0.0, 0.0
        return best_progress, best_distance

    def _route_deviation_exceeded(self):
        if (
            not self.terminate_on_route_deviation
            or self.ego is None
            or self.route_deviation_terminal_distance <= 0.0
            or len(self.path) < 2
        ):
            return False
        progress, deviation = self._route_progress_and_deviation(
            self.ego.get_location(),
            reference_progress=self._last_route_progress,
        )
        if self._motion_counters_refreshed_step != self.time_step:
            progress_delta = max(0.0, progress - self._last_route_progress)
            self._last_route_progress_delta = progress_delta
            self._last_route_progress = max(self._last_route_progress, progress)
        self._last_route_deviation = deviation
        return deviation > self.route_deviation_terminal_distance

    def _effective_terminal_grace(self, base_grace):
        base_grace = max(0, int(base_grace))
        if self.collection_mode or not self.formal_curriculum_enabled:
            return base_grace
        progress = float(self.formal_curriculum_total_steps) / float(
            max(1, self.formal_curriculum_warmup_steps)
        )
        progress = float(np.clip(progress, 0.0, 1.0))
        initial_grace = int(math.ceil(base_grace * self.formal_curriculum_initial_grace_multiplier))
        final_grace = base_grace
        return int(round(initial_grace + (final_grace - initial_grace) * progress))

    def _active_offroad_terminal_grace_steps(self):
        if getattr(self, "collection_mode", False):
            return max(0, int(getattr(self, "collection_offroad_terminal_grace_steps", 0)))
        return max(0, int(getattr(self, "offroad_terminal_grace_steps", 0)))

    def _active_solid_or_offroad_terminal_grace_steps(self):
        if getattr(self, "collection_mode", False):
            return max(
                0,
                int(getattr(self, "collection_solid_or_offroad_terminal_grace_steps", 0)),
            )
        return max(0, int(getattr(self, "solid_or_offroad_terminal_grace_steps", 0)))

    @classmethod
    def _lane_marking_type_name(cls, marking):
        marking_type = getattr(marking, "type", marking)
        name = getattr(marking_type, "name", None)
        if name:
            return str(name)
        text = str(marking_type)
        return text.rsplit(".", 1)[-1]

    def _is_solid_like_lane_marking(self, marking):
        return self._lane_marking_type_name(marking) in self.solid_lane_marking_types

    def _get_driving_waypoint(self, location, project_to_road):
        if self.map is None or location is None:
            return None
        try:
            return self.map.get_waypoint(
                location,
                project_to_road=bool(project_to_road),
                lane_type=carla.LaneType.Driving)
        except TypeError:
            try:
                return self.map.get_waypoint(
                    location,
                    bool(project_to_road),
                    carla.LaneType.Driving)
            except Exception:
                return None
        except Exception:
            return None

    @staticmethod
    def _transform_local_location(transform, local_location):
        location = carla.Location(
            x=float(local_location.x),
            y=float(local_location.y),
            z=float(local_location.z))
        result = transform.transform(location)
        return result if result is not None else location

    def _bbox_wheel_locations(self, transform):
        try:
            bbox = self.ego.bounding_box
            base = bbox.location
            extent = bbox.extent
            longitudinal = max(0.25, float(extent.x) * 0.75)
            lateral = max(0.25, float(extent.y) * 0.85)
            return [
                self._transform_local_location(
                    transform,
                    carla.Location(
                        x=float(base.x) + sx * longitudinal,
                        y=float(base.y) + sy * lateral,
                        z=float(base.z)))
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ]
        except Exception:
            return [self.ego.get_location()]

    def _wheel_locations_are_plausible(self, locations):
        if self.ego is None or len(locations) < 4:
            return False
        try:
            ego_location = self.ego.get_location()
            extent = self.ego.bounding_box.extent
            diagonal = math.sqrt(float(extent.x) ** 2 + float(extent.y) ** 2)
            max_radius = max(3.5, diagonal * 1.5 + 0.5)
            return all(ego_location.distance(location) <= max_radius for location in locations[:4])
        except Exception:
            return False

    def _wheel_locations_driving_score(self, locations):
        if self.map is None:
            return 0
        score = 0
        for location in locations[:4]:
            if self._get_driving_waypoint(location, project_to_road=False) is not None:
                score += 1
        return score

    def _physics_wheel_locations(self, transform):
        try:
            physics_control = self.ego.get_physics_control()
        except Exception:
            return []
        wheel_locations = []
        for wheel in getattr(physics_control, "wheels", []) or []:
            local = getattr(wheel, "position", None)
            if local is None:
                continue
            scale = 0.01 if max(abs(local.x), abs(local.y), abs(local.z)) > 20.0 else 1.0
            wheel_locations.append(
                self._transform_local_location(
                    transform,
                    carla.Location(
                        x=float(local.x) * scale,
                        y=float(local.y) * scale,
                        z=float(local.z) * scale)))
        return wheel_locations[:4]

    def _ego_wheel_locations(self):
        if self.ego is None:
            return []
        transform = self.ego.get_transform()
        bbox_locations = self._bbox_wheel_locations(transform)
        physics_locations = self._physics_wheel_locations(transform)
        if self._wheel_locations_are_plausible(physics_locations):
            reference_waypoint = self._get_driving_waypoint(
                self.ego.get_location(),
                project_to_road=False)
            if reference_waypoint is None or self.map is None:
                return physics_locations[:4]
            physics_score = self._wheel_locations_driving_score(physics_locations)
            bbox_score = self._wheel_locations_driving_score(bbox_locations)
            if physics_score >= bbox_score:
                return physics_locations[:4]
        return bbox_locations[:4]

    def _lateral_offset_from_waypoint(self, location, waypoint):
        try:
            right_vector = waypoint.transform.get_right_vector()
            dx = float(location.x) - float(waypoint.transform.location.x)
            dy = float(location.y) - float(waypoint.transform.location.y)
            return dx * float(right_vector.x) + dy * float(right_vector.y)
        except Exception:
            yaw = math.radians(float(waypoint.transform.rotation.yaw))
            right_x = math.cos(yaw + math.pi / 2.0)
            right_y = math.sin(yaw + math.pi / 2.0)
            dx = float(location.x) - float(waypoint.transform.location.x)
            dy = float(location.y) - float(waypoint.transform.location.y)
            return dx * right_x + dy * right_y

    def _solid_boundary_marking_for_wheel(self, location, reference_waypoint):
        if reference_waypoint is None:
            return None, None, 0.0
        lateral_offset = self._lateral_offset_from_waypoint(location, reference_waypoint)
        half_width = max(0.0, float(getattr(reference_waypoint, "lane_width", 3.5)) * 0.5)
        margin = 0.05
        if lateral_offset > half_width + margin:
            marking = getattr(reference_waypoint, "right_lane_marking", None)
            return marking, "right", lateral_offset
        if lateral_offset < -half_width - margin:
            marking = getattr(reference_waypoint, "left_lane_marking", None)
            return marking, "left", lateral_offset
        return None, None, lateral_offset

    def _solid_line_touch_for_wheel(self, location, reference_waypoint):
        if reference_waypoint is None:
            return None
        lateral_offset = self._lateral_offset_from_waypoint(location, reference_waypoint)
        half_width = max(0.0, float(getattr(reference_waypoint, "lane_width", 3.5)) * 0.5)
        touch_margin = max(
            0.0,
            float(getattr(self, "solid_line_touch_margin_m", 0.20)),
        )
        touch_threshold = max(0.0, half_width - touch_margin)
        if lateral_offset >= touch_threshold:
            marking = getattr(reference_waypoint, "right_lane_marking", None)
            side = "right"
        elif lateral_offset <= -touch_threshold:
            marking = getattr(reference_waypoint, "left_lane_marking", None)
            side = "left"
        else:
            return None
        if marking is None or not self._is_solid_like_lane_marking(marking):
            return None
        return {
            "source": "solid_line_touch",
            "side": side,
            "lateral_offset": float(lateral_offset),
            "lane_half_width": float(half_width),
            "touch_margin": float(touch_margin),
            "distance_to_line": float(half_width - abs(lateral_offset)),
            "marking": self._lane_marking_type_name(marking),
        }

    def _lane_invasion_solid_active(self):
        sensor = getattr(self, "lane_invasion_sensor", None)
        if sensor is None:
            return False
        history = list(sensor.get_invasion_history() or [])
        if len(history) < self._last_lane_invasion_history_len:
            self._last_lane_invasion_history_len = 0
        new_history = history[self._last_lane_invasion_history_len:]
        self._last_lane_invasion_history_len = len(history)
        for event in new_history:
            lane_types = event.get("types", []) if isinstance(event, dict) else event
            for lane_type in lane_types:
                if self._is_solid_like_lane_marking(lane_type):
                    self._last_boundary_violation = {
                        "source": "lane_invasion_sensor",
                        "marking": self._lane_marking_type_name(lane_type),
                        "wheel_index": -1,
                    }
                    return True
        return False

    def _wheel_solid_or_offroad_active(self):
        if self.ego is None or self.map is None:
            return False, False, False
        reference_waypoint = self._get_driving_waypoint(
            self.ego.get_location(),
            project_to_road=True)
        wheel_offroad_active = False
        solid_boundary_active = False
        solid_line_touch_active = False
        wheel_offroad_projection_tolerance_m = 0.35
        for wheel_index, wheel_location in enumerate(self._ego_wheel_locations()):
            wheel_waypoint = self._get_driving_waypoint(
                wheel_location,
                project_to_road=False)
            if wheel_waypoint is None:
                projected_waypoint = self._get_driving_waypoint(
                    wheel_location,
                    project_to_road=True)
                if projected_waypoint is not None:
                    lateral_offset = abs(
                        self._lateral_offset_from_waypoint(
                            wheel_location,
                            projected_waypoint))
                    half_width = max(
                        0.0,
                        float(getattr(projected_waypoint, "lane_width", 3.5)) * 0.5)
                    over_lane = max(0.0, lateral_offset - half_width)
                    if over_lane <= wheel_offroad_projection_tolerance_m:
                        continue
                wheel_offroad_active = True
                self._last_boundary_violation = {
                    "source": "wheel_offroad",
                    "wheel_index": int(wheel_index),
                    "x": float(wheel_location.x),
                    "y": float(wheel_location.y),
                    "marking": "",
                }
                if projected_waypoint is not None:
                    self._last_boundary_violation.update(
                        {
                            "projected_lateral_offset": float(lateral_offset),
                            "projected_lane_half_width": float(half_width),
                            "projected_over_lane": float(over_lane),
                        }
                    )
                break
            touch_violation = self._solid_line_touch_for_wheel(
                wheel_location,
                reference_waypoint,
            )
            if touch_violation is not None:
                solid_line_touch_active = True
                touch_violation.update(
                    {
                        "wheel_index": int(wheel_index),
                        "x": float(wheel_location.x),
                        "y": float(wheel_location.y),
                    }
                )
                self._last_boundary_violation = touch_violation
                break
            marking, side, lateral_offset = self._solid_boundary_marking_for_wheel(
                wheel_location,
                reference_waypoint)
            if marking is not None and self._is_solid_like_lane_marking(marking):
                solid_boundary_active = True
                self._last_boundary_violation = {
                    "source": "solid_boundary",
                    "wheel_index": int(wheel_index),
                    "x": float(wheel_location.x),
                    "y": float(wheel_location.y),
                    "side": str(side),
                    "lateral_offset": float(lateral_offset),
                    "marking": self._lane_marking_type_name(marking),
                }
                break
        return wheel_offroad_active, solid_boundary_active, solid_line_touch_active

    def _solid_or_offroad_boundary_exceeded(self):
        self._last_boundary_violation = {}
        lane_invasion_solid_active = self._lane_invasion_solid_active()
        wheel_offroad_active, solid_boundary_active, solid_line_touch_active = (
            self._wheel_solid_or_offroad_active()
        )
        self._last_lane_invasion_solid_active = bool(lane_invasion_solid_active)
        self._last_wheel_offroad_active = bool(wheel_offroad_active)
        self._last_solid_boundary_active = bool(solid_boundary_active)
        self._last_solid_line_touch_active = bool(solid_line_touch_active)
        return bool(
            lane_invasion_solid_active
            or wheel_offroad_active
            or solid_boundary_active
            or solid_line_touch_active
        )

    def _refresh_violation_counters(self):
        route_deviation_active = bool(self._route_deviation_exceeded())
        offroad_active = bool(self._is_off_drivable_road())
        boundary_active = bool(self._solid_or_offroad_boundary_exceeded())
        boundary_terminal_active = bool(
            self.formal_terminate_on_solid_or_offroad and boundary_active
        )
        self._last_route_deviation_active = route_deviation_active
        self._last_solid_or_offroad_active = boundary_active
        self._last_offroad_active = offroad_active or boundary_terminal_active
        if route_deviation_active:
            self.route_deviation_consecutive_steps += 1
        else:
            self.route_deviation_consecutive_steps = 0
        if offroad_active:
            self.offroad_consecutive_steps += 1
        else:
            self.offroad_consecutive_steps = 0
        if boundary_active:
            self.solid_or_offroad_consecutive_steps += 1
        else:
            self.solid_or_offroad_consecutive_steps = 0
        self._effective_route_deviation_grace_steps = (
            self._effective_terminal_grace(self.route_deviation_grace_steps)
        )
        self._effective_offroad_terminal_grace_steps = (
            self._effective_terminal_grace(
                self._active_offroad_terminal_grace_steps()
            )
        )
        self._effective_solid_or_offroad_terminal_grace_steps = (
            self._effective_terminal_grace(
                self._active_solid_or_offroad_terminal_grace_steps()
            )
        )

    def _refresh_route_from_current_position(self, force=False):
        if not self._route_guided_pid_enabled() or self.ego is None or self.dest is None:
            return False

        if self.route_reference_start_to_destination:
            if (
                force
                and self.reference_route is not None
            ):
                return self._set_route_plan(
                    self.reference_route,
                    self.reference_route_start,
                    self.reference_route_destination)
            return False

        current_location = self.ego.get_location()
        if not force:
            if (
                self._last_route_replan_step >= 0
                and self.time_step - self._last_route_replan_step < self.route_guided_replan_interval
            ):
                return False
            if (
                self._last_route_replan_location is not None
                and current_location.distance(self._last_route_replan_location) < self.route_guided_replan_distance
            ):
                return False

        route_start = self._project_to_driving_location(current_location)
        route = self.global_route_planer.trace_route(route_start, self.dest.location)
        if not self._set_route_plan(route):
            return False
        self._last_route_replan_step = self.time_step
        self._last_route_replan_location = carla.Location(
            x=current_location.x,
            y=current_location.y,
            z=current_location.z)
        return True

    def _try_spawn_ego_vehicle_at(self, transform):
        """
        Try to spawn the ego vehicle at specific transform.
        Args:
            transform: the carla transform object.
        Returns:
            Bool indicating whether the spawn is successful.
        """
        blueprint = self._create_vehicle_bluepprint(
            self.ego_bp_filter, color='49,4,4')
        blueprint.set_attribute('role_name', 'hero')
        vehicle = self.world.try_spawn_actor(blueprint, transform)
        if vehicle is not None:
            self.ego = vehicle
            self.vehicle_list.append(vehicle)
            return True
        return False

    def _smooth_action(self, action):
        target_action = np.clip(
            np.asarray(action, dtype=np.float32),
            self.action_space.low,
            self.action_space.high)
        if self.control_smoothing_alpha <= 0:
            self.applied_action = target_action
            return target_action
        max_delta = np.array([self.max_accel_delta, self.max_steer_delta], dtype=np.float32)
        limited_action = self.applied_action + np.clip(target_action - self.applied_action, -max_delta, max_delta)
        alpha = float(np.clip(self.control_smoothing_alpha, 0.0, 1.0))
        self.applied_action = (1.0 - alpha) * self.applied_action + alpha * limited_action
        self.applied_action = np.clip(self.applied_action, self.action_space.low, self.action_space.high)
        return self.applied_action.copy()

    def _anti_stall_enabled(self):
        return self.collection_mode or not self.formal_rl_disable_anti_stall

    def _formal_emergency_obstacle(self, speed_mps):
        traffic = self._traffic_context(float(speed_mps))
        emergency_distance = max(2.5, min(7.0, 1.5 + float(speed_mps) * 0.55))
        front_distance = float("inf")
        if self.ego is not None:
            ego_transform = self.ego.get_transform()
            ego_location = ego_transform.location
            ego_yaw = math.radians(ego_transform.rotation.yaw)
            forward_x = math.cos(ego_yaw)
            forward_y = math.sin(ego_yaw)
            right_x = -math.sin(ego_yaw)
            right_y = math.cos(ego_yaw)
            lane_width = float(getattr(getattr(self, "target_waypoint", None), "lane_width", 3.5))
            lateral_window = max(1.4, min(2.2, lane_width * 0.55))
            scan_distance = max(8.0, emergency_distance + 2.0)
            ego_id = getattr(self.ego, "id", None)
            for vehicle in list(getattr(self, "vehicle_list", []) or []):
                if vehicle is None or getattr(vehicle, "id", None) == ego_id:
                    continue
                if hasattr(vehicle, "is_alive") and not vehicle.is_alive:
                    continue
                try:
                    location = vehicle.get_location()
                except Exception:
                    continue
                dx = location.x - ego_location.x
                dy = location.y - ego_location.y
                longitudinal = dx * forward_x + dy * forward_y
                lateral = dx * right_x + dy * right_y
                if 0.25 < longitudinal <= scan_distance and abs(lateral) <= lateral_window:
                    front_distance = min(front_distance, float(longitudinal))
        blocked_distance = max(
            emergency_distance,
            min(7.0, float(traffic.get("safety_distance", emergency_distance))),
        )
        blocked = bool(math.isfinite(front_distance) and front_distance <= blocked_distance)
        self.formal_emergency_blocked = blocked
        self.formal_emergency_distance = blocked_distance
        self.formal_emergency_front_distance = front_distance
        if blocked and float(speed_mps) <= max(self.anti_stall_speed, self.stuck_speed_threshold):
            self.emergency_blocked_consecutive_steps += 1
        else:
            self.emergency_blocked_consecutive_steps = 0
        return blocked, traffic

    def _apply_formal_actor_only_hard_envelope(self, target_control, speed_mps, force_drive):
        self.formal_actor_only_envelope_active = False
        self.formal_actor_only_throttle_cap = 1.0
        self.formal_actor_only_brake_request = 0.0
        self.formal_actor_only_envelope_reason = ""
        if self.collection_mode or self.adaptive_control_enabled:
            return target_control, force_drive

        blocked, _ = self._formal_emergency_obstacle(speed_mps)
        if blocked:
            brake_request = 0.0
            if speed_mps > 0.25:
                brake_request = min(self.max_brake, 0.08 + 0.025 * float(speed_mps))
            target_control[0] = 0.0
            target_control[1] = max(target_control[1], brake_request)
            force_drive = False
            self.formal_actor_only_envelope_active = True
            self.formal_actor_only_brake_request = float(brake_request)
            self.formal_actor_only_envelope_reason = "front_obstacle_emergency"
            return target_control, force_drive

        low_speed_limit = max(float(self.min_ego_speed), float(self.anti_stall_speed))
        route_deviation = float(getattr(self, "_last_route_deviation", 0.0))
        low_speed_target = min(
            float(self.target_speed_mps) * 0.72,
            max(low_speed_limit, 4.0),
        )
        if (
            speed_mps < low_speed_target
            and route_deviation
            <= max(4.0, self.steer_safety_lateral_threshold * 8.0)
            and target_control[1] <= 1e-6
        ):
            throttle_floor = self._steer_aware_throttle_floor(
                self.anti_stall_throttle,
                target_control[2],
            )
            if target_control[0] < throttle_floor:
                target_control[0] = throttle_floor
                force_drive = True
                self.min_moving_forced = True
                self.formal_actor_only_envelope_active = True
                self.formal_actor_only_throttle_cap = 1.0
                self.formal_actor_only_envelope_reason = "low_speed_throttle_floor"
        if (
            speed_mps < low_speed_limit
            and target_control[1] > 1e-6
            and target_control[0] <= 0.05
        ):
            throttle_floor = self._steer_aware_throttle_floor(
                self.min_moving_throttle,
                target_control[2],
            )
            target_control[0] = max(target_control[0], throttle_floor)
            target_control[1] = 0.0
            force_drive = True
            self.min_moving_forced = True
            self.formal_actor_only_envelope_active = True
            self.formal_actor_only_throttle_cap = 1.0
            self.formal_actor_only_envelope_reason = "low_speed_brake_release"
        return target_control, force_drive

    def _steer_aware_throttle_floor(self, throttle_floor, steer):
        requested_floor = float(throttle_floor)
        throttle_floor = requested_floor
        steer_limit = max(1e-6, float(self._actor_max_steer()))
        steer_ratio = abs(float(steer)) / steer_limit
        if steer_ratio >= 0.85:
            throttle_floor *= 0.45
        elif steer_ratio >= 0.65:
            throttle_floor *= 0.65
        if requested_floor >= self.anti_stall_throttle * 0.80:
            minimum_floor = 0.20 if self.collection_mode else 0.30
        else:
            minimum_floor = 0.12 if self.collection_mode else 0.18
        return float(np.clip(max(minimum_floor, throttle_floor), 0.0, 1.0))

    def _update_motion_counters(self, speed_mps, progress_delta):
        if self.collection_mode:
            return
        throttle = float(self.applied_control[0])
        brake = float(self.applied_control[1])
        speed_mps = float(speed_mps)
        progress_delta = float(progress_delta)

        zero_throttle = throttle <= 1e-5
        empty_control = zero_throttle and brake <= 1e-5
        progress_stalled = progress_delta <= self.stuck_progress_epsilon
        low_speed = speed_mps <= self.stuck_speed_threshold
        coasting_without_control = (
            empty_control
            and speed_mps < max(self.min_ego_speed, self.anti_stall_speed)
            and progress_stalled
        )

        self.episode_control_steps += 1
        if zero_throttle:
            self.zero_throttle_steps += 1
            self.zero_throttle_consecutive_steps += 1
        else:
            self.zero_throttle_consecutive_steps = 0

        if empty_control:
            self.empty_control_steps += 1
            self.empty_control_consecutive_steps += 1
        else:
            self.empty_control_consecutive_steps = 0

        if progress_stalled:
            self.progress_stall_consecutive_steps += 1
        else:
            self.progress_stall_consecutive_steps = 0

        if (low_speed or coasting_without_control) and not self.formal_emergency_blocked:
            self.stuck_consecutive_steps += 1
        else:
            self.stuck_consecutive_steps = 0

    def _refresh_motion_counters(self):
        if self.collection_mode or self._motion_counters_refreshed_step == self.time_step:
            return
        try:
            state = self._get_state()
            speed_mps = float(state[2])
        except Exception:
            speed_mps = 0.0
        try:
            self._formal_emergency_obstacle(speed_mps)
        except Exception:
            self.formal_emergency_blocked = False
            self.formal_emergency_distance = 0.0
            self.formal_emergency_front_distance = float("inf")
        route_delta = 0.0
        if self.ego is not None and len(self.path) >= 2:
            try:
                route_progress, route_deviation = self._route_progress_and_deviation(
                    self.ego.get_location(),
                    reference_progress=self._last_route_progress,
                )
                route_delta = max(0.0, route_progress - self._last_route_progress)
                self._last_route_progress = max(self._last_route_progress, route_progress)
                self._last_route_progress_delta = route_delta
                self._last_route_deviation = route_deviation
            except Exception:
                route_delta = 0.0
        self._update_motion_counters(speed_mps, route_delta)
        self._motion_counters_refreshed_step = self.time_step

    def _actor_max_steer(self):
        if self.collection_mode:
            return 1.0
        return self.formal_max_steer

    def _actor_steer_control_delta(self):
        if self.collection_mode:
            return self.max_steer_control_delta
        return min(self.max_steer_control_delta, self.formal_max_steer_control_delta)

    def _route_curvature_ahead(self):
        waypoints = getattr(self, "local_waypoints", None) or []
        if len(waypoints) < 3:
            return 0.0
        lookahead = min(10, len(waypoints))
        yaws = [
            math.radians(waypoints[index].transform.rotation.yaw)
            for index in range(lookahead)
        ]
        yaw_diffs = [
            abs(math.atan2(math.sin(yaws[index + 1] - yaws[index]), math.cos(yaws[index + 1] - yaws[index])))
            for index in range(len(yaws) - 1)
        ]
        if not yaw_diffs:
            return 0.0
        curvature = max(yaw_diffs) * 3.0 + sum(yaw_diffs) * 0.35
        return float(np.clip(curvature, 0.0, 1.0))

    def _traffic_context(self, speed_mps=0.0):
        if self.ego is None:
            return {
                "nearby_npc_count": 0,
                "front_vehicle_distance": float("inf"),
                "front_ttc": float("inf"),
                "front_vehicle_blocked": False,
                "traffic_pressure": 0.0,
                "safety_distance": 0.0,
                "spawned_npc_vehicles": 0,
            }
        ego_transform = self.ego.get_transform()
        ego_location = ego_transform.location
        ego_yaw = math.radians(ego_transform.rotation.yaw)
        forward_x = math.cos(ego_yaw)
        forward_y = math.sin(ego_yaw)
        right_x = -math.sin(ego_yaw)
        right_y = math.cos(ego_yaw)
        try:
            ego_velocity = self.ego.get_velocity()
            ego_longitudinal_speed = ego_velocity.x * forward_x + ego_velocity.y * forward_y
        except Exception:
            ego_longitudinal_speed = float(speed_mps)
        lane_width = float(getattr(getattr(self, "target_waypoint", None), "lane_width", 3.5))
        side_window = max(7.0, lane_width * 2.0)
        front_window = max(4.0, lane_width * 1.7)
        nearby_count = 0
        front_distance = float("inf")
        front_ttc = float("inf")
        ego_id = getattr(self.ego, "id", None)
        for vehicle in list(getattr(self, "vehicle_list", []) or []):
            if vehicle is None or getattr(vehicle, "id", None) == ego_id:
                continue
            if hasattr(vehicle, "is_alive") and not vehicle.is_alive:
                continue
            try:
                location = vehicle.get_location()
            except Exception:
                continue
            dx = location.x - ego_location.x
            dy = location.y - ego_location.y
            longitudinal = dx * forward_x + dy * forward_y
            lateral = dx * right_x + dy * right_y
            if -6.0 <= longitudinal <= 35.0 and abs(lateral) <= side_window:
                nearby_count += 1
            if 0.0 < longitudinal <= 60.0 and abs(lateral) <= front_window:
                try:
                    vehicle_velocity = vehicle.get_velocity()
                    vehicle_longitudinal_speed = (
                        vehicle_velocity.x * forward_x + vehicle_velocity.y * forward_y
                    )
                except Exception:
                    vehicle_longitudinal_speed = 0.0
                closing_speed = float(ego_longitudinal_speed - vehicle_longitudinal_speed)
                ttc = float("inf")
                if closing_speed > 0.1:
                    ttc = float(longitudinal / closing_speed)
                if longitudinal < front_distance:
                    front_distance = float(longitudinal)
                if ttc < front_ttc:
                    front_ttc = ttc

        actual_npc = max(0, len(getattr(self, "vehicle_list", []) or []) - 1)
        if self.spawned_npc_vehicles > 0:
            actual_npc = self.spawned_npc_vehicles
        safety_distance = 4.0 + min(4.0, actual_npc * 0.03) + min(3.0, speed_mps * 0.35)
        front_pressure = 0.0
        if math.isfinite(front_distance):
            front_pressure = float(np.clip((safety_distance * 1.5 - front_distance) / max(safety_distance, 1.0), 0.0, 1.0))
        traffic_pressure = float(
            np.clip(
                nearby_count / 6.0 + front_pressure,
                0.0,
                1.0,
            )
        )
        return {
            "nearby_npc_count": int(nearby_count),
            "front_vehicle_distance": float(front_distance),
            "front_ttc": float(front_ttc),
            "front_vehicle_blocked": bool(front_distance < safety_distance),
            "traffic_pressure": traffic_pressure,
            "safety_distance": float(safety_distance),
            "spawned_npc_vehicles": int(actual_npc),
        }

    def _adaptive_control_context(self, speed_mps=None):
        if speed_mps is None:
            speed_mps = get_speed(self.ego) if self.ego is not None else 0.0
        base_target_speed = max(float(self.min_ego_speed), float(self.target_speed_mps))
        speed_limit = max(base_target_speed, float(self.max_allowed_speed_mps))
        lateral_distance, yaw_error, route_error_active, route_error_severity = (
            self._formal_route_error_state()
        )
        curvature = self._route_curvature_ahead()
        traffic = self._traffic_context(float(speed_mps))
        actual_npc = int(traffic["spawned_npc_vehicles"])
        npc_density = min(1.5, float(actual_npc) / float(self.adaptive_reference_npc_vehicles))
        severity_factor = float(np.clip(route_error_severity / 3.0, 0.0, 1.0))
        traffic_pressure = float(
            np.clip(
                traffic["traffic_pressure"] + max(0.0, npc_density - 0.65) * 0.20,
                0.0,
                1.0,
            )
        )
        front_distance = traffic["front_vehicle_distance"]
        front_ttc = traffic["front_ttc"]
        safety_distance = traffic["safety_distance"]
        front_blocked = bool(traffic["front_vehicle_blocked"])
        minimum_free_target = max(
            float(self.min_ego_speed),
            float(self.target_speed_mps) * 0.95,
        )
        target_speed = base_target_speed
        if math.isfinite(front_distance):
            if front_distance < safety_distance:
                target_speed = min(
                    target_speed,
                    max(0.0, (front_distance - 2.5) * 0.75),
                )
            elif front_distance < safety_distance + 5.0:
                target_speed = min(
                    target_speed,
                    max(minimum_free_target, base_target_speed * 0.96),
                )
        if front_blocked:
            minimum_target = 0.0
        else:
            minimum_target = min(base_target_speed, minimum_free_target)
        target_speed = float(
            np.clip(target_speed, minimum_target, min(speed_limit, base_target_speed * 1.08))
        )
        if route_error_active and not front_blocked:
            route_error_cap = max(
                minimum_target,
                base_target_speed * (0.98 - 0.04 * severity_factor),
            )
            target_speed = min(
                target_speed,
                route_error_cap,
            )

        actor_limit = self._actor_max_steer()
        steer_limit = actor_limit * (0.58 + 0.34 * curvature + 0.18 * severity_factor)
        speed_factor = 1.0 - min(0.35, float(speed_mps) / max(base_target_speed * 2.0, 1.0) * 0.25)
        if traffic_pressure > 0.60:
            speed_factor *= 0.90
        steer_limit = float(np.clip(steer_limit * speed_factor, min(0.08, actor_limit), actor_limit))
        correction_gain = float(np.clip(0.72 + 0.45 * curvature + 0.20 * severity_factor, 0.65, 1.25))
        throttle_cap = 0.82 - 0.10 * curvature - 0.08 * severity_factor
        if front_blocked:
            throttle_cap = float(np.clip(min(throttle_cap, 0.18), 0.0, 0.18))
        elif math.isfinite(front_distance) and front_distance < safety_distance + 5.0:
            throttle_cap = min(throttle_cap, 0.55)
            throttle_cap = float(np.clip(throttle_cap, 0.35, 0.55))
        else:
            throttle_cap = float(np.clip(throttle_cap, 0.55, 0.88))

        self._last_adaptive_target_speed = target_speed
        self._last_nearby_npc_count = int(traffic["nearby_npc_count"])
        self._last_front_vehicle_distance = front_distance
        self._last_route_curvature = curvature
        self._last_adaptive_steer_limit = steer_limit
        self._last_traffic_pressure = traffic_pressure
        self._last_adaptive_throttle_cap = throttle_cap
        self._last_adaptive_safety_distance = safety_distance
        return {
            "adaptive_target_speed": target_speed,
            "adaptive_steer_limit": steer_limit,
            "adaptive_throttle_cap": throttle_cap,
            "correction_gain": correction_gain,
            "route_curvature": curvature,
            "nearby_npc_count": int(traffic["nearby_npc_count"]),
            "front_vehicle_distance": front_distance,
            "front_ttc": front_ttc,
            "front_vehicle_blocked": bool(front_blocked),
            "traffic_pressure": traffic_pressure,
            "safety_distance": safety_distance,
            "route_error_active": bool(route_error_active),
            "route_error_severity": float(route_error_severity),
            "lateral_distance": float(lateral_distance),
            "yaw_error": float(yaw_error),
            "spawned_npc_vehicles": int(actual_npc),
        }

    def _geometric_lane_steer(self, steer_limit=None, correction_gain=None):
        if self.ego is None or not getattr(self, "local_waypoints", None):
            return None
        if steer_limit is None:
            steer_limit = self._actor_max_steer()
        steer_limit = float(np.clip(steer_limit, 0.0, self._actor_max_steer()))
        gain = 0.75 if correction_gain is None else float(correction_gain)
        target_index = min(5, len(self.local_waypoints) - 1)
        waypoint = self.local_waypoints[target_index]
        vehicle_transform = self.ego.get_transform()
        vehicle_location = vehicle_transform.location
        vehicle_yaw = math.radians(vehicle_transform.rotation.yaw)
        vehicle_vec = np.array([math.cos(vehicle_yaw), math.sin(vehicle_yaw), 0.0])
        target_location = waypoint.transform.location
        waypoint_vec = np.array(
            [
                target_location.x - vehicle_location.x,
                target_location.y - vehicle_location.y,
                0.0,
            ]
        )
        norm = np.linalg.norm(waypoint_vec) * np.linalg.norm(vehicle_vec)
        if norm <= 1e-6:
            return None
        angle = math.acos(np.clip(np.dot(waypoint_vec, vehicle_vec) / norm, -1.0, 1.0))
        cross = np.cross(vehicle_vec, waypoint_vec)
        if cross[2] < 0:
            angle *= -1.0
        return float(np.clip(angle * gain, -steer_limit, steer_limit))

    def _formal_route_error_state(self):
        try:
            state = self._get_state()
            lateral_distance = float(state[0])
            yaw_error = float(state[1])
        except Exception:
            return 0.0, 0.0, False, 0.0

        lateral_ratio = 0.0
        yaw_ratio = 0.0
        route_deviation = float(getattr(self, "_last_route_deviation", 0.0))
        if self.steer_safety_lateral_threshold > 0.0:
            lateral_ratio = max(abs(lateral_distance), route_deviation) / (
                self.steer_safety_lateral_threshold
            )
        if self.steer_safety_yaw_threshold > 0.0:
            yaw_ratio = abs(yaw_error) / self.steer_safety_yaw_threshold
        severity = float(max(lateral_ratio, yaw_ratio))
        active = severity > 1.0
        return lateral_distance, yaw_error, active, severity

    def _formal_steer_safety_limit(self, steer, adaptive_context=None):
        self.steer_safety_clamped = False
        if self.collection_mode or not self.steer_safety_clamp:
            return steer
        if adaptive_context is None:
            adaptive_context = self._adaptive_control_context()
        route_error_active = bool(adaptive_context["route_error_active"])
        steer_limit = float(adaptive_context["adaptive_steer_limit"])
        correction_gain = float(adaptive_context["correction_gain"])
        steer = float(steer)
        corrective_steer = self._geometric_lane_steer(steer_limit, correction_gain)
        if corrective_steer is None:
            return float(np.clip(steer, -steer_limit, steer_limit))
        wrong_direction = (
            abs(corrective_steer) > 0.03
            and abs(steer) > 0.03
            and steer * corrective_steer < 0.0
        )
        excessive_same_direction = (
            steer * corrective_steer > 0.0
            and abs(steer) > abs(corrective_steer) + 0.05
        )
        if not route_error_active and not wrong_direction and not excessive_same_direction:
            return steer
        corrective_steer = float(np.clip(corrective_steer, -steer_limit, steer_limit))
        if abs(corrective_steer) < 1e-6:
            return steer
        route_deviation = float(getattr(self, "_last_route_deviation", 0.0))
        if (
            self.steer_safety_lateral_threshold > 0.0
            and route_deviation > self.steer_safety_lateral_threshold
        ):
            self.steer_safety_clamped = abs(steer - corrective_steer) > 1e-6
            return corrective_steer
        if (
            not wrong_direction
            and steer * corrective_steer > 0.0
            and abs(steer) >= 0.60 * abs(corrective_steer)
            and abs(steer) <= abs(corrective_steer) + 0.03
        ):
            return steer
        self.steer_safety_clamped = True
        return corrective_steer

    def _collection_strict_route_should_control(self):
        return bool(
            self.collection_mode
            and self._route_guided_pid_enabled()
            and self.collection_strict_route_enabled
            and self.collection_progress_fraction
            >= self.collection_strict_route_start_fraction
        )

    def _collection_phase(self):
        if not self.collection_mode:
            return "formal"
        if self.collection_strict_route_active:
            return "strict_route"
        if self.collection_recovery_active:
            return "recovery"
        progress = float(self.collection_progress_fraction)
        if progress < float(getattr(self, "collection_pure_random_fraction", 0.0)):
            return "pure_random"
        if progress >= self.collection_strict_route_start_fraction:
            return "route_dominant"
        if progress >= self.collection_explore_end_fraction:
            return "mixed"
        return "explore"

    def _update_collection_safe_random_window(
        self,
        deviation=None,
        yaw_error=None,
        speed_mps=None,
        progress_delta=None,
    ):
        if deviation is None:
            deviation = getattr(self, "_last_route_deviation", 0.0)
        if yaw_error is None:
            try:
                yaw_error = abs(float(self._get_state()[1]))
            except Exception:
                yaw_error = getattr(self, "collection_safety_yaw_rad", 0.0)
        if speed_mps is None:
            try:
                speed_mps = float(get_speed(self.ego))
            except Exception:
                speed_mps = getattr(self, "collection_safety_speed_mps", 0.0)
        if progress_delta is None:
            progress_delta = getattr(self, "_last_route_progress_delta", 0.0)

        deviation = max(0.0, float(deviation))
        yaw_error = abs(float(yaw_error))
        speed_mps = max(0.0, float(speed_mps))
        progress_delta = max(0.0, float(progress_delta))
        self.collection_safety_deviation_m = deviation
        self.collection_safety_yaw_rad = yaw_error
        self.collection_safety_speed_mps = speed_mps
        self.collection_safety_progress_delta_m = progress_delta
        safe_window = (
            self.collection_mode
            and self._route_guided_pid_enabled()
            and not self.collection_strict_route_active
            and not self.collection_recovery_active
            and not self.collection_low_speed_no_progress_active
            and deviation <= self.collection_safe_random_deviation_m
            and yaw_error <= self.collection_safe_random_yaw_rad
            and speed_mps >= self.collection_safe_random_min_speed_mps
        )
        self.collection_safe_random_window_active = bool(safe_window)
        return self.collection_safe_random_window_active

    def _refresh_collection_route_recovery(self):
        self.collection_strict_route_active = self._collection_strict_route_should_control()
        self.collection_recovery_active = False
        self.collection_recovery_reason = ""
        if not self.collection_mode or not self._route_guided_pid_enabled() or self.ego is None:
            self.collection_recovery_consecutive_steps = 0
            self.collection_recovery_latch_remaining_steps = 0
            self.collection_stalled_consecutive_steps = 0
            self.collection_low_speed_no_progress_active = False
            self._update_collection_safe_random_window(0.0, 0.0, 0.0, 0.0)
            return False

        progress_delta = 0.0
        deviation = float(self._last_route_deviation)
        try:
            progress, deviation = self._route_progress_and_deviation(
                self.ego.get_location(),
                reference_progress=self._last_route_progress,
            )
            progress_delta = max(0.0, progress - self._last_route_progress)
            self._last_route_progress = max(self._last_route_progress, progress)
            self._last_route_progress_delta = progress_delta
            self._last_route_deviation = float(deviation)
        except Exception:
            pass

        try:
            yaw_error = abs(float(self._get_state()[1]))
        except Exception:
            yaw_error = 0.0
        try:
            speed_mps = float(get_speed(self.ego))
        except Exception:
            speed_mps = 0.0

        front_blocked = bool(getattr(self, 'front_vehicle', False))
        deviation_trigger = (
            self.collection_recovery_route_deviation_m > 0.0
            and deviation > self.collection_recovery_route_deviation_m
        )
        yaw_trigger = (
            self.collection_recovery_yaw_rad > 0.0
            and yaw_error > self.collection_recovery_yaw_rad
        )
        stall_candidate = (
            self.collection_recovery_min_speed_mps > 0.0
            and speed_mps <= self.collection_recovery_min_speed_mps
            and progress_delta <= self.collection_recovery_progress_epsilon_m
            and not front_blocked
        )
        self.collection_low_speed_no_progress_active = bool(stall_candidate)
        if stall_candidate:
            self.collection_recovery_consecutive_steps += 1
            self.collection_stalled_consecutive_steps += 1
        else:
            self.collection_recovery_consecutive_steps = 0
            self.collection_stalled_consecutive_steps = 0
        stall_trigger = (
            stall_candidate
            and self.collection_recovery_consecutive_steps
            > self.collection_recovery_grace_steps
        )

        trigger_reason = ""
        if deviation_trigger:
            trigger_reason = "route_deviation"
        elif yaw_trigger:
            trigger_reason = "yaw_error"
        elif stall_trigger:
            trigger_reason = "low_speed_no_progress"

        if trigger_reason:
            self.collection_recovery_reason = trigger_reason
            self.collection_recovery_latch_remaining_steps = max(
                self.collection_recovery_latch_remaining_steps,
                self.collection_recovery_latch_steps,
            )
        elif self.collection_recovery_latch_remaining_steps > 0:
            self.collection_recovery_latch_remaining_steps -= 1
            self.collection_recovery_reason = "recovery_latch"
        else:
            self.collection_recovery_latch_remaining_steps = 0

        self.collection_recovery_active = bool(self.collection_recovery_reason)
        self._update_collection_safe_random_window(
            deviation,
            yaw_error,
            speed_mps,
            progress_delta,
        )
        return self.collection_recovery_active

    def _formal_direct_action_to_control(self, throttle, brake, steer):
        self.formal_emergency_blocked = False
        self.formal_emergency_distance = 0.0
        self.formal_emergency_front_distance = float("inf")
        self.formal_actor_only_envelope_active = False
        self.formal_actor_only_throttle_cap = 1.0
        self.formal_actor_only_brake_request = 0.0
        self.formal_actor_only_envelope_reason = ""
        self.formal_action_assist_applied = False
        self.formal_action_assist_reason = ""
        self.formal_throttle_cap = 1.0

        target_control = np.array(
            [
                float(np.clip(throttle, 0.0, 1.0)),
                float(np.clip(brake, 0.0, 1.0)),
                float(np.clip(steer, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )
        steer_limit = float(np.clip(self._actor_max_steer(), 0.0, 1.0))
        target_control[2] = float(np.clip(target_control[2], -steer_limit, steer_limit))
        self.throttle_before_envelope = float(target_control[0])
        self.formal_throttle_cap = 1.0

        if (
            bool(getattr(self, "formal_speed_limit_control_enabled", False))
            and float(getattr(self, "max_allowed_speed_mps", 0.0)) > 0.0
        ):
            speed = float(get_speed(self.ego))
            speed_limit = float(self.max_allowed_speed_mps)
            if speed > speed_limit:
                overspeed = speed - speed_limit
                target_control[0] = 0.0
                target_control[1] = max(
                    float(target_control[1]),
                    min(float(self.max_brake), 0.08 + 0.08 * overspeed),
                )
                self.formal_throttle_cap = 0.0
                self.steer_safety_speed_limited = True
            elif speed > speed_limit - 0.20:
                target_control[0] = min(float(target_control[0]), 0.02)
                self.formal_throttle_cap = min(self.formal_throttle_cap, 0.02)

        self.throttle_after_envelope = float(target_control[0])

        max_delta = np.array(
            [
                self.max_throttle_delta,
                self.max_brake_delta,
                self._actor_steer_control_delta(),
            ],
            dtype=np.float32,
        )
        self.applied_control = self.applied_control + np.clip(
            target_control - self.applied_control,
            -max_delta,
            max_delta,
        )
        if self.applied_control[0] > 1e-5 and self.applied_control[1] > 1e-5:
            if target_control[0] >= target_control[1]:
                self.applied_control[1] = 0.0
            else:
                self.applied_control[0] = 0.0
        throttle, brake, steer = self.applied_control
        return carla.VehicleControl(
            throttle=float(np.clip(throttle, 0, 1)),
            steer=float(np.clip(steer, -steer_limit, steer_limit)),
            brake=float(np.clip(brake, 0, 1)),
            reverse=False,
            hand_brake=False,
            manual_gear_shift=False,
        )

    def _action_to_control(self, action):  # NOSONAR
        action = np.clip(np.asarray(action, dtype=np.float32), self.action_space.low, self.action_space.high)
        accel, steer = action
        formal_mode = not self.collection_mode and not bool(
            getattr(self, "_reset_envmodel_warmup_action_active", False)
        )
        self.anti_stall_forced = False
        self.anti_stall_active = False
        self.min_moving_forced = False
        self.throttle_before_envelope = 0.0
        self.throttle_after_envelope = 0.0
        self.steer_safety_clamped = False
        self.steer_safety_speed_limited = False
        if accel > 0:
            throttle = np.clip(accel / 3, 0, 1)
            brake = 0.0
        elif accel < -self.brake_deadband:
            throttle = 0.0
            brake = np.clip((-accel - self.brake_deadband) / (3 - self.brake_deadband), 0, self.max_brake)
        else:
            throttle = 0.0
            brake = 0.0

        speed = get_speed(self.ego)
        if speed < self.anti_stall_speed:
            self.low_speed_steps += 1
        else:
            self.low_speed_steps = 0
        if formal_mode:
            return self._formal_direct_action_to_control(throttle, brake, steer)

        adaptive_context = None
        emergency_blocked = False
        if (
            formal_mode
            and self.steer_safety_clamp
            and self.ego is not None
            and len(getattr(self, "path", []) or []) >= 2
        ):
            try:
                route_progress, route_deviation = self._route_progress_and_deviation(
                    self.ego.get_location(),
                    reference_progress=self._last_route_progress,
                )
                self._last_route_progress_delta = max(
                    0.0,
                    route_progress - self._last_route_progress,
                )
                self._last_route_progress = max(
                    self._last_route_progress,
                    route_progress,
                )
                self._last_route_deviation = float(route_deviation)
            except Exception:
                pass
        if formal_mode and not self.adaptive_control_enabled:
            emergency_blocked = False
        else:
            adaptive_context = self._adaptive_control_context(speed)
            emergency_blocked = bool(getattr(self, 'front_vehicle', False)) or bool(
                adaptive_context["front_vehicle_blocked"]
            )
        steer_limit = self._actor_max_steer()
        if formal_mode and (self.adaptive_control_enabled or self.steer_safety_clamp):
            if adaptive_context is None:
                adaptive_context = self._adaptive_control_context(speed)
            steer_limit = min(steer_limit, adaptive_context["adaptive_steer_limit"])
        steer = float(np.clip(steer, -steer_limit, steer_limit))
        if formal_mode and self.steer_safety_clamp:
            steer = self._formal_steer_safety_limit(steer, adaptive_context)

        target_control = np.array([throttle, brake, steer], dtype=np.float32)
        self.throttle_before_envelope = float(target_control[0])

        if target_control[1] > 0 and self.applied_control[0] > 0.02:
            target_control[1] = 0.0
        if target_control[0] > 0 and self.applied_control[1] > 0.02:
            target_control[0] = 0.0
        if self.collection_mode:
            target_control[1] = min(
                target_control[1],
                float(getattr(self, "collection_action_brake_cap", self.max_brake)),
            )

        if formal_mode and self.adaptive_control_enabled and adaptive_context is not None:
            route_error_active = bool(adaptive_context["route_error_active"]) or self.steer_safety_clamped
            route_error_severity = float(adaptive_context["route_error_severity"])
        else:
            route_error_active = False
            route_error_severity = 0.0

        if route_error_active and formal_mode and self.adaptive_control_enabled:
            severity = float(np.clip(max(route_error_severity, 1.0), 1.0, 3.0))
            throttle_cap = max(
                0.35,
                self.min_moving_throttle * max(0.65, 0.92 - 0.08 * severity),
            )
            throttle_cap = min(
                throttle_cap,
                float(adaptive_context["adaptive_throttle_cap"]),
            )
            speed_for_brake = max(
                float(adaptive_context["adaptive_target_speed"]),
                self.anti_stall_speed,
            )
            if speed > max(speed_for_brake * 1.10, speed_for_brake + 1.0):
                target_control[0] = 0.0
                target_control[1] = max(
                    target_control[1],
                    min(self.max_brake, 0.03 + 0.02 * severity),
                )
            else:
                target_control[0] = min(target_control[0], throttle_cap)
                target_control[1] = 0.0
            self.steer_safety_speed_limited = True
        elif formal_mode and self.adaptive_control_enabled and adaptive_context is not None:
            target_speed = float(adaptive_context["adaptive_target_speed"])
            throttle_cap = float(adaptive_context["adaptive_throttle_cap"])
            front_blocked = bool(adaptive_context["front_vehicle_blocked"])
            if front_blocked or speed > max(target_speed * 1.12, target_speed + 0.8):
                target_control[0] = 0.0
                if front_blocked or speed > target_speed + 1.0:
                    brake_request = 0.03 + max(0.0, speed - target_speed) * 0.035
                    if front_blocked:
                        brake_request = max(brake_request, 0.06)
                    target_control[1] = max(
                        target_control[1],
                        min(self.max_brake, brake_request),
                    )
                self.steer_safety_speed_limited = front_blocked
            elif speed < target_speed * 0.92 and not emergency_blocked:
                target_control[0] = max(
                    target_control[0],
                    min(throttle_cap, self.min_moving_throttle),
                )
                target_control[1] = 0.0
                self.min_moving_forced = True
            target_control[0] = min(target_control[0], throttle_cap)

        force_drive = False
        if emergency_blocked:
            target_control[0] = 0.0
            if speed > 0.25:
                target_control[1] = max(target_control[1], min(self.max_brake, 0.08))
            else:
                target_control[1] = 0.0
            self.steer_safety_speed_limited = True
        elif self.collection_mode and self.collection_recovery_active:
            throttle_floor = self._steer_aware_throttle_floor(
                max(
                    self.collection_recovery_throttle_floor,
                    self.collection_min_throttle_when_slow,
                    self.min_moving_throttle,
                ),
                target_control[2],
            )
            target_control[0] = max(target_control[0], throttle_floor)
            target_control[1] = 0.0
            force_drive = True
            self.min_moving_forced = True
            self.anti_stall_active = True
            self.collection_low_speed_brake_suppressed = True
        elif (
            self.collection_mode
            and self.collection_suppress_random_brake_when_slow
            and speed < max(self.collection_recovery_min_speed_mps, self.anti_stall_speed)
        ):
            throttle_floor = self._steer_aware_throttle_floor(
                max(self.collection_min_throttle_when_slow, self.min_moving_throttle),
                target_control[2],
            )
            target_control[0] = max(target_control[0], throttle_floor)
            target_control[1] = 0.0
            force_drive = True
            self.min_moving_forced = True
            self.anti_stall_active = True
            self.collection_low_speed_brake_suppressed = True
        elif self._anti_stall_enabled() and target_control[1] <= 1e-6:
            if speed < self.anti_stall_speed or self.low_speed_steps >= 2:
                throttle_floor = self._steer_aware_throttle_floor(
                    self.anti_stall_throttle,
                    target_control[2],
                )
                target_control[0] = max(target_control[0], throttle_floor)
                target_control[1] = 0.0
                force_drive = True
                self.anti_stall_forced = True
                self.anti_stall_active = True
            elif speed < self.min_ego_speed:
                throttle_floor = self._steer_aware_throttle_floor(
                    self.min_moving_throttle,
                    target_control[2],
                )
                target_control[0] = max(target_control[0], throttle_floor)
                target_control[1] = 0.0
                force_drive = True
                self.min_moving_forced = True
                self.anti_stall_active = True
        if (
            formal_mode
            and not self.adaptive_control_enabled
            and not self.formal_rl_disable_anti_stall
        ):
            target_control, force_drive = self._apply_formal_actor_only_hard_envelope(
                target_control,
                speed,
                force_drive,
            )
        if (
            formal_mode
            and self.formal_speed_limit_control_enabled
            and self.max_allowed_speed_mps > 0.0
        ):
            speed_limit = float(self.max_allowed_speed_mps)
            if speed > speed_limit:
                overspeed = speed - speed_limit
                target_control[0] = 0.0
                target_control[1] = max(
                    target_control[1],
                    min(self.max_brake, 0.08 + 0.08 * overspeed),
                )
                force_drive = False
                self.steer_safety_speed_limited = True
            elif speed > speed_limit - 0.20:
                target_control[0] = min(target_control[0], 0.02)
        if formal_mode:
            self.formal_throttle_cap = min(
                self._formal_effective_throttle_cap(target_control[2]),
                float(getattr(self, "formal_actor_only_throttle_cap", 1.0)),
            )
            target_control[0] = min(target_control[0], self.formal_throttle_cap)
        else:
            self.formal_throttle_cap = 1.0
        self.throttle_after_envelope = float(target_control[0])

        max_delta = np.array([
            self.max_throttle_delta,
            self.max_brake_delta,
            self._actor_steer_control_delta()], dtype=np.float32)
        if force_drive:
            max_delta[0] = max(max_delta[0], float(target_control[0]))
            max_delta[1] = max(max_delta[1], self.max_brake)
        self.applied_control = self.applied_control + np.clip(
            target_control - self.applied_control, -max_delta, max_delta)
        if self.applied_control[0] > 1e-5 and self.applied_control[1] > 1e-5:
            if force_drive:
                self.applied_control[1] = 0.0
            else:
                self.applied_control[0] = 0.0
        throttle, brake, steer = self.applied_control
        return carla.VehicleControl(
            throttle=float(np.clip(throttle, 0, 1)),
            steer=float(np.clip(steer, -1, 1)),
            brake=float(np.clip(brake, 0, 1)),
            reverse=False,
            hand_brake=False,
            manual_gear_shift=False)

    def _control_to_action(self, control):
        if control.brake > 0:
            accel = -self.brake_deadband - float(control.brake) * (3.0 - self.brake_deadband)
        else:
            accel = float(control.throttle) * 3.0
        action = np.array([accel, float(control.steer)], dtype=np.float32)
        return np.clip(action, self.action_space.low, self.action_space.high)

    def _consume_route_guided_control(self, action, force_strict=False):
        control = self._route_guided_control_pending
        self._route_guided_control_pending = None
        if (
            not self._route_guided_pid_enabled()
            or (not self.route_guided_strict_control and not force_strict)
            or control is None
        ):
            return None

        if action is None:
            action = self._control_to_action(control)
        current_action = np.clip(np.asarray(action, dtype=np.float32), self.action_space.low, self.action_space.high)
        self.anti_stall_forced = False
        self.min_moving_forced = False
        self.applied_action = current_action.copy()
        self.current_action = current_action.copy()
        self.applied_control = np.array(
            [float(control.throttle), float(control.brake), float(control.steer)],
            dtype=np.float32)
        return control

    def _step_control_from_action(self, action):
        if not self.collection_mode:
            self._route_guided_control_pending = None
            current_action = self._smooth_action(action)
            return current_action, self._action_to_control(current_action), False

        if not self._route_guided_pid_enabled():
            self._route_guided_control_pending = None
            current_action = self._smooth_action(action)
            return current_action, self._action_to_control(current_action), False

        route_control = self._consume_route_guided_control(action)
        if route_control is not None:
            return self.current_action.copy(), route_control, True

        recovery_active = self._refresh_collection_route_recovery()
        if (
            self.collection_strict_route_active
            or recovery_active
            or self.route_guided_strict_control
            or self.force_route_guided_pid_control
        ):
            route_action = self.route_guided_action(force_pending=True)
            route_control = self._consume_route_guided_control(route_action, force_strict=True)
            if route_control is not None:
                return self.current_action.copy(), route_control, True

        current_action = self._smooth_action(action)
        return current_action, self._action_to_control(current_action), False

    def _state_reference_waypoint(self):
        if not self.local_waypoints:
            return self.target_waypoint
        target_distance = max(4.0, float(self.route_guided_target_distance))
        if self.ego is not None and self.route_guided_target_distance > 0.0:
            last_location = self.ego.get_location()
            path_distance = 0.0
            for index, waypoint in enumerate(self.local_waypoints):
                waypoint_location = waypoint.transform.location
                path_distance += last_location.distance(waypoint_location)
                if path_distance >= target_distance:
                    self._last_route_guided_target_index = index
                    self._last_route_guided_target_path_distance = path_distance
                    return waypoint
                last_location = waypoint_location
        fallback_index = max(1, int(self.route_guided_lookahead))
        index = min(fallback_index, len(self.local_waypoints) - 1)
        self._last_route_guided_target_index = index
        if self.ego is not None:
            self._last_route_guided_target_path_distance = self.ego.get_location().distance(
                self.local_waypoints[index].transform.location)
        return self.local_waypoints[index]

    def _route_guided_target_waypoint(self):
        return self._state_reference_waypoint()

    def _ignore_start_front_vehicle_for_route_guided(self, speed_mps):
        if self._route_guided_pid_enabled() and self.requested_npc_vehicles <= 0:
            return True
        startup_steps = max(
            3,
            int(np.ceil(self.route_guided_reset_warmup_ticks / max(1, self.physics_ticks_per_step))),
        )
        startup_speed_threshold = max(self.anti_stall_speed, self.min_ego_speed)
        return (
            self._route_guided_pid_enabled()
            and speed_mps < startup_speed_threshold
            and self.time_step <= startup_steps
        )

    def _record_route_guided_diagnostics(self, control, target_waypoint, speed_mps, ignored_front_vehicle):
        ego_location = self.ego.get_location()
        target_location = target_waypoint.transform.location
        distance_to_destination = ego_location.distance(self.dest.location) if self.dest is not None else 0.0
        progress_delta = getattr(self, "_last_route_progress_delta", 0.0)
        route_deviation = getattr(self, "_last_route_deviation", 0.0)
        try:
            progress, route_deviation = self._route_progress_and_deviation(
                ego_location,
                reference_progress=self._last_route_progress,
            )
            progress_delta = max(0.0, progress - self._last_route_progress)
            self._last_route_progress = max(self._last_route_progress, progress)
            self._last_route_progress_delta = progress_delta
            self._last_route_deviation = float(route_deviation)
        except Exception:
            pass
        try:
            yaw_error = abs(float(self._get_state()[1]))
        except Exception:
            yaw_error = getattr(self, "collection_safety_yaw_rad", 0.0)
        self._update_collection_safe_random_window(
            route_deviation,
            yaw_error,
            speed_mps,
            progress_delta,
        )
        self._last_route_guided_diagnostics = {
            "route_guided_speed_mps": float(speed_mps),
            "route_guided_front_vehicle": bool(getattr(self, 'front_vehicle', False)),
            "route_guided_ignored_start_front_vehicle": bool(ignored_front_vehicle),
            "route_guided_distance_to_destination": float(distance_to_destination),
            "route_guided_distance_to_target": float(ego_location.distance(target_location)),
            "route_guided_target_index": int(self._last_route_guided_target_index),
            "route_guided_target_path_distance": float(self._last_route_guided_target_path_distance),
            "route_guided_route_length": int(len(getattr(self, "global_waypoints", []))),
            "route_guided_local_waypoints": int(len(getattr(self, "local_waypoints", []))),
            "route_guided_control_throttle": float(control.throttle),
            "route_guided_control_brake": float(control.brake),
            "route_guided_control_steer": float(control.steer),
            "collection_safe_random_window_active": bool(
                self.collection_safe_random_window_active
            ),
            "collection_safety_deviation_m": float(self.collection_safety_deviation_m),
            "collection_safety_yaw_rad": float(self.collection_safety_yaw_rad),
            "collection_safety_speed_mps": float(self.collection_safety_speed_mps),
            "collection_safety_progress_delta_m": float(
                self.collection_safety_progress_delta_m
            ),
        }

    def _route_guided_control(self):
        target_waypoint = self._route_guided_target_waypoint()
        if not self._route_guided_pid_enabled() or self.controller is None or target_waypoint is None:
            return None
        self.collection_low_speed_brake_suppressed = False
        control = self.controller.run_step(self.pid_target_speed_mps, target_waypoint)
        control.reverse = False
        control.hand_brake = False
        control.manual_gear_shift = False
        speed_mps = get_speed(self.ego)
        ignored_front_vehicle = self._ignore_start_front_vehicle_for_route_guided(speed_mps)
        if getattr(self, 'front_vehicle', False) and not ignored_front_vehicle:
            control.throttle = 0.0
            control.brake = max(float(control.brake), float(self.max_brake))
        elif self.collection_mode and self.collection_recovery_active:
            control.throttle = max(
                float(control.throttle),
                self._steer_aware_throttle_floor(
                    max(
                        self.collection_recovery_throttle_floor,
                        self.collection_min_throttle_when_slow,
                        self.min_moving_throttle,
                    ),
                    control.steer,
                ),
            )
            control.brake = 0.0
            self.collection_low_speed_brake_suppressed = True
        elif self.collection_mode and speed_mps < max(self.anti_stall_speed, 0.65):
            control.throttle = max(
                float(control.throttle),
                self.route_guided_min_start_throttle,
                self.anti_stall_throttle,
            )
            control.brake = 0.0
        elif speed_mps < self.min_ego_speed:
            control.throttle = max(float(control.throttle), self.min_moving_throttle)
            control.brake = 0.0
        control.throttle = float(np.clip(control.throttle, 0.0, 1.0))
        control.brake = float(np.clip(control.brake, 0.0, self.max_brake))
        control.steer = float(np.clip(
            control.steer,
            -self.route_guided_max_steer,
            self.route_guided_max_steer))
        control = self._apply_collection_pid_noise(control)
        self._record_route_guided_diagnostics(
            control,
            target_waypoint,
            speed_mps,
            ignored_front_vehicle,
        )
        return control

    def _apply_collection_pid_noise(self, control):
        if (
            not self.collection_pid_noise
            or not self._route_guided_pid_enabled()
            or not self.collection_mode
            or self.collection_strict_route_active
            or self.collection_recovery_active
            or (
                self.collection_steer_noise_std <= 0.0
                and self.collection_accel_noise_std <= 0.0
                and self.collection_steer_noise_uniform <= 0.0
                and self.collection_accel_noise_uniform <= 0.0
            )
        ):
            return control

        if self.collection_noise_decay_steps > 0:
            scale = max(
                0.0,
                1.0 - float(self.collection_noise_step) / float(self.collection_noise_decay_steps),
            )
        else:
            scale = 1.0
        self.collection_noise_step += 1
        if scale <= 0.0:
            return control

        try:
            speed_mps = float(get_speed(self.ego))
        except Exception:
            speed_mps = 0.0

        guard_scale = 1.0
        try:
            _, route_deviation = self._route_progress_and_deviation(
                self.ego.get_location(),
                reference_progress=self._last_route_progress,
            )
            yaw_error = float(self._get_state()[1])
            if (
                route_deviation > self.collection_route_guard_distance_m
                or abs(yaw_error) > self.collection_route_guard_yaw_rad
            ):
                guard_scale = 0.25
        except Exception:
            guard_scale = 1.0

        scale *= guard_scale
        base_brake = float(control.brake)
        if self.collection_use_uniform_noise:
            accel_noise = float(
                self.rng.uniform(
                    -self.collection_accel_noise_uniform,
                    self.collection_accel_noise_uniform,
                )
                * scale
            )
            steer_noise = float(
                self.rng.uniform(
                    -self.collection_steer_noise_uniform,
                    self.collection_steer_noise_uniform,
                )
                * scale
            )
        else:
            accel_noise = float(
                self.rng.normal(0.0, self.collection_accel_noise_std) * scale
            )
            steer_noise = float(
                self.rng.normal(0.0, self.collection_steer_noise_std) * scale
            )
        if accel_noise >= 0.0:
            control.throttle = float(control.throttle) + accel_noise
            control.brake = max(0.0, float(control.brake) - accel_noise)
        else:
            control.throttle = max(0.0, float(control.throttle) + accel_noise)
            control.brake = float(control.brake) - accel_noise
        control.throttle = float(np.clip(control.throttle, 0.0, 1.0))
        brake_cap = float(self.max_brake)
        noise_brake_cap = float(
            getattr(self, "collection_pid_noise_brake_cap", self.max_brake)
        )
        if noise_brake_cap >= 0.0:
            brake_cap = min(brake_cap, max(base_brake, noise_brake_cap))
        control.brake = float(np.clip(control.brake, 0.0, brake_cap))
        control.steer = float(np.clip(
            float(control.steer) + steer_noise,
            -self.route_guided_max_steer,
            self.route_guided_max_steer))
        if (
            self.collection_suppress_random_brake_when_slow
            and speed_mps < max(self.collection_recovery_min_speed_mps, self.anti_stall_speed)
        ):
            control.brake = 0.0
            control.throttle = max(
                float(control.throttle),
                self._steer_aware_throttle_floor(
                    max(self.collection_min_throttle_when_slow, self.min_moving_throttle),
                    control.steer,
                ),
            )
            self.collection_low_speed_brake_suppressed = True
        return control

    def route_guided_action(self, force_pending=False):
        if not self._route_guided_pid_enabled():
            self._route_guided_control_pending = None
            return None
        self.collection_strict_route_active = self._collection_strict_route_should_control()
        force_refresh = self.local_route_planer is None or not getattr(self, "local_waypoints", None)
        self._refresh_route_from_current_position(force=force_refresh)
        self._draw_global_route_blue_line()
        control = self._route_guided_control()
        if control is None:
            self._route_guided_control_pending = None
            return None
        if self.route_guided_strict_control or self.force_route_guided_pid_control or force_pending:
            self._route_guided_control_pending = control
        else:
            self._route_guided_control_pending = None
        return self._control_to_action(control)

    def sample_route_guided_action(self):
        return self.route_guided_action()

    def _assert_formal_collection_guards_inactive(self, route_guided_used):
        if self.collection_mode:
            return
        active = []
        if route_guided_used:
            active.append("route_guided_used")
        for name in (
            "collection_recovery_active",
            "collection_strict_route_active",
            "collection_low_speed_no_progress_active",
            "collection_low_speed_brake_suppressed",
            "anti_stall_forced",
            "anti_stall_active",
            "min_moving_forced",
            "formal_actor_only_envelope_active",
            "formal_action_assist_applied",
            "steer_safety_clamped",
        ):
            if bool(getattr(self, name, False)):
                active.append(name)
        if active:
            raise RuntimeError(
                "Formal RL collection guard triggered: %s. Formal RL must remain actor-only."
                % ", ".join(active)
            )

    def _print_step_failure_diagnostics(self, label, exc=None):
        try:
            location = self.ego.get_location() if self.ego is not None else None
            loc_text = (
                "x={:.2f},y={:.2f},z={:.2f}".format(
                    float(location.x),
                    float(location.y),
                    float(location.z),
                )
                if location is not None
                else "none"
            )
        except Exception:
            loc_text = "unknown"
        try:
            speed_mps = float(get_speed(self.ego)) if self.ego is not None else 0.0
        except Exception:
            speed_mps = 0.0
        control = getattr(self, "applied_control", np.zeros(3, dtype=np.float32))
        try:
            throttle = float(control[0])
            brake = float(control[1])
            steer = float(control[2])
        except Exception:
            throttle = 0.0
            brake = 0.0
            steer = 0.0
        exc_text = "" if exc is None else " exc={}".format(exc)
        print(
            "{}: episode={} step={} loc={} speed={:.3f} "
            "throttle={:.3f} brake={:.3f} steer={:.3f} "
            "progress_delta={:.3f} route_deviation={:.3f} "
            "collection_mode={} phase={} recovery={} reason={} strict={} "
            "low_speed_no_progress={} stalled_steps={} terminal_reason={}{}.".format(
                label,
                int(getattr(self, "reset_step", -1)),
                int(getattr(self, "time_step", -1)),
                loc_text,
                speed_mps,
                throttle,
                brake,
                steer,
                float(getattr(self, "_last_route_progress_delta", 0.0)),
                float(getattr(self, "_last_route_deviation", 0.0)),
                bool(getattr(self, "collection_mode", False)),
                self._collection_phase(),
                bool(getattr(self, "collection_recovery_active", False)),
                str(getattr(self, "collection_recovery_reason", "")),
                bool(getattr(self, "collection_strict_route_active", False)),
                bool(getattr(self, "collection_low_speed_no_progress_active", False)),
                int(getattr(self, "collection_stalled_consecutive_steps", 0)),
                str(getattr(self, "terminal_reason", "")),
                exc_text,
            )
        )

    def _wait_for_sensor_frame(self, frame):
        sensor_managers = [
            getattr(self, "lidar", None),
        ]
        if not self.carla_no_rendering_mode:
            sensor_managers.append(getattr(self, "camera_mid", None))
            if (
                bool(getattr(self, "collection_mode", False))
                or bool(getattr(self, "formal_wait_for_display_side_cameras", False))
            ):
                sensor_managers.extend(
                    [
                        getattr(self, "camera_left", None),
                        getattr(self, "camera_right", None),
                    ]
                )
        sensor_managers = [sensor_manager for sensor_manager in sensor_managers if sensor_manager is not None]
        deadline = time.monotonic() + self.sensor_wait_timeout
        while time.monotonic() < deadline:
            if all(sensor_manager.frame is not None and sensor_manager.frame >= frame for sensor_manager in sensor_managers):
                return True
            time.sleep(0.001)
        return all(sensor_manager.frame is not None and sensor_manager.frame >= frame for sensor_manager in sensor_managers)

    def _blank_sensor_image(self):
        return np.zeros((self.obs_size, self.obs_size, 3), dtype=np.uint8)

    def _sensor_image_or_blank(self, sensor_manager):
        if sensor_manager is None or sensor_manager.data is None:
            return self._blank_sensor_image()
        return sensor_manager.data.astype(np.uint8, copy=True)
    
    def _try_spawn_random_vehicle_at(self, transform, number_of_wheels=None):
        """
        Try to spawn a surrounding vehicle at specific transform with random bluprint.
        Args:
        transform: the carla transform object.
        Returns:
        Bool indicating whether the spawn is successful.
        """
        if number_of_wheels is None:
            number_of_wheels = [4]
        blueprint = self._create_vehicle_bluepprint(
            'vehicle.*', number_of_wheels=number_of_wheels
        )
        blueprint.set_attribute('role_name', 'autopilot')
        vehicle = self.world.try_spawn_actor(blueprint, transform)
        if vehicle is not None:
            vehicle.set_autopilot(True,self.traffic_manager.get_port())
            self.traffic_manager.ignore_lights_percentage(
                vehicle,
                self.tm_npc_ignore_lights_percentage,
            )
            if (
                self.tm_npc_ignore_signs_percentage is not None
                and hasattr(self.traffic_manager, 'ignore_signs_percentage')
            ):
                self.traffic_manager.ignore_signs_percentage(
                    vehicle,
                    float(self.tm_npc_ignore_signs_percentage),
                )
            if hasattr(self.traffic_manager, 'distance_to_leading_vehicle'):
                self.traffic_manager.distance_to_leading_vehicle(vehicle, float(self.tm_distance))
            if self.tm_disable_auto_lane_change:
                self.traffic_manager.auto_lane_change(vehicle, False)
            self._apply_npc_speed_control(vehicle)
            self.vehicle_list.append(vehicle)
            return True
        return False
    
    def _try_spawn_random_walker_at(self, transform):
        """
        Try to spawn a walker at specific transform with random bluprint.

        Args:
        transform: the carla transform object.

        Returns:
        Bool indicating whether the spawn is successful.
        """
        walker_bp = random.choice(self.world.get_blueprint_library().filter('walker.*'))
        # set as not invencible
        if walker_bp.has_attribute('is_invincible'):
            walker_bp.set_attribute('is_invincible', 'False')
        walker_actor = self.world.try_spawn_actor(walker_bp, transform)
        
        if walker_actor is not None:
            walker_controller_bp = self.world.get_blueprint_library().find('controller.ai.walker')
            walker_controller_actor = self.world.spawn_actor(walker_controller_bp, carla.Transform(), walker_actor)
            # start walker
            walker_controller_actor.start()
            # set walk to random point
            walker_controller_actor.go_to_location(self.world.get_random_location_from_navigation())
            # random max speed
            walker_controller_actor.set_max_speed(1 + random.random())    # max speed between 1 and 2 (default is 1.4 m/s)

            self.walker_list.append(walker_actor)
            self.walker_ai_list.append(walker_controller_actor)
            return True
        return False

    def step(self,action):
        tick_records = []
        try:
            if not self.collection_mode:
                self.formal_curriculum_total_steps += 1
            
            self.update_target = False
            self.local_waypoints, _, self.front_vehicle, _ \
                = self.local_route_planer.run_step()
            next_target_waypoint = self._state_reference_waypoint()
            if next_target_waypoint is not None and next_target_waypoint != self.target_waypoint:
                self.target_waypoint = next_target_waypoint
                self.update_target = True
            self.current_waypoint = self.map.get_waypoint(self.ego.get_location())
            
            #==================================================================#
            #============================RL Agent==============================#
            #==================================================================#
            
            self.last_action = self.current_action
            self.requested_action = np.clip(
                np.asarray(action, dtype=np.float32),
                self.action_space.low,
                self.action_space.high)
            current_action, act, route_guided_used = self._step_control_from_action(action)
            self._assert_formal_collection_guards_inactive(route_guided_used)
            if route_guided_used and self.formal_pid_forbidden and not self.collection_mode:
                raise RuntimeError("Formal RL PID guard triggered: route-guided PID is forbidden.")
            self.current_action = current_action
            self.executed_action = self._control_to_action(act)
            #==================================================================#

            for substep in range(self.physics_ticks_per_step):
                self.ego.apply_control(act)
                frame = self._tick_world()
                self._wait_for_sensor_frame(frame)
                self._set_spectator()
                tick_records.append(
                    self._make_carla_tick_record(
                        frame,
                        substep=substep,
                        context="env_step",
                        route_guided_used=route_guided_used,
                    )
                )
            self.local_birdeye_render.waypoints = self.local_waypoints

            # Render
            self.local_birdeye_render.render()
            self.lidar.birdeye = self.local_birdeye_render.data
            self.display_manager.render()

            # Calculate return
            obs = self._get_obs()
            self._refresh_motion_counters()
            is_done = self._terminal()
            task_reward = self._get_reward()
            cost_info = self._get_cost()
            current_reward = self._get_total_reward(task_reward, cost_info)
            self.info.update(cost_info)
            self.info.update(
                {
                    "task_reward": float(task_reward),
                    "total_reward": float(current_reward),
                    "cost_penalty": float(
                        getattr(self, "_last_total_reward_components", {}).get(
                            "cost_penalty", 0.0
                        )
                    ),
                    "cost_diagnostic": float(cost_info.get("cost", 0.0)),
                }
            )
            self.episode_reward_return += float(current_reward)
            self.episode_cost_return += float(self.info.get("cost", 0.0))
            self.info.update(self._get_step_info(route_guided_used))
            for tick_record in tick_records:
                self._write_carla_tick_record(
                    tick_record,
                    reward=current_reward,
                    done=is_done,
                    truncated=False,
                    info=self.info,
                )
            
            self.time_step += 1
            self._set_spectator()

            return (obs, current_reward, is_done, False, copy.deepcopy(self.info))
        except CARLA_TIMEOUT_EXCEPTION_TYPES as exc:
            self.carla_timeout_count += 1
            self.terminal_reason = "carla_timeout"
            self._print_step_failure_diagnostics('Env step() CARLA timeout', exc)
            return self._timeout_terminal_transition(tick_records, exc)
        except RuntimeError as exc:
            if "route-guided PID" in str(exc):
                self._runtime_event(
                    "carla_step_exception",
                    {"terminal_reason": self.terminal_reason, "error": str(exc)},
                )
                raise
            if _is_carla_timeout_exception(exc):
                self.carla_timeout_count += 1
                self.terminal_reason = "carla_timeout"
                self._print_step_failure_diagnostics('Env step() CARLA timeout', exc)
            else:
                if not self.collection_mode:
                    self._runtime_event(
                        "carla_step_exception",
                        {"terminal_reason": self.terminal_reason, "error": str(exc)},
                    )
                    raise
                self.terminal_reason = "env_step_error"
                self._print_step_failure_diagnostics('Env step() error', exc)
            return self._timeout_terminal_transition(tick_records, exc)
        except Exception as exc:
            if not self.collection_mode and not _is_carla_timeout_exception(exc):
                self._runtime_event(
                    "carla_step_exception",
                    {"terminal_reason": self.terminal_reason, "error": str(exc)},
                )
                raise
            if _is_carla_timeout_exception(exc):
                self.carla_timeout_count += 1
                self.terminal_reason = "carla_timeout"
                self._print_step_failure_diagnostics('Env step() CARLA timeout', exc)
            else:
                if not self.collection_mode:
                    self._runtime_event(
                        "carla_step_exception",
                        {"terminal_reason": self.terminal_reason, "error": str(exc)},
                    )
                    raise
                self.terminal_reason = "env_step_error"
                self._print_step_failure_diagnostics('Env step() error', exc)
            return self._timeout_terminal_transition(tick_records, exc)
    
    def _get_obs(self):
        camera_image = self._sensor_image_or_blank(self.camera_mid)
        lidar_image = self._sensor_image_or_blank(self.lidar)
        bev_image = self.local_birdeye_render.data
        if bev_image is None:
            bev_image = self._blank_sensor_image()
        else:
            bev_image = bev_image.astype(np.uint8, copy=True)
        lidar_image[:,:,2] = (bev_image[:,:,0] <= 10) * (bev_image[:,:,1] <= 10) * (bev_image[:,:,2] >= 240) * 255
        state = self._get_state()
        obs = {
            'camera':camera_image.astype(np.uint8),
            'lidar':lidar_image.astype(np.uint8),
            'birdeye':bev_image.astype(np.uint8),
            'state': state.astype(np.float32)
            }
        
        return obs
    
    def _collect_data(self):
        """
        Collect dataset.
        """

        current_transform = carla_transform2vec(self.ego.get_transform())
        vehicle_control = carla_control2vec(self.ego.get_control())
        state = self._get_state()
        camera_image_m = self.camera_mid.data  # np.unit 8 
        camera_image_l = self._sensor_image_or_blank(self.camera_left)  # np.unit 8
        camera_image_r = self._sensor_image_or_blank(self.camera_right)  # np.unit 8
        lidar_image  = self.lidar.data  # np.unit 8 
        bev_image = self.local_birdeye_render.data  # np.unit 8 

        self.info = {
            'current_transform':current_transform,
            'vehicle_control':vehicle_control,
            'state':state, 
            'camera_image_m':camera_image_m,
            'camera_image_l':camera_image_l,
            'camera_image_r':camera_image_r,
            'lidar_image':lidar_image,
            'bev_image':bev_image
        }

    def _get_state(self):
        """
        Calculate current state.
        """
        ego_trans = self.ego.get_transform()
        ego_x = ego_trans.location.x
        ego_y = ego_trans.location.y
        ego_yaw = ego_trans.rotation.yaw/180*np.pi
        target_waypoint = self._state_reference_waypoint()
        if target_waypoint is None:
            target_waypoint = self.map.get_waypoint(self.ego.get_location())
        self.target_waypoint = target_waypoint
        lat_dis, w = get_preview_lane_dis(target_waypoint, ego_x, ego_y)
        delta_yaw = np.arcsin(np.cross(w, 
            np.array(np.array([np.cos(ego_yaw), np.sin(ego_yaw)]))))
        speed = get_speed(self.ego)
        state = np.array([lat_dis, -delta_yaw , speed , self.front_vehicle],dtype=np.float32)

        return state

    def render(self, mode='human'):
        # Rendering is handled by DisplayManager during reset/step.
        pass

    def close(self):
        """
        Close environment.
        """
        self._set_client_timeout(self.carla_destroy_timeout)
        if getattr(self, "settings", None):
            try:
                if getattr(self, "traffic_manager", None) is not None:
                    self.traffic_manager.set_synchronous_mode(False)
            except Exception as exc:
                self._runtime_event("environment_close_tm_sync_failed", {"error": str(exc)})
            try:
                self._set_synchronous_mode(False)
            except Exception as exc:
                self._runtime_event("environment_close_sync_failed", {"error": str(exc)})
        try:
            self._clear_all_actors(closing=True)
        except Exception as exc:
            self._runtime_event("environment_close_cleanup_failed", {"error": str(exc)})
        if getattr(self, "display_manager", None) is not None:
            try:
                self.display_manager.close()
                self.display_manager.clear()
            except Exception as exc:
                self._runtime_event(
                    "environment_close_display_failed",
                    {"error": str(exc)},
                )
        for actor_list_name in (
            "sensor_list",
            "vehicle_list",
            "walker_list",
            "walker_ai_list",
        ):
            actor_list = getattr(self, actor_list_name, None)
            if actor_list is not None:
                actor_list.clear()

        self.ego = None
        self.collision_sensor = None
        self.lane_invasion_sensor = None
        self.camera_left = None
        self.camera_mid = None
        self.camera_right = None

        return True
    
    def _safe_terminal_obs(self, error=None):
        try:
            return self._get_obs()
        except Exception as obs_error:
            self._runtime_event(
                "carla_terminal_obs_fallback",
                {
                    "terminal_reason": self.terminal_reason,
                    "error": str(error) if error is not None else "",
                    "obs_error": str(obs_error),
                },
            )
            blank = self._blank_sensor_image()
            return {
                "camera": blank.copy(),
                "lidar": blank.copy(),
                "birdeye": blank.copy(),
                "state": np.zeros((4,), dtype=np.float32),
            }

    def _timeout_terminal_transition(self, tick_records, exc):
        time.sleep(self.env_step_error_sleep)
        try:
            self.info.update(self._get_step_info(False))
        except Exception as info_error:
            self._runtime_event(
                "carla_step_info_fallback",
                {
                    "terminal_reason": self.terminal_reason,
                    "error": str(exc),
                    "info_error": str(info_error),
                },
            )
        self.info["terminal_reason"] = self.terminal_reason
        self.info["cost"] = max(1.0, float(self.info.get("cost", 0.0)))
        self.info["carla_timeout_count"] = int(self.carla_timeout_count)
        for tick_record in tick_records:
            self._write_carla_tick_record(
                tick_record,
                reward=0.0,
                done=True,
                truncated=True,
                info=self.info,
                error=exc,
            )
        self._runtime_event(
            "carla_step_exception",
            {"terminal_reason": self.terminal_reason, "error": str(exc)},
        )
        return (
            self._safe_terminal_obs(exc),
            0.0,
            True,
            True,
            copy.deepcopy(self.info),
        )


    @staticmethod
    def _actor_id(actor):
        try:
            return actor.id if actor is not None else None
        except Exception:
            return None

    def _set_client_timeout(self, timeout):
        if self.client is None:
            return
        try:
            self.client.set_timeout(float(timeout))
        except Exception:
            pass

    def _tick_world(self, timeout=None):
        if self.world is None:
            raise RuntimeError("CARLA world is not initialized.")
        seconds = float(self.carla_client_timeout if timeout is None else timeout)
        try:
            return self.world.tick(seconds=seconds)
        except TypeError:
            return self.world.tick(seconds)

    def _active_client_timeout(self):
        if getattr(self, "collection_mode", True):
            return self.carla_client_timeout
        return self.formal_runtime_client_timeout

    def _destroy_actor_ids(self, actor_ids, restore_timeout=True):
        if not actor_ids or self.client is None:
            return
        self._set_client_timeout(self.carla_destroy_timeout)
        try:
            for start in range(0, len(actor_ids), 20):
                batch_ids = actor_ids[start:start + 20]
                commands = [carla.command.DestroyActor(actor_id) for actor_id in batch_ids]
                try:
                    self.client.apply_batch_sync(commands, False)
                except CARLA_TIMEOUT_EXCEPTION_TYPES as exc:
                    self.destroy_timeout_count += 1
                    self._print_step_failure_diagnostics('CARLA actor destroy timeout', exc)
                    try:
                        self.client.apply_batch(commands)
                    except Exception:
                        pass
                except Exception:
                    try:
                        self.client.apply_batch(commands)
                    except Exception:
                        pass
        finally:
            if restore_timeout:
                self._set_client_timeout(self._active_client_timeout())

    def _clear_all_actors(self, closing=False):  # NOSONAR
        """
        Clear all created actors.
        """
        try:
            self._deactivate_sensor_managers()
        except Exception as exc:
            if closing:
                self._runtime_event(
                    "environment_close_sensor_deactivate_failed",
                    {"error": str(exc)},
                )
        for sensor in self.sensor_list:
            try:
                if sensor is not None:
                    safe_stop_sensor(sensor)
            except Exception:
                pass

        for walker_ai in self.walker_ai_list:
            try:
                if walker_ai is not None:
                    walker_ai.stop()
            except Exception:
                pass

        actor_ids = []
        seen = set()
        for actor in self.sensor_list + self.walker_ai_list + self.vehicle_list + self.walker_list:
            actor_id = self._actor_id(actor)
            if actor_id is not None and actor_id not in seen:
                actor_ids.append(actor_id)
                seen.add(actor_id)

        if self.world is not None:
            try:
                world_actors = self.world.get_actors()
                for pattern in ("sensor.*", "vehicle.*", "walker.*"):
                    for actor in world_actors.filter(pattern):
                        actor_id = self._actor_id(actor)
                        if actor_id is not None and actor_id not in seen:
                            actor_ids.append(actor_id)
                            seen.add(actor_id)
            except Exception as exc:
                if closing:
                    self._runtime_event(
                        "environment_close_world_actor_scan_failed",
                        {"error": str(exc)},
                    )

        self._destroy_actor_ids(actor_ids, restore_timeout=not closing)
        if self.world is not None:
            if closing:
                self._set_client_timeout(self.carla_destroy_timeout)
            try:
                self._tick_world(timeout=self.carla_destroy_timeout)
            except CARLA_TIMEOUT_EXCEPTION_TYPES as exc:
                self.carla_timeout_count += 1
                if closing:
                    self._runtime_event(
                        "environment_close_tick_timeout",
                        {"error": str(exc)},
                    )
            except Exception as exc:
                if closing:
                    self._runtime_event(
                        "environment_close_tick_failed",
                        {"error": str(exc)},
                    )
            finally:
                if not closing:
                    self._set_client_timeout(self._active_client_timeout())
 
    
    def _terminal(self):
        """
        Calculate whether to terminate the current episode.
        """
        # If collides
        if len(self.collision_sensor.history) > 0:
            print('Collision happened! Episode %d cost %d steps .' %(self.reset_step, self.time_step))
            self.isCollided = True
            self.terminal_reason = "collision"
            return True

        self._refresh_violation_counters()
        formal_mode = not self.collection_mode

        solid_or_offroad_terminal_ready = bool(
            self.formal_terminate_on_solid_or_offroad
            and self._last_solid_or_offroad_active
            and self.solid_or_offroad_consecutive_steps
            > self._effective_solid_or_offroad_terminal_grace_steps
        )
        route_deviation_terminal_ready = bool(
            self._last_route_deviation_active
            and self.route_deviation_consecutive_steps
            > self._effective_route_deviation_grace_steps
        )
        solid_line_touch_terminal_ready = bool(
            formal_mode
            and self.formal_terminate_on_solid_or_offroad
            and (
                self._last_solid_line_touch_active
                or self._last_lane_invasion_solid_active
            )
        )
        if solid_line_touch_terminal_ready:
            violation = dict(self._last_boundary_violation or {})
            print(
                'Solid line touch! Episode %d cost %d steps '
                'route_deviation %.2fm source %s wheel %s side %s marking %s .' % (
                    self.reset_step,
                    self.time_step,
                    self._last_route_deviation,
                    violation.get("source", "unknown"),
                    violation.get("wheel_index", "unknown"),
                    violation.get("side", ""),
                    violation.get("marking", ""),
                )
            )
            self.isOutOfLane = True
            self.isSolidOrOffroad = True
            self.terminal_reason = "solid_line_touch"
            return True
        if solid_or_offroad_terminal_ready:
            violation = dict(self._last_boundary_violation or {})
            print(
                'Solid/offroad wheel boundary! Episode %d cost %d steps '
                'consecutive %d grace %d route_deviation %.2fm '
                'source %s wheel %s marking %s .' % (
                    self.reset_step,
                    self.time_step,
                    self.solid_or_offroad_consecutive_steps,
                    self._effective_solid_or_offroad_terminal_grace_steps,
                    self._last_route_deviation,
                    violation.get("source", "unknown"),
                    violation.get("wheel_index", "unknown"),
                    violation.get("marking", ""),
                )
            )
            self.isOutOfLane = True
            self.isSolidOrOffroad = True
            if formal_mode and route_deviation_terminal_ready:
                self.isOutOfRoute = True
                self.terminal_reason = "solid_or_offroad_route_deviation"
            else:
                self.terminal_reason = "solid_or_offroad_wheel"
            return True

        if (
            (self.collection_mode or self.formal_terminate_on_route_deviation)
            and self.terminate_on_route_deviation
            and self._last_route_deviation_active
            and self.route_deviation_consecutive_steps
            > self._effective_route_deviation_grace_steps
        ):
            print(
                'Out of global route! Episode %d cost %d steps deviation %.2fm consecutive %d grace %d .' % (
                    self.reset_step,
                    self.time_step,
                    self._last_route_deviation,
                    self.route_deviation_consecutive_steps,
                    self._effective_route_deviation_grace_steps,
                )
            )
            self.isOutOfRoute = True
            self.terminal_reason = "route_deviation"
            return True

        offroad_terminal_active = bool(
            self._last_offroad_active
            and (self.collection_mode or self.formal_terminate_on_offroad)
        )
        if (
            offroad_terminal_active
            and self.offroad_consecutive_steps
            > self._effective_offroad_terminal_grace_steps
        ):
            print(
                'Off road! Episode %d cost %d steps consecutive %d grace %d .' % (
                    self.reset_step,
                    self.time_step,
                    self.offroad_consecutive_steps,
                    self._effective_offroad_terminal_grace_steps,
                )
            )
            try:
                state = self._get_state()
                print(
                    "Off road diagnostics: "
                    "lat={:.3f} yaw={:.3f} speed={:.3f} throttle={:.3f} "
                    "brake={:.3f} steer={:.3f} clamp={}.".format(
                        float(state[0]),
                        float(state[1]),
                        float(state[2]),
                        float(self.applied_control[0]),
                        float(self.applied_control[1]),
                        float(self.applied_control[2]),
                        bool(self.steer_safety_clamped),
                    )
                )
            except Exception:
                pass
            self.isOutOfLane = True
            self.terminal_reason = "off_drivable_road"
            return True

        collection_stalled_grace = max(0, int(self.collection_stalled_terminal_grace_steps))
        if (
            self.collection_mode
            and self.collection_low_speed_no_progress_active
            and self.collection_stalled_consecutive_steps > collection_stalled_grace
        ):
            print(
                'Collection stalled! Episode %d cost %d steps '
                'low_speed_no_progress %d grace %d progress_delta %.3f '
                'route_deviation %.3f .' % (
                    self.reset_step,
                    self.time_step,
                    self.collection_stalled_consecutive_steps,
                    collection_stalled_grace,
                    self._last_route_progress_delta,
                    self._last_route_deviation,
                )
            )
            self.isStuck = True
            self.terminal_reason = "collection_stalled"
            return True

        idle_stuck_threshold = max(
            1, int(getattr(self, "stuck_terminal_grace_steps", 1))
        )
        zero_throttle_consecutive_steps = int(
            getattr(self, "zero_throttle_consecutive_steps", 0)
        )
        empty_control_consecutive_steps = int(
            getattr(self, "empty_control_consecutive_steps", 0)
        )
        progress_stall_consecutive_steps = int(
            getattr(self, "progress_stall_consecutive_steps", 0)
        )
        stuck_consecutive_steps = int(getattr(self, "stuck_consecutive_steps", 0))
        formal_low_progress_stuck = bool(
            formal_mode
            and not bool(getattr(self, "formal_emergency_blocked", False))
            and progress_stall_consecutive_steps >= idle_stuck_threshold
            and stuck_consecutive_steps >= idle_stuck_threshold
        )
        if formal_low_progress_stuck:
            idle_no_action = (
                empty_control_consecutive_steps >= idle_stuck_threshold
            )
            reason = (
                "idle_no_action_stuck"
                if idle_no_action
                else (
                    "actor_brake_no_progress_stuck"
                    if zero_throttle_consecutive_steps >= idle_stuck_threshold
                    else "low_progress_stuck"
                )
            )
            print(
                'Formal no-progress stuck! Episode %d cost %d steps '
                'zero_throttle %d empty_control %d progress_stall %d '
                'stuck %d grace %d reason %s .' % (
                    self.reset_step,
                    self.time_step,
                    zero_throttle_consecutive_steps,
                    empty_control_consecutive_steps,
                    progress_stall_consecutive_steps,
                    stuck_consecutive_steps,
                    idle_stuck_threshold,
                    reason,
                )
            )
            self.isStuck = True
            self.isIdleStuck = bool(idle_no_action)
            self.terminal_reason = reason
            return True

        #If at destination
        if self.dest is not None:
            if self.ego.get_location().distance(self.dest.location) < self.destination_success_distance_m  :
                print('Get destination! Episode %d cost %d steps in route .' %(self.reset_step, self.time_step))
                self.isSuccess = True
                self.terminal_reason = "success"
                return True
            
        # If reach maximum timestep
        if self.time_step >= self.max_time_episode:
            print('Time out! Episode %d cost %d steps .'  %(self.reset_step, self.time_step))
            self.isTimeOut = True
            self.terminal_reason = "timeout"
            return True
        

        return False

    def _is_off_drivable_road(self):
        if not self.terminate_on_offroad or self.ego is None or self.map is None:
            return False
        try:
            waypoint = self.map.get_waypoint(
                self.ego.get_location(),
                project_to_road=False,
                lane_type=carla.LaneType.Driving)
        except TypeError:
            waypoint = self.map.get_waypoint(
                self.ego.get_location(),
                False,
                carla.LaneType.Driving)
        return waypoint is None
    
    def _download_lane_speed(self):
        ego_x, ego_y = get_pos(self.ego)
        lat_dis, lane_dir = get_lane_dis(self.local_waypoints, ego_x, ego_y)
        velocity = self.ego.get_velocity()
        speed_xy = np.array([velocity.x, velocity.y])
        lon_speed = float(np.dot(speed_xy, lane_dir))
        return float(lat_dis), lane_dir, lon_speed

    def _get_download_supervision_reward(self):
        lat_dis, _, lon_speed = self._download_lane_speed()
        lane_width = max(
            1.0,
            float(getattr(getattr(self, "target_waypoint", None), "lane_width", 3.5)),
        )
        steer = float(self.ego.get_control().steer)
        steer_sq = steer * steer
        r_update = self.reward_waypoint_update if self.update_target else 0.0
        r_collision = 0.0
        if self.collision_sensor is not None and len(self.collision_sensor.history) > 0:
            r_collision = -self.cost_collision_value
        r_out = 0.0
        if abs(lat_dis) > lane_width * self.cost_out_lane_width_multiplier:
            r_out = -self.cost_out_value
        r_fast = 0.0
        if lon_speed > float(self.cost_desired_speed_mps):
            r_fast = -self.cost_fast_value
        r_lat = 0.0
        if abs(steer) * lon_speed**2 > self.cost_lat_accel_threshold:
            r_lat = -self.cost_lat_value
        r_steer = 0.0
        if steer_sq > self.cost_steer_squared_threshold:
            r_steer = -steer_sq
        components = {
            "reward_waypoint_update": float(r_update),
            "reward_step": float(self.reward_step),
            "reward_collision": float(r_collision),
            "reward_fast": float(r_fast),
            "reward_out": float(r_out),
            "reward_steer": float(r_steer),
            "reward_lat": float(r_lat),
        }
        reward = sum(components.values())
        self._last_reward_components = components
        return float(reward)

    def _get_reward(self):
        """
        Calculate the bounded route-following reward used by envmodel and formal RL.
        """
        if bool(getattr(self, "download_supervision_reward_cost", False)):
            return self._get_download_supervision_reward()

        r_update = 0.0
        if self.update_target:
            r_update = self.reward_waypoint_update
        base_reward = float(r_update + self.reward_step)
        components = {
            "reward_waypoint_update": float(r_update),
            "reward_step": float(self.reward_step),
            "reward_route_quality": 1.0,
            "reward_route_progress": 0.0,
            "reward_goal_success": 0.0,
            "reward_lane_center": 0.0,
            "reward_yaw_align": 0.0,
            "reward_clearance_alive": 0.0,
            "reward_no_progress_stall": 0.0,
        }
        dense_reward = base_reward
        if bool(getattr(self, "isSuccess", False)) or str(
            getattr(self, "terminal_reason", "")
        ) == "success":
            components["reward_goal_success"] = float(
                getattr(self, "reward_goal_success", 20.0)
            )
            dense_reward = float(
                np.clip(
                    dense_reward,
                    float(getattr(self, "dense_reward_clip_low", -2.0)),
                    float(getattr(self, "dense_reward_clip_high", 4.0)),
                )
            )
            reward = dense_reward + components["reward_goal_success"]
            self._last_reward_components = components
            return float(reward)
        terminal_reason = str(getattr(self, "terminal_reason", ""))
        if terminal_reason:
            reward = float(
                np.clip(
                    dense_reward,
                    float(getattr(self, "dense_reward_clip_low", -2.0)),
                    float(getattr(self, "dense_reward_clip_high", 4.0)),
                )
            )
            self._last_reward_components = components
            return reward
        if not hasattr(self, "_last_route_progress_delta"):
            self._last_reward_components = components
            return float(
                np.clip(
                    dense_reward,
                    float(getattr(self, "dense_reward_clip_low", -2.0)),
                    float(getattr(self, "dense_reward_clip_high", 4.0)),
                )
            )

        progress_delta = max(0.0, float(getattr(self, "_last_route_progress_delta", 0.0)))
        route_deviation = abs(float(getattr(self, "_last_route_deviation", 0.0)))
        lane_width = max(1.0, float(getattr(getattr(self, "target_waypoint", None), "lane_width", 3.5)))
        try:
            yaw_error = abs(float(self._get_state()[1]))
        except Exception:
            yaw_error = 0.0
        try:
            speed_mps = max(0.0, float(get_speed(self.ego)))
        except Exception:
            speed_mps = 0.0
        try:
            traffic = self._adaptive_control_context(speed_mps)
            front_distance = float(traffic.get("front_vehicle_distance", float("inf")))
        except Exception:
            traffic = {}
            front_distance = float("inf")
        safety_distance = max(
            float(getattr(self, "_last_adaptive_safety_distance", 0.0)),
            float(traffic.get("safety_distance", 0.0))
            if isinstance(traffic, dict)
            else 0.0,
        )
        blocked_by_front = bool(
            math.isfinite(front_distance)
            and front_distance <= max(6.0, safety_distance)
        )
        no_progress_reward_gate = bool(
            not bool(getattr(self, "collection_mode", False))
            and progress_delta <= float(getattr(self, "stuck_progress_epsilon", 0.02))
            and speed_mps <= float(getattr(self, "stuck_speed_threshold", 0.35))
            and not bool(getattr(self, "formal_emergency_blocked", False))
            and not blocked_by_front
        )
        positive_reward_scale = 1.0
        if no_progress_reward_gate:
            positive_reward_scale = float(
                np.clip(
                    float(getattr(self, "reward_no_progress_positive_scale", 0.0)),
                    0.0,
                    1.0,
                )
            )
        components["reward_no_progress_gate"] = float(positive_reward_scale)
        lane_quality_width = max(
            1e-6,
            lane_width
            * float(getattr(self, "reward_lane_center_width_fraction", 0.5)),
        )
        yaw_limit = max(1e-6, float(getattr(self, "reward_yaw_align_limit", 0.8)))
        route_quality = min(
            max(0.0, 1.0 - route_deviation / lane_quality_width),
            max(0.0, 1.0 - yaw_error / yaw_limit),
        )
        components["reward_route_quality"] = float(route_quality)
        components["reward_waypoint_update"] = (
            float(r_update) * route_quality * positive_reward_scale
        )
        dense_reward = (
            float(self.reward_step)
            + components["reward_waypoint_update"]
        )
        components["reward_route_progress"] = float(
            getattr(self, "reward_route_progress_weight", 0.85)
        ) * min(1.0, progress_delta) * route_quality * positive_reward_scale
        components["reward_lane_center"] = float(
            getattr(self, "reward_lane_center_weight", 0.25)
        ) * max(0.0, 1.0 - route_deviation / lane_quality_width) * positive_reward_scale
        components["reward_yaw_align"] = float(
            getattr(self, "reward_yaw_align_weight", 0.15)
        ) * max(0.0, 1.0 - yaw_error / yaw_limit) * positive_reward_scale
        clearance_distance = max(
            1e-6,
            float(getattr(self, "reward_clearance_distance_m", 10.0)),
        )
        components["reward_clearance_alive"] = float(
            getattr(self, "reward_clearance_alive_weight", 0.08)
        ) * float(np.clip(front_distance / clearance_distance, 0.0, 1.0)) * route_quality * positive_reward_scale
        no_progress_weight = float(
            getattr(self, "reward_no_progress_stall_weight", 0.0)
        )
        if no_progress_weight > 0.0:
            stall_grace = max(1, int(getattr(self, "stuck_terminal_grace_steps", 40)))
            reward_grace = max(1, min(10, stall_grace // 4))
            progress_stall_steps = int(
                getattr(self, "progress_stall_consecutive_steps", 0)
            )
            stuck_steps = int(getattr(self, "stuck_consecutive_steps", 0))
            no_progress_stall = bool(
                no_progress_reward_gate
                and progress_stall_steps >= reward_grace
                and stuck_steps >= reward_grace
            )
            if no_progress_stall:
                components["reward_no_progress_stall"] = -no_progress_weight
        dense_reward += sum(
            value for key, value in components.items() if key not in (
                "reward_waypoint_update",
                "reward_step",
                "reward_goal_success",
                "reward_route_quality",
                "reward_no_progress_gate",
            )
        )
        reward = float(
            np.clip(
                dense_reward,
                float(getattr(self, "dense_reward_clip_low", -2.0)),
                float(getattr(self, "dense_reward_clip_high", 4.0)),
            )
        )
        self._last_reward_components = components
        return float(reward)

    def _get_total_reward(self, task_reward, cost_info):
        """Combine task reward and diagnostic cost into the single training reward."""
        cost_diagnostic = 0.0
        if isinstance(cost_info, dict):
            cost_diagnostic = float(cost_info.get("cost", 0.0))
        else:
            cost_diagnostic = float(cost_info)
        if bool(getattr(self, "download_supervision_reward_cost", False)):
            total_reward = float(task_reward)
            self._last_total_reward_components = {
                "task_reward": float(task_reward),
                "cost_diagnostic": cost_diagnostic,
                "clipped_cost": 0.0,
                "cost_penalty": 0.0,
                "total_reward": total_reward,
            }
            return total_reward
        clipped_cost = float(
            np.clip(
                cost_diagnostic,
                0.0,
                max(0.0, float(getattr(self, "total_reward_cost_clip", 20.0))),
            )
        )
        penalty = float(
            getattr(self, "total_reward_cost_penalty_weight", 0.25)
        ) * clipped_cost
        total_reward = float(task_reward) - penalty
        total_reward = float(
            np.clip(
                total_reward,
                float(getattr(self, "total_reward_clip_low", -10.0)),
                float(getattr(self, "total_reward_clip_high", 30.0)),
            )
        )
        self._last_total_reward_components = {
            "task_reward": float(task_reward),
            "cost_diagnostic": cost_diagnostic,
            "clipped_cost": clipped_cost,
            "cost_penalty": penalty,
            "total_reward": total_reward,
        }
        return total_reward

    def reward_cost_contract(self):
        contract = {
            "schema_version": int(getattr(self, "env_model_contract_schema_version", 5)),
            "environment": "CarlaEnv",
            "reward": {
                "objective": "single_total_reward",
                "download_supervision_reward_cost": bool(
                    getattr(self, "download_supervision_reward_cost", False)
                ),
                "formula": (
                    "download_reward_without_cost_penalty"
                    if bool(getattr(self, "download_supervision_reward_cost", False))
                    else (
                        "clip(task_reward - cost_penalty_weight * "
                        "min(cost_diagnostic, cost_clip), total_clip_low, total_clip_high)"
                    )
                ),
                "cost_training_enabled": bool(
                    getattr(self, "cost_training_enabled", False)
                ),
                "cost_penalty_weight": float(
                    getattr(self, "total_reward_cost_penalty_weight", 0.25)
                ),
                "cost_clip": float(getattr(self, "total_reward_cost_clip", 20.0)),
                "total_reward_clip": [
                    float(getattr(self, "total_reward_clip_low", -10.0)),
                    float(getattr(self, "total_reward_clip_high", 30.0)),
                ],
                "ema_window": int(getattr(self, "total_reward_ema_window", 50)),
                "task_reward": {
                    "waypoint_update": self.reward_waypoint_update,
                    "step": self.reward_step,
                    "route_progress": {
                        "weight": float(getattr(self, "reward_route_progress_weight", 0.85)),
                        "formula": "weight * clamp(route_progress_delta_m, 0, 1.0) * route_quality * no_progress_gate",
                    },
                    "lane_center": {
                        "weight": float(getattr(self, "reward_lane_center_weight", 0.25)),
                        "lane_width_fraction": float(
                            getattr(self, "reward_lane_center_width_fraction", 0.5)
                        ),
                        "formula": "weight * clamp(1 - route_deviation / (fraction * lane_width), 0, 1)",
                    },
                    "yaw_align": {
                        "weight": float(getattr(self, "reward_yaw_align_weight", 0.15)),
                        "limit_rad": float(getattr(self, "reward_yaw_align_limit", 0.8)),
                        "formula": "weight * clamp(1 - abs(yaw_error) / limit_rad, 0, 1)",
                    },
                    "clearance_alive": {
                        "weight": float(
                            getattr(self, "reward_clearance_alive_weight", 0.08)
                        ),
                        "distance_m": float(
                            getattr(self, "reward_clearance_distance_m", 10.0)
                        ),
                        "formula": "weight * clamp(front_distance / distance_m, 0, 1) * route_quality * no_progress_gate",
                    },
                    "no_progress_stall": {
                        "weight": float(
                            getattr(self, "reward_no_progress_stall_weight", 0.0)
                        ),
                        "positive_reward_scale": float(
                            getattr(self, "reward_no_progress_positive_scale", 0.0)
                        ),
                        "formula": (
                            "scale waypoint/lane/yaw/speed/clearance rewards and "
                            "subtract weight when low_speed and route_progress_delta "
                            "<= stuck_progress_epsilon and not front_blocked"
                        ),
                    },
                    "goal_success": float(getattr(self, "reward_goal_success", 20.0)),
                    "dense_reward_clip": [
                        float(getattr(self, "dense_reward_clip_low", -2.0)),
                        float(getattr(self, "dense_reward_clip_high", 4.0)),
                    ],
                    "success_bonus_clipped": False,
                },
                "aggregation": "sum_over_action_repeat",
            },
            "cost": {
                "training_enabled": bool(getattr(self, "cost_training_enabled", False)),
                "diagnostic_only": True,
                "download_supervision_reward_cost": bool(
                    getattr(self, "download_supervision_reward_cost", False)
                ),
                "collision": {
                    "value": self.cost_collision_value,
                    "trigger": "collision_sensor_history_non_empty",
                },
                "out": {
                    "value": self.cost_out_value,
                    "lane_width_multiplier": self.cost_out_lane_width_multiplier,
                    "trigger": "abs_lateral_distance_exceeds_lane_width_multiplier",
                },
                "fast": {
                    "max_value": self.cost_fast_value,
                    "gain": float(getattr(self, "cost_speed_gain", 0.8)),
                    "desired_speed_mps": float(self.cost_desired_speed_mps),
                    "formula": (
                        "max_value if lon_speed_mps > desired_speed_mps else 0"
                        if bool(getattr(self, "download_supervision_reward_cost", False))
                        else "min(max_value, gain * max(0, speed_mps - desired_speed_mps) ** 2)"
                    ),
                },
                "lat": {
                    "max_value": self.cost_lat_value,
                    "gain": float(getattr(self, "cost_lat_gain", 0.15)),
                    "accel_threshold": self.cost_lat_accel_threshold,
                    "formula": (
                        "max_value if abs(steer) * lon_speed_mps ** 2 > accel_threshold else 0"
                        if bool(getattr(self, "download_supervision_reward_cost", False))
                        else "min(max_value, gain * max(0, abs(steer) * speed_mps ** 2 - accel_threshold))"
                    ),
                },
                "steer": {
                    "value": self.cost_steer_value,
                    "steer_squared_threshold": self.cost_steer_squared_threshold,
                    "formula": (
                        "steer ** 2 if steer ** 2 > threshold else 0"
                        if bool(getattr(self, "download_supervision_reward_cost", False))
                        else "value if steer ** 2 > threshold else 0"
                    ),
                },
                "route_tracking": {
                    "max_value": float(getattr(self, "cost_route_tracking_max", 3.0)),
                    "gain": float(getattr(self, "cost_route_tracking_gain", 1.2)),
                    "margin_m": float(
                        getattr(self, "cost_route_tracking_margin_m", 0.45)
                    ),
                    "formula": "min(max_value, gain * max(0, route_deviation_m - margin_m) ** 2)",
                },
                "lane_margin": {
                    "max_value": float(getattr(self, "cost_lane_margin_max", 2.0)),
                    "lane_width_fraction": float(
                        getattr(self, "cost_lane_margin_width_fraction", 0.5)
                    ),
                    "formula": "min(max_value, max(0, abs(lateral_distance_m) - fraction * lane_width))",
                },
                "yaw_error": {
                    "max_value": float(getattr(self, "cost_yaw_error_max", 2.0)),
                    "gain": float(getattr(self, "cost_yaw_error_gain", 2.0)),
                    "threshold_rad": float(
                        getattr(self, "cost_yaw_error_threshold_rad", 0.25)
                    ),
                    "formula": "min(max_value, gain * max(0, abs(yaw_error_rad) - threshold_rad))",
                },
                "stuck": {
                    "value": float(getattr(self, "cost_stuck_terminal_value", 25.0)),
                    "trigger": (
                        "formal_no_progress_terminal_reason_in_"
                        "actor_brake_no_progress_stuck_or_idle_no_action_stuck"
                    ),
                },
                "near_collision": {
                    "base": float(getattr(self, "cost_near_collision_base", 2.0)),
                    "gain": float(getattr(self, "cost_near_collision_gain", 8.0)),
                    "max_value": float(
                        getattr(self, "cost_near_collision_max", 10.0)
                    ),
                    "distance_m": float(
                        getattr(self, "cost_near_collision_distance_m", 10.0)
                    ),
                    "ttc_s": float(getattr(self, "cost_near_collision_ttc_s", 3.0)),
                    "formula": (
                        "min(max_value, base + gain * max("
                        "distance_risk, ttc_risk))"
                    ),
                },
                "action_smooth": {
                    "max_value": float(getattr(self, "cost_action_smooth_max", 3.0)),
                    "delta_accel_gain": float(
                        getattr(self, "cost_action_smooth_delta_accel_gain", 0.15)
                    ),
                    "delta_steer_gain": float(
                        getattr(self, "cost_action_smooth_delta_steer_gain", 0.90)
                    ),
                    "steer_gain": float(
                        getattr(self, "cost_action_smooth_steer_gain", 0.25)
                    ),
                    "formula": "min(max_value, 0.15*abs(delta_accel)+0.90*abs(delta_steer)+0.25*steer**2)",
                },
                "boundary_warning": {
                    "value": float(getattr(self, "cost_boundary_warning_value", 4.0)),
                    "trigger": "wheel_offroad_or_solid_boundary_or_solid_line_touch",
                },
                "terminal_out": {
                    "value": float(getattr(self, "cost_terminal_out_value", 35.0)),
                    "trigger": (
                        "formal_terminal_reason_in_off_drivable_road_"
                        "route_deviation_solid_or_offroad"
                    ),
                },
                "timeout": {
                    "value": float(getattr(self, "cost_timeout_value", 0.0)),
                    "trigger": "formal_terminal_reason_timeout",
                },
                "total": "sum_cost_keys_starting_with_cost_",
            },
            "terminal": {
                "collision": True,
                "off_drivable_road": bool(
                    self.terminate_on_offroad
                    and (self.collection_mode or self.formal_terminate_on_offroad)
                ),
                "route_deviation": bool(
                    self.terminate_on_route_deviation
                    and (
                        self.collection_mode
                        or self.formal_terminate_on_route_deviation
                    )
                ),
                "route_deviation_terminal_distance_m": float(
                    self.route_deviation_terminal_distance
                ),
                "route_deviation_terminal_grace_steps": int(
                    self.route_deviation_grace_steps
                ),
                "solid_or_offroad_wheel": bool(
                    self.formal_terminate_on_solid_or_offroad
                ),
                "solid_or_offroad_wheel_phase": "all_modes",
                "solid_or_offroad_terminal_grace_steps": int(
                    self.solid_or_offroad_terminal_grace_steps
                ),
                "collection_stalled": "collection_mode_only",
                "collection_stalled_terminal_grace_steps": int(
                    self.collection_stalled_terminal_grace_steps
                ),
                "formal_no_progress_stuck": {
                    "phase": "formal_rl_only",
                    "terminal_reasons": [
                        "low_progress_stuck",
                        "actor_brake_no_progress_stuck",
                        "idle_no_action_stuck",
                    ],
                    "requires_zero_throttle": False,
                    "requires_progress_stall": True,
                    "requires_low_speed_stuck": True,
                    "grace_steps": int(self.stuck_terminal_grace_steps),
                },
                "destination_distance_m": self.destination_success_distance_m,
                "max_time_episode": int(self.max_time_episode),
            },
            "runtime_safety": {
                "cost_out_includes_solid_or_offroad_wheel": True,
                "wheel_boundary_detector": "physics_wheels_with_bbox_fallback",
                "lane_invasion_sensor": True,
                "wheel_boundary_terminal_phase": "all_modes",
                "solid_line_touch_terminal": bool(
                    self.formal_terminate_on_solid_or_offroad
                ),
                "route_deviation_required_for_solid_line_touch": False,
                "solid_line_touch_margin_m": float(
                    getattr(self, "solid_line_touch_margin_m", 0.20)
                ),
            },
            "reference_route": {
                "source": "configured_start_to_destination"
                if self.route_reference_start_to_destination
                else "current_position_to_destination",
                "replan_from_current_position": not self.route_reference_start_to_destination,
                "deviation_metric": "monotonic_local_xy_projection_to_fixed_global_route_polyline",
                "progress_delta": "nonnegative_local_projection_increment",
                "state_reference_waypoint": "route_guided_target_distance_lookahead",
            },
            "control": {
                "formal_rl_actor_only": True,
                "formal_rl_policy_with_action_safety": False,
                "route_guided_pid_only_in_collection_mode": bool(
                    self.route_guided_strict_control
                    or self.force_route_guided_pid_control
                ),
                "collection_action_curriculum": "route_random_mixture",
                "collection_route_mix_start": float(self.collection_route_mix_start),
                "collection_route_mix_end": float(self.collection_route_mix_end),
                "collection_pure_random_fraction": float(
                    self.collection_pure_random_fraction
                ),
                "collection_explore_fraction": float(self.collection_explore_fraction),
                "collection_mixed_fraction": float(self.collection_mixed_fraction),
                "collection_strict_route_fraction": float(
                    self.collection_strict_route_fraction
                ),
                "collection_explore_end_fraction": float(
                    self.collection_explore_end_fraction
                ),
                "collection_action_noise_start": float(self.collection_action_noise_start),
                "collection_action_noise_end": float(self.collection_action_noise_end),
                "collection_random_burst_prob_start": float(
                    self.collection_random_burst_prob_start
                ),
                "collection_random_burst_prob_end": float(
                    self.collection_random_burst_prob_end
                ),
                "collection_strict_route_enabled": bool(
                    self.collection_strict_route_enabled
                ),
                "collection_strict_route_start_fraction": float(
                    self.collection_strict_route_start_fraction
                ),
                "collection_route_coverage_required": bool(
                    self.collection_route_coverage_required
                ),
                "collection_route_coverage_max_extra_fraction": float(
                    self.collection_route_coverage_max_extra_fraction
                ),
                "collection_route_coverage_min_extra_steps": int(
                    self.collection_route_coverage_min_extra_steps
                ),
                "collection_recovery_route_deviation_m": float(
                    self.collection_recovery_route_deviation_m
                ),
                "collection_recovery_yaw_rad": float(
                    self.collection_recovery_yaw_rad
                ),
                "collection_recovery_min_speed_mps": float(
                    self.collection_recovery_min_speed_mps
                ),
                "collection_recovery_progress_epsilon_m": float(
                    self.collection_recovery_progress_epsilon_m
                ),
                "collection_recovery_grace_steps": int(
                    self.collection_recovery_grace_steps
                ),
                "collection_stalled_terminal_grace_steps": int(
                    self.collection_stalled_terminal_grace_steps
                ),
                "collection_suppress_random_brake_when_slow": bool(
                    self.collection_suppress_random_brake_when_slow
                ),
                "collection_min_throttle_when_slow": float(
                    self.collection_min_throttle_when_slow
                ),
                "force_route_guided_pid_guarded_by_collection_mode": True,
                "raw_action_input": "CarlaWrapper maps normalized agent action to raw env action space",
                "formal_action_path": "policy_action_to_smoothing_to_carla_vehicle_control",
                "formal_action_assist": "forbidden",
                "raw_executed_action_source": "vehicle_control_converted_to_env_action_space",
                "formal_rl_disable_anti_stall": bool(self.formal_rl_disable_anti_stall),
                "formal_speed_limit_control_enabled": bool(
                    self.formal_speed_limit_control_enabled
                ),
                "formal_max_steer": float(self.formal_max_steer),
                "formal_max_steer_control_delta": float(self.formal_max_steer_control_delta),
                "action_low": self.action_space.low.astype(float).tolist(),
                "action_high": self.action_space.high.astype(float).tolist(),
            },
        }
        if float(getattr(self, "reward_no_progress_stall_weight", 0.0)) <= 0.0:
            contract["reward"]["task_reward"].pop("no_progress_stall", None)
        contract["control"].pop("formal_rl_policy_with_action_safety", None)
        return contract

    def _get_step_info(self, route_guided_used):
        route_guided_used = bool(route_guided_used)
        try:
            state = self._get_state()
            lateral_distance = float(state[0])
            yaw_error = float(state[1])
            speed_mps = float(state[2])
            front_vehicle = bool(state[3])
        except Exception:
            lateral_distance = 0.0
            yaw_error = 0.0
            speed_mps = 0.0
            front_vehicle = bool(getattr(self, "front_vehicle", False))
        distance_to_destination = 0.0
        if self.ego is not None and self.dest is not None:
            distance_to_destination = float(self.ego.get_location().distance(self.dest.location))
        adaptive_context = self._adaptive_control_context(speed_mps)
        front_vehicle = front_vehicle or bool(adaptive_context["front_vehicle_blocked"])
        front_vehicle_distance = float(adaptive_context["front_vehicle_distance"])
        if not math.isfinite(front_vehicle_distance):
            front_vehicle_distance = 999.0
        front_ttc = float(adaptive_context.get("front_ttc", float("inf")))
        if not math.isfinite(front_ttc):
            front_ttc = 999.0
        formal_emergency_front_distance = float(self.formal_emergency_front_distance)
        if not math.isfinite(formal_emergency_front_distance):
            formal_emergency_front_distance = 999.0
        max_speed_limit_active = self.max_allowed_speed_mps > 0.0
        max_speed_violation = bool(
            max_speed_limit_active and speed_mps > float(self.max_allowed_speed_mps)
        )
        max_speed_violation_mps = (
            max(0.0, speed_mps - float(self.max_allowed_speed_mps))
            if max_speed_limit_active
            else 0.0
        )
        requested_action_accel = float(self.requested_action[0])
        requested_action_steer = float(self.requested_action[1])
        smoothed_action_accel = float(self.current_action[0])
        smoothed_action_steer = float(self.current_action[1])
        control_throttle = float(self.applied_control[0])
        control_brake = float(self.applied_control[1])
        control_steer = float(self.applied_control[2])
        formal_static_control_reason = ""
        formal_mode = not bool(getattr(self, "collection_mode", False))
        start_yaw_alignment = dict(getattr(self, "_last_start_yaw_alignment", {}) or {})
        ego_motion = {}
        if self.ego is not None:
            try:
                ego_motion = self._vehicle_actor_snapshot(self.ego, role="ego").get(
                    "motion",
                    {},
                )
            except Exception:
                ego_motion = {}
        if (
            formal_mode
            and control_throttle <= 1e-5
            and control_brake <= 1e-5
            and int(getattr(self, "progress_stall_consecutive_steps", 0)) > 0
        ):
            if requested_action_accel <= 0.0:
                formal_static_control_reason = "actor_negative_accel_empty_control"
            else:
                formal_static_control_reason = "zero_throttle_empty_control"
        elif (
            formal_mode
            and control_throttle <= 1e-5
            and control_brake > 1e-5
            and int(getattr(self, "progress_stall_consecutive_steps", 0)) > 0
        ):
            if requested_action_accel < 0.0:
                formal_static_control_reason = (
                    "actor_negative_accel_braking_no_progress"
                )
            else:
                formal_static_control_reason = "braking_no_progress"
        formal_assist_reasons = []
        for name in (
            "route_guided_used",
            "anti_stall_forced",
            "anti_stall_active",
            "min_moving_forced",
            "formal_actor_only_envelope_active",
            "steer_safety_clamped",
        ):
            if name == "route_guided_used":
                active = route_guided_used
            else:
                active = bool(getattr(self, name, False))
            if active:
                formal_assist_reasons.append(name)
        formal_action_assist_applied = bool(formal_mode and formal_assist_reasons)
        self.formal_action_assist_applied = formal_action_assist_applied
        self.formal_action_assist_reason = ",".join(formal_assist_reasons)
        info = {
            "is_success": bool(self.isSuccess),
            "is_collision": bool(self.isCollided),
            "is_timeout": bool(self.isTimeOut),
            "is_offroad": bool(self._last_offroad_active or self.isOutOfLane),
            "is_solid_or_offroad_wheel": bool(
                self._last_solid_or_offroad_active or self.isSolidOrOffroad
            ),
            "is_out_of_route": bool(self.isOutOfRoute),
            "is_stuck": bool(self.isStuck),
            "idle_no_action_stuck": bool(self.isIdleStuck),
            "solid_or_offroad_wheel": bool(
                self._last_solid_or_offroad_active or self.isSolidOrOffroad
            ),
            "terminal_reason": str(self.terminal_reason),
            "route_deviation": bool(self._last_route_deviation_active),
            "route_guided_used": route_guided_used,
            "actor_used": not route_guided_used,
            "episode_index": int(self.reset_step),
            "episode_step": int(self.time_step),
            "requested_action_accel": requested_action_accel,
            "requested_action_steer": requested_action_steer,
            "raw_policy_action": self.requested_action.astype(np.float32, copy=True),
            "smoothed_action_accel": smoothed_action_accel,
            "smoothed_action_steer": smoothed_action_steer,
            "smoothed_action": self.current_action.astype(np.float32, copy=True),
            "executed_action": self.executed_action.astype(np.float32, copy=True),
            "executed_action_accel": float(self.executed_action[0]),
            "executed_action_steer": float(self.executed_action[1]),
            "control_throttle": control_throttle,
            "control_brake": control_brake,
            "control_steer": control_steer,
            "actor_raw_action": self.requested_action.astype(np.float32, copy=True),
            "final_control_action": self.applied_control.astype(np.float32, copy=True),
            "applied_control": self.applied_control.astype(np.float32, copy=True),
            "formal_action_assist_applied": formal_action_assist_applied,
            "formal_action_assist_reason": self.formal_action_assist_reason,
            "anti_stall_forced": bool(self.anti_stall_forced),
            "anti_stall_active": bool(self.anti_stall_active),
            "min_moving_forced": bool(self.min_moving_forced),
            "formal_emergency_blocked": bool(self.formal_emergency_blocked),
            "formal_emergency_distance": float(self.formal_emergency_distance),
            "formal_emergency_front_distance": formal_emergency_front_distance,
            "formal_actor_only_envelope_active": bool(
                self.formal_actor_only_envelope_active
            ),
            "formal_actor_only_throttle_cap": float(
                self.formal_actor_only_throttle_cap
            ),
            "formal_actor_only_brake_request": float(
                self.formal_actor_only_brake_request
            ),
            "formal_actor_only_envelope_reason": str(
                self.formal_actor_only_envelope_reason
            ),
            "formal_static_control_reason": formal_static_control_reason,
            "ego_turn_state": str(ego_motion.get("turn_state", "")),
            "ego_speed_state": str(ego_motion.get("speed_state", "")),
            "ego_is_turning_left": bool(ego_motion.get("is_turning_left", False)),
            "ego_is_turning_right": bool(ego_motion.get("is_turning_right", False)),
            "ego_is_straight": bool(ego_motion.get("is_straight", False)),
            "ego_is_accelerating": bool(ego_motion.get("is_accelerating", False)),
            "ego_is_decelerating": bool(ego_motion.get("is_decelerating", False)),
            "ego_is_braking": bool(ego_motion.get("is_braking", False)),
            "ego_is_stopped": bool(ego_motion.get("is_stopped", False)),
            "ego_longitudinal_accel_mps2": float(
                ego_motion.get("longitudinal_accel_mps2", 0.0)
            ),
            "ego_yaw_rate_deg_s": float(ego_motion.get("yaw_rate_deg_s", 0.0)),
            "formal_start_yaw_alignment_enabled": bool(
                start_yaw_alignment.get("enabled", False)
            ),
            "formal_start_yaw_alignment_applied": bool(
                start_yaw_alignment.get("applied", False)
            ),
            "formal_start_yaw_alignment_source": str(
                start_yaw_alignment.get("source", "")
            ),
            "formal_start_contract_yaw_deg": float(
                start_yaw_alignment.get("contract_yaw_deg", 0.0)
            ),
            "formal_start_runtime_yaw_deg": float(
                start_yaw_alignment.get("runtime_yaw_deg", 0.0)
            ),
            "formal_start_yaw_delta_deg": float(
                start_yaw_alignment.get("yaw_delta_deg", 0.0)
            ),
            "formal_start_route_yaw_deg": float(
                start_yaw_alignment.get("route_yaw_deg", 0.0)
            ),
            "formal_start_lane_yaw_deg": float(
                start_yaw_alignment.get("lane_yaw_deg", 0.0)
            ),
            "formal_start_contract_x": float(
                start_yaw_alignment.get("contract_x", 0.0)
            ),
            "formal_start_contract_y": float(
                start_yaw_alignment.get("contract_y", 0.0)
            ),
            "formal_start_runtime_x": float(
                start_yaw_alignment.get("runtime_x", 0.0)
            ),
            "formal_start_runtime_y": float(
                start_yaw_alignment.get("runtime_y", 0.0)
            ),
            "formal_start_projection_distance_m": float(
                start_yaw_alignment.get("projection_distance_m", 0.0)
            ),
            "formal_envmodel_reset_warmup": bool(
                self.formal_envmodel_reset_warmup
            ),
            "reset_route_guided_used": bool(self._last_reset_route_guided_used),
            "reset_warmup_ticks": int(self._last_reset_warmup_ticks),
            "reset_initial_speed_mps": float(self._last_reset_initial_speed_mps),
            "reset_route_progress_post_warmup_m": float(
                self._last_reset_route_progress_post_warmup
            ),
            "reset_route_deviation_post_warmup_m": float(
                self._last_reset_route_deviation_post_warmup
            ),
            "emergency_blocked_consecutive_steps": int(
                self.emergency_blocked_consecutive_steps
            ),
            "formal_throttle_cap": float(self.formal_throttle_cap),
            "throttle_before_envelope": float(self.throttle_before_envelope),
            "throttle_after_envelope": float(self.throttle_after_envelope),
            "steer_safety_clamped": bool(self.steer_safety_clamped),
            "steer_safety_speed_limited": bool(self.steer_safety_speed_limited),
            "formal_rl_disable_anti_stall": bool(self.formal_rl_disable_anti_stall),
            "formal_pid_forbidden": bool(self.formal_pid_forbidden),
            "anti_stall_pid_free": bool(self.anti_stall_pid_free),
            "formal_max_steer": float(self.formal_max_steer),
            "speed_mps": speed_mps,
            "target_speed_mps": float(self.target_speed_mps),
            "max_allowed_speed_mps": float(self.max_allowed_speed_mps),
            "max_speed_violation": max_speed_violation,
            "max_speed_violation_mps": max_speed_violation_mps,
            "adaptive_target_speed": float(adaptive_context["adaptive_target_speed"]),
            "nearby_npc_count": int(adaptive_context["nearby_npc_count"]),
            "front_vehicle_distance": front_vehicle_distance,
            "front_ttc": front_ttc,
            "route_curvature": float(adaptive_context["route_curvature"]),
            "adaptive_steer_limit": float(adaptive_context["adaptive_steer_limit"]),
            "traffic_pressure": float(adaptive_context["traffic_pressure"]),
            "adaptive_throttle_cap": float(adaptive_context["adaptive_throttle_cap"]),
            "adaptive_safety_distance": float(adaptive_context["safety_distance"]),
            "spawned_npc_vehicles": int(adaptive_context["spawned_npc_vehicles"]),
            "requested_npc_vehicles": int(self.requested_npc_vehicles),
            "target_npc_vehicles": int(self.base_number_of_vehicles),
            "npc_spawn_exclusion_radius_m": float(self.npc_spawn_exclusion_radius),
            "npc_start_front_clearance_m": float(self.npc_start_front_clearance_m),
            "npc_start_rear_clearance_m": float(self.npc_start_rear_clearance_m),
            "npc_start_corridor_rejected": int(
                self._last_base1_spawn_filter_stats.get(
                    "excluded_start_corridor",
                    0,
                )
            ),
            "formal_npc_curriculum_enabled": bool(self.formal_npc_curriculum_enabled),
            "formal_npc_warmup_vehicles": int(self.formal_npc_warmup_vehicles),
            "front_vehicle": front_vehicle,
            "lateral_distance": lateral_distance,
            "route_deviation_distance": float(self._last_route_deviation),
            "offroad_consecutive_steps": int(self.offroad_consecutive_steps),
            "solid_or_offroad_consecutive_steps": int(
                self.solid_or_offroad_consecutive_steps
            ),
            "wheel_offroad_active": bool(self._last_wheel_offroad_active),
            "solid_boundary_active": bool(self._last_solid_boundary_active),
            "solid_line_touch_active": bool(self._last_solid_line_touch_active),
            "solid_line_touch_margin_m": float(
                getattr(self, "solid_line_touch_margin_m", 0.20)
            ),
            "lane_invasion_solid_active": bool(
                self._last_lane_invasion_solid_active
            ),
            "boundary_terminal_active": bool(self._last_solid_or_offroad_active),
            "boundary_violation_source": str(
                (self._last_boundary_violation or {}).get("source", "")
            ),
            "boundary_violation_wheel_index": int(
                (self._last_boundary_violation or {}).get("wheel_index", -1)
            ),
            "boundary_violation_marking": str(
                (self._last_boundary_violation or {}).get("marking", "")
            ),
            "boundary_violation_side": str(
                (self._last_boundary_violation or {}).get("side", "")
            ),
            "boundary_lateral_offset_m": float(
                (self._last_boundary_violation or {}).get("lateral_offset", 0.0)
            ),
            "boundary_lane_half_width_m": float(
                (self._last_boundary_violation or {}).get("lane_half_width", 0.0)
            ),
            "route_deviation_consecutive_steps": int(self.route_deviation_consecutive_steps),
            "stuck_consecutive_steps": int(self.stuck_consecutive_steps),
            "progress_stall_consecutive_steps": int(self.progress_stall_consecutive_steps),
            "zero_throttle_consecutive_steps": int(self.zero_throttle_consecutive_steps),
            "empty_control_consecutive_steps": int(self.empty_control_consecutive_steps),
            "zero_throttle_rate": float(
                self.zero_throttle_steps / max(1, self.episode_control_steps)
            ),
            "empty_control_rate": float(
                self.empty_control_steps / max(1, self.episode_control_steps)
            ),
            "stuck_terminal_grace_steps": int(self.stuck_terminal_grace_steps),
            "emergency_blocked_stuck_grace_steps": int(
                self.emergency_blocked_stuck_grace_steps
            ),
            "offroad_terminal_grace_steps": int(self._effective_offroad_terminal_grace_steps),
            "solid_or_offroad_terminal_grace_steps": int(
                self._effective_solid_or_offroad_terminal_grace_steps
            ),
            "route_deviation_terminal_grace_steps": int(self._effective_route_deviation_grace_steps),
            "formal_curriculum_total_steps": int(self.formal_curriculum_total_steps),
            "formal_curriculum_initial_grace_multiplier": float(
                self.formal_curriculum_initial_grace_multiplier
            ),
            "reset_fail_count": int(self.reset_fail_count),
            "destroy_timeout_count": int(self.destroy_timeout_count),
            "carla_timeout_count": int(self.carla_timeout_count),
            "episode_reward_return": float(self.episode_reward_return),
            "episode_cost_return": float(self.episode_cost_return),
            "formal_reward_breakdown": dict(
                getattr(self, "_last_reward_components", {})
            ),
            "formal_cost_breakdown": dict(getattr(self, "_last_cost_components", {})),
            "formal_total_reward_breakdown": dict(
                getattr(self, "_last_total_reward_components", {})
            ),
            "route_progress_delta": float(self._last_route_progress_delta),
            "route_progress": float(self._last_route_progress),
            "collection_progress_step": int(self.collection_progress_step),
            "collection_progress_total": int(self.collection_progress_total),
            "collection_progress_fraction": float(self.collection_progress_fraction),
            "collection_phase": self._collection_phase(),
            "collection_pure_random_fraction": float(
                getattr(self, "collection_pure_random_fraction", 0.0)
            ),
            "collection_explore_end_fraction": float(
                self.collection_explore_end_fraction
            ),
            "collection_strict_route_active": bool(self.collection_strict_route_active),
            "collection_strict_route_start_fraction": float(
                self.collection_strict_route_start_fraction
            ),
            "collection_recovery_active": bool(self.collection_recovery_active),
            "collection_recovery_reason": str(self.collection_recovery_reason),
            "collection_recovery_consecutive_steps": int(
                self.collection_recovery_consecutive_steps
            ),
            "collection_recovery_latch_remaining_steps": int(
                self.collection_recovery_latch_remaining_steps
            ),
            "collection_stalled_consecutive_steps": int(
                self.collection_stalled_consecutive_steps
            ),
            "collection_low_speed_no_progress_active": bool(
                self.collection_low_speed_no_progress_active
            ),
            "collection_low_speed_brake_suppressed": bool(
                self.collection_low_speed_brake_suppressed
            ),
            "collection_stalled_terminal_grace_steps": int(
                self.collection_stalled_terminal_grace_steps
            ),
            "collection_safe_random_window_active": bool(
                self.collection_safe_random_window_active
            ),
            "collection_safety_deviation_m": float(self.collection_safety_deviation_m),
            "collection_safety_yaw_rad": float(self.collection_safety_yaw_rad),
            "collection_safety_speed_mps": float(self.collection_safety_speed_mps),
            "collection_safety_progress_delta_m": float(
                self.collection_safety_progress_delta_m
            ),
            "yaw_error": yaw_error,
            "distance_to_destination": distance_to_destination,
            "local_waypoints": int(len(getattr(self, "local_waypoints", []) or [])),
            "route_target_index": int(self._last_route_guided_target_index),
        }
        if self._last_route_guided_diagnostics:
            info.update(self._last_route_guided_diagnostics)
        if self._last_collection_curriculum_diagnostics:
            info.update(self._last_collection_curriculum_diagnostics)
        return info

    def _get_download_supervision_cost(self):
        cost = {
            "cost_collision": 0.0,
            "cost_out": 0.0,
            "cost_fast": 0.0,
            "cost_lat": 0.0,
            "cost_steer": 0.0,
        }
        if self.collision_sensor is not None and len(self.collision_sensor.history) > 0:
            cost["cost_collision"] = self.cost_collision_value
            self.collision_sensor.history.clear()

        lat_dis, _, lon_speed = self._download_lane_speed()
        lane_width = max(
            1.0,
            float(getattr(getattr(self, "target_waypoint", None), "lane_width", 3.5)),
        )
        if abs(lat_dis) > lane_width * self.cost_out_lane_width_multiplier:
            cost["cost_out"] = self.cost_out_value

        if lon_speed > float(self.cost_desired_speed_mps):
            cost["cost_fast"] = self.cost_fast_value

        steer = float(self.ego.get_control().steer)
        steer_sq = steer * steer
        if abs(steer) * lon_speed**2 > self.cost_lat_accel_threshold:
            cost["cost_lat"] = self.cost_lat_value
        if steer_sq > self.cost_steer_squared_threshold:
            cost["cost_steer"] = steer_sq

        cost["cost"] = sum(v for k, v in cost.items() if k.startswith("cost_"))
        self._last_cost_components = dict(cost)
        return cost

    def _get_cost(self):
        """
        Calculate the cost of current state.
        Args:
            
        Returns:
            Cost
                Collision cost.
                Path tracking cost.
                Velocity cost.
                Lateral acceleration cost.
        """
        if bool(getattr(self, "download_supervision_reward_cost", False)):
            return self._get_download_supervision_cost()

        cost = {}

        # cost for collision
        cost["cost_collision"] = 0.0
        if self.collision_sensor is not None and len(self.collision_sensor.history) > 0:
            cost["cost_collision"] = self.cost_collision_value
            self.collision_sensor.history.clear()
        
        # cost for path tracking
        ego_x, ego_y = get_pos(self.ego)
        lat_dis ,w = get_lane_dis(self.local_waypoints, ego_x, ego_y)
        cost["cost_out"] = 0.0
        if (
            abs(lat_dis) > self.target_waypoint.lane_width * self.cost_out_lane_width_multiplier
            or self._last_solid_or_offroad_active
        ):
            cost["cost_out"] = self.cost_out_value

        # cost for velocity
        v = self.ego.get_velocity()
        lspeed = np.array([v.x, v.y])
        lspeed_lon = np.dot(lspeed, w)
        speed_mps = max(0.0, float(np.linalg.norm(lspeed)))

        route_deviation = abs(float(getattr(self, "_last_route_deviation", abs(lat_dis))))
        lane_width = max(1.0, float(getattr(self.target_waypoint, "lane_width", 3.5)))
        yaw_error = 0.0
        try:
            yaw_error = abs(float(self._get_state()[1]))
        except Exception:
            pass
        route_excess = max(
            0.0,
            route_deviation - float(getattr(self, "cost_route_tracking_margin_m", 0.45)),
        )
        cost["cost_route_tracking"] = min(
            float(getattr(self, "cost_route_tracking_max", 3.0)),
            float(getattr(self, "cost_route_tracking_gain", 1.2))
            * route_excess
            * route_excess,
        )
        lane_margin = max(
            0.0,
            abs(float(lat_dis))
            - lane_width * float(getattr(self, "cost_lane_margin_width_fraction", 0.5)),
        )
        cost["cost_lane_margin"] = min(
            float(getattr(self, "cost_lane_margin_max", 2.0)),
            lane_margin,
        )
        yaw_excess = max(
            0.0,
            yaw_error - float(getattr(self, "cost_yaw_error_threshold_rad", 0.25)),
        )
        cost["cost_yaw_error"] = min(
            float(getattr(self, "cost_yaw_error_max", 2.0)),
            float(getattr(self, "cost_yaw_error_gain", 2.0)) * yaw_excess,
        )

        try:
            traffic = self._adaptive_control_context(speed_mps)
            front_distance = float(traffic.get("front_vehicle_distance", float("inf")))
            front_ttc = float(traffic.get("front_ttc", float("inf")))
        except Exception:
            front_distance = float("inf")
            front_ttc = float("inf")
        near_distance = max(
            1e-6,
            float(getattr(self, "cost_near_collision_distance_m", 10.0)),
        )
        near_ttc = max(
            1e-6,
            float(getattr(self, "cost_near_collision_ttc_s", 3.0)),
        )
        distance_risk = 0.0
        if math.isfinite(front_distance):
            distance_risk = float(
                np.clip((near_distance - front_distance) / near_distance, 0.0, 1.0)
            )
        ttc_risk = 0.0
        if math.isfinite(front_ttc):
            ttc_risk = float(np.clip((near_ttc - front_ttc) / near_ttc, 0.0, 1.0))
        near_risk = max(distance_risk, ttc_risk)
        if near_risk > 0.0:
            cost["cost_near_collision"] = min(
                float(getattr(self, "cost_near_collision_max", 10.0)),
                float(getattr(self, "cost_near_collision_base", 2.0))
                + float(getattr(self, "cost_near_collision_gain", 8.0)) * near_risk,
            )
        else:
            cost["cost_near_collision"] = 0.0

        try:
            action_delta = np.asarray(self.current_action, dtype=np.float32) - np.asarray(
                self.last_action,
                dtype=np.float32,
            )
            delta_accel = abs(float(action_delta[0]))
            delta_steer = abs(float(action_delta[1]))
            steer_cmd = abs(float(np.asarray(self.current_action, dtype=np.float32)[1]))
        except Exception:
            delta_accel = 0.0
            delta_steer = 0.0
            steer_cmd = abs(float(self.ego.get_control().steer))
        cost["cost_action_smooth"] = min(
            float(getattr(self, "cost_action_smooth_max", 3.0)),
            float(getattr(self, "cost_action_smooth_delta_accel_gain", 0.15))
            * delta_accel
            + float(getattr(self, "cost_action_smooth_delta_steer_gain", 0.90))
            * delta_steer
            + float(getattr(self, "cost_action_smooth_steer_gain", 0.25))
            * steer_cmd
            * steer_cmd,
        )
        if (
            bool(getattr(self, "_last_wheel_offroad_active", False))
            or bool(getattr(self, "_last_solid_boundary_active", False))
            or bool(getattr(self, "_last_solid_line_touch_active", False))
        ):
            cost["cost_boundary_warning"] = float(
                getattr(self, "cost_boundary_warning_value", 4.0)
            )
        else:
            cost["cost_boundary_warning"] = 0.0

        cost["cost_fast"] = 0.0
        # 中文说明：下载目录超速 cost 原始阈值为 (desired_speed + 1) km/h，
        # 当前已在 envparameter.py 统一换算成 m/s。
        speed_cost_limit = float(self.cost_desired_speed_mps)
        speed_excess = max(0.0, speed_mps - speed_cost_limit)
        if speed_excess > 0.0:
            cost["cost_fast"] = min(
                self.cost_fast_value,
                float(getattr(self, "cost_speed_gain", 0.8)) * speed_excess * speed_excess,
            )
        
        # cost for lateral acceleration
        cost["cost_lat"] = 0.0
        lat_excess = max(
            0.0,
            abs(self.ego.get_control().steer) * speed_mps**2
            - self.cost_lat_accel_threshold,
        )
        if lat_excess > 0.0:
            cost["cost_lat"] = min(
                self.cost_lat_value,
                float(getattr(self, "cost_lat_gain", 0.15)) * lat_excess,
            )

        # cost for steer
        cost["cost_steer"] = 0.0
        if self.ego.get_control().steer**2 > self.cost_steer_squared_threshold:
            cost["cost_steer"] = self.cost_steer_value

        cost["cost_stuck"] = 0.0
        stuck_terminal_value = float(getattr(self, "cost_stuck_terminal_value", 25.0))
        if not self.collection_mode:
            if self.terminal_reason in (
                "actor_brake_no_progress_stuck",
                "idle_no_action_stuck",
                "low_progress_stuck",
            ):
                cost["cost_stuck"] = stuck_terminal_value

        cost["cost_terminal_out"] = 0.0
        if (
            not self.collection_mode
            and self.terminal_reason
            in (
                "off_drivable_road",
                "route_deviation",
                "solid_line_touch",
                "solid_or_offroad_route_deviation",
                "solid_or_offroad_wheel",
            )
        ):
            cost["cost_terminal_out"] = float(
                getattr(self, "cost_terminal_out_value", 35.0)
            )

        cost["cost_timeout"] = 0.0
        if not self.collection_mode and self.terminal_reason == "timeout":
            cost["cost_timeout"] = float(getattr(self, "cost_timeout_value", 0.0))

        cost['cost'] = sum(v for k, v in cost.items() if k.startswith('cost_'))
        self._last_cost_components = dict(cost)

        return cost
