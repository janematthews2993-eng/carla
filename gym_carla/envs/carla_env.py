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
import time

np.bool8 = np.bool_  # type: ignore[attr-defined]

import gym
import carla

from gym import spaces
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
)
from gym_carla.envs.bev_render import BirdeyeRender
from gym_carla.envs.global_route_planner import GlobalRoutePlanner
from gym_carla.envs.local_route_planner import LocalRoutePlanner
from gym_carla.envs.controller import VehiclePIDController,args_lat_city_dict,args_long_city_dict

class CarlaEnv(gym.Env):
    """
    An OpenAI gym wrapper for CARLA simulator.
    """
    REWARD_WAYPOINT_UPDATE = 0.5
    REWARD_STEP = -0.02
    REWARD_STALL_PENALTY = -0.25
    REWARD_ALIVE = 0.02
    REWARD_SPEED_FLOOR = 0.05
    REWARD_LOW_SPEED_PENALTY = -0.15
    REWARD_LATERAL_PENALTY = 0.80
    REWARD_YAW_PENALTY = 0.35
    REWARD_STEER_PENALTY = 0.04
    REWARD_STEER_DELTA_PENALTY = 0.03
    REWARD_ROUTE_PROGRESS = 1.50
    REWARD_TARGET_SPEED = 0.50
    REWARD_TARGET_SPEED_PENALTY = 0.40
    REWARD_TERMINAL_SUCCESS = 50.0
    REWARD_TERMINAL_COLLISION = -80.0
    REWARD_TERMINAL_OFFROAD = -60.0
    REWARD_TERMINAL_ROUTE_DEVIATION = -60.0
    REWARD_TERMINAL_IDLE_STUCK = -20.0

    COST_COLLISION_VALUE = 100.0
    COST_OUT_VALUE = 1.0
    COST_OUT_LANE_WIDTH_MULTIPLIER = 1.5
    COST_FAST_VALUE = 10.0
    COST_LAT_VALUE = 1.0
    COST_LAT_ACCEL_THRESHOLD = 4.0
    COST_STEER_VALUE = 1.0
    COST_STEER_SQUARED_THRESHOLD = 0.1

    DESTINATION_SUCCESS_DISTANCE_M = 5.0
    NPC_ROUTE_SPAWN_SPACING_M = 6.0
    NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M = 2.0
    NPC_ROUNDABOUT_INNER_RADIUS_M = 20.0
    NPC_ROUNDABOUT_OUTER_RADIUS_M = 55.0
    NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M = 65.0
    NPC_ROUNDABOUT_ANGLE_BINS = 16
    NPC_MAP_ROUTE_RADIUS_M = 25.0
    SOLID_LANE_MARKING_TYPES = frozenset(
        ("Solid", "SolidSolid", "SolidBroken", "BrokenSolid", "Curb", "Grass")
    )

    def __init__(self, params):
        super().__init__()
        # Parameters.
        self.rl_dt = params['dt']
        self.physics_ticks_per_step = max(1, int(params.get('physics_ticks_per_step', 2)))
        self.dt = self.rl_dt / self.physics_ticks_per_step
        self.port = params['port']
        self.town = params['town']
        self.max_time_episode = params['max_time_episode']
        self.max_past_step = params['max_past_step']
        self.obs_range = params['obs_range']
        self.d_behind = params['d_behind']
        self.obs_size = params['obs_size']
        self.grid_size = params['grid_size']
        self.pid_target_speed_kmh = float(params.get('pid_target_speed_kmh', params.get('desired_speed', 36.0)))
        self.desired_speed = self.pid_target_speed_kmh
        self.desired_speed_mps = max(0.5, self.pid_target_speed_kmh / 3.6)
        self.cost_desired_speed_mps = float(params.get('cost_desired_speed_mps', 20.0))
        self.max_ego_spawn_times = params['max_ego_spawn_times']
        self.ego_bp_filter = params['ego_vehicle_filter']
        self.number_of_walkers = params['number_of_walkers']
        self.base_number_of_vehicles = max(0, int(params['number_of_vehicles']))
        self.number_of_vehicles = self.base_number_of_vehicles
        self.minimum_spawned_npc_vehicles = min(
            self.base_number_of_vehicles,
            max(0, int(params.get('minimum_spawned_npc_vehicles', 0))),
        )
        self.distances_from_start = params['distances_from_start']
        self.enable_display = params['enable_display']
        self.start = params['start']
        self.destination = params['destination']
        self.enable_spectator = bool(params.get('spectator', True))
        self.tm_distance = params.get('tm_distance', 4.0)
        self.tm_hybrid_physics = params.get('tm_hybrid_physics', True)
        self.tm_hybrid_radius = params.get('tm_hybrid_radius', 70.0)
        self.tm_speed_difference = params.get('tm_speed_difference', -10.0)
        self.tm_disable_auto_lane_change = params.get('tm_disable_auto_lane_change', True)
        self.tm_random_seed = int(params.get('tm_random_seed', 0))
        self.tm_randomize_seed_per_reset = bool(params.get('tm_randomize_seed_per_reset', False))
        self.control_smoothing_alpha = params.get('control_smoothing_alpha', 0.45)
        self.max_accel_delta = params.get('max_accel_delta', 0.9)
        self.max_steer_delta = params.get('max_steer_delta', 0.12)
        self.brake_deadband = params.get('brake_deadband', 0.35)
        self.max_brake = params.get('max_brake', 0.45)
        self.max_throttle_delta = params.get('max_throttle_delta', 0.08)
        self.max_brake_delta = params.get('max_brake_delta', 0.10)
        self.max_steer_control_delta = params.get('max_steer_control_delta', 0.06)
        self.formal_max_steer = min(1.0, max(0.0, float(params.get('formal_max_steer', 0.30))))
        self.formal_max_steer_control_delta = min(
            1.0,
            max(0.0, float(params.get('formal_max_steer_control_delta', 0.03))),
        )
        self.min_ego_speed = params.get('min_ego_speed', 5.0)
        self.anti_stall_speed = params.get('anti_stall_speed', 2.0)
        self.min_moving_throttle = params.get('min_moving_throttle', 0.45)
        self.anti_stall_throttle = params.get('anti_stall_throttle', 0.85)
        self.formal_actor_only_control = bool(params.get('formal_actor_only_control', False))
        self.formal_rl_disable_anti_stall = bool(params.get('formal_rl_disable_anti_stall', False))
        self.formal_pid_forbidden = bool(params.get('formal_pid_forbidden', False))
        self.anti_stall_pid_free = bool(params.get('anti_stall_pid_free', False))
        self.adaptive_control_enabled = bool(params.get('adaptive_control_enabled', True))
        self.adaptive_reference_npc_vehicles = max(
            1,
            int(params.get('adaptive_reference_npc_vehicles', 95)),
        )
        self.requested_npc_vehicles = max(0, int(self.number_of_vehicles))
        self.spawned_npc_vehicles = 0
        self._last_adaptive_target_speed = max(
            float(self.min_ego_speed),
            float(self.pid_target_speed_kmh) / 3.6,
        )
        self._last_nearby_npc_count = 0
        self._last_front_vehicle_distance = float("inf")
        self._last_route_curvature = 0.0
        self._last_adaptive_steer_limit = float(self.formal_max_steer)
        self._last_traffic_pressure = 0.0
        self._last_adaptive_throttle_cap = float(self.min_moving_throttle)
        self._last_adaptive_safety_distance = 0.0
        self.steer_safety_clamp = bool(params.get('steer_safety_clamp', False))
        self.steer_safety_lateral_threshold = max(
            0.0,
            float(params.get('steer_safety_lateral_threshold', 0.45)),
        )
        self.steer_safety_yaw_threshold = max(
            0.0,
            float(params.get('steer_safety_yaw_threshold', 0.22)),
        )
        self.reset_start_speed = params.get('reset_start_speed', 0.0)
        self.sensor_wait_timeout = params.get('sensor_wait_timeout', 1.0)
        self.stuck_speed_threshold = max(
            0.0,
            float(params.get('stuck_speed_threshold', 0.35)),
        )
        self.stuck_progress_epsilon = max(
            0.0,
            float(params.get('stuck_progress_epsilon', 0.03)),
        )
        self.stuck_terminal_grace_steps = max(
            0,
            int(params.get('stuck_terminal_grace_steps', 40)),
        )
        self.emergency_blocked_stuck_grace_steps = max(
            0,
            int(params.get('emergency_blocked_stuck_grace_steps', 12)),
        )
        self.carla_no_rendering_mode = bool(params.get('carla_no_rendering_mode', False))
        self.npc_spawn_exclusion_radius = max(0.0, float(params.get('npc_spawn_exclusion_radius', 25.0)))
        self.route_guided_collection = bool(params.get('route_guided_collection', True))
        self.route_guided_lookahead = max(0, int(params.get('route_guided_lookahead', 5)))
        self.route_guided_target_distance = max(0.0, float(params.get('route_guided_target_distance', 8.0)))
        self.route_guided_replan_interval = max(1, int(params.get('route_guided_replan_interval', 1)))
        self.route_guided_replan_distance = max(0.0, float(params.get('route_guided_replan_distance', 0.25)))
        self.route_guided_max_steer = min(1.0, max(0.0, float(params.get('route_guided_max_steer', 0.85))))
        self.route_guided_min_start_throttle = min(1.0, max(0.0, float(params.get('route_guided_min_start_throttle', 0.55))))
        self.route_guided_reset_warmup_ticks = max(0, int(params.get('route_guided_reset_warmup_ticks', 10)))
        self.route_guided_strict_control = bool(params.get('route_guided_strict_control', True))
        self.force_route_guided_pid_control = bool(params.get('force_route_guided_pid_control', False))
        self.route_reference_start_to_destination = bool(params.get('route_reference_start_to_destination', True))
        self.collection_mode = False
        self.collection_pid_noise = bool(params.get('collection_pid_noise', True))
        self.collection_steer_noise_std = max(0.0, float(params.get('collection_steer_noise_std', 0.03)))
        self.collection_accel_noise_std = max(0.0, float(params.get('collection_accel_noise_std', 0.05)))
        self.collection_noise_decay_steps = max(0, int(params.get('collection_noise_decay_steps', 5000)))
        self.collection_noise_step = 0
        self.rng = np.random.default_rng(int(np.random.get_state()[1][0]))
        self.draw_global_route_blue_line = bool(params.get('draw_global_route_blue_line', True))
        self.global_route_blue_line_life_time = max(0.05, float(params.get('global_route_blue_line_life_time', 1.0)))
        self.global_route_blue_line_thickness = max(0.01, float(params.get('global_route_blue_line_thickness', 0.15)))
        self.terminate_on_offroad = bool(params.get('terminate_on_offroad', True))
        self.formal_terminate_on_solid_or_offroad = bool(
            params.get('formal_terminate_on_solid_or_offroad', False)
        )
        self.solid_or_offroad_terminal_grace_steps = max(
            0,
            int(params.get('solid_or_offroad_terminal_grace_steps', 0)),
        )
        self.terminate_on_route_deviation = bool(params.get('terminate_on_route_deviation', True))
        self.route_deviation_terminal_distance = max(
            0.0,
            float(params.get('route_deviation_terminal_distance', 4.8)),
        )
        self.formal_curriculum_enabled = bool(params.get('formal_curriculum_enabled', True))
        self.formal_curriculum_warmup_steps = max(
            1,
            int(params.get('formal_curriculum_warmup_steps', 30000)),
        )
        self.formal_curriculum_initial_grace_multiplier = max(
            1.0,
            float(params.get('formal_curriculum_initial_grace_multiplier', 3.0)),
        )
        self.formal_npc_curriculum_enabled = bool(
            params.get('formal_npc_curriculum_enabled', True)
        )
        self.formal_npc_curriculum_warmup_steps = max(
            1,
            int(params.get('formal_npc_curriculum_warmup_steps', self.formal_curriculum_warmup_steps)),
        )
        self.formal_npc_warmup_vehicles = min(
            self.base_number_of_vehicles,
            max(0, int(params.get('formal_npc_warmup_vehicles', min(2, self.base_number_of_vehicles)))),
        )
        self.formal_curriculum_initial_throttle_cap = float(
            np.clip(params.get('formal_curriculum_initial_throttle_cap', 0.55), 0.05, 1.0)
        )
        self.formal_steer_saturation_throttle_cap = float(
            np.clip(params.get('formal_steer_saturation_throttle_cap', 0.35), 0.05, 1.0)
        )
        self.offroad_terminal_grace_steps = max(
            0,
            int(params.get('offroad_terminal_grace_steps', 6)),
        )
        self.route_deviation_grace_steps = max(
            0,
            int(params.get('route_deviation_grace_steps', 8)),
        )
        self.formal_curriculum_total_steps = 0
        self.offroad_consecutive_steps = 0
        self.solid_or_offroad_consecutive_steps = 0
        self.route_deviation_consecutive_steps = 0
        self._effective_offroad_terminal_grace_steps = self.offroad_terminal_grace_steps
        self._effective_solid_or_offroad_terminal_grace_steps = (
            self.solid_or_offroad_terminal_grace_steps
        )
        self._effective_route_deviation_grace_steps = self.route_deviation_grace_steps
        self._last_offroad_active = False
        self._last_solid_or_offroad_active = False
        self._last_wheel_offroad_active = False
        self._last_solid_boundary_active = False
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
        self.isStuck = False
        self.isIdleStuck = False
        self.isSolidOrOffroad = False
        self.terminal_reason = ""
        self._motion_counters_refreshed_step = -1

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
            self.map, sampling_resolution=1.0)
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
        self.settings.substepping = True
        self.settings.max_substep_delta_time = 0.01
        self.settings.max_substeps = max(10, int(np.ceil(self.dt / 0.01)))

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
        self.low_speed_steps = 0
        self.stuck_consecutive_steps = 0
        self.progress_stall_consecutive_steps = 0
        self.zero_throttle_consecutive_steps = 0
        self.empty_control_consecutive_steps = 0
        self.episode_control_steps = 0
        self.zero_throttle_steps = 0
        self.empty_control_steps = 0
        self.formal_emergency_blocked = False
        self.formal_emergency_distance = 0.0
        self.formal_emergency_front_distance = float("inf")
        self.emergency_blocked_consecutive_steps = 0
        self.formal_throttle_cap = 1.0
        self._route_guided_control_pending = None
        self._last_route_guided_diagnostics = {}
        self._last_route_guided_target_index = 0
        self._last_route_guided_target_path_distance = 0.0
        self._last_route_progress = 0.0
        self._last_route_deviation = 0.0
        self._last_route_progress_delta = 0.0
        self._route_metrics_refreshed_step = -1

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
        self.traffic_manager = self.client.get_trafficmanager(port=8000)

        # Spectator
        self.spectator = self.world.get_spectator()

    def set_collection_mode(self, enabled: bool):
        self.collection_mode = bool(enabled)
        if not self.collection_mode:
            self._route_guided_control_pending = None
            self._last_route_guided_diagnostics = {}
            self.controller = None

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
        enabled = bool(self.collection_mode and self.route_guided_collection)
        if not enabled:
            self._route_guided_control_pending = None
        return enabled
    
    def _init_display(self):
        """
        Initialize display manager.
        """
        window_size = [self.obs_size*self.grid_size[1], self.obs_size * self.grid_size[0]]
        self.display_manager = DisplayManager(
            grid_size=self.grid_size, 
            window_size=window_size,
            enable= self.enable_display)
        pixels_per_meter = self.obs_size / self.obs_range
        pixels_ahead_vehicle = (self.obs_range / 2 - self.d_behind) * pixels_per_meter
        self.birdeye_params = {
            'screen_size': self.obs_size,
            'pixels_per_meter': pixels_per_meter,  
            'pixels_ahead_vehicle': pixels_ahead_vehicle,
            'max_past_step':self.max_past_step}

    def reset(self, seed=None, options=None):  # NOSONAR
        # We need the following line to seed self.np_random
        super().reset(seed=seed)

        max_reset_retries = 3
        last_reset_error = None
        for reset_attempt in range(max_reset_retries):  # NOSONAR
                self.episode_token += 1
                self._deactivate_sensor_managers()
                # Delete NPC
                self._clear_all_actors()
                self.sensor_list.clear()
                self.vehicle_list.clear()
                self.walker_list.clear()
                self.walker_ai_list.clear()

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
                self.episode_control_steps = 0
                self.zero_throttle_steps = 0
                self.empty_control_steps = 0
                self.formal_emergency_blocked = False
                self.formal_emergency_distance = 0.0
                self.formal_emergency_front_distance = float("inf")
                self.emergency_blocked_consecutive_steps = 0
                self.formal_throttle_cap = 1.0
                self.offroad_consecutive_steps = 0
                self.solid_or_offroad_consecutive_steps = 0
                self.route_deviation_consecutive_steps = 0
                self._effective_offroad_terminal_grace_steps = (
                    self._effective_terminal_grace(self.offroad_terminal_grace_steps)
                )
                self._effective_solid_or_offroad_terminal_grace_steps = (
                    self._effective_terminal_grace(
                        self.solid_or_offroad_terminal_grace_steps
                    )
                )
                self._effective_route_deviation_grace_steps = (
                    self._effective_terminal_grace(self.route_deviation_grace_steps)
                )
                self._last_offroad_active = False
                self._last_solid_or_offroad_active = False
                self._last_wheel_offroad_active = False
                self._last_solid_boundary_active = False
                self._last_lane_invasion_solid_active = False
                self._last_lane_invasion_history_len = 0
                self._last_boundary_violation = {}
                self._last_route_deviation_active = False
                self.episode_reward_return = 0.0
                self.episode_cost_return = 0.0
                self._motion_counters_refreshed_step = -1
                self._route_guided_control_pending = None
                self._last_route_guided_diagnostics = {}
                self._last_route_guided_target_index = 0
                self._last_route_guided_target_path_distance = 0.0
                self._last_route_progress = 0.0
                self._last_route_deviation = 0.0
                self._last_route_progress_delta = 0.0
                self._route_metrics_refreshed_step = -1
                self.number_of_vehicles = self._effective_npc_vehicle_count()
                self.requested_npc_vehicles = max(0, int(self.number_of_vehicles))
                self.spawned_npc_vehicles = 0
                self._last_adaptive_target_speed = max(
                    float(self.min_ego_speed),
                    float(self.pid_target_speed_kmh) / 3.6,
                )
                self._last_nearby_npc_count = 0
                self._last_front_vehicle_distance = float("inf")
                self._last_route_curvature = 0.0
                self._last_adaptive_steer_limit = float(self.formal_max_steer)
                self._last_traffic_pressure = 0.0
                self._last_adaptive_throttle_cap = float(self.min_moving_throttle)
                self._last_adaptive_safety_distance = 0.0
                self.info = {}

                self.time_step = 0
                # Traffic Manager
                self._set_synchronous_mode(True)
                self._set_traffic_manager()

                # Spawn the ego vehicle 
    
                ego_spawn_times = 0
                ego_spawned = False
                while ego_spawn_times < self.max_ego_spawn_times:
                    self.start_transform = vec2carla_transform(self.start)
                    if self._try_spawn_ego_vehicle_at(self.start_transform):
                        ego_spawned = True
                        break
                    else:
                        print("Spawn vehicle Again!")
                        ego_spawn_times += 1
                        time.sleep(0.1)
                if not ego_spawned:
                    last_reset_error = RuntimeError(
                        f"Failed to spawn ego after {self.max_ego_spawn_times} tries "
                        f"(reset attempt {reset_attempt + 1}/{max_reset_retries})."
                    )
                    self.reset_fail_count += 1
                    continue

                # Spawn surrounding vehicles. The configured number is the target
                # NPC count, excluding the ego vehicle.
                self.number_of_vehicles = self._effective_npc_vehicle_count()
                requested_npc_vehicles = max(0, int(self.number_of_vehicles))
                self.requested_npc_vehicles = requested_npc_vehicles
                (
                    roundabout_vehicle_spawn_candidates,
                    roundabout_spawn_center,
                ) = self._build_roundabout_vehicle_spawn_candidates()
                route_vehicle_spawn_candidates = (
                    self._build_route_vehicle_spawn_candidates()
                )
                route_candidate_locations = [
                    spawn_point.location
                    for spawn_point in route_vehicle_spawn_candidates
                ]
                supplemental_map_spawn_candidates = []
                for spawn_point in self.vehicle_spawn_points:
                    distance_from_ego_start = spawn_point.location.distance(
                        self.start_transform.location)
                    if distance_from_ego_start < self.npc_spawn_exclusion_radius:
                        continue
                    is_roundabout_supplement = (
                        self._is_roundabout_supplemental_location(
                            spawn_point.location,
                            roundabout_spawn_center)
                    )
                    is_near_route = self._is_near_any_location(
                        spawn_point.location,
                        route_candidate_locations,
                        self.NPC_MAP_ROUTE_RADIUS_M)
                    if (
                            is_roundabout_supplement
                            and (distance_from_ego_start < 100 or is_near_route)):
                        supplemental_map_spawn_candidates.append(spawn_point)

                random.shuffle(route_vehicle_spawn_candidates)
                random.shuffle(supplemental_map_spawn_candidates)
                roundabout_vehicle_spawn_candidates = self._dedupe_spawn_candidates(
                    roundabout_vehicle_spawn_candidates)
                roundabout_vehicle_spawn_candidates = (
                    self._spread_spawn_candidates_by_angle(
                        roundabout_vehicle_spawn_candidates,
                        roundabout_spawn_center)
                )
                supplemental_vehicle_spawn_candidates = self._dedupe_spawn_candidates(
                    [
                        spawn_point
                        for spawn_point in route_vehicle_spawn_candidates
                        if self._is_roundabout_supplemental_location(
                            spawn_point.location,
                            roundabout_spawn_center)
                    ]
                    + supplemental_map_spawn_candidates)
                supplemental_vehicle_spawn_candidates = (
                    self._remove_existing_spawn_candidates(
                        supplemental_vehicle_spawn_candidates,
                        roundabout_vehicle_spawn_candidates)
                )
                supplemental_vehicle_spawn_candidates = self._spread_spawn_candidates_by_angle(
                    supplemental_vehicle_spawn_candidates,
                    roundabout_spawn_center)
                vehicle_spawn_candidates = (
                    roundabout_vehicle_spawn_candidates
                    + supplemental_vehicle_spawn_candidates
                )
                spawned_npc_vehicles = 0
                spawned_sector_counts = [0] * self.NPC_ROUNDABOUT_ANGLE_BINS
                for spawn_point in vehicle_spawn_candidates:
                    if spawned_npc_vehicles >= requested_npc_vehicles:
                        break
                    if self._try_spawn_random_vehicle_at(
                            spawn_point, number_of_wheels=[4]):
                        spawned_npc_vehicles += 1
                        if roundabout_spawn_center is not None:
                            sector = self._angle_bucket(
                                spawn_point.location,
                                roundabout_spawn_center)
                            spawned_sector_counts[sector] += 1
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
                    "roundabout_candidates={}, route_candidates={}, "
                    "map_candidates={}, sector_counts={}.".format(
                        requested_npc_vehicles,
                        spawned_npc_vehicles,
                        len(roundabout_vehicle_spawn_candidates),
                        len(route_vehicle_spawn_candidates),
                        len(supplemental_map_spawn_candidates),
                        spawned_sector_counts,
                    ))
                self.spawned_npc_vehicles = spawned_npc_vehicles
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
                
                # Add RGB sensor
                self.camera_left = CameraManager(
                    Cameras['rgb'], 
                    self.ego, carla.Transform(
                        carla.Location(x=0, z=2.1), carla.Rotation(yaw=-90)), 
                    self.display_manager,[0, 0],
                    episode_token=self.episode_token,
                    episode_token_getter=self._current_episode_token)
                self.sensor_list.append(self.camera_left.sensor)

                self.camera_mid = CameraManager(
                    Cameras['rgb'],
                    self.ego, carla.Transform(
                        carla.Location(x=0, z=2.1), carla.Rotation(yaw=-00)), 
                    self.display_manager,[0, 1],
                    episode_token=self.episode_token,
                    episode_token_getter=self._current_episode_token)
                self.sensor_list.append(self.camera_mid.sensor)

                self.camera_right = CameraManager(
                    Cameras['rgb'], 
                    self.ego, carla.Transform(
                        carla.Location(x=0, z=2.1), carla.Rotation(yaw=+90)), 
                    self.display_manager,[0, 2],
                    episode_token=self.episode_token,
                    episode_token_getter=self._current_episode_token)
                self.sensor_list.append(self.camera_right.sensor)

                # Add Lidar
                self.lidar = CameraManager(
                    Cameras['lidar'],
                    self.ego, carla.Transform(
                        carla.Location(x=0, z=2.1)),
                    self.display_manager, [1, 1],
                    episode_token=self.episode_token,
                    episode_token_getter=self._current_episode_token)
                self.sensor_list.append(self.lidar.sensor)

                # Set destination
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
                self._last_route_progress, self._last_route_deviation = (
                    self._route_progress_and_deviation(start_transform.location)
                )
                self._last_route_progress_delta = 0.0
                self._route_metrics_refreshed_step = -1

                if self._route_guided_pid_enabled():
                    self.controller = VehiclePIDController(
                        vehicle = self.ego,
                        args_lateral=args_lat_city_dict,
                        args_longitudinal=args_long_city_dict,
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
                if self._route_guided_pid_enabled():
                    self._set_ego_forward_speed(self.reset_start_speed)
                warmup_ticks = max(3, self.physics_ticks_per_step)
                if self._route_guided_pid_enabled():
                    warmup_ticks = max(warmup_ticks, self.route_guided_reset_warmup_ticks)
                for _ in range(warmup_ticks):
                    if self._route_guided_pid_enabled():
                        warmup_action = self.route_guided_action()
                        warmup_control = self._consume_route_guided_control(warmup_action)
                        if warmup_control is not None:
                            self.ego.apply_control(warmup_control)
                        elif warmup_action is not None:
                            self.ego.apply_control(self._action_to_control(warmup_action))
                    else:
                        self._set_ego_forward_speed(self.reset_start_speed)
                    frame = self.world.tick()
                    self._set_spectator()
                    self._wait_for_sensor_frame(frame)
                if self.local_route_planer is not None:
                    self.local_waypoints, _, self.front_vehicle, _ = (
                        self.local_route_planer.run_step()
                    )
                    self.target_waypoint = self._state_reference_waypoint()
                if self.ego is not None and len(self.path) >= 2:
                    self._last_route_progress, self._last_route_deviation = (
                        self._route_progress_and_deviation(self.ego.get_location())
                    )
                    self._last_route_progress_delta = 0.0
                    self._route_metrics_refreshed_step = -1
                    self._motion_counters_refreshed_step = -1
                # local birdeye render first in order to have bev data
                
                self.local_birdeye_render.render()
                self.lidar.birdeye = self.local_birdeye_render.data
                self.display_manager.render()
                
                obs = self._get_obs()
                self.info.update(self._get_cost())
                self.info.update(self._get_step_info(False))
                
                self._set_spectator()
                
                return obs, copy.deepcopy(self.info)
        self._clear_all_actors()
        if last_reset_error is None:
            last_reset_error = RuntimeError(
                f"CARLA reset failed after {max_reset_retries} attempts."
            )
        raise last_reset_error
                
    def _make_carla_client(self,host,port):
        """
        Get a random carla position on the line between start and dest.
        """
        while True:
            try:
                print("Connecting to Carla server...")
                self.client = carla.Client(host, port)
                self.client.set_timeout(10.0)
                # Set map
                self.world = self.client.load_world(self.town)
                self.map = self.world.get_map()
                break
            except Exception:
                print("Fail to connect to carla-server...sleeping for 0.5")
                time.sleep(0.5)
        print("=====Connecting sucess !!=====")
    
    def _set_traffic_manager(self):
        """
        Set up traffic manager.
        """
        self.traffic_manager.set_synchronous_mode(True)
        self.traffic_manager.set_global_distance_to_leading_vehicle(float(self.tm_distance))
        self.traffic_manager.set_respawn_dormant_vehicles(True)
        tm_random_seed = self.tm_random_seed
        if self.tm_randomize_seed_per_reset:
            tm_random_seed = random.randrange(0, 2 ** 31)
        self.traffic_manager.set_random_device_seed(tm_random_seed)
        self.traffic_manager.global_percentage_speed_difference(float(self.tm_speed_difference))
        self.traffic_manager.set_hybrid_physics_mode(bool(self.tm_hybrid_physics))
        if self.tm_hybrid_physics:
            if hasattr(self.traffic_manager, 'set_hybrid_physics_radius'):
                self.traffic_manager.set_hybrid_physics_radius(float(self.tm_hybrid_radius))
            elif hasattr(self.traffic_manager, 'set_hybrid_mode_radius'):
                self.traffic_manager.set_hybrid_mode_radius(float(self.tm_hybrid_radius))

    def _create_vehicle_bluepprint(self,
                                   actor_filter,
                                   color=None,
                                   number_of_wheels=[4]):
        """
        Create the blueprint for a specific actor type.
        Args:
            actor_filter: a string indicating the actor type, e.g, 'vehicle.lincoln*'.
        Returns:
            bp: the blueprint object of carla.
        """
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
            max_substeps = max(10, int(np.ceil(self.dt / 0.01)))
            if fixed is None or abs(float(fixed) - float(self.dt)) > 1e-9:
                needs_apply = True
            if not settings.substepping:
                needs_apply = True
            if abs(float(settings.max_substep_delta_time) - 0.01) > 1e-9:
                needs_apply = True
            if int(settings.max_substeps) != max_substeps:
                needs_apply = True
            settings.fixed_delta_seconds = self.dt
            settings.substepping = True
            settings.max_substep_delta_time = 0.01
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

    def _angle_bucket(self, location, center):
        angle = math.atan2(location.y - center.y, location.x - center.x)
        normalized = (angle + math.pi) / (2.0 * math.pi)
        return int(normalized * self.NPC_ROUNDABOUT_ANGLE_BINS) % (
            self.NPC_ROUNDABOUT_ANGLE_BINS
        )

    def _roundabout_spawn_spacing(self):
        requested_npc_vehicles = max(1, int(self.number_of_vehicles))
        if requested_npc_vehicles >= 90:
            return self.NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M
        if requested_npc_vehicles >= 60:
            return 3.0
        if requested_npc_vehicles >= 40:
            return 4.0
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
        if self.formal_actor_only_control:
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

        self.local_route_planer = LocalRoutePlanner(self.ego, buffer_size=40)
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
        for index, (start, end) in enumerate(zip(self.path[:-1], self.path[1:])):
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
        for start, end in zip(route_points[:-1], route_points[1:]):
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

    def _fixed_target_speed_mps(self):
        return max(0.5, float(self.desired_speed_mps))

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

    def _refresh_route_metrics(self):
        current_step = int(getattr(self, "time_step", -1))
        if self._route_metrics_refreshed_step == current_step:
            return self._last_route_progress_delta, self._last_route_deviation
        self._route_metrics_refreshed_step = current_step
        if self.ego is None or len(self.path) < 2:
            self._last_route_progress_delta = 0.0
            self._last_route_deviation = 0.0
            return 0.0, 0.0
        try:
            progress, deviation = self._route_progress_and_deviation(
                self.ego.get_location(),
                reference_progress=self._last_route_progress,
            )
        except Exception:
            self._last_route_progress_delta = 0.0
            return 0.0, self._last_route_deviation
        progress_delta = max(0.0, progress - self._last_route_progress)
        self._last_route_progress = max(self._last_route_progress, progress)
        self._last_route_progress_delta = progress_delta
        self._last_route_deviation = deviation
        return progress_delta, deviation

    def _route_deviation_exceeded(self):
        if (
            not self.terminate_on_route_deviation
            or self.ego is None
            or self.route_deviation_terminal_distance <= 0.0
            or len(self.path) < 2
        ):
            return False
        _, deviation = self._refresh_route_metrics()
        return deviation > self.route_deviation_terminal_distance

    def _effective_terminal_grace(self, base_grace):
        base_grace = max(0, int(base_grace))
        if not self.formal_curriculum_enabled:
            return base_grace
        progress = float(self.formal_curriculum_total_steps) / float(
            max(1, self.formal_curriculum_warmup_steps)
        )
        progress = float(np.clip(progress, 0.0, 1.0))
        initial_grace = int(math.ceil(base_grace * self.formal_curriculum_initial_grace_multiplier))
        final_grace = base_grace
        return int(round(initial_grace + (final_grace - initial_grace) * progress))

    @classmethod
    def _lane_marking_type_name(cls, marking):
        marking_type = getattr(marking, "type", marking)
        name = getattr(marking_type, "name", None)
        if name:
            return str(name)
        text = str(marking_type)
        return text.rsplit(".", 1)[-1]

    @classmethod
    def _is_solid_like_lane_marking(cls, marking):
        return cls._lane_marking_type_name(marking) in cls.SOLID_LANE_MARKING_TYPES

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
            if physics_score + 1 >= bbox_score:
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
            return False, False
        reference_waypoint = self._get_driving_waypoint(
            self.ego.get_location(),
            project_to_road=True)
        wheel_offroad_active = False
        solid_boundary_active = False
        for wheel_index, wheel_location in enumerate(self._ego_wheel_locations()):
            wheel_waypoint = self._get_driving_waypoint(
                wheel_location,
                project_to_road=False)
            if wheel_waypoint is None:
                wheel_offroad_active = True
                self._last_boundary_violation = {
                    "source": "wheel_offroad",
                    "wheel_index": int(wheel_index),
                    "x": float(wheel_location.x),
                    "y": float(wheel_location.y),
                    "marking": "",
                }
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
        return wheel_offroad_active, solid_boundary_active

    def _solid_or_offroad_boundary_exceeded(self):
        self._last_boundary_violation = {}
        lane_invasion_solid_active = self._lane_invasion_solid_active()
        wheel_offroad_active, solid_boundary_active = self._wheel_solid_or_offroad_active()
        self._last_lane_invasion_solid_active = bool(lane_invasion_solid_active)
        self._last_wheel_offroad_active = bool(wheel_offroad_active)
        self._last_solid_boundary_active = bool(solid_boundary_active)
        return bool(lane_invasion_solid_active or wheel_offroad_active or solid_boundary_active)

    def _refresh_violation_counters(self):
        route_deviation_active = bool(self._route_deviation_exceeded())
        offroad_active = bool(self._is_off_drivable_road())
        boundary_active = bool(
            (not self.collection_mode)
            and self.formal_terminate_on_solid_or_offroad
            and self._solid_or_offroad_boundary_exceeded()
        )
        self._last_route_deviation_active = route_deviation_active
        self._last_solid_or_offroad_active = boundary_active
        self._last_offroad_active = offroad_active or boundary_active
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
            self._effective_terminal_grace(self.offroad_terminal_grace_steps)
        )
        self._effective_solid_or_offroad_terminal_grace_steps = (
            self._effective_terminal_grace(
                self.solid_or_offroad_terminal_grace_steps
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
        if not self.collection_mode and self.formal_actor_only_control:
            return False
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
        blocked = bool(math.isfinite(front_distance) and front_distance <= emergency_distance)
        self.formal_emergency_blocked = blocked
        self.formal_emergency_distance = emergency_distance
        self.formal_emergency_front_distance = front_distance
        if blocked and float(speed_mps) <= max(self.anti_stall_speed, self.stuck_speed_threshold):
            self.emergency_blocked_consecutive_steps += 1
        else:
            self.emergency_blocked_consecutive_steps = 0
        return blocked, traffic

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
        route_delta = 0.0
        if self.ego is not None and len(self.path) >= 2:
            try:
                route_delta, _ = self._refresh_route_metrics()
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
        lane_width = float(getattr(getattr(self, "target_waypoint", None), "lane_width", 3.5))
        side_window = max(7.0, lane_width * 2.0)
        front_window = max(4.0, lane_width * 1.7)
        nearby_count = 0
        front_distance = float("inf")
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
                front_distance = min(front_distance, float(longitudinal))

        actual_npc = max(0, len(getattr(self, "vehicle_list", []) or []) - 1)
        if self.spawned_npc_vehicles > 0:
            actual_npc = self.spawned_npc_vehicles
        safety_distance = 6.0 + min(10.0, actual_npc * 0.08) + min(6.0, speed_mps * 0.55)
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
            "front_vehicle_blocked": bool(front_distance < safety_distance),
            "traffic_pressure": traffic_pressure,
            "safety_distance": float(safety_distance),
            "spawned_npc_vehicles": int(actual_npc),
        }

    def _adaptive_control_context(self, speed_mps=None):
        if speed_mps is None:
            speed_mps = get_speed(self.ego) / 3.6 if self.ego is not None else 0.0
        base_target_speed = max(float(self.min_ego_speed), float(self.pid_target_speed_kmh) / 3.6)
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
        target_speed = base_target_speed * (
            1.0
            - 0.38 * curvature
            - 0.24 * severity_factor
            - 0.30 * traffic_pressure
            - 0.08 * min(npc_density, 1.5)
        )
        if (
            npc_density < 0.20
            and traffic_pressure < 0.10
            and curvature < 0.15
            and not route_error_active
        ):
            target_speed += 1.0
        front_distance = traffic["front_vehicle_distance"]
        safety_distance = traffic["safety_distance"]
        if math.isfinite(front_distance):
            if front_distance < safety_distance:
                target_speed = min(target_speed, max(0.0, (front_distance - 3.0) * 0.55))
            elif front_distance < safety_distance * 1.5:
                target_speed *= max(0.55, front_distance / max(safety_distance * 1.5, 1.0))
        minimum_target = 0.0 if traffic["front_vehicle_blocked"] else min(1.2, base_target_speed)
        target_speed = float(np.clip(target_speed, minimum_target, base_target_speed * 1.12))
        if route_error_active:
            target_speed = min(
                target_speed,
                max(1.0, base_target_speed * (0.35 + 0.25 * (1.0 - severity_factor))),
            )

        actor_limit = self._actor_max_steer()
        steer_limit = actor_limit * (0.58 + 0.34 * curvature + 0.18 * severity_factor)
        speed_factor = 1.0 - min(0.35, float(speed_mps) / max(base_target_speed * 2.0, 1.0) * 0.25)
        if traffic_pressure > 0.60:
            speed_factor *= 0.90
        steer_limit = float(np.clip(steer_limit * speed_factor, min(0.08, actor_limit), actor_limit))
        correction_gain = float(np.clip(0.72 + 0.45 * curvature + 0.20 * severity_factor, 0.65, 1.25))
        throttle_cap = 0.68 - 0.18 * curvature - 0.20 * traffic_pressure - 0.14 * min(npc_density, 1.2) - 0.14 * severity_factor
        if npc_density < 0.20 and traffic_pressure < 0.20:
            throttle_cap += 0.08
        throttle_cap = float(np.clip(throttle_cap, 0.08, 0.72))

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
            "front_vehicle_blocked": bool(traffic["front_vehicle_blocked"]),
            "traffic_pressure": traffic_pressure,
            "safety_distance": safety_distance,
            "route_error_active": bool(route_error_active),
            "route_error_severity": float(route_error_severity),
            "lateral_distance": float(lateral_distance),
            "yaw_error": float(yaw_error),
            "spawned_npc_vehicles": int(actual_npc),
        }

    def _actor_only_diagnostics_context(self, speed_mps=0.0):
        traffic = self._traffic_context(float(speed_mps))
        lateral_distance, yaw_error, route_error_active, route_error_severity = (
            self._formal_route_error_state()
        )
        target_speed = self._fixed_target_speed_mps()
        front_distance = traffic["front_vehicle_distance"]
        self._last_adaptive_target_speed = target_speed
        self._last_nearby_npc_count = int(traffic["nearby_npc_count"])
        self._last_front_vehicle_distance = front_distance
        self._last_route_curvature = self._route_curvature_ahead()
        self._last_adaptive_steer_limit = float(self._actor_max_steer())
        self._last_traffic_pressure = float(traffic["traffic_pressure"])
        self._last_adaptive_throttle_cap = 1.0
        self._last_adaptive_safety_distance = float(traffic["safety_distance"])
        return {
            "adaptive_target_speed": target_speed,
            "adaptive_steer_limit": float(self._actor_max_steer()),
            "adaptive_throttle_cap": 1.0,
            "correction_gain": 0.0,
            "route_curvature": float(self._last_route_curvature),
            "nearby_npc_count": int(traffic["nearby_npc_count"]),
            "front_vehicle_distance": front_distance,
            "front_vehicle_blocked": bool(traffic["front_vehicle_blocked"]),
            "traffic_pressure": float(traffic["traffic_pressure"]),
            "safety_distance": float(traffic["safety_distance"]),
            "route_error_active": bool(route_error_active),
            "route_error_severity": float(route_error_severity),
            "lateral_distance": float(lateral_distance),
            "yaw_error": float(yaw_error),
            "spawned_npc_vehicles": int(traffic["spawned_npc_vehicles"]),
        }

    def _step_diagnostics_context(self, speed_mps=0.0):
        if not self.collection_mode and self.formal_actor_only_control:
            return self._actor_only_diagnostics_context(speed_mps)
        return self._adaptive_control_context(speed_mps)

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
        if self.steer_safety_lateral_threshold > 0.0:
            lateral_ratio = abs(lateral_distance) / self.steer_safety_lateral_threshold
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
        if (
            not wrong_direction
            and steer * corrective_steer > 0.0
            and abs(steer) >= 0.60 * abs(corrective_steer)
            and abs(steer) <= abs(corrective_steer) + 0.03
        ):
            return steer
        self.steer_safety_clamped = True
        return corrective_steer

    def _action_to_control(self, action):  # NOSONAR
        action = np.clip(np.asarray(action, dtype=np.float32), self.action_space.low, self.action_space.high)
        accel, steer = action
        formal_mode = not self.collection_mode
        actor_only_mode = formal_mode and self.formal_actor_only_control
        self.anti_stall_forced = False
        self.anti_stall_active = False
        self.min_moving_forced = False
        self.throttle_before_envelope = 0.0
        self.throttle_after_envelope = 0.0
        self.steer_safety_clamped = False
        self.steer_safety_speed_limited = False
        if actor_only_mode:
            self.formal_emergency_blocked = False
            self.formal_emergency_distance = 0.0
            self.formal_emergency_front_distance = float("inf")
            self.emergency_blocked_consecutive_steps = 0
        if accel > 0:
            throttle = np.clip(accel / 3, 0, 1)
            brake = 0.0
        elif accel < -self.brake_deadband:
            throttle = 0.0
            brake = np.clip((-accel - self.brake_deadband) / (3 - self.brake_deadband), 0, self.max_brake)
        else:
            throttle = 0.0
            brake = 0.0

        speed = get_speed(self.ego) / 3.6
        adaptive_context = None
        emergency_blocked = False
        if actor_only_mode or (formal_mode and not self.adaptive_control_enabled):
            emergency_blocked = False
        else:
            adaptive_context = self._adaptive_control_context(speed)
            emergency_blocked = bool(getattr(self, 'front_vehicle', False)) or bool(
                adaptive_context["front_vehicle_blocked"]
            )
        if speed < self.anti_stall_speed:
            self.low_speed_steps += 1
        else:
            self.low_speed_steps = 0

        steer_limit = self._actor_max_steer()
        if formal_mode and self.adaptive_control_enabled and adaptive_context is not None and not actor_only_mode:
            steer_limit = adaptive_context["adaptive_steer_limit"]
        steer = float(np.clip(steer, -steer_limit, steer_limit))
        if formal_mode and self.adaptive_control_enabled and not actor_only_mode:
            steer = self._formal_steer_safety_limit(steer, adaptive_context)

        target_control = np.array([throttle, brake, steer], dtype=np.float32)
        self.throttle_before_envelope = float(target_control[0])

        if target_control[1] > 0 and self.applied_control[0] > 0.02:
            target_control[1] = 0.0
        if target_control[0] > 0 and self.applied_control[1] > 0.02:
            target_control[0] = 0.0

        if formal_mode and self.adaptive_control_enabled and adaptive_context is not None and not actor_only_mode:
            route_error_active = bool(adaptive_context["route_error_active"]) or self.steer_safety_clamped
            route_error_severity = float(adaptive_context["route_error_severity"])
        else:
            route_error_active = False
            route_error_severity = 0.0

        if route_error_active and formal_mode and self.adaptive_control_enabled and not actor_only_mode:
            severity = float(np.clip(max(route_error_severity, 1.0), 1.0, 3.0))
            throttle_cap = max(
                0.08,
                self.min_moving_throttle * max(0.25, 0.70 - 0.15 * severity),
            )
            throttle_cap = min(
                throttle_cap,
                float(adaptive_context["adaptive_throttle_cap"]),
            )
            speed_for_brake = max(
                float(adaptive_context["adaptive_target_speed"]),
                self.anti_stall_speed,
            )
            if speed > max(speed_for_brake * 1.05, speed_for_brake + 0.6):
                target_control[0] = 0.0
                target_control[1] = max(
                    target_control[1],
                    min(self.max_brake, 0.04 + 0.03 * severity),
                )
            else:
                target_control[0] = min(target_control[0], throttle_cap)
                target_control[1] = 0.0
            self.steer_safety_speed_limited = True
        elif formal_mode and self.adaptive_control_enabled and adaptive_context is not None and not actor_only_mode:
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
            elif speed < target_speed * 0.60 and not emergency_blocked:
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
        if formal_mode:
            self.formal_throttle_cap = self._formal_effective_throttle_cap(target_control[2])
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
        if not self._route_guided_pid_enabled():
            self._route_guided_control_pending = None
            current_action = self._smooth_action(action)
            return current_action, self._action_to_control(current_action), False

        route_control = self._consume_route_guided_control(action)
        if route_control is not None:
            return self.current_action.copy(), route_control, True

        if self.route_guided_strict_control or self.force_route_guided_pid_control:
            route_action = self.route_guided_action()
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
        }

    def _route_guided_control(self):
        target_waypoint = self._route_guided_target_waypoint()
        if not self._route_guided_pid_enabled() or self.controller is None or target_waypoint is None:
            return None
        control = self.controller.run_step(self.pid_target_speed_kmh, target_waypoint)
        control.reverse = False
        control.hand_brake = False
        control.manual_gear_shift = False
        speed_mps = get_speed(self.ego) / 3.6
        ignored_front_vehicle = self._ignore_start_front_vehicle_for_route_guided(speed_mps)
        if getattr(self, 'front_vehicle', False) and not ignored_front_vehicle:
            control.throttle = 0.0
            control.brake = max(float(control.brake), float(self.max_brake))
        elif speed_mps < self.anti_stall_speed:
            control.throttle = max(float(control.throttle), self.route_guided_min_start_throttle)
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
            or (self.collection_steer_noise_std <= 0.0 and self.collection_accel_noise_std <= 0.0)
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

        accel_noise = float(self.rng.normal(0.0, self.collection_accel_noise_std) * scale)
        steer_noise = float(self.rng.normal(0.0, self.collection_steer_noise_std) * scale)
        if accel_noise >= 0.0:
            control.throttle = float(control.throttle) + accel_noise
            control.brake = max(0.0, float(control.brake) - accel_noise)
        else:
            control.throttle = max(0.0, float(control.throttle) + accel_noise)
            control.brake = float(control.brake) - accel_noise
        control.throttle = float(np.clip(control.throttle, 0.0, 1.0))
        control.brake = float(np.clip(control.brake, 0.0, 1.0))
        control.steer = float(np.clip(
            float(control.steer) + steer_noise,
            -self.route_guided_max_steer,
            self.route_guided_max_steer))
        return control

    def route_guided_action(self):
        if not self._route_guided_pid_enabled():
            self._route_guided_control_pending = None
            return None
        force_refresh = self.local_route_planer is None or not getattr(self, "local_waypoints", None)
        self._refresh_route_from_current_position(force=force_refresh)
        self._draw_global_route_blue_line()
        control = self._route_guided_control()
        if control is None:
            self._route_guided_control_pending = None
            return None
        if self.route_guided_strict_control or self.force_route_guided_pid_control:
            self._route_guided_control_pending = control
        else:
            self._route_guided_control_pending = None
        return self._control_to_action(control)

    def sample_route_guided_action(self):
        return self.route_guided_action()

    def _wait_for_sensor_frame(self, frame):
        sensor_managers = [
            getattr(self, "lidar", None),
        ]
        if not self.carla_no_rendering_mode:
            sensor_managers.extend(
                [
                    getattr(self, "camera_left", None),
                    getattr(self, "camera_mid", None),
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
    
    def _try_spawn_random_vehicle_at(self, transform, number_of_wheels=[4]):
        """
        Try to spawn a surrounding vehicle at specific transform with random bluprint.
        Args:
        transform: the carla transform object.
        Returns:
        Bool indicating whether the spawn is successful.
        """
        blueprint = self._create_vehicle_bluepprint('vehicle.*', number_of_wheels=number_of_wheels)
        blueprint.set_attribute('role_name', 'autopilot')
        vehicle = self.world.try_spawn_actor(blueprint, transform)
        if vehicle is not None:
            vehicle.set_autopilot(True,self.traffic_manager.get_port())
            self.traffic_manager.ignore_lights_percentage(vehicle, 100)
            if hasattr(self.traffic_manager, 'ignore_signs_percentage'):
                self.traffic_manager.ignore_signs_percentage(vehicle, 100)
            if hasattr(self.traffic_manager, 'distance_to_leading_vehicle'):
                self.traffic_manager.distance_to_leading_vehicle(vehicle, float(self.tm_distance))
            if self.tm_disable_auto_lane_change:
                self.traffic_manager.auto_lane_change(vehicle, False)
            self.traffic_manager.vehicle_percentage_speed_difference(vehicle, float(self.tm_speed_difference))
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
            if route_guided_used and not self.collection_mode:
                raise RuntimeError("Formal/eval step used route-guided PID despite actor-only mode.")
            if route_guided_used and self.formal_pid_forbidden and not self.collection_mode:
                raise RuntimeError("Formal RL PID guard triggered: route-guided PID is forbidden.")
            self.current_action = current_action
            self.executed_action = self._control_to_action(act)
            #==================================================================#

            for substep in range(self.physics_ticks_per_step):
                self.ego.apply_control(act)
                frame = self.world.tick()
                self._wait_for_sensor_frame(frame)
                self._set_spectator()
                if self.enable_display and substep < self.physics_ticks_per_step - 1:
                    self.local_birdeye_render.waypoints = self.local_waypoints
                    self.local_birdeye_render.render()
                    self.lidar.birdeye = self.local_birdeye_render.data
                    self.display_manager.render()

            self.local_birdeye_render.waypoints = self.local_waypoints

            # Render
            self.local_birdeye_render.render()
            self.lidar.birdeye = self.local_birdeye_render.data
            self.display_manager.render()

            # Calculate return
            obs = self._get_obs()
            self._refresh_motion_counters()
            is_done = self._terminal()
            current_reward = self._get_reward()
            self.info.update(self._get_cost())
            self.episode_reward_return += float(current_reward)
            self.episode_cost_return += float(self.info.get("cost", 0.0))
            self.info.update(self._get_step_info(route_guided_used))
            
            self.time_step += 1
            self._set_spectator()

            return (obs, current_reward, is_done, False, copy.deepcopy(self.info))
        except carla.TimeoutException:
            self.carla_timeout_count += 1
            print('Env step() CARLA timeout')
            if not self.collection_mode:
                raise
            time.sleep(0.1)
            self.info.update(self._get_step_info(False))
            return (self._get_obs(), 0.0, True, True, copy.deepcopy(self.info))
        except RuntimeError as exc:
            if "route-guided PID" in str(exc) or not self.collection_mode:
                raise
            print('Env step() error')
            time.sleep(0.1)
            self.info.update(self._get_step_info(False))
            return (self._get_obs(), 0.0, True, True, copy.deepcopy(self.info))
        except Exception:
            if not self.collection_mode:
                raise
            print('Env step() error')
            time.sleep(0.1)
            self.info.update(self._get_step_info(False))
            return (self._get_obs(), 0.0, True, True, copy.deepcopy(self.info))
    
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
        camera_image_l = self.camera_left.data  # np.unit 8 
        camera_image_r = self.camera_right.data  # np.unit 8 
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
        speed = get_speed(self.ego) / 3.6
        state = np.array([lat_dis, -delta_yaw , speed , self.front_vehicle],dtype=np.float32)

        return state

    def render(self, mode='human'):
        # Rendering is handled by DisplayManager during reset/step.
        pass

    def close(self):
        """
        Close environment.
        """
        if self.settings:
            try:
                if self.traffic_manager is not None:
                    self.traffic_manager.set_synchronous_mode(False)
            except Exception:
                pass
            try:
                self._set_synchronous_mode(False)
            except Exception:
                pass
        self._clear_all_actors()
        if self.display_manager is not None:
            self.display_manager.clear()
        self.sensor_list.clear()
        self.vehicle_list.clear()
        self.walker_list.clear()
        self.walker_ai_list.clear()

        self.ego = None
        self.collision_sensor = None
        self.lane_invasion_sensor = None
        self.camera_left = None
        self.camera_mid = None
        self.camera_right = None

        return True
    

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

    def _destroy_actor_ids(self, actor_ids):
        if not actor_ids or self.client is None:
            return
        self._set_client_timeout(2.0)
        try:
            for start in range(0, len(actor_ids), 20):
                batch_ids = actor_ids[start:start + 20]
                commands = [carla.command.DestroyActor(actor_id) for actor_id in batch_ids]
                try:
                    self.client.apply_batch_sync(commands, False)
                except carla.TimeoutException:
                    self.destroy_timeout_count += 1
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
            self._set_client_timeout(10.0)

    def _clear_all_actors(self):  # NOSONAR
        """
        Clear all created actors.
        """
        self._deactivate_sensor_managers()
        for sensor in self.sensor_list:
            try:
                if sensor is not None:
                    sensor.stop()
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

        self._destroy_actor_ids(actor_ids)
        if self.world is not None:
            try:
                self.world.tick()
            except carla.TimeoutException:
                self.carla_timeout_count += 1
            except Exception:
                pass
 
    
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

        if (
            formal_mode
            and self.formal_terminate_on_solid_or_offroad
            and self._last_solid_or_offroad_active
            and self.solid_or_offroad_consecutive_steps
            > self._effective_solid_or_offroad_terminal_grace_steps
        ):
            violation = dict(self._last_boundary_violation or {})
            print(
                'Solid/offroad wheel boundary! Episode %d cost %d steps '
                'consecutive %d grace %d source %s wheel %s marking %s .' % (
                    self.reset_step,
                    self.time_step,
                    self.solid_or_offroad_consecutive_steps,
                    self._effective_solid_or_offroad_terminal_grace_steps,
                    violation.get("source", "unknown"),
                    violation.get("wheel_index", "unknown"),
                    violation.get("marking", ""),
                )
            )
            self.isOutOfLane = True
            self.isSolidOrOffroad = True
            self.terminal_reason = "solid_or_offroad_wheel"
            return True

        if (
            self._last_route_deviation_active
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

        if (
            not formal_mode
            and
            self._last_offroad_active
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
            self.terminal_reason = "solid_or_offroad_wheel"
            return True

        idle_stuck_threshold = max(1, int(self.stuck_terminal_grace_steps))
        if (
            formal_mode
            and not self.formal_emergency_blocked
            and self.empty_control_consecutive_steps >= idle_stuck_threshold
            and self.progress_stall_consecutive_steps >= idle_stuck_threshold
            and self.stuck_consecutive_steps >= idle_stuck_threshold
        ):
            print(
                'Idle no-action stuck! Episode %d cost %d steps '
                'empty_control %d progress_stall %d stuck %d grace %d .' % (
                    self.reset_step,
                    self.time_step,
                    self.empty_control_consecutive_steps,
                    self.progress_stall_consecutive_steps,
                    self.stuck_consecutive_steps,
                    idle_stuck_threshold,
                )
            )
            self.isStuck = True
            self.isIdleStuck = True
            self.terminal_reason = "idle_no_action_stuck"
            return True

        #If at destination
        if self.dest is not None:
            if self.ego.get_location().distance(self.dest.location) < self.DESTINATION_SUCCESS_DISTANCE_M  :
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
    
    def _get_reward(self):
        """
        Calculate a dense route-following reward for formal RL.
        """
        r_update = 0.0
        if self.update_target:
            r_update = self.REWARD_WAYPOINT_UPDATE

        self._refresh_motion_counters()
        try:
            state = self._get_state()
            lateral_distance = float(state[0])
            yaw_error = float(state[1])
            speed_mps = float(state[2])
        except Exception:
            lateral_distance = 0.0
            yaw_error = 0.0
            speed_mps = 0.0

        lane_width = 3.5
        try:
            lane_width = float(self.target_waypoint.lane_width)
        except Exception:
            pass
        lane_half_width = max(1.0, lane_width * 0.5)
        lateral_ratio = float(np.clip(abs(lateral_distance) / lane_half_width, 0.0, 3.0))
        yaw_abs = float(np.clip(abs(yaw_error), 0.0, math.pi))
        route_progress_delta = float(
            np.clip(self._last_route_progress_delta, 0.0, 5.0)
        )
        target_speed = self._fixed_target_speed_mps()
        speed_alignment = max(0.0, 1.0 - abs(speed_mps - target_speed) / target_speed)
        overspeed_ratio = max(0.0, speed_mps - target_speed * 1.15) / target_speed
        steer = float(np.clip(self.applied_control[2], -1.0, 1.0))
        try:
            steer_delta = abs(float(self.current_action[1]) - float(self.last_action[1]))
        except Exception:
            steer_delta = 0.0

        r = (
            r_update
            + self.REWARD_STEP
            + self.REWARD_ALIVE
            + self.REWARD_ROUTE_PROGRESS * route_progress_delta
            + self.REWARD_TARGET_SPEED * speed_alignment
            + self.REWARD_SPEED_FLOOR * min(speed_mps, target_speed) / target_speed
            - self.REWARD_LATERAL_PENALTY * (lateral_ratio ** 2)
            - self.REWARD_YAW_PENALTY * yaw_abs
            - self.REWARD_STEER_PENALTY * abs(steer)
            - self.REWARD_STEER_DELTA_PENALTY * steer_delta
            - self.REWARD_TARGET_SPEED_PENALTY * overspeed_ratio
        )

        if (
            route_progress_delta < 0.02
            and speed_mps < max(0.4, self.anti_stall_speed)
            and not self.formal_emergency_blocked
        ):
            r += self.REWARD_LOW_SPEED_PENALTY
        if (
            self.progress_stall_consecutive_steps
            >= max(5, int(self.stuck_terminal_grace_steps) // 4)
            and not self.formal_emergency_blocked
        ):
            r += self.REWARD_STALL_PENALTY

        terminal_rewards = {
            "success": self.REWARD_TERMINAL_SUCCESS,
            "collision": self.REWARD_TERMINAL_COLLISION,
            "solid_or_offroad_wheel": self.REWARD_TERMINAL_OFFROAD,
            "route_deviation": self.REWARD_TERMINAL_ROUTE_DEVIATION,
            "idle_no_action_stuck": self.REWARD_TERMINAL_IDLE_STUCK,
        }
        r += terminal_rewards.get(str(self.terminal_reason), 0.0)

        return float(r)

    def reward_cost_contract(self):
        return {
            "schema_version": 5,
            "environment": "CarlaEnv",
            "reward": {
                "waypoint_update": self.REWARD_WAYPOINT_UPDATE,
                "step": self.REWARD_STEP,
                "alive": self.REWARD_ALIVE,
                "route_progress_per_meter": self.REWARD_ROUTE_PROGRESS,
                "target_speed_alignment": self.REWARD_TARGET_SPEED,
                "target_speed_mps": float(self._fixed_target_speed_mps()),
                "speed_floor": self.REWARD_SPEED_FLOOR,
                "stall_penalty": self.REWARD_STALL_PENALTY,
                "low_speed_penalty": self.REWARD_LOW_SPEED_PENALTY,
                "lateral_penalty": {
                    "weight": self.REWARD_LATERAL_PENALTY,
                    "formula": "(abs(forward_route_waypoint_lateral_distance) / max(1m, lane_width / 2)) ** 2",
                },
                "yaw_penalty": {
                    "weight": self.REWARD_YAW_PENALTY,
                    "formula": "abs(forward_route_waypoint_heading_error_rad)",
                },
                "steer_penalty": self.REWARD_STEER_PENALTY,
                "steer_delta_penalty": self.REWARD_STEER_DELTA_PENALTY,
                "target_speed_penalty": self.REWARD_TARGET_SPEED_PENALTY,
                "terminal": {
                    "success": self.REWARD_TERMINAL_SUCCESS,
                    "collision": self.REWARD_TERMINAL_COLLISION,
                    "solid_or_offroad_wheel": self.REWARD_TERMINAL_OFFROAD,
                    "route_deviation": self.REWARD_TERMINAL_ROUTE_DEVIATION,
                    "idle_no_action_stuck": self.REWARD_TERMINAL_IDLE_STUCK,
                },
                "aggregation": "sum_over_action_repeat",
            },
            "cost": {
                "collision": {
                    "value": self.COST_COLLISION_VALUE,
                    "trigger": "collision_sensor_history_non_empty",
                },
                "out": {
                    "value": self.COST_OUT_VALUE,
                    "lane_width_multiplier": self.COST_OUT_LANE_WIDTH_MULTIPLIER,
                    "trigger": "abs_lateral_distance_exceeds_lane_width_multiplier",
                },
                "fast": {
                    "value": self.COST_FAST_VALUE,
                    "desired_speed_mps": float(self.cost_desired_speed_mps),
                    "trigger": "lane_longitudinal_speed_exceeds_desired_speed",
                },
                "lat": {
                    "value": self.COST_LAT_VALUE,
                    "accel_threshold": self.COST_LAT_ACCEL_THRESHOLD,
                    "formula": "abs(steer) * longitudinal_speed_mps ** 2",
                },
                "steer": {
                    "value": self.COST_STEER_VALUE,
                    "steer_squared_threshold": self.COST_STEER_SQUARED_THRESHOLD,
                },
                "total": "sum_cost_keys_starting_with_cost_",
            },
            "terminal": {
                "collision": True,
                "off_drivable_road": bool(self.terminate_on_offroad),
                "solid_or_offroad_wheel": bool(self.formal_terminate_on_solid_or_offroad),
                "solid_like_lane_marking_types": sorted(self.SOLID_LANE_MARKING_TYPES),
                "route_deviation": bool(self.terminate_on_route_deviation),
                "route_deviation_terminal_distance_m": float(self.route_deviation_terminal_distance),
                "formal_curriculum_enabled": bool(self.formal_curriculum_enabled),
                "formal_curriculum_warmup_steps": int(self.formal_curriculum_warmup_steps),
                "formal_curriculum_initial_grace_multiplier": float(
                    self.formal_curriculum_initial_grace_multiplier
                ),
                "formal_npc_curriculum_enabled": bool(self.formal_npc_curriculum_enabled),
                "formal_npc_warmup_vehicles": int(self.formal_npc_warmup_vehicles),
                "formal_npc_curriculum_warmup_steps": int(
                    self.formal_npc_curriculum_warmup_steps
                ),
                "formal_curriculum_initial_throttle_cap": float(
                    self.formal_curriculum_initial_throttle_cap
                ),
                "formal_steer_saturation_throttle_cap": float(
                    self.formal_steer_saturation_throttle_cap
                ),
                "offroad_terminal_grace_steps": int(self.offroad_terminal_grace_steps),
                "solid_or_offroad_terminal_grace_steps": int(
                    self.solid_or_offroad_terminal_grace_steps
                ),
                "route_deviation_grace_steps": int(self.route_deviation_grace_steps),
                "idle_no_action_stuck": True,
                "stuck_terminal_grace_steps": int(self.stuck_terminal_grace_steps),
                "destination_distance_m": self.DESTINATION_SUCCESS_DISTANCE_M,
                "max_time_episode": int(self.max_time_episode),
            },
            "runtime_safety": {
                "cost_out_includes_solid_or_offroad_wheel": True,
                "wheel_boundary_detector": "physics_wheels_with_bbox_fallback",
                "lane_invasion_sensor": True,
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
                "formal_rl_actor_only": bool(self.formal_actor_only_control),
                "formal_pid_forbidden": bool(self.formal_pid_forbidden),
                "route_guided_pid_only_in_collection_mode": True,
                "force_route_guided_pid_guarded_by_collection_mode": True,
                "raw_action_input": "CarlaWrapper maps normalized agent action to raw env action space",
                "raw_executed_action_source": "vehicle_control_converted_to_env_action_space",
                "formal_rl_disable_anti_stall": bool(self.formal_rl_disable_anti_stall),
                "anti_stall_pid_free": bool(self.anti_stall_pid_free),
                "steer_safety_clamp": bool(self.steer_safety_clamp),
                "steer_safety_lateral_threshold": float(self.steer_safety_lateral_threshold),
                "steer_safety_yaw_threshold": float(self.steer_safety_yaw_threshold),
                "formal_max_steer": float(self.formal_max_steer),
                "formal_max_steer_control_delta": float(self.formal_max_steer_control_delta),
                "emergency_blocked_stuck_grace_steps": int(
                    self.emergency_blocked_stuck_grace_steps
                ),
                "adaptive_control_enabled": bool(self.adaptive_control_enabled),
                "adaptive_reference_npc_vehicles": int(self.adaptive_reference_npc_vehicles),
                "formal_actor_only_envelope": "action limits, steering rate limit, throttle/brake mutex",
                "adaptive_target_speed": "disabled unless adaptive_control_enabled is true",
                "adaptive_steer_limit": "disabled unless adaptive_control_enabled is true",
                "action_low": self.action_space.low.astype(float).tolist(),
                "action_high": self.action_space.high.astype(float).tolist(),
            },
        }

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
        adaptive_context = self._step_diagnostics_context(speed_mps)
        front_vehicle = front_vehicle or bool(adaptive_context["front_vehicle_blocked"])
        front_vehicle_distance = float(adaptive_context["front_vehicle_distance"])
        if not math.isfinite(front_vehicle_distance):
            front_vehicle_distance = 999.0
        formal_emergency_front_distance = float(self.formal_emergency_front_distance)
        if not math.isfinite(formal_emergency_front_distance):
            formal_emergency_front_distance = 999.0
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
            "requested_action_accel": float(self.requested_action[0]),
            "requested_action_steer": float(self.requested_action[1]),
            "smoothed_action_accel": float(self.current_action[0]),
            "smoothed_action_steer": float(self.current_action[1]),
            "executed_action": self.executed_action.astype(np.float32, copy=True),
            "executed_action_accel": float(self.executed_action[0]),
            "executed_action_steer": float(self.executed_action[1]),
            "control_throttle": float(self.applied_control[0]),
            "control_brake": float(self.applied_control[1]),
            "control_steer": float(self.applied_control[2]),
            "actor_raw_action": self.requested_action.astype(np.float32, copy=True),
            "final_control_action": self.applied_control.astype(np.float32, copy=True),
            "anti_stall_forced": bool(self.anti_stall_forced),
            "anti_stall_active": bool(self.anti_stall_active),
            "min_moving_forced": bool(self.min_moving_forced),
            "formal_emergency_blocked": bool(self.formal_emergency_blocked),
            "formal_emergency_distance": float(self.formal_emergency_distance),
            "formal_emergency_front_distance": formal_emergency_front_distance,
            "emergency_blocked_consecutive_steps": int(
                self.emergency_blocked_consecutive_steps
            ),
            "formal_throttle_cap": float(self.formal_throttle_cap),
            "throttle_before_envelope": float(self.throttle_before_envelope),
            "throttle_after_envelope": float(self.throttle_after_envelope),
            "steer_safety_clamped": bool(self.steer_safety_clamped),
            "steer_safety_speed_limited": bool(self.steer_safety_speed_limited),
            "formal_rl_disable_anti_stall": bool(self.formal_rl_disable_anti_stall),
            "formal_actor_only_control": bool(self.formal_actor_only_control),
            "formal_pid_forbidden": bool(self.formal_pid_forbidden),
            "anti_stall_pid_free": bool(self.anti_stall_pid_free),
            "formal_max_steer": float(self.formal_max_steer),
            "speed_mps": speed_mps,
            "target_speed_mps": float(adaptive_context["adaptive_target_speed"]),
            "adaptive_target_speed": float(adaptive_context["adaptive_target_speed"]),
            "nearby_npc_count": int(adaptive_context["nearby_npc_count"]),
            "front_vehicle_distance": front_vehicle_distance,
            "route_curvature": float(adaptive_context["route_curvature"]),
            "adaptive_steer_limit": float(adaptive_context["adaptive_steer_limit"]),
            "traffic_pressure": float(adaptive_context["traffic_pressure"]),
            "adaptive_throttle_cap": float(adaptive_context["adaptive_throttle_cap"]),
            "adaptive_safety_distance": float(adaptive_context["safety_distance"]),
            "spawned_npc_vehicles": int(adaptive_context["spawned_npc_vehicles"]),
            "requested_npc_vehicles": int(self.requested_npc_vehicles),
            "target_npc_vehicles": int(self.base_number_of_vehicles),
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
            "lane_invasion_solid_active": bool(
                self._last_lane_invasion_solid_active
            ),
            "boundary_violation_source": str(
                (self._last_boundary_violation or {}).get("source", "")
            ),
            "boundary_violation_wheel_index": int(
                (self._last_boundary_violation or {}).get("wheel_index", -1)
            ),
            "boundary_violation_marking": str(
                (self._last_boundary_violation or {}).get("marking", "")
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
            "route_progress_delta": float(self._last_route_progress_delta),
            "route_progress": float(self._last_route_progress),
            "yaw_error": yaw_error,
            "distance_to_destination": distance_to_destination,
            "local_waypoints": int(len(getattr(self, "local_waypoints", []) or [])),
            "route_target_index": int(self._last_route_guided_target_index),
        }
        if route_guided_used:
            info.update(self._last_route_guided_diagnostics)
        return info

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
        cost = {}

        # cost for collision
        cost["cost_collision"] = 0.0
        if self.collision_sensor is not None and len(self.collision_sensor.history) > 0:
            cost["cost_collision"] = self.COST_COLLISION_VALUE
            self.collision_sensor.history.clear()
        
        # cost for path tracking
        ego_x, ego_y = get_pos(self.ego)
        lat_dis ,w = get_lane_dis(self.local_waypoints, ego_x, ego_y)
        cost["cost_out"] = 0.0
        if (
            abs(lat_dis) > self.target_waypoint.lane_width * self.COST_OUT_LANE_WIDTH_MULTIPLIER
            or self._last_solid_or_offroad_active
        ):
            cost["cost_out"] = self.COST_OUT_VALUE
        
        # cost for velocity
        v = self.ego.get_velocity()
        lspeed = np.array([v.x, v.y])
        lspeed_lon = np.dot(lspeed, w)

        cost["cost_fast"] = 0.0
        if lspeed_lon > self.cost_desired_speed_mps:
            cost["cost_fast"] = self.COST_FAST_VALUE
        
        # cost for lateral acceleration
        cost["cost_lat"] = 0.0
        if abs(self.ego.get_control().steer) * lspeed_lon**2 > self.COST_LAT_ACCEL_THRESHOLD:
            cost["cost_lat"] = self.COST_LAT_VALUE

        # cost for steer
        cost["cost_steer"] = 0.0
        if self.ego.get_control().steer**2 > self.COST_STEER_SQUARED_THRESHOLD:
            cost["cost_steer"] = self.COST_STEER_VALUE

        cost['cost'] = sum(v for k, v in cost.items() if k.startswith('cost_'))

        return cost
