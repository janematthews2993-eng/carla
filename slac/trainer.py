import cv2
import copy
import csv
import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import torch
from collections import deque
from dataclasses import dataclass, replace
from datetime import timedelta
from time import sleep, time

import numpy as np
import pandas as pd
from tensorboardX import SummaryWriter
from tqdm import tqdm
from runtime_logging import current_run_logger
from slac.algo import (
    ACTOR_MODEL_FILE,
    CRITIC_MODEL_FILE,
    LATENT_MODEL_FILE,
    SAFETY_CRITIC_MODEL_FILE,
    _formal_actor_lr,
)
from slac.utils import sample_reproduction_sensors


FORMAL_RL_REWARD_COST_RUNTIME_OVERRIDE_CONTRACT_PATHS = frozenset(
    {
        "cost.action_smooth.steer_gain",
        "cost.action_smooth.delta_accel_gain",
        "cost.action_smooth.delta_steer_gain",
        "cost.action_smooth.formula",
        "cost.action_smooth.max_value",
        "cost.collision.value",
        "cost.fast.gain",
        "cost.fast.max_value",
        "cost.lane_margin.max_value",
        "cost.lat.max_value",
        "cost.near_collision.base",
        "cost.near_collision.gain",
        "cost.near_collision.formula",
        "cost.near_collision.max_value",
        "cost.near_collision.distance_m",
        "cost.near_collision.ttc_s",
        "cost.route_tracking.gain",
        "cost.route_tracking.max_value",
        "cost.steer.value",
        "cost.steer.steer_squared_threshold",
        "cost.stuck.trigger",
        "cost.stuck.value",
        "cost.terminal_out.value",
        "cost.yaw_error.gain",
        "cost.yaw_error.max_value",
        "reward.cost_clip",
        "reward.cost_penalty_weight",
        "reward.task_reward.clearance_alive.formula",
        "reward.task_reward.lane_center.formula",
        "reward.task_reward.no_progress_gate.formula",
        "reward.task_reward.no_progress_gate.progress_epsilon_m",
        "reward.task_reward.no_progress_gate.speed_threshold_mps",
        "reward.task_reward.no_progress_penalty",
        "reward.task_reward.no_progress_penalty.formula",
        "reward.task_reward.no_progress_penalty.weight",
        "reward.task_reward.no_progress_stall.formula",
        "reward.task_reward.no_progress_stall.weight",
        "reward.task_reward.route_progress.formula",
        "reward.task_reward.step",
        "reward.task_reward.yaw_align.formula",
        "reward.total_reward_clip",
        "terminal.formal_no_progress_stuck.grace_steps",
    }
)


class SlacObservation:
    """
    Observation for SLAC.
    """

    def __init__(self, state_shape, action_shape, num_sequences):
        self.state_shape = state_shape
        self.action_shape = action_shape
        self.num_sequences = num_sequences
        self._state = {}

    def reset_episode(self, state):
        self._state.clear()
        self._state['camera'] = deque(maxlen=self.num_sequences)
        self._state['lidar'] = deque(maxlen=self.num_sequences)
        self._state['birdeye'] = deque(maxlen=self.num_sequences)
        self._action = deque(maxlen=self.num_sequences - 1)
        for _ in range(self.num_sequences - 1):
            self._state['camera'].append(np.zeros(self.state_shape, dtype=np.uint8))
            self._state['lidar'].append(np.zeros(self.state_shape, dtype=np.uint8))
            self._state['birdeye'].append(np.zeros(self.state_shape, dtype=np.uint8))
            self._action.append(np.zeros(self.action_shape, dtype=np.float32))
        self._state['camera'].append(state['camera'])
        self._state['lidar'].append(state['lidar'])
        self._state['birdeye'].append(state['birdeye'])

    def append(self, state, action):
        self._state['camera'].append(state['camera'])
        self._state['lidar'].append(state['lidar'])
        self._state['birdeye'].append(state['birdeye'])
        self._action.append(action)

    @property
    def state(self):
        s = {
            'camera': np.array(self._state['camera'])[None, ...],
            'lidar': np.array(self._state['lidar'])[None, ...],
            'birdeye': np.array(self._state['birdeye'])[None, ...]}
        return s
    
    @property
    def last_state(self):
        s = {
            'camera': np.array(self._state['camera'][-1])[None, ...],
            'lidar': np.array(self._state['lidar'][-1])[None, ...],
            'birdeye': np.array(self._state['birdeye'][-1])[None, ...]}
        return s

    @property
    def action(self):
        return np.array(self._action).reshape(1, -1)

    @property
    def last_action(self):
        return np.array(self._action[-1])


@dataclass(frozen=True)
class TrainerSettings:
    seed: int = 0
    num_steps: int = 3 * 10 ** 6
    initial_collection_steps: int = 2 * 10 ** 4
    collection_curriculum_plan: object = None
    initial_learning_steps: int = 10 ** 4
    collect_with_policy: bool = False
    num_sequences: int = 8
    eval_interval: int = 10 ** 3
    num_eval_episodes: int = 3
    env_steps_per_train_step: int = 1
    action_repeat: int = 1
    train_steps_per_iter: int = 1
    total_reward_ema_window: int = 50
    show_opencv_display: bool = False
    show_formal_reward_window: bool = False
    resume_training: bool = True
    checkpoint_interval: int = 0
    checkpoint_keep: int = 5
    env_model_dir: str = "envmodel"
    env_model_source_dir: str = "envmodel"
    training_phase: str = "full"
    training_contract: object = None
    training_context: object = None
    console_progress_only: bool = False
    formal_initial_random_exploration_steps: int = 0
    formal_offline_warmup_updates: int = 0
    formal_bc_warmup_updates: int = 0
    formal_critic_warmup_updates: int = 0
    freeze_latent_during_formal_rl: bool = False
    formal_actor_health_guard_enabled: bool = False
    formal_actor_health_guard_window: int = 256
    formal_actor_health_guard_min_samples: int = 128
    formal_actor_health_guard_min_actor_updates: int = 16
    formal_actor_health_guard_bad_terminal_rate: float = 0.08
    formal_actor_health_guard_saturated_action_rate: float = 0.45
    formal_actor_health_guard_directional_bad_terminal_rate: float = 0.20
    formal_actor_health_guard_directional_turn_rate: float = 0.55
    formal_actor_health_guard_high_throttle_turn_rate: float = 0.35
    formal_actor_health_guard_cooldown_sac_steps: int = 768
    formal_actor_health_guard_recovery_update_bad_rate_limit: float = 0.95
    formal_policy_log_std_reset: object = None
    formal_policy_mean_reset: object = None
    formal_csv_flush_rows: int = 32
    formal_resource_monitor_interval_seconds: float = 10.0
    formal_failure_warning_interval_env_steps: int = 1000
    formal_failure_recovery_enabled: bool = False
    formal_failure_recovery_min_episodes: int = 30
    formal_failure_recovery_bad_rate_threshold: float = 1.0
    formal_failure_recovery_median_length_threshold: float = 0.0
    formal_failure_recovery_cooldown_env_steps: int = 0
    formal_failure_recovery_q_loss_multiplier: float = 1.0
    formal_failure_recovery_steer_limit_multiplier: float = 1.0
    formal_failure_recovery_accel_limit_multiplier: float = 1.0
    formal_failure_recovery_restore_actor: bool = False
    formal_update_burst_env_steps: int = 1
    formal_visual_pump_render: bool = True
    formal_visual_pump_max_fps: float = 12.0


class Trainer:
    """
    Trainer for SLAC.
    """

    def __init__(
        self,
        env,
        env_test,
        algo,
        log_dir,
        settings=None,
        **legacy_settings,
    ):
        settings = settings or TrainerSettings()
        if legacy_settings:
            settings = replace(settings, **legacy_settings)

        # Env to collect samples.
        self.env = env
        self.train_steps_per_iter = max(1, int(settings.train_steps_per_iter))
        # Env for evaluation.
        self.env_test = env_test

        np.random.seed(settings.seed)

        # Observations for training and evaluation.
        self.ob = SlacObservation(
            env.observation_space.shape,
            env.action_space.shape,
            settings.num_sequences,
        )
        self.ob_test = SlacObservation(
            env.observation_space.shape,
            env.action_space.shape,
            settings.num_sequences,
        )

        # Algorithm to learn.
        self.algo = algo

        # Log setting.
        self.log = {"step": [], "return": [], "cost": []}
        self.log_dir = log_dir
        self.summary_dir = os.path.join(log_dir, "summary")
        self.results_dir = os.path.join(log_dir, "results")
        self.model_root_dir = os.path.join(log_dir, "models")
        self.model_dir = os.path.join(self.model_root_dir, "latest")
        self.env_model_dir = settings.env_model_dir
        self.env_model_source_dir = settings.env_model_source_dir
        self.training_phase = settings.training_phase
        self.console_progress_only = settings.console_progress_only
        self.formal_initial_random_exploration_steps = max(
            0,
            int(settings.formal_initial_random_exploration_steps),
        )
        self.formal_offline_warmup_updates = max(
            0,
            int(settings.formal_offline_warmup_updates),
        )
        self.formal_bc_warmup_updates = max(
            0,
            int(settings.formal_bc_warmup_updates),
        )
        self.formal_critic_warmup_updates = max(
            0,
            int(settings.formal_critic_warmup_updates),
        )
        self.freeze_latent_during_formal_rl = bool(
            settings.freeze_latent_during_formal_rl
        )
        self.runtime_logger = current_run_logger()
        self.checkpoint_dir = os.path.join(log_dir, "checkpoints")
        self.checkpoint_archive_dir = os.path.join(self.checkpoint_dir, "archive")
        self.replay_buffer_dir = os.path.join(log_dir, "replay_buffer")
        self.replay_buffer_archive_dir = os.path.join(self.replay_buffer_dir, "archive")
        for path in (
            self.log_dir,
            self.summary_dir,
            self.results_dir,
            self.model_dir,
            self.env_model_dir,
            self.checkpoint_dir,
            self.checkpoint_archive_dir,
            self.replay_buffer_dir,
            self.replay_buffer_archive_dir,
        ):
            os.makedirs(path, exist_ok=True)
        self.csv_path = os.path.join(self.results_dir, "log.csv")
        self.formal_step_debug_path = os.path.join(
            self.results_dir,
            "formal_step_debug.csv",
        )
        self.formal_vehicle_monitor_path = os.path.join(
            self.results_dir,
            "formal_vehicle_monitor.csv",
        )
        self.formal_vehicle_anomaly_path = os.path.join(
            self.results_dir,
            "formal_vehicle_anomalies.csv",
        )
        self.formal_vehicle_snapshot_path = os.path.join(
            self.results_dir,
            "formal_vehicle_snapshots.ndjson",
        )
        self._csv_row_buffers = {}
        self._csv_buffer_flush_rows = max(1, int(settings.formal_csv_flush_rows))
        self._resource_monitor_interval_s = max(
            1.0,
            float(settings.formal_resource_monitor_interval_seconds),
        )
        self._last_resource_monitor_time = 0.0
        self._last_resource_cpu_clock = None
        self._last_resource_cpu_wall = None
        self._last_resource_snapshot = {}
        self._gpu_resource_lock = threading.Lock()
        self._gpu_resource_snapshot = {}
        self._gpu_resource_sample_inflight = False
        self._gpu_resource_last_request_time = 0.0
        self.progress_path = os.path.join(self.results_dir, "progress.json")
        self.checkpoint_path = os.path.join(self.checkpoint_dir, "latest.pt")
        self.replay_buffer_path = os.path.join(self.replay_buffer_dir, "latest.pt")
        self.training_contract_path = os.path.join(self.log_dir, "reward_cost_contract.json")
        self.training_context_path = os.path.join(self.log_dir, "training_context.json")
        self.training_context_diff_path = os.path.join(
            self.log_dir,
            "training_context_resume_diff.json",
        )
        self.training_contract = self._json_ready(settings.training_contract)
        self.training_contract_hash = self._validated_contract_hash(self.training_contract)
        self.training_context = self._json_ready(settings.training_context)
        self.writer = SummaryWriter(log_dir=self.summary_dir, flush_secs=60)
        self.algo.sample_dir = os.path.join(self.results_dir, "latent_samples")
        self._load_existing_log()

        # Other parameters.
        self.action_repeat = settings.action_repeat
        self._formal_scalar_interval_env_steps = max(int(self.action_repeat), 40)
        self.num_steps = settings.num_steps
        self.initial_collection_steps = settings.initial_collection_steps
        self.collection_curriculum_plan = self._json_ready(
            settings.collection_curriculum_plan or {}
        )
        self.collection_route_coverage_success_seen = False
        self.collection_route_coverage_extra_steps = 0
        self.collection_route_coverage_failed = False
        self.initial_learning_steps = settings.initial_learning_steps
        self.eval_interval = settings.eval_interval
        self.num_eval_episodes = settings.num_eval_episodes
        self.env_steps_per_train_step = max(1, int(settings.env_steps_per_train_step))
        self.formal_update_burst_env_steps = max(
            int(self.action_repeat),
            int(settings.formal_update_burst_env_steps),
        )
        self.collect_with_policy = settings.collect_with_policy
        self.show_opencv_display = settings.show_opencv_display
        self.show_formal_reward_window = settings.show_formal_reward_window
        self._require_display_for_requested_windows()
        self._formal_total_reward_history = []
        self.total_reward_ema_window = max(1, int(settings.total_reward_ema_window))
        self._formal_episode_window = deque(maxlen=self.total_reward_ema_window)
        self._total_reward_ema = None
        self._formal_action_window = deque(maxlen=500)
        self.formal_actor_health_guard_enabled = bool(
            settings.formal_actor_health_guard_enabled
        )
        self.formal_actor_health_guard_window = max(
            1,
            int(settings.formal_actor_health_guard_window),
        )
        self.formal_actor_health_guard_min_samples = max(
            1,
            int(settings.formal_actor_health_guard_min_samples),
        )
        self.formal_actor_health_guard_min_actor_updates = max(
            0,
            int(settings.formal_actor_health_guard_min_actor_updates),
        )
        self.formal_actor_health_guard_bad_terminal_rate = float(
            np.clip(settings.formal_actor_health_guard_bad_terminal_rate, 0.0, 1.0)
        )
        self.formal_actor_health_guard_saturated_action_rate = float(
            np.clip(
                settings.formal_actor_health_guard_saturated_action_rate,
                0.0,
                1.0,
            )
        )
        self.formal_actor_health_guard_directional_bad_terminal_rate = float(
            np.clip(
                settings.formal_actor_health_guard_directional_bad_terminal_rate,
                0.0,
                1.0,
            )
        )
        self.formal_actor_health_guard_directional_turn_rate = float(
            np.clip(
                settings.formal_actor_health_guard_directional_turn_rate,
                0.0,
                1.0,
            )
        )
        self.formal_actor_health_guard_high_throttle_turn_rate = float(
            np.clip(
                settings.formal_actor_health_guard_high_throttle_turn_rate,
                0.0,
                1.0,
            )
        )
        self.formal_actor_health_guard_cooldown_sac_steps = max(
            0,
            int(settings.formal_actor_health_guard_cooldown_sac_steps),
        )
        self.formal_actor_health_guard_recovery_update_bad_rate_limit = float(
            np.clip(
                settings.formal_actor_health_guard_recovery_update_bad_rate_limit,
                0.0,
                1.0,
            )
        )
        self.formal_policy_log_std_reset = settings.formal_policy_log_std_reset
        self.formal_policy_mean_reset = settings.formal_policy_mean_reset
        self._formal_actor_health_window = deque(
            maxlen=self.formal_actor_health_guard_window
        )
        self._formal_actor_guard_cooldown_until_sac = 0
        self._formal_actor_guard_last_reason = ""
        self._formal_actor_guard_last_metrics = {
            "bad_terminal_rate": 0.0,
            "saturated_action_rate": 0.0,
            "directional_turn_rate": 0.0,
            "high_throttle_rate": 0.0,
            "high_throttle_turn_rate": 0.0,
            "overspeed_rate": 0.0,
            "high_throttle_overspeed_rate": 0.0,
            "recovery_update_bad_rate_limit": (
                self.formal_actor_health_guard_recovery_update_bad_rate_limit
            ),
        }
        self._formal_actor_updates_applied = 0
        self._last_formal_failure_warning_step = -10**12
        self._last_formal_failure_warning_signature = None
        self._formal_failure_warning_interval_env_steps = max(
            1,
            int(settings.formal_failure_warning_interval_env_steps),
        )
        self._formal_failure_recovery_enabled = bool(
            settings.formal_failure_recovery_enabled
        )
        self._formal_failure_recovery_min_episodes = max(
            1,
            int(settings.formal_failure_recovery_min_episodes),
        )
        self._formal_failure_recovery_bad_rate_threshold = float(
            np.clip(
                settings.formal_failure_recovery_bad_rate_threshold,
                0.0,
                1.0,
            )
        )
        self._formal_failure_recovery_median_length_threshold = max(
            0.0,
            float(settings.formal_failure_recovery_median_length_threshold),
        )
        self._formal_failure_recovery_cooldown_env_steps = max(
            0,
            int(settings.formal_failure_recovery_cooldown_env_steps),
        )
        self._formal_failure_recovery_q_loss_multiplier = float(
            np.clip(settings.formal_failure_recovery_q_loss_multiplier, 0.0, 1.0)
        )
        self._formal_failure_recovery_steer_limit_multiplier = float(
            np.clip(
                settings.formal_failure_recovery_steer_limit_multiplier,
                0.0,
                1.0,
            )
        )
        self._formal_failure_recovery_accel_limit_multiplier = float(
            np.clip(
                settings.formal_failure_recovery_accel_limit_multiplier,
                0.0,
                1.0,
            )
        )
        self._formal_failure_recovery_restore_actor = bool(
            settings.formal_failure_recovery_restore_actor
        )
        self._formal_failure_recovery_until_env_step = -1
        self._formal_failure_recovery_reason = ""
        self._last_formal_failure_recovery_actor_restore_step = -1
        self._last_formal_failure_recovery_actor_restored = False
        self._last_formal_training_update_wall_time_s = 0.0
        self._formal_visual_pump_between_updates = True
        self._formal_visual_pump_render = bool(settings.formal_visual_pump_render)
        self._formal_visual_pump_min_interval_s = 1.0 / max(
            1.0,
            float(settings.formal_visual_pump_max_fps),
        )
        self._last_formal_visual_pump_render_time = 0.0
        self._formal_visual_pump_render_count = 0
        self._formal_reward_window_name = "Formal RL Total Reward"
        self._formal_reward_window_ready = False
        self._formal_reward_pygame_module = None
        self._formal_reward_pygame_display = None
        self._formal_reward_pygame_closed = False
        self._vehicle_monitor_state = {}
        self._vehicle_static_anomaly_steps = 100
        self._vehicle_repeat_anomaly_steps = 120
        self._vehicle_snapshot_interval_env_steps = 100
        self._formal_vehicle_monitor_fields = (
            "formal_env_step",
            "episode_index",
            "episode_step",
            "vehicle_count",
            "ego_count",
            "npc_count",
            "alive_count",
            "left_count",
            "right_count",
            "straight_count",
            "accelerating_count",
            "decelerating_count",
            "braking_count",
            "stopped_count",
            "static_vehicle_count",
            "repeated_control_vehicle_count",
            "min_front_ttc",
            "anomaly_count",
            "anomaly_vehicle_ids",
        )
        self._formal_vehicle_anomaly_fields = (
            "formal_env_step",
            "episode_index",
            "episode_step",
            "vehicle_id",
            "role",
            "type_id",
            "reason",
            "speed_mps",
            "turn_state",
            "speed_state",
            "static_steps",
            "repeated_control_steps",
            "ttc",
        )
        self.resume_training = settings.resume_training
        self.checkpoint_interval = settings.checkpoint_interval
        self.checkpoint_keep = max(1, settings.checkpoint_keep)

        # Time to start training.
        self.start_time = time()
        self._last_env_speed_time = self.start_time
        self._last_env_speed_step = 0
        self._last_console_progress_time = 0.0
        self._formal_env_model_reward_cost_override_allowed = False
        self._formal_step_debug_fields = (
            "formal_env_step",
            "episode_index",
            "episode_step",
            "terminal_reason",
            "route_guided_used",
            "actor_used",
            "formal_initial_random_exploration_active",
            "lateral_distance",
            "yaw_error",
            "speed_mps",
            "target_speed_mps",
            "max_allowed_speed_mps",
            "max_speed_violation",
            "max_speed_violation_mps",
            "raw_requested_action_accel",
            "raw_requested_action_steer",
            "raw_executed_action_accel",
            "raw_executed_action_steer",
            "policy_start_accel_floor",
            "policy_start_accel_floor_raw",
            "policy_start_accel_floor_applied",
            "control_throttle",
            "control_brake",
            "control_steer",
            "task_reward",
            "total_reward",
            "cost_penalty",
            "cost_diagnostic",
            "cost",
            "cost_stuck",
            "cost_terminal_out",
            "cost_collision",
            "cost_out",
            "cost_route_tracking",
            "cost_lane_margin",
            "cost_yaw_error",
            "cost_near_collision",
            "cost_action_smooth",
            "cost_boundary_warning",
            "cost_fast",
            "cost_lat",
            "cost_steer",
            "steer_safety_clamped",
            "anti_stall_forced",
            "anti_stall_active",
            "route_progress_delta",
            "route_progress",
            "route_deviation_distance",
            "adaptive_target_speed",
            "adaptive_steer_limit",
            "adaptive_throttle_cap",
            "adaptive_safety_distance",
            "traffic_pressure",
            "front_vehicle_distance",
            "front_ttc",
            "formal_emergency_blocked",
            "formal_emergency_distance",
            "formal_emergency_front_distance",
            "formal_actor_only_envelope_active",
            "formal_actor_only_throttle_cap",
            "formal_actor_only_brake_request",
            "formal_actor_only_envelope_reason",
            "policy_adaptive_envelope_active",
            "policy_adaptive_steer_limit",
            "policy_adaptive_throttle_cap",
            "policy_adaptive_route_error_pressure",
            "formal_static_control_reason",
            "ego_turn_state",
            "ego_speed_state",
            "ego_is_turning_left",
            "ego_is_turning_right",
            "ego_is_straight",
            "ego_is_accelerating",
            "ego_is_decelerating",
            "ego_is_braking",
            "ego_is_stopped",
            "ego_longitudinal_accel_mps2",
            "ego_yaw_rate_deg_s",
            "zero_throttle_rate",
            "empty_control_rate",
            "formal_start_yaw_alignment_enabled",
            "formal_start_yaw_alignment_applied",
            "formal_start_yaw_alignment_source",
            "formal_start_contract_yaw_deg",
            "formal_start_runtime_yaw_deg",
            "formal_start_yaw_delta_deg",
            "formal_start_route_yaw_deg",
            "formal_start_lane_yaw_deg",
            "formal_start_contract_x",
            "formal_start_contract_y",
            "formal_start_runtime_x",
            "formal_start_runtime_y",
            "formal_start_projection_distance_m",
            "formal_envmodel_reset_warmup",
            "reset_route_guided_used",
            "reset_warmup_ticks",
            "reset_initial_speed_mps",
            "reset_route_progress_post_warmup_m",
            "reset_route_deviation_post_warmup_m",
            "nearby_npc_count",
            "spawned_npc_vehicles",
            "requested_npc_vehicles",
            "target_npc_vehicles",
            "formal_throttle_cap",
            "route_target_index",
            "terminal",
            "policy_action_warmup_fraction",
            "policy_steer_limit",
            "policy_steer_limit_multiplier",
            "policy_accel_limit_multiplier",
            "policy_steer_limited",
            "policy_low_progress_context",
            "policy_throttle_limited",
            "policy_steer_for_throttle",
            "policy_turn_throttle_cap",
            "policy_start_accel_cap",
            "policy_unshaped_action_accel",
            "policy_unshaped_action_steer",
            "boundary_violation_source",
            "boundary_violation_wheel_index",
            "boundary_violation_marking",
            "boundary_violation_side",
            "boundary_lateral_offset_m",
            "boundary_lane_half_width_m",
            "wheel_offroad_active",
            "solid_boundary_active",
            "solid_line_touch_active",
            "solid_line_touch_margin_m",
            "lane_invasion_solid_active",
            "replay_buffer_samples",
            "formal_updates_this_step",
            "formal_train_steps_per_iter",
            "formal_update_interval_env_steps",
            "formal_actor_update_start_steps",
            "formal_actor_update_interval",
            "formal_critic_update_interval",
            "formal_latent_update_interval",
            "formal_actor_q_loss_start_scale",
            "formal_actor_q_loss_ramp_steps",
            "formal_actor_q_loss_scale",
            "formal_failure_recovery_active",
            "formal_failure_recovery_until_env_step",
            "formal_failure_recovery_reason",
            "formal_failure_recovery_q_loss_multiplier",
            "formal_failure_recovery_steer_limit_multiplier",
            "formal_failure_recovery_accel_limit_multiplier",
            "formal_failure_recovery_actor_restored_this_step",
            "formal_actor_updated_this_step",
            "formal_critic_updates_this_step",
            "formal_latent_updates_this_step",
            "formal_actor_health_guard_active",
            "formal_actor_health_guard_action_prior_active",
            "formal_actor_health_guard_reason",
            "formal_actor_health_bad_terminal_rate",
            "formal_actor_health_saturated_action_rate",
            "formal_actor_health_directional_turn_rate",
            "formal_actor_health_high_throttle_rate",
            "formal_actor_health_high_throttle_turn_rate",
            "formal_actor_health_overspeed_rate",
            "formal_actor_health_high_throttle_overspeed_rate",
            "formal_actor_health_episode_bad_rate",
            "formal_actor_health_episode_length_median",
            "formal_actor_health_recent_short_bad_rate",
            "formal_actor_health_recent_short_median_length",
            "formal_actor_health_cooldown_remaining_sac",
            "formal_actor_health_recovery_update_bad_rate_limit",
            "formal_policy_log_std_reset",
            "formal_policy_mean_reset_accel",
            "formal_policy_mean_reset_steer",
            "formal_training_update_wall_time_s",
            "formal_visual_pump_between_updates",
            "formal_visual_pump_render_enabled",
            "formal_visual_pump_max_fps",
            "formal_visual_pump_render_count",
            "pygame_render_mode",
            "pygame_publish_frame_count",
            "pygame_drop_frame_count",
            "pygame_visual_fps",
            "pygame_display_frame_count",
            "pygame_queue_size",
            "pygame_queue_maxsize",
            "pygame_process_alive",
            "cost_training_enabled",
            "learning_steps_sac",
            "formal_online_sac_updates",
            "learning_steps_latent",
            "env_step_wall_time_s",
            "env_steps_per_second",
            "high_level_steps_per_second",
            "cuda_device_index",
            "cuda_memory_allocated_mb",
            "cuda_memory_reserved_mb",
            "cuda_max_memory_allocated_mb",
            "process_cpu_percent_cores",
            "process_cpu_percent_total",
            "system_load_1m_percent",
            "torch_cpu_threads",
            "gpu_util_percent",
            "gpu_memory_util_percent",
            "gpu_memory_used_mb",
            "gpu_memory_total_mb",
            "gpu_power_draw_w",
            "gpu_power_limit_w",
            "actor_lr",
            "critic_lr",
            "safety_critic_lr",
            "alpha_lr",
            "lagrange_lr",
            "latent_lr",
            "loss_actor",
            "loss_actor_base",
            "loss_actor_prior",
            "loss_alpha",
            "stats_alpha",
            "stats_entropy",
            "loss_critic",
            "loss_latent_kld",
            "loss_latent_reward",
            "loss_latent_image",
            "loss_latent_cost",
        )
        self._validate_training_phase_boundaries()

    def _validate_training_phase_boundaries(self):
        if self.training_phase == "env_model":
            if self.formal_offline_warmup_updates != 0:
                raise RuntimeError("env_model 入口禁止配置正式 RL offline warmup。")
            if getattr(self, "formal_critic_warmup_updates", 0) != 0:
                raise RuntimeError("env_model 入口禁止配置正式 RL critic warmup。")
            return
        if self.training_phase == "formal_rl":
            if self.initial_collection_steps != 0:
                raise RuntimeError("formal_rl 入口禁止环境数据采集。")
            if self.initial_learning_steps != 0:
                raise RuntimeError("formal_rl 入口禁止环境模型预训练。")
            if self.collect_with_policy:
                raise RuntimeError("formal_rl 入口禁止环境采集策略。")
            formal_random_steps = int(
                getattr(self, "formal_initial_random_exploration_steps", 0)
            )
            if formal_random_steps < 0:
                raise RuntimeError("formal_rl 初始随机探索步数不能为负。")
            num_steps = int(getattr(self, "num_steps", formal_random_steps))
            if formal_random_steps > num_steps:
                raise RuntimeError("formal_rl 初始随机探索步数不能超过总训练步数。")
            if self.formal_offline_warmup_updates != 0:
                raise RuntimeError("formal_rl 入口禁止 offline warmup。")
            if self.formal_bc_warmup_updates < 0:
                raise RuntimeError("formal_rl BC warmup 不能为负。")
            if self.formal_critic_warmup_updates < 0:
                raise RuntimeError("formal_rl critic warmup 不能为负。")
            if self.formal_bc_warmup_updates > num_steps:
                raise RuntimeError("formal_rl BC warmup 不能超过总训练步数。")
            if self.formal_critic_warmup_updates > num_steps:
                raise RuntimeError("formal_rl critic warmup 不能超过总训练步数。")

    def _require_display_for_requested_windows(self):
        if os.name == "nt":
            return
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            requested = []
            if self.show_opencv_display:
                requested.append("OpenCV Playback")
            if self.show_formal_reward_window:
                requested.append("Formal RL Total Reward")
            if requested:
                raise RuntimeError(
                    "窗口显示已在 envparameter.py 开启，但当前进程没有 DISPLAY/WAYLAND_DISPLAY："
                    f"{requested}"
                )

    def _set_collection_mode(self, enabled):
        if hasattr(self.env, "set_collection_mode"):
            self.env.set_collection_mode(enabled)
        if self.env_test is not self.env and hasattr(self.env_test, "set_collection_mode"):
            self.env_test.set_collection_mode(enabled)

    def _set_collection_progress(self, step, total_steps):
        if hasattr(self.env, "set_collection_progress"):
            self.env.set_collection_progress(step, total_steps)
        if self.env_test is not self.env and hasattr(self.env_test, "set_collection_progress"):
            self.env_test.set_collection_progress(step, total_steps)

    def _collection_plan_value(self, key, default=0):
        try:
            return self.collection_curriculum_plan.get(key, default)
        except AttributeError:
            return default

    def _collection_coverage_required(self):
        return bool(self._collection_plan_value("route_coverage_required", False))

    def _collection_max_extra_strict_steps(self):
        return max(0, int(self._collection_plan_value("max_extra_strict_steps", 0)))

    @staticmethod
    def _strict_route_success_info(info):
        if str(info.get("terminal_reason", "")) != "success":
            return False
        return bool(
            info.get("collection_strict_route_active", False)
            or str(info.get("collection_phase", "")) == "strict_route"
        )

    def _set_formal_curriculum_step(self, total_steps):
        if hasattr(self.env, "set_formal_curriculum_step"):
            self.env.set_formal_curriculum_step(total_steps)
        if self.env_test is not self.env and hasattr(self.env_test, "set_formal_curriculum_step"):
            self.env_test.set_formal_curriculum_step(total_steps)

    def _formal_train_update_count(self, previous_step_env, step_env, formal_random_active):
        if formal_random_active:
            return 0
        interval = max(1, int(self.env_steps_per_train_step))
        train_steps_per_iter = max(1, int(self.train_steps_per_iter))
        random_steps = max(0, int(self.formal_initial_random_exploration_steps))
        previous_post_random = max(0, int(previous_step_env) - random_steps)
        current_post_random = max(0, int(step_env) - random_steps)
        crossed_intervals = (current_post_random // interval) - (
            previous_post_random // interval
        )
        return max(0, int(crossed_intervals)) * train_steps_per_iter

    def _formal_random_replay_boundary_update_count(self, previous_step_env, formal_random_active):
        del previous_step_env, formal_random_active
        return 0

    @staticmethod
    def _optimizer_has_stepped(optimizer):
        if optimizer is None:
            return True
        if bool(getattr(optimizer, "_opt_called", False)):
            return True
        return bool(getattr(optimizer, "state", None))

    @classmethod
    def _scheduler_ready_to_step(cls, scheduler):
        return cls._optimizer_has_stepped(getattr(scheduler, "optimizer", None))

    def _should_update_formal_latent(self):
        interval = max(
            1,
            int(getattr(self.algo, "formal_latent_update_interval", 1)),
        )
        sac_step = int(getattr(self.algo, "learning_steps_sac", 0))
        return sac_step % interval == 0

    def _run_formal_training_updates(self, t, updates, update_actor=True):
        updates = max(0, int(updates))
        if updates <= 0:
            self._last_formal_critic_updates_this_step = 0
            self._last_formal_latent_updates_this_step = 0
            self._last_formal_training_update_wall_time_s = 0.0
            return 0
        replay_samples = self._current_replay_samples()
        batch_size_sac = int(getattr(self.algo, "batch_size_sac", 0))
        required_samples = max(batch_size_sac, 1)
        if replay_samples < required_samples:
            self._last_formal_critic_updates_this_step = 0
            self._last_formal_latent_updates_this_step = 0
            self._last_formal_training_update_wall_time_s = 0.0
            return 0
        self.algo.update_lag(t, self.writer)
        update_sac = self.algo.update_sac
        if not update_actor:
            update_sac = getattr(self.algo, "update_critics_only", update_sac)
        completed = 0
        critic_updates = 0
        latent_updates = 0
        update_start = time()
        for _ in range(updates):
            if (
                not self.freeze_latent_during_formal_rl
                and self._should_update_formal_latent()
            ):
                self.algo.update_latent(self.writer)
                latent_updates += 1
                self._pump_visualization_events(render_if_due=True)
            update_sac(self.writer)
            if bool(getattr(self.algo, "last_critic_update_applied", False)):
                critic_updates += 1
            if bool(getattr(self.algo, "last_actor_update_applied", False)):
                self._formal_actor_updates_applied = (
                    int(getattr(self, "_formal_actor_updates_applied", 0)) + 1
                )
            self._pump_visualization_events(render_if_due=True)
            completed += 1
        self._last_formal_critic_updates_this_step = int(critic_updates)
        self._last_formal_latent_updates_this_step = int(latent_updates)
        self._last_formal_training_update_wall_time_s = float(time() - update_start)
        return completed

    def _pump_visualization_events(self, render_if_due=False):
        if not bool(getattr(self, "_formal_visual_pump_between_updates", True)):
            return
        display_manager = getattr(getattr(self, "env", None), "display_manager", None)
        if display_manager is not None:
            try:
                if display_manager.render_enabled():
                    import pygame

                    pygame.event.pump()
                    if (
                        render_if_due
                        and bool(getattr(self, "_formal_visual_pump_render", True))
                    ):
                        now = time()
                        min_interval = float(
                            getattr(self, "_formal_visual_pump_min_interval_s", 0.0)
                        )
                        if (
                            now
                            - float(
                                getattr(
                                    self,
                                    "_last_formal_visual_pump_render_time",
                                    0.0,
                                )
                            )
                            >= min_interval
                        ):
                            display_manager.render()
                            self._last_formal_visual_pump_render_time = now
                            self._formal_visual_pump_render_count = int(
                                getattr(self, "_formal_visual_pump_render_count", 0)
                            ) + 1
            except Exception:
                pass
    @staticmethod
    def _formal_info_float(info, name, default=0.0):
        try:
            return float(info.get(name, default))
        except (AttributeError, TypeError, ValueError):
            return float(default)

    def _update_formal_actor_health(self, info):
        if not bool(
            getattr(self, "formal_actor_health_guard_enabled", False)
        ) or not isinstance(info, dict):
            return
        terminal_reason = str(info.get("terminal_reason", "") or "")
        bad_terminal_reasons = {
            "collision",
            "off_drivable_road",
            "route_deviation",
            "solid_line_touch",
            "solid_or_offroad_route_deviation",
            "solid_or_offroad_wheel",
            "low_progress_stuck",
            "actor_brake_no_progress_stuck",
            "idle_no_action_stuck",
        }
        bad_terminal = bool(
            terminal_reason in bad_terminal_reasons
            or info.get("is_collision", False)
            or info.get("is_offroad", False)
            or info.get("route_deviation", False)
            or info.get("solid_or_offroad_wheel", False)
        )
        throttle = self._formal_info_float(info, "control_throttle")
        raw_accel = max(
            self._formal_info_float(info, "raw_executed_action_accel"),
            self._formal_info_float(info, "raw_requested_action_accel"),
            self._formal_info_float(info, "requested_action_accel"),
            self._formal_info_float(info, "policy_unshaped_action_accel"),
        )
        steer_candidates = (
            self._formal_info_float(info, "control_steer"),
            self._formal_info_float(info, "raw_executed_action_steer"),
            self._formal_info_float(info, "raw_requested_action_steer"),
            self._formal_info_float(info, "requested_action_steer"),
            self._formal_info_float(info, "policy_unshaped_action_steer"),
        )
        signed_steer = max(steer_candidates, key=lambda value: abs(float(value)))
        steer = abs(signed_steer)
        progress_delta = self._formal_info_float(info, "route_progress_delta")
        speed_mps = self._formal_info_float(info, "speed_mps")
        policy_steer_limit = abs(self._formal_info_float(info, "policy_steer_limit"))
        if policy_steer_limit <= 0.0:
            policy_steer_limit = abs(
                float(getattr(self.algo, "formal_steer_limit", 1.0))
            )
        turn_threshold = max(0.08, min(0.35, 0.50 * policy_steer_limit))
        max_forward_accel = 3.0
        try:
            env = getattr(self, "env", None)
            action_high = np.asarray(getattr(env, "high", []), dtype=float)
            if action_high.size:
                max_forward_accel = max(1.0, float(action_high.reshape(-1)[0]))
        except (TypeError, ValueError):
            max_forward_accel = 3.0
        high_raw_accel = raw_accel >= 0.80 * max_forward_accel
        saturation_steer_threshold = max(0.10, min(0.70, 0.90 * turn_threshold))
        saturated_action = throttle >= 0.65 and steer >= saturation_steer_threshold
        high_throttle = throttle >= 0.65 or high_raw_accel
        left_turn = signed_steer <= -turn_threshold
        right_turn = signed_steer >= turn_threshold
        large_turn = left_turn or right_turn
        high_throttle_turn = high_throttle and (left_turn or right_turn)
        cost_breakdown = info.get("formal_cost_breakdown", {})
        cost_fast = (
            self._formal_info_float(cost_breakdown, "cost_fast")
            if isinstance(cost_breakdown, dict)
            else 0.0
        )
        target_speed_mps = self._formal_info_float(info, "target_speed_mps")
        speed_margin_mps = max(0.25, 0.05 * target_speed_mps)
        overspeed = bool(
            cost_fast > 1e-6
            or (
                target_speed_mps > 0.0
                and speed_mps >= target_speed_mps + speed_margin_mps
            )
        )
        no_progress_terminal = terminal_reason in {
            "low_progress_stuck",
            "actor_brake_no_progress_stuck",
            "idle_no_action_stuck",
        }
        low_progress = no_progress_terminal or (
            progress_delta <= 0.08 and speed_mps <= 1.20
        )
        health_window = getattr(self, "_formal_actor_health_window", None)
        if health_window is None:
            return
        health_window.append(
            {
                "bad_terminal": float(bad_terminal),
                "terminal": float(bool(terminal_reason)),
                "saturated_action": float(saturated_action),
                "large_turn": float(large_turn),
                "left_turn": float(left_turn),
                "right_turn": float(right_turn),
                "high_throttle": float(high_throttle),
                "turn_threshold": float(turn_threshold),
                "high_throttle_left_turn": float(high_throttle and left_turn),
                "high_throttle_right_turn": float(high_throttle and right_turn),
                "high_throttle_turn": float(high_throttle_turn),
                "overspeed": float(overspeed),
                "high_throttle_overspeed": float(high_throttle and overspeed),
                "low_progress": float(low_progress),
            }
        )

    def _formal_actor_health_guard_state(self):
        if not bool(getattr(self, "formal_actor_health_guard_enabled", False)):
            return True, False, ""
        sac_step = int(getattr(self.algo, "learning_steps_sac", 0))
        cooldown_remaining = max(
            0,
            int(getattr(self, "_formal_actor_guard_cooldown_until_sac", 0))
            - sac_step,
        )
        if cooldown_remaining > 0:
            allow_actor_updates = bool(
                getattr(self, "_formal_actor_guard_allow_actor_updates", False)
            )
            return (
                allow_actor_updates,
                True,
                getattr(self, "_formal_actor_guard_last_reason", ""),
            )
        self._formal_actor_guard_allow_actor_updates = False
        actor_updates_applied = int(getattr(self, "_formal_actor_updates_applied", 0))
        window = list(getattr(self, "_formal_actor_health_window", ()))
        min_samples = min(
            int(getattr(self, "formal_actor_health_guard_min_samples", 1)),
            int(getattr(self, "formal_actor_health_guard_window", 1)),
        )
        window_ready = len(window) >= min_samples
        terminal_rows = [row for row in window if row.get("terminal", 0.0) > 0.0]
        bad_terminal_rate = (
            float(np.mean([row["bad_terminal"] for row in terminal_rows]))
            if terminal_rows
            else 0.0
        )
        saturated_action_rate = (
            float(np.mean([row["saturated_action"] for row in window]))
            if window
            else 0.0
        )
        left_turn_rate = (
            float(np.mean([row["left_turn"] for row in window])) if window else 0.0
        )
        right_turn_rate = (
            float(np.mean([row["right_turn"] for row in window])) if window else 0.0
        )
        large_turn_rate = (
            float(np.mean([row["large_turn"] for row in window])) if window else 0.0
        )
        directional_turn_rate = max(left_turn_rate, right_turn_rate)
        high_throttle_rate = (
            float(np.mean([row.get("high_throttle", 0.0) for row in window]))
            if window
            else 0.0
        )
        high_throttle_left_turn_rate = (
            float(
                np.mean(
                    [row.get("high_throttle_left_turn", 0.0) for row in window]
                )
            )
            if window
            else 0.0
        )
        high_throttle_right_turn_rate = (
            float(
                np.mean(
                    [row.get("high_throttle_right_turn", 0.0) for row in window]
                )
            )
            if window
            else 0.0
        )
        high_throttle_turn_rate = max(
            high_throttle_left_turn_rate,
            high_throttle_right_turn_rate,
        )
        overspeed_rate = (
            float(np.mean([row.get("overspeed", 0.0) for row in window]))
            if window
            else 0.0
        )
        high_throttle_overspeed_rate = float(
            np.mean([row.get("high_throttle_overspeed", 0.0) for row in window])
        ) if window else 0.0
        low_progress_rate = (
            float(np.mean([row["low_progress"] for row in window]))
            if window
            else 0.0
        )
        recent_episodes = list(getattr(self, "_formal_episode_window", ()))
        episode_bad_rate = 0.0
        episode_length_median = float("inf")
        latest_episode_length = float("inf")
        recent_short_bad_rate = 0.0
        recent_short_median_length = float("inf")

        def _episode_bad(item):
            terminal_reason = str(item.get("terminal_reason") or "")
            no_progress_terminal = terminal_reason in {
                "low_progress_stuck",
                "actor_brake_no_progress_stuck",
                "idle_no_action_stuck",
            }
            return max(
                item.get("offroad", 0.0),
                item.get("collision", 0.0),
                item.get("solid", 0.0),
                item.get("route_deviation", 0.0),
                item.get("stuck", 0.0),
                item.get("idle_no_action_stuck", 0.0),
                item.get("low_progress", 0.0),
                float(no_progress_terminal),
            )

        if recent_episodes:
            latest_episode_length = float(recent_episodes[-1]["length"])
        recent_episodes_30 = recent_episodes[-30:]
        if len(recent_episodes_30) >= 30:
            episode_bad_rate = float(
                np.mean([_episode_bad(item) for item in recent_episodes_30])
            )
            episode_length_median = float(
                np.median([item["length"] for item in recent_episodes_30])
            )
        recent_short_episodes = recent_episodes[-8:]
        if len(recent_short_episodes) >= 6:
            recent_short_bad_rate = float(
                np.mean([_episode_bad(item) for item in recent_short_episodes])
            )
            recent_short_median_length = float(
                np.median([item["length"] for item in recent_short_episodes])
            )
        self._formal_actor_guard_last_metrics = {
            "bad_terminal_rate": bad_terminal_rate,
            "saturated_action_rate": saturated_action_rate,
            "large_turn_rate": large_turn_rate,
            "directional_turn_rate": directional_turn_rate,
            "high_throttle_rate": high_throttle_rate,
            "high_throttle_turn_rate": high_throttle_turn_rate,
            "overspeed_rate": overspeed_rate,
            "high_throttle_overspeed_rate": high_throttle_overspeed_rate,
            "low_progress_rate": low_progress_rate,
            "episode_bad_rate": episode_bad_rate,
            "episode_length_median": episode_length_median,
            "latest_episode_length": latest_episode_length,
            "recent_short_bad_rate": recent_short_bad_rate,
            "recent_short_median_length": recent_short_median_length,
        }
        min_actor_updates_required = int(
            getattr(self, "formal_actor_health_guard_min_actor_updates", 0)
        )
        saturated_rate_threshold = float(
            getattr(self, "formal_actor_health_guard_saturated_action_rate", 1.0)
        )
        high_throttle_threshold = float(
            getattr(self, "formal_actor_health_guard_high_throttle_turn_rate", 1.0)
        )
        directional_bad_threshold = float(
            getattr(
                self,
                "formal_actor_health_guard_directional_bad_terminal_rate",
                1.0,
            )
        )
        directional_turn_threshold = float(
            getattr(
                self,
                "formal_actor_health_guard_directional_turn_rate",
                1.0,
            )
        )
        early_short_samples = max(16, min(64, min_samples))
        early_short_failure_pattern_ready = (
            len(recent_short_episodes) >= 6
            and recent_short_bad_rate >= 0.75
            and recent_short_median_length <= 35.0
        )
        early_short_action_ready = (
            len(window) >= early_short_samples
            and early_short_failure_pattern_ready
            and (
                saturated_action_rate >= saturated_rate_threshold
                or high_throttle_rate >= high_throttle_threshold
                or large_turn_rate >= directional_turn_threshold
                or directional_turn_rate >= directional_turn_threshold
                or low_progress_rate >= 0.95
            )
        )
        if (
            actor_updates_applied < min_actor_updates_required
            and not early_short_action_ready
        ):
            return True, False, ""
        saturated_collapse = (
            window_ready
            and bad_terminal_rate
            >= float(getattr(self, "formal_actor_health_guard_bad_terminal_rate", 1.0))
            and saturated_action_rate
            >= saturated_rate_threshold
        )
        high_throttle_overspeed_collapse = (
            window_ready
            and bad_terminal_rate
            >= float(getattr(self, "formal_actor_health_guard_bad_terminal_rate", 1.0))
            and high_throttle_rate >= high_throttle_threshold
            and high_throttle_overspeed_rate >= min(0.25, high_throttle_threshold)
        )
        directional_collapse = (
            window_ready
            and directional_bad_threshold < 1.0
            and directional_turn_threshold < 1.0
            and bad_terminal_rate >= directional_bad_threshold
            and directional_turn_rate >= directional_turn_threshold
            and high_throttle_turn_rate
            >= high_throttle_threshold
        )
        action_collapse_signal = (
            saturated_collapse
            or high_throttle_overspeed_collapse
            or directional_collapse
        )
        low_progress_collapse = (
            window_ready
            and bad_terminal_rate
            >= float(getattr(self, "formal_actor_health_guard_bad_terminal_rate", 1.0))
            and low_progress_rate >= 0.95
        )
        episode_failure_collapse = (
            action_collapse_signal
            and episode_bad_rate >= 0.95
            and episode_length_median <= 60.0
            and latest_episode_length <= 60.0
        )
        recent_short_failure_collapse = (
            action_collapse_signal
            and recent_short_bad_rate >= 0.75
            and recent_short_median_length <= 35.0
        )
        early_short_action_signal = (
            early_short_action_ready
        )
        recent_short_directional_collapse = (
            recent_short_bad_rate >= 0.75
            and recent_short_median_length <= 35.0
            and directional_turn_rate
            >= float(
                getattr(
                    self,
                    "formal_actor_health_guard_directional_turn_rate",
                    1.0,
                )
            )
        )
        recent_short_large_turn_collapse = (
            recent_short_bad_rate >= 0.75
            and recent_short_median_length <= 35.0
            and large_turn_rate
            >= float(
                getattr(
                    self,
                    "formal_actor_health_guard_directional_turn_rate",
                    1.0,
                )
            )
        )
        recent_short_high_throttle_collapse = (
            recent_short_bad_rate >= 0.75
            and recent_short_median_length <= 35.0
            and high_throttle_rate >= high_throttle_threshold
        )
        short_bad_episode_pattern = (
            episode_bad_rate >= 0.95
            and episode_length_median <= 60.0
            and latest_episode_length <= 60.0
        )
        recent_short_failure_pattern = (
            recent_short_bad_rate >= 0.75
            and recent_short_median_length <= 35.0
        )
        early_short_bad_episode_pattern = (
            len(recent_short_episodes) >= 6
            and recent_short_bad_rate >= 0.95
            and recent_short_median_length <= 16.0
        )
        recovery_prior_pattern = (
            len(recent_short_episodes) >= 6
            and recent_short_bad_rate >= 0.75
            and recent_short_median_length <= 45.0
            and latest_episode_length <= 80.0
        ) or short_bad_episode_pattern
        if (
            saturated_collapse
            or high_throttle_overspeed_collapse
            or directional_collapse
            or low_progress_collapse
            or episode_failure_collapse
            or recent_short_failure_collapse
            or recent_short_directional_collapse
            or recent_short_large_turn_collapse
            or recent_short_high_throttle_collapse
            or early_short_action_signal
            or recovery_prior_pattern
        ):
            if directional_collapse:
                reason_prefix = "bad_terminal_and_directional_turn_rates"
            elif saturated_collapse:
                reason_prefix = "bad_terminal_and_saturated_action_rates"
            elif high_throttle_overspeed_collapse:
                reason_prefix = "bad_terminal_and_high_throttle_overspeed_rates"
            elif episode_failure_collapse:
                reason_prefix = "bad_episode_rate_and_action_collapse"
            elif low_progress_collapse:
                reason_prefix = "low_progress_action_collapse"
            elif recent_short_failure_collapse:
                reason_prefix = "recent_short_failure_action_collapse"
            elif recent_short_directional_collapse:
                reason_prefix = "recent_short_failure_directional_turn"
            elif recent_short_high_throttle_collapse:
                reason_prefix = "recent_short_failure_high_throttle"
            elif recent_short_large_turn_collapse:
                reason_prefix = "recent_short_failure_large_turn"
            elif early_short_action_signal:
                reason_prefix = "early_short_failure_action_collapse"
            elif recovery_prior_pattern:
                reason_prefix = "recent_short_failure_recovery_prior"
            else:
                reason_prefix = "recent_short_failure_large_turn"
            reason = (
                f"{reason_prefix} "
                f"bad_terminal_rate={bad_terminal_rate:.3f} "
                f"saturated_action_rate={saturated_action_rate:.3f} "
                f"large_turn_rate={large_turn_rate:.3f} "
                f"directional_turn_rate={directional_turn_rate:.3f} "
                f"high_throttle_rate={high_throttle_rate:.3f} "
                f"high_throttle_turn_rate={high_throttle_turn_rate:.3f} "
                f"overspeed_rate={overspeed_rate:.3f} "
                f"high_throttle_overspeed_rate={high_throttle_overspeed_rate:.3f} "
                f"low_progress_rate={low_progress_rate:.3f} "
                f"action_collapse_signal={float(action_collapse_signal):.1f} "
                f"short_bad_episode_pattern={float(short_bad_episode_pattern):.1f} "
                f"recent_short_failure_pattern={float(recent_short_failure_pattern):.1f} "
                f"early_short_bad_episode_pattern={float(early_short_bad_episode_pattern):.1f} "
                f"episode_bad_rate={episode_bad_rate:.3f} "
                f"episode_length_median={episode_length_median:.1f} "
                f"latest_episode_length={latest_episode_length:.1f} "
                f"recent_short_bad_rate={recent_short_bad_rate:.3f} "
                f"recent_short_median_length={recent_short_median_length:.1f} "
                f"window_samples={len(window)} "
                f"terminal_events={len(terminal_rows)}"
            )
            cooldown_steps = int(
                getattr(self, "formal_actor_health_guard_cooldown_sac_steps", 0)
            )
            recovery_update_bad_rate_limit = float(
                getattr(
                    self,
                    "formal_actor_health_guard_recovery_update_bad_rate_limit",
                    0.95,
                )
            )
            allow_actor_updates_during_guard = (
                reason_prefix == "recent_short_failure_recovery_prior"
                and recent_short_bad_rate <= recovery_update_bad_rate_limit
            )
            self._formal_actor_guard_last_reason = reason
            self._formal_actor_guard_allow_actor_updates = (
                allow_actor_updates_during_guard
            )
            self._formal_actor_guard_cooldown_until_sac = (
                sac_step
                + cooldown_steps
            )
            self._restore_formal_actor_recovery_state(reason)
            self._runtime_event(
                "formal_actor_health_guard_cooldown",
                {
                    "learning_steps_sac": sac_step,
                    "actor_updates_applied": int(self._formal_actor_updates_applied),
                    "bad_terminal_rate": bad_terminal_rate,
                    "saturated_action_rate": saturated_action_rate,
                    "large_turn_rate": large_turn_rate,
                    "directional_turn_rate": directional_turn_rate,
                    "high_throttle_rate": high_throttle_rate,
                    "high_throttle_turn_rate": high_throttle_turn_rate,
                    "overspeed_rate": overspeed_rate,
                    "high_throttle_overspeed_rate": high_throttle_overspeed_rate,
                    "low_progress_rate": low_progress_rate,
                    "episode_bad_rate": episode_bad_rate,
                    "episode_length_median": episode_length_median,
                    "latest_episode_length": latest_episode_length,
                    "recent_short_bad_rate": recent_short_bad_rate,
                    "recent_short_median_length": recent_short_median_length,
                    "recovery_update_bad_rate_limit": recovery_update_bad_rate_limit,
                    "cooldown_sac_steps": cooldown_steps,
                    "allow_actor_updates": float(
                        allow_actor_updates_during_guard
                    ),
                },
            )
            return allow_actor_updates_during_guard, True, reason
        return True, False, ""

    def _formal_actor_health_guard_info(self):
        sac_step = int(getattr(self.algo, "learning_steps_sac", 0))
        cooldown_remaining = max(
            0,
            int(getattr(self, "_formal_actor_guard_cooldown_until_sac", 0))
            - sac_step,
        )
        metrics = dict(getattr(self, "_formal_actor_guard_last_metrics", {}))
        return {
            "formal_actor_health_guard_active": bool(cooldown_remaining > 0),
            "formal_actor_health_guard_reason": getattr(
                self,
                "_formal_actor_guard_last_reason",
                "",
            )
            if cooldown_remaining > 0
            else "",
            "formal_actor_health_bad_terminal_rate": float(
                metrics.get("bad_terminal_rate", 0.0)
            ),
            "formal_actor_health_saturated_action_rate": float(
                metrics.get("saturated_action_rate", 0.0)
            ),
            "formal_actor_health_directional_turn_rate": float(
                metrics.get("directional_turn_rate", 0.0)
            ),
            "formal_actor_health_high_throttle_rate": float(
                metrics.get("high_throttle_rate", 0.0)
            ),
            "formal_actor_health_high_throttle_turn_rate": float(
                metrics.get("high_throttle_turn_rate", 0.0)
            ),
            "formal_actor_health_overspeed_rate": float(
                metrics.get("overspeed_rate", 0.0)
            ),
            "formal_actor_health_high_throttle_overspeed_rate": float(
                metrics.get("high_throttle_overspeed_rate", 0.0)
            ),
            "formal_actor_health_episode_bad_rate": float(
                metrics.get("episode_bad_rate", 0.0)
            ),
            "formal_actor_health_episode_length_median": float(
                metrics.get("episode_length_median", 0.0)
            ),
            "formal_actor_health_recent_short_bad_rate": float(
                metrics.get("recent_short_bad_rate", 0.0)
            ),
            "formal_actor_health_recent_short_median_length": float(
                metrics.get("recent_short_median_length", 0.0)
            ),
            "formal_actor_health_cooldown_remaining_sac": int(cooldown_remaining),
            "formal_actor_health_recovery_update_bad_rate_limit": float(
                getattr(
                    self,
                    "formal_actor_health_guard_recovery_update_bad_rate_limit",
                    0.95,
                )
            ),
        }

    def _optimizer_lr(self, optimizer_name):
        optimizer = getattr(self.algo, optimizer_name, None)
        try:
            return float(optimizer.param_groups[0]["lr"])
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _parse_nvidia_smi_metrics(output):
        values = [item.strip() for item in str(output).split(",")]
        if len(values) < 6:
            return {}
        keys = (
            "gpu_util_percent",
            "gpu_memory_util_percent",
            "gpu_memory_used_mb",
            "gpu_memory_total_mb",
            "gpu_power_draw_w",
            "gpu_power_limit_w",
        )
        metrics = {}
        for key, value in zip(keys, values):
            try:
                metrics[key] = float(value)
            except (TypeError, ValueError):
                continue
        return metrics

    def _collect_gpu_resource_snapshot(self):
        self._ensure_gpu_resource_monitor_state()
        snapshot = {}
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if result.returncode == 0:
                snapshot.update(self._parse_nvidia_smi_metrics(result.stdout.strip()))
            else:
                snapshot["resource_monitor_error"] = str(result.stderr).strip()[:160]
        except Exception as exc:
            snapshot["resource_monitor_error"] = str(exc)[:160]
        with self._gpu_resource_lock:
            self._gpu_resource_snapshot = dict(snapshot)
            self._gpu_resource_sample_inflight = False

    def _ensure_gpu_resource_monitor_state(self):
        if not hasattr(self, "_gpu_resource_lock"):
            self._gpu_resource_lock = threading.Lock()
        if not hasattr(self, "_gpu_resource_snapshot"):
            self._gpu_resource_snapshot = {}
        if not hasattr(self, "_gpu_resource_sample_inflight"):
            self._gpu_resource_sample_inflight = False
        if not hasattr(self, "_gpu_resource_last_request_time"):
            self._gpu_resource_last_request_time = 0.0

    def _request_gpu_resource_snapshot(self, now):
        self._ensure_gpu_resource_monitor_state()
        with self._gpu_resource_lock:
            if self._gpu_resource_sample_inflight:
                return
            if (
                now - float(getattr(self, "_gpu_resource_last_request_time", 0.0))
                < float(getattr(self, "_resource_monitor_interval_s", 10.0))
            ):
                return
            self._gpu_resource_sample_inflight = True
            self._gpu_resource_last_request_time = now
        thread = threading.Thread(
            target=self._collect_gpu_resource_snapshot,
            name="formal-gpu-resource-monitor",
            daemon=True,
        )
        thread.start()

    def _sample_runtime_resources(self):
        now = time()
        last_snapshot = getattr(self, "_last_resource_snapshot", {}) or {}
        if (
            last_snapshot
            and now - float(getattr(self, "_last_resource_monitor_time", 0.0))
            < float(getattr(self, "_resource_monitor_interval_s", 10.0))
        ):
            return dict(last_snapshot)

        cpu_count = max(1, int(os.cpu_count() or 1))
        process_times = os.times()
        cpu_clock = float(process_times.user + process_times.system)
        previous_clock = getattr(self, "_last_resource_cpu_clock", None)
        previous_wall = getattr(self, "_last_resource_cpu_wall", None)
        process_cpu_percent_cores = 0.0
        process_cpu_percent_total = 0.0
        if previous_clock is not None and previous_wall is not None:
            elapsed_wall = max(1e-9, now - float(previous_wall))
            elapsed_cpu = max(0.0, cpu_clock - float(previous_clock))
            process_cpu_percent_cores = 100.0 * elapsed_cpu / elapsed_wall
            process_cpu_percent_total = process_cpu_percent_cores / float(cpu_count)

        snapshot = {
            "process_cpu_percent_cores": float(process_cpu_percent_cores),
            "process_cpu_percent_total": float(process_cpu_percent_total),
            "torch_cpu_threads": float(torch.get_num_threads()),
        }
        try:
            load_1m = os.getloadavg()[0]
        except (AttributeError, OSError):
            load_1m = None
        if load_1m is not None:
            snapshot["system_load_1m_percent"] = float(
                100.0 * float(load_1m) / float(cpu_count)
            )

        self._request_gpu_resource_snapshot(now)
        with self._gpu_resource_lock:
            snapshot.update(getattr(self, "_gpu_resource_snapshot", {}) or {})

        self._last_resource_cpu_clock = cpu_clock
        self._last_resource_cpu_wall = now
        self._last_resource_monitor_time = now
        self._last_resource_snapshot = dict(snapshot)
        return snapshot

    def _set_optimizer_lr(self, optimizer_name, lr):
        optimizer = getattr(self.algo, optimizer_name, None)
        if optimizer is None:
            return False
        for group in optimizer.param_groups:
            group["lr"] = float(lr)
        return True

    def _set_scheduler_lr(self, scheduler_name, lr):
        scheduler = getattr(self.algo, scheduler_name, None)
        if scheduler is None:
            return
        try:
            scheduler.base_lrs = [float(lr) for _ in scheduler.base_lrs]
            scheduler._last_lr = [float(lr) for _ in scheduler._last_lr]
        except (AttributeError, TypeError, ValueError):
            return

    def _enforce_optimizer_group_lr(self, optimizer_name, scheduler_name, lr):
        previous_lr = self._optimizer_lr(optimizer_name)
        changed = self._set_optimizer_lr(optimizer_name, lr)
        self._set_scheduler_lr(scheduler_name, lr)
        return changed, previous_lr

    def _enforce_formal_optimizer_learning_rates(self):
        if self.training_phase != "formal_rl":
            return
        lr_sac = getattr(self.algo, "lr_sac", None)
        lr_latent = getattr(self.algo, "lr_latent", None)
        lr_lagrange = getattr(self.algo, "lr_lagrange", 0.0)
        if lr_sac is None or lr_latent is None:
            return
        optimizer_targets = {
            "actor": (
                "optim_actor",
                "sched_actor",
                _formal_actor_lr(
                    lr_sac,
                    getattr(self.algo, "formal_actor_lr_scale", 1.0),
                ),
            ),
            "critic": ("optim_critic", "sched_critic", max(1e-8, float(lr_sac))),
            "safety_critic": (
                "optim_safety_critic",
                "sched_safety_critic",
                max(1e-8, float(lr_sac)),
            ),
            "alpha": ("optim_alpha", "sched_alpha", max(1e-8, float(lr_sac))),
            "latent": (
                "optim_latent",
                "sched_latent",
                max(1e-8, float(lr_latent)),
            ),
            "lagrange": (
                "optim_lagrange",
                "sched_lagrange",
                max(0.0, float(lr_lagrange)),
            ),
        }
        changes = {}
        for label, (optimizer_name, scheduler_name, target_lr) in optimizer_targets.items():
            changed, previous_lr = self._enforce_optimizer_group_lr(
                optimizer_name,
                scheduler_name,
                target_lr,
            )
            if changed and previous_lr != target_lr:
                changes[label] = {
                    "previous_lr": previous_lr,
                    "lr": target_lr,
                }
        if changes:
            self._runtime_event(
                "formal_optimizer_lrs_enforced",
                {"optimizer_lrs": changes, "lr_sac": float(lr_sac)},
            )

    def _reset_formal_entropy_temperature_for_restart(self):
        if getattr(self, "training_phase", "formal_rl") != "formal_rl":
            return
        start_alpha = getattr(self.algo, "start_alpha", None)
        if start_alpha is None or not hasattr(self.algo, "log_alpha"):
            return
        start_alpha = max(1e-8, float(start_alpha))
        with torch.no_grad():
            self.algo.log_alpha.data.fill_(float(np.log(start_alpha)))
            self.algo.alpha = self.algo.log_alpha.exp()
        optim_alpha = getattr(self.algo, "optim_alpha", None)
        if optim_alpha is not None:
            optim_alpha.state.clear()
        self._runtime_event(
            "formal_entropy_temperature_reset",
            {"start_alpha": float(start_alpha)},
        )

    def _reset_formal_policy_exploration_for_restart(self):
        if getattr(self, "training_phase", "formal_rl") != "formal_rl":
            return
        value = getattr(self, "formal_policy_log_std_reset", None)
        if value is None:
            return
        log_std = float(np.clip(float(value), -5.0, 0.5))
        mean_bias = getattr(self, "formal_policy_mean_reset", None)
        reset_policy_output = getattr(self.algo, "reset_policy_output", None)
        reset_policy_log_std = getattr(self.algo, "reset_policy_log_std", None)
        if reset_policy_output is not None:
            mean_biases = None
            if mean_bias is not None:
                mean_biases = [float(item) for item in mean_bias]
            applied = bool(reset_policy_output(log_std, mean_biases))
        elif reset_policy_log_std is not None:
            applied = bool(reset_policy_log_std(log_std))
        else:
            return
        actor_optimizer_state_cleared = False
        optim_actor = getattr(self.algo, "optim_actor", None)
        if applied and optim_actor is not None:
            optim_actor.state.clear()
            actor_optimizer_state_cleared = True
        self._runtime_event(
            "formal_policy_exploration_reset",
            {
                "applied": applied,
                "log_std": log_std,
                "std": float(np.exp(log_std)),
                "mean_bias": None if mean_bias is None else list(mean_bias),
                "actor_optimizer_state_cleared": actor_optimizer_state_cleared,
            },
        )
        if applied and mean_bias is not None:
            optim_actor = getattr(self.algo, "optim_actor", None)
            if optim_actor is not None:
                optim_actor.state.clear()

    def _capture_formal_actor_recovery_state(self, source):
        if getattr(self, "training_phase", "formal_rl") != "formal_rl" or not hasattr(
            self.algo, "actor"
        ):
            return None
        state = {
            "source": str(source),
            "actor": copy.deepcopy(self.algo.actor.state_dict()),
            "actor_updates_applied": int(
                getattr(self, "_formal_actor_updates_applied", 0)
            ),
        }
        optim_actor = getattr(self.algo, "optim_actor", None)
        if optim_actor is not None:
            state["optim_actor"] = copy.deepcopy(optim_actor.state_dict())
        self._formal_actor_recovery_state = state
        self._runtime_event(
            "formal_actor_recovery_state_captured",
            {"source": state["source"]},
        )
        return state

    def _prepare_formal_actor_recovery_state_from_envmodel(self):
        if getattr(self, "training_phase", "formal_rl") != "formal_rl":
            return getattr(self, "_formal_actor_recovery_state", None)
        existing = getattr(self, "_formal_actor_recovery_state", None)
        if existing:
            return existing
        component_paths = self._environment_model_component_paths(
            self.env_model_source_dir
        )
        actor_path = component_paths.get("actor")
        if not actor_path or not os.path.exists(actor_path):
            return None
        current_actor = copy.deepcopy(self.algo.actor.state_dict())
        optim_actor = getattr(self.algo, "optim_actor", None)
        current_optim_actor = (
            copy.deepcopy(optim_actor.state_dict())
            if optim_actor is not None
            else None
        )
        try:
            actor_state = self._torch_load_env_model_path(
                actor_path,
                self.env_model_source_dir,
            )
            self.algo.actor.load_state_dict(actor_state)
            self._reset_formal_policy_exploration_for_restart()
            return self._capture_formal_actor_recovery_state(actor_path)
        finally:
            self.algo.actor.load_state_dict(current_actor)
            if optim_actor is not None and current_optim_actor is not None:
                optim_actor.load_state_dict(current_optim_actor)
                self._optimizer_to_device(optim_actor)

    def _restore_formal_actor_recovery_state(self, reason):
        if getattr(self, "training_phase", "formal_rl") != "formal_rl" or not hasattr(
            self.algo, "actor"
        ):
            return False
        state = self._prepare_formal_actor_recovery_state_from_envmodel()
        if not state:
            self._reset_formal_policy_exploration_for_restart()
            return False
        self.algo.actor.load_state_dict(state["actor"])
        optim_actor = getattr(self.algo, "optim_actor", None)
        if optim_actor is not None:
            optim_state = state.get("optim_actor")
            if optim_state:
                optim_actor.load_state_dict(optim_state)
                self._optimizer_to_device(optim_actor)
            else:
                optim_actor.state.clear()
        self._formal_actor_updates_applied = int(
            state.get("actor_updates_applied", 0)
        )
        self._reset_formal_entropy_temperature_for_restart()
        self._runtime_event(
            "formal_actor_health_guard_actor_restored",
            {
                "reason": str(reason),
                "source": state.get("source", ""),
                "actor_updates_applied": int(self._formal_actor_updates_applied),
            },
        )
        return True

    def _snapshot_formal_control_state(self):
        if self.training_phase != "formal_rl":
            return None
        model_names = (
            "actor",
            "critic",
            "critic_target",
            "safety_critic",
            "safety_critic_target",
        )
        optimizer_names = (
            "optim_actor",
            "optim_critic",
            "optim_safety_critic",
            "optim_alpha",
            "optim_lagrange",
        )
        scheduler_names = (
            "sched_actor",
            "sched_critic",
            "sched_safety_critic",
            "sched_alpha",
            "sched_lagrange",
        )
        state = {
            "models": {
                name: copy.deepcopy(getattr(self.algo, name).state_dict())
                for name in model_names
                if hasattr(self.algo, name)
            },
            "optimizers": {
                name: copy.deepcopy(getattr(self.algo, name).state_dict())
                for name in optimizer_names
                if hasattr(self.algo, name)
            },
            "schedulers": {
                name: copy.deepcopy(getattr(self.algo, name).state_dict())
                for name in scheduler_names
                if hasattr(self.algo, name)
            },
            "learning_steps_sac": int(getattr(self.algo, "learning_steps_sac", 0)),
            "formal_online_sac_updates": int(
                getattr(self.algo, "formal_online_sac_updates", 0)
            ),
            "random_action": np.array(
                getattr(self.algo, "random_action", []),
                dtype=np.float32,
                copy=True,
            ),
        }
        if hasattr(self.algo, "log_alpha"):
            state["log_alpha"] = self.algo.log_alpha.detach().clone()
        if hasattr(self.algo, "raw_lag"):
            state["raw_lag"] = self.algo.raw_lag.detach().clone()
        return state

    def _restore_formal_control_state(self, state):
        if self.training_phase != "formal_rl" or not state:
            return
        for name, model_state in state.get("models", {}).items():
            if hasattr(self.algo, name):
                getattr(self.algo, name).load_state_dict(model_state)
        if "log_alpha" in state and hasattr(self.algo, "log_alpha"):
            self.algo.log_alpha.data.copy_(state["log_alpha"].to(self.algo.device))
        if "raw_lag" in state and hasattr(self.algo, "raw_lag"):
            self.algo.raw_lag.data.copy_(state["raw_lag"].to(self.algo.device))
        with torch.no_grad():
            if hasattr(self.algo, "log_alpha"):
                self.algo.alpha = self.algo.log_alpha.exp()
        if hasattr(self.algo, "raw_lag"):
            self.algo.lagrange = torch.nn.functional.softplus(self.algo.raw_lag)
            clamp_lagrange = getattr(self.algo, "_clamp_lagrange", None)
            if clamp_lagrange is not None:
                clamp_lagrange()
        for name, optimizer_state in state.get("optimizers", {}).items():
            if hasattr(self.algo, name):
                optimizer = getattr(self.algo, name)
                optimizer.load_state_dict(optimizer_state)
                self._optimizer_to_device(optimizer)
        for name, scheduler_state in state.get("schedulers", {}).items():
            if hasattr(self.algo, name):
                getattr(self.algo, name).load_state_dict(scheduler_state)
        self.algo.learning_steps_sac = int(state.get("learning_steps_sac", 0))
        self.algo.formal_online_sac_updates = int(
            state.get("formal_online_sac_updates", 0)
        )
        if "random_action" in state:
            self.algo.random_action = np.array(
                state["random_action"],
                dtype=np.float32,
                copy=True,
            )
        self.algo.episode_costreturn = 0
        self.algo.episode_rewardreturn = 0
        if hasattr(self.algo, "episode_length"):
            self.algo.episode_length = 0
        self._enforce_formal_optimizer_learning_rates()
        self._runtime_event(
            "formal_control_state_reset",
            {
                "reason": "fresh_formal_rl_actor_critic_start",
                "models": sorted(state.get("models", {}).keys()),
            },
        )

    def _reset_formal_learning_state_after_handoff(self, state):
        if self.training_phase != "formal_rl" or not state:
            return
        self._restore_optimizers(state)
        self._restore_schedulers(state)
        self.algo.learning_steps_sac = int(state.get("learning_steps_sac", 0))
        self.algo.formal_online_sac_updates = int(
            state.get("formal_online_sac_updates", 0)
        )
        if "random_action" in state:
            self.algo.random_action = np.array(
                state["random_action"],
                dtype=np.float32,
                copy=True,
            )
        self.algo.episode_costreturn = 0
        self.algo.episode_rewardreturn = 0
        if hasattr(self.algo, "episode_length"):
            self.algo.episode_length = 0
        self._enforce_formal_optimizer_learning_rates()
        self._runtime_event(
            "formal_learning_state_reset",
            {
                "reason": "envmodel_handoff_actor_fresh_formal_optimizer",
                "kept_models": True,
                "formal_online_sac_updates": int(
                    getattr(self.algo, "formal_online_sac_updates", 0)
                ),
            },
        )

    def _annotate_formal_learning_info(
        self,
        info,
        updates_this_step,
        scheduled_updates_this_step=0,
        pending_updates_after_step=0,
        current_step_env=None,
    ):
        if not isinstance(info, dict):
            return {}
        info["formal_updates_this_step"] = int(updates_this_step)
        info["formal_scheduled_updates_this_step"] = int(
            scheduled_updates_this_step
        )
        info["formal_pending_updates_after_step"] = int(pending_updates_after_step)
        info["formal_update_burst_env_steps"] = int(
            getattr(self, "formal_update_burst_env_steps", self.action_repeat)
        )
        info["formal_train_steps_per_iter"] = int(self.train_steps_per_iter)
        info["formal_update_interval_env_steps"] = int(self.env_steps_per_train_step)
        info["formal_actor_update_start_steps"] = int(
            getattr(self.algo, "formal_actor_update_start_steps", 0)
        )
        info["formal_actor_update_interval"] = int(
            getattr(self.algo, "formal_actor_update_interval", 1)
        )
        info["formal_critic_update_interval"] = int(
            getattr(self.algo, "formal_critic_update_interval", 1)
        )
        info["formal_latent_update_interval"] = int(
            getattr(self.algo, "formal_latent_update_interval", 1)
        )
        info["formal_actor_q_loss_start_scale"] = float(
            getattr(self.algo, "formal_actor_q_loss_start_scale", 1.0)
        )
        info["formal_actor_q_loss_ramp_steps"] = int(
            getattr(self.algo, "formal_actor_q_loss_ramp_steps", 0)
        )
        info["formal_actor_q_loss_scale"] = float(
            getattr(self.algo, "last_formal_actor_q_loss_scale", 1.0)
        )
        recovery_step = (
            current_step_env
            if current_step_env is not None
            else info.get(
                "formal_env_step",
                getattr(self.algo, "formal_env_step", 0),
            )
        )
        recovery_active = self._formal_failure_recovery_active(recovery_step)
        info["formal_failure_recovery_active"] = bool(recovery_active)
        info["formal_failure_recovery_until_env_step"] = int(
            getattr(self, "_formal_failure_recovery_until_env_step", -1)
        )
        info["formal_failure_recovery_reason"] = (
            getattr(self, "_formal_failure_recovery_reason", "")
            if recovery_active
            else ""
        )
        info["formal_failure_recovery_q_loss_multiplier"] = float(
            getattr(self.algo, "formal_recovery_q_loss_multiplier", 1.0)
        )
        info["formal_failure_recovery_steer_limit_multiplier"] = float(
            getattr(self.algo, "formal_recovery_steer_limit_multiplier", 1.0)
        )
        info["formal_failure_recovery_accel_limit_multiplier"] = float(
            getattr(self.algo, "formal_recovery_accel_limit_multiplier", 1.0)
        )
        info["formal_failure_recovery_actor_restored_this_step"] = bool(
            int(info.get("formal_env_step", -1))
            == int(
                getattr(
                    self,
                    "_last_formal_failure_recovery_actor_restore_step",
                    -2,
                )
            )
            and bool(
                getattr(
                    self,
                    "_last_formal_failure_recovery_actor_restored",
                    False,
                )
            )
        )
        policy_log_std_reset = getattr(self, "formal_policy_log_std_reset", None)
        if policy_log_std_reset is not None:
            info["formal_policy_log_std_reset"] = float(policy_log_std_reset)
        policy_mean_reset = getattr(self, "formal_policy_mean_reset", None)
        if policy_mean_reset is not None:
            info["formal_policy_mean_reset_accel"] = float(policy_mean_reset[0])
            info["formal_policy_mean_reset_steer"] = float(policy_mean_reset[1])
        info["formal_actor_updated_this_step"] = bool(
            getattr(self.algo, "last_actor_update_applied", False)
        )
        info["formal_critic_updates_this_step"] = int(
            getattr(self, "_last_formal_critic_updates_this_step", 0)
        )
        info["formal_latent_updates_this_step"] = int(
            getattr(self, "_last_formal_latent_updates_this_step", 0)
        )
        info.update(self._formal_actor_health_guard_info())
        info["formal_training_update_wall_time_s"] = float(
            getattr(self, "_last_formal_training_update_wall_time_s", 0.0)
        )
        info["formal_visual_pump_between_updates"] = bool(
            getattr(self, "_formal_visual_pump_between_updates", False)
        )
        info["formal_visual_pump_render_enabled"] = bool(
            getattr(self, "_formal_visual_pump_render", False)
        )
        info["formal_visual_pump_max_fps"] = float(
            1.0
            / max(
                1e-9,
                float(getattr(self, "_formal_visual_pump_min_interval_s", 1.0)),
            )
        )
        info["formal_visual_pump_render_count"] = int(
            getattr(self, "_formal_visual_pump_render_count", 0)
        )
        display_manager = getattr(getattr(self, "env", None), "display_manager", None)
        metrics = getattr(display_manager, "metrics", None)
        if metrics is not None:
            info.update(metrics())
        info["cost_training_enabled"] = bool(
            getattr(self.algo, "cost_training_enabled", False)
        )
        info["learning_steps_sac"] = int(getattr(self.algo, "learning_steps_sac", 0))
        info["formal_online_sac_updates"] = int(
            getattr(self.algo, "formal_online_sac_updates", 0)
        )
        info["learning_steps_latent"] = int(getattr(self.algo, "learning_steps_latent", 0))
        lr_fields = {
            "actor_lr": "optim_actor",
            "critic_lr": "optim_critic",
            "safety_critic_lr": "optim_safety_critic",
            "alpha_lr": "optim_alpha",
            "lagrange_lr": "optim_lagrange",
            "latent_lr": "optim_latent",
        }
        for field, optimizer_name in lr_fields.items():
            lr = self._optimizer_lr(optimizer_name)
            if lr is not None:
                info[field] = lr
        for field, attr in {
            "loss_actor": "last_loss_actor",
            "loss_actor_base": "last_loss_actor_base",
            "loss_actor_prior": "last_loss_actor_prior",
            "loss_alpha": "last_loss_alpha",
            "stats_alpha": "last_stats_alpha",
            "stats_entropy": "last_stats_entropy",
            "loss_critic": "last_loss_critic",
            "loss_latent_kld": "last_loss_latent_kld",
            "loss_latent_reward": "last_loss_latent_reward",
            "loss_latent_image": "last_loss_latent_image",
            "loss_latent_cost": "last_loss_latent_cost",
        }.items():
            value = getattr(self.algo, attr, None)
            if value is not None:
                info[field] = float(value)
        if torch.cuda.is_available():
            device_index = torch.cuda.current_device()
            info["cuda_device_index"] = int(device_index)
            info["cuda_memory_allocated_mb"] = float(
                torch.cuda.memory_allocated(device_index) / (1024 * 1024)
            )
            info["cuda_memory_reserved_mb"] = float(
                torch.cuda.memory_reserved(device_index) / (1024 * 1024)
            )
            info["cuda_max_memory_allocated_mb"] = float(
                torch.cuda.max_memory_allocated(device_index) / (1024 * 1024)
            )
        for key, value in self._sample_runtime_resources().items():
            info[key] = value
        return info

    def _formal_failure_recovery_active(self, step_env):
        return bool(
            bool(getattr(self, "_formal_failure_recovery_enabled", False))
            and int(step_env)
            < int(getattr(self, "_formal_failure_recovery_until_env_step", -1))
        )

    def _apply_formal_failure_recovery_state(self, step_env):
        active = self._formal_failure_recovery_active(step_env)
        q_multiplier = (
            self._formal_failure_recovery_q_loss_multiplier if active else 1.0
        )
        steer_multiplier = (
            self._formal_failure_recovery_steer_limit_multiplier if active else 1.0
        )
        accel_multiplier = (
            self._formal_failure_recovery_accel_limit_multiplier if active else 1.0
        )
        setter = getattr(self.algo, "set_formal_recovery_multipliers", None)
        if setter is not None:
            setter(q_multiplier, steer_multiplier, accel_multiplier)
        return active, q_multiplier, steer_multiplier, accel_multiplier

    def _activate_formal_failure_recovery(
        self,
        step_env,
        bad_rate,
        median_length,
        terminal_reason_counts,
    ):
        if not self._formal_failure_recovery_enabled:
            return False
        if self._formal_failure_recovery_cooldown_env_steps <= 0:
            return False
        if bad_rate < self._formal_failure_recovery_bad_rate_threshold:
            return False
        if median_length > self._formal_failure_recovery_median_length_threshold:
            return False
        was_active = self._formal_failure_recovery_active(step_env)
        until_step = int(step_env) + int(
            self._formal_failure_recovery_cooldown_env_steps
        )
        self._formal_failure_recovery_until_env_step = max(
            int(self._formal_failure_recovery_until_env_step),
            until_step,
        )
        self._formal_failure_recovery_reason = (
            "short_bad_episodes:"
            f"bad_rate={bad_rate:.3f},median={median_length:.1f},"
            f"terminal={terminal_reason_counts}"
        )
        self._apply_formal_failure_recovery_state(step_env)
        actor_restored = False
        if self._formal_failure_recovery_restore_actor and not was_active:
            actor_restored = bool(
                self._restore_formal_actor_recovery_state(
                    self._formal_failure_recovery_reason
                )
            )
            self._last_formal_failure_recovery_actor_restore_step = int(step_env)
            self._last_formal_failure_recovery_actor_restored = bool(actor_restored)
        self._runtime_event(
            "formal_rl_failure_recovery_active",
            {
                "step_env": int(step_env),
                "until_env_step": int(self._formal_failure_recovery_until_env_step),
                "bad_rate_recent": float(bad_rate),
                "median_length_recent": float(median_length),
                "terminal_reason_counts_recent": terminal_reason_counts,
                "q_loss_multiplier": float(
                    self._formal_failure_recovery_q_loss_multiplier
                ),
                "steer_limit_multiplier": float(
                    self._formal_failure_recovery_steer_limit_multiplier
                ),
                "accel_limit_multiplier": float(
                    self._formal_failure_recovery_accel_limit_multiplier
                ),
                "actor_restored": bool(actor_restored),
            },
        )
        return True

    def _runtime_event(self, event, payload=None):
        logger = current_run_logger() or self.runtime_logger
        if logger is None:
            return
        try:
            logger.write_event(
                event,
                {
                    "training_phase": self.training_phase,
                    "training_log_dir": self.log_dir,
                    **(payload or {}),
                },
            )
        except Exception as exc:
            print(f"Runtime trainer event logging failed: {exc}", file=sys.stderr)

    def _runtime_training_step(self, phase, payload=None):
        logger = current_run_logger() or self.runtime_logger
        if logger is None:
            return
        record = {
            "phase": phase,
            "training_phase": self.training_phase,
            "training_log_dir": self.log_dir,
        }
        if payload:
            record.update(payload)
        try:
            logger.write_training_step(record)
        except Exception as exc:
            print(f"Runtime training step logging failed: {exc}", file=sys.stderr)

    def _runtime_exception(self, event, exc):
        logger = current_run_logger() or self.runtime_logger
        if logger is None:
            return
        try:
            logger.write_event(
                event,
                {
                    "training_phase": self.training_phase,
                    "training_log_dir": self.log_dir,
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                },
            )
        except Exception as log_exc:
            print(f"Runtime trainer exception logging failed: {log_exc}", file=sys.stderr)

    def _format_console_duration(self, seconds):
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _print_formal_console_progress(self, step_env, total_env_steps, start_time, force=False):
        if not self.console_progress_only:
            return
        now = time()
        if not force and now - self._last_console_progress_time < 5.0:
            return
        self._last_console_progress_time = now
        step_env = min(max(0, int(step_env)), int(total_env_steps))
        total_env_steps = max(1, int(total_env_steps))
        elapsed = max(0.0, now - start_time)
        if step_env > 0:
            remaining = elapsed * max(0, total_env_steps - step_env) / step_env
        else:
            remaining = 0.0
        percent = 100.0 * step_env / total_env_steps
        stream = sys.stdout
        stream.write(
            "\r"
            f"训练进度 {step_env}/{total_env_steps} ({percent:.2f}%) "
            f"已用 {self._format_console_duration(elapsed)} "
            f"剩余 {self._format_console_duration(remaining)}"
        )
        if step_env >= total_env_steps:
            stream.write("\n")
        stream.flush()

    def _load_existing_log(self):
        if not os.path.exists(self.csv_path):
            return
        try:
            data = pd.read_csv(self.csv_path)
            for key in self.log:
                if key in data:
                    self.log[key] = data[key].tolist()
        except Exception as exc:
            print(f"Skip existing log.csv because it cannot be read: {exc}")

    def _trusted_checkpoint_path(self):
        checkpoint_path = os.path.realpath(self.checkpoint_path)
        checkpoint_dir = os.path.realpath(self.checkpoint_dir)
        if os.path.dirname(checkpoint_path) != checkpoint_dir:
            raise ValueError(f"Unexpected checkpoint path: {self.checkpoint_path}")
        if os.path.basename(checkpoint_path) != "latest.pt":
            raise ValueError(f"Unexpected checkpoint file: {self.checkpoint_path}")
        return checkpoint_path

    def _safe_checkpoint_path(self, path):
        checkpoint_root = os.path.realpath(self.checkpoint_dir)
        checkpoint_path = os.path.realpath(path)
        if os.path.commonpath([checkpoint_root, checkpoint_path]) != checkpoint_root:
            raise ValueError(f"Unexpected checkpoint path: {path}")
        if not checkpoint_path.endswith(".pt"):
            raise ValueError(f"Unexpected checkpoint file: {path}")
        return checkpoint_path

    def _safe_replay_buffer_path(self, path):
        replay_buffer_root = os.path.realpath(self.replay_buffer_dir)
        replay_buffer_path = os.path.realpath(path)
        if os.path.commonpath([replay_buffer_root, replay_buffer_path]) != replay_buffer_root:
            raise ValueError(f"Unexpected replay buffer path: {path}")
        if not replay_buffer_path.endswith(".pt"):
            raise ValueError(f"Unexpected replay buffer file: {path}")
        return replay_buffer_path

    def _torch_load_path(self, path):
        path = self._safe_checkpoint_path(path)
        try:
            return torch.load(  # NOSONAR
                path,
                map_location=self.algo.device,
                weights_only=False,
            )
        except TypeError:
            return torch.load(path, map_location=self.algo.device)  # NOSONAR

    def _torch_load(self):
        return self._torch_load_path(self._trusted_checkpoint_path())

    def _torch_load_replay_buffer_path(self, path):
        path = self._safe_replay_buffer_path(path)
        try:
            return torch.load(  # NOSONAR
                path,
                map_location=self.algo.device,
                weights_only=False,
            )
        except TypeError:
            return torch.load(path, map_location=self.algo.device)  # NOSONAR

    def _safe_env_model_path(self, path, model_dir):
        model_root = os.path.realpath(model_dir)
        model_path = os.path.realpath(path)
        if os.path.commonpath([model_root, model_path]) != model_root:
            raise ValueError(f"Unexpected environment model path: {path}")
        return model_path

    def _torch_load_env_model_path(self, path, model_dir):
        path = self._safe_env_model_path(path, model_dir)
        try:
            return torch.load(  # NOSONAR
                path,
                map_location=self.algo.device,
                weights_only=False,
            )
        except TypeError:
            return torch.load(path, map_location=self.algo.device)  # NOSONAR

    def _atomic_torch_save(self, payload, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    def _atomic_json_save(self, payload, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)

    def _copy_archive_or_warn(self, src, dst, label):
        try:
            shutil.copy2(src, dst)
            return True
        except OSError as exc:
            if exc.errno != errno.ENOSPC:
                raise
            try:
                if os.path.exists(dst):
                    os.remove(dst)
            except OSError:
                pass
            print(
                f"WARNING: skipped {label} archive because disk is full: {dst}",
                flush=True,
            )
            return False

    def _json_ready(self, payload):
        return json.loads(json.dumps(payload or {}, ensure_ascii=False, sort_keys=True))

    def _contract_hash(self, contract):
        payload = self._json_ready(contract)
        payload.pop("sha256", None)
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _validated_contract_hash(self, contract):
        if not contract:
            raise RuntimeError("Missing current reward/cost contract.")
        expected_hash = contract.get("sha256")
        actual_hash = self._contract_hash(contract)
        if not expected_hash:
            contract["sha256"] = actual_hash
            return actual_hash
        if expected_hash != actual_hash:
            raise RuntimeError(
                "Current reward/cost contract hash is invalid: "
                f"expected={expected_hash} actual={actual_hash}"
            )
        return expected_hash

    def _load_json_file(self, path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _env_model_source_contract_path(self, metadata, metadata_path):
        source_log_dir = metadata.get("source_log_dir")
        if not source_log_dir:
            raise RuntimeError(
                "Formal RL environment model metadata has no source_log_dir; "
                f"metadata={metadata_path}"
            )
        if not os.path.isabs(source_log_dir):
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(metadata_path)))
            source_log_dir = os.path.join(project_root, source_log_dir)
        return os.path.join(source_log_dir, "reward_cost_contract.json")

    def _semantic_contract_view(self, contract):
        contract = self._json_ready(contract)
        wrapper = contract.get("environment", {})
        env_contract = wrapper.get("environment", {})
        action_space = wrapper.get("agent_action_space", {})
        return {
            "wrapper_schema_version": wrapper.get("schema_version"),
            "environment_schema_version": env_contract.get("schema_version"),
            "action_repeat": wrapper.get("action_repeat"),
            "agent_action_space": {
                "low": action_space.get("low"),
                "high": action_space.get("high"),
                "raw_low": action_space.get("raw_low"),
                "raw_high": action_space.get("raw_high"),
                "replay_action_source": action_space.get("replay_action_source"),
            },
            "reward_aggregation": wrapper.get("reward_aggregation"),
            "cost_aggregation": wrapper.get("cost_aggregation"),
            "reward": env_contract.get("reward", {}),
            "cost": env_contract.get("cost", {}),
            "terminal": env_contract.get("terminal", {}),
        }

    def _allow_legacy_env_model_contract(self):
        context = self.training_context if isinstance(self.training_context, dict) else {}
        conditions = context.get("external_training_conditions", {})
        return self.training_phase == "formal_rl" and bool(
            conditions.get("allow_legacy_env_model_contract", False)
        )

    def _validate_env_model_semantic_contract(self, metadata, metadata_path):
        self._formal_env_model_reward_cost_override_allowed = False
        source_contract_path = self._env_model_source_contract_path(metadata, metadata_path)
        if not os.path.exists(source_contract_path):
            raise RuntimeError(
                "Formal RL environment model source contract is missing; "
                f"source={source_contract_path}"
            )
        source_contract = self._load_json_file(source_contract_path)
        source_hash = source_contract.get("sha256")
        metadata_hash = metadata.get("training_contract_hash")
        if metadata_hash and source_hash != metadata_hash:
            raise RuntimeError(
                "Formal RL environment model metadata/contract hash mismatch; "
                f"metadata_hash={metadata_hash} source_hash={source_hash} "
                f"source={source_contract_path}"
            )
        source_view = self._semantic_contract_view(source_contract)
        current_view = self._semantic_contract_view(self.training_contract)
        legacy_contract_allowed = False
        reward_cost_override_allowed = False
        if source_view != current_view:
            diff = self._context_diff(source_view, current_view)
            reward_cost_override_allowed = (
                self.training_phase == "formal_rl"
                and not diff["removed"]
                and set(diff["added"])
                <= FORMAL_RL_REWARD_COST_RUNTIME_OVERRIDE_CONTRACT_PATHS
                and set(diff["changed"])
                <= FORMAL_RL_REWARD_COST_RUNTIME_OVERRIDE_CONTRACT_PATHS
            )
            if reward_cost_override_allowed:
                self._formal_env_model_reward_cost_override_allowed = True
                print(
                    "Formal RL envmodel semantic contract accepts reward/cost "
                    f"runtime overrides; source={source_contract_path} diff={diff}"
                )
            elif not self._allow_legacy_env_model_contract():
                raise RuntimeError(
                    "Formal RL environment model semantic contract mismatch; refusing "
                    "to train with incompatible reward/cost/action/horizon. "
                    f"source={source_contract_path} diff={diff}"
                )
            else:
                legacy_contract_allowed = True
                print(
                    "WARNING: Formal RL uses legacy environment model contract by explicit "
                    f"config; source={source_contract_path} diff={diff}"
                )
        if metadata_hash and metadata_hash != self.training_contract_hash:
            if legacy_contract_allowed:
                print(
                    "WARNING: Formal RL envmodel hash differs and legacy contract is allowed; "
                    f"env_model_hash={metadata_hash} formal_hash={self.training_contract_hash}"
                )
            elif reward_cost_override_allowed:
                print(
                    "Formal RL envmodel hash differs only by accepted reward/cost "
                    f"runtime overrides; env_model_hash={metadata_hash} "
                    f"formal_hash={self.training_contract_hash}"
                )
            else:
                print(
                    "Formal RL environment model full hash differs, semantic contract matches; "
                    f"env_model_hash={metadata_hash} formal_hash={self.training_contract_hash}"
                )
        return metadata_hash

    def _contract_mismatch_message(self, source, saved_hash):
        return (
            "Reward/cost contract mismatch; refusing to resume this run. "
            f"source={source} checkpoint_hash={saved_hash} "
            f"current_hash={self.training_contract_hash}. "
            "Start a new run with --training-start-mode restart_from_collection "
            "or use a new --run-name."
        )

    def _formal_contract_semantically_compatible(self, saved_contract):
        return (
            getattr(self, "training_phase", None) == "formal_rl"
            and isinstance(saved_contract, dict)
            and self._semantic_contract_view(saved_contract)
            == self._semantic_contract_view(self.training_contract)
        )

    def _validate_existing_training_contract_file(self):
        if not os.path.exists(self.training_contract_path):
            return
        saved_contract = self._load_json_file(self.training_contract_path)
        saved_hash = saved_contract.get("sha256")
        if not saved_hash:
            raise RuntimeError(
                "Existing reward_cost_contract.json has no hash; refusing to reuse this run. "
                "Start a new run with --training-start-mode restart_from_collection "
                "or use a new --run-name."
            )
        if saved_hash != self.training_contract_hash:
            if self._formal_contract_semantically_compatible(saved_contract):
                print(
                    "Formal RL contract full hash changed but semantic resume view "
                    f"matches; source={self.training_contract_path} "
                    f"saved_hash={saved_hash} current_hash={self.training_contract_hash}"
                )
            else:
                raise RuntimeError(self._contract_mismatch_message(self.training_contract_path, saved_hash))

    def _current_formal_env_model_snapshot(self):
        if self.training_phase != "formal_rl":
            return {}
        snapshot = self.training_context.get("formal_env_model")
        if not snapshot:
            raise RuntimeError(
                "Formal RL training_context has no envmodel snapshot; refusing to train."
            )
        return self._json_ready(snapshot)

    def _saved_formal_env_model_snapshot(self, payload):
        if not isinstance(payload, dict):
            return {}
        snapshot = payload.get("formal_env_model")
        if snapshot:
            return self._json_ready(snapshot)
        context = payload.get("training_context")
        if isinstance(context, dict):
            return self._json_ready(context.get("formal_env_model", {}))
        return {}

    def _formal_env_model_mismatch_message(self, source, saved_snapshot):
        diff = self._context_diff(
            self._json_ready(saved_snapshot),
            self._current_formal_env_model_snapshot(),
        )
        return (
            "Formal RL envmodel mismatch; refusing stale resume. "
            f"source={source} diff={diff}. "
            "Use train_ego_rl.py restart_formal_rl with the current envmodel."
        )

    def _validate_formal_env_model_snapshot(self, payload, source):
        if self.training_phase != "formal_rl":
            return
        saved_snapshot = self._saved_formal_env_model_snapshot(payload)
        if not saved_snapshot:
            raise RuntimeError(
                "Formal RL saved state has no envmodel snapshot; refusing stale resume. "
                f"source={source}. Use train_ego_rl.py restart_formal_rl."
            )
        current_snapshot = self._current_formal_env_model_snapshot()
        if saved_snapshot != current_snapshot:
            raise RuntimeError(
                self._formal_env_model_mismatch_message(source, saved_snapshot)
            )

    def _validate_existing_training_context_file(self):
        if self.training_phase != "formal_rl":
            return
        if not os.path.exists(self.training_context_path):
            return
        previous = self._load_json_file(self.training_context_path)
        self._validate_formal_env_model_snapshot(previous, self.training_context_path)

    def _write_training_contract_snapshot(self):
        if not os.path.exists(self.training_contract_path):
            self._atomic_json_save(self.training_contract, self.training_contract_path)
        self.writer.add_text("reward_cost_contract_sha256", self.training_contract_hash, 0)

    def _flatten_dict(self, payload, prefix=""):
        flat = {}
        if isinstance(payload, dict):
            for key, value in payload.items():
                child_prefix = f"{prefix}.{key}" if prefix else str(key)
                flat.update(self._flatten_dict(value, child_prefix))
        else:
            flat[prefix] = payload
        return flat

    def _context_diff(self, previous, current):
        previous_flat = self._flatten_dict(previous)
        current_flat = self._flatten_dict(current)
        previous_keys = set(previous_flat)
        current_keys = set(current_flat)
        return {
            "added": {key: current_flat[key] for key in sorted(current_keys - previous_keys)},
            "removed": {key: previous_flat[key] for key in sorted(previous_keys - current_keys)},
            "changed": {
                key: {
                    "previous": previous_flat[key],
                    "current": current_flat[key],
                }
                for key in sorted(previous_keys & current_keys)
                if previous_flat[key] != current_flat[key]
            },
        }

    def _write_training_context_snapshot(self):
        previous = None
        if os.path.exists(self.training_context_path):
            previous = self._load_json_file(self.training_context_path)
        if previous is not None:
            diff = self._context_diff(previous, self.training_context)
            if diff["added"] or diff["removed"] or diff["changed"]:
                self._atomic_json_save(diff, self.training_context_diff_path)
                print(
                    "Training context changed; continuing because reward/cost contract is unchanged. "
                    f"diff={self.training_context_diff_path}"
                )
                self.writer.add_text(
                    "training_context_resume_diff",
                    json.dumps(diff, ensure_ascii=False, indent=2),
                    0,
                )
        self._atomic_json_save(self.training_context, self.training_context_path)

    def _checkpoint_contract_hash(self, payload):
        contract_hash = payload.get("training_contract_hash")
        if contract_hash:
            return contract_hash
        progress_hash = payload.get("progress", {}).get("training_contract_hash")
        if progress_hash:
            return progress_hash
        checkpoint_contract = payload.get("training_contract")
        if isinstance(checkpoint_contract, dict):
            return checkpoint_contract.get("sha256") or self._contract_hash(checkpoint_contract)
        return None

    def _checkpoint_env_step(self, payload):
        progress = payload.get("progress", {}) if isinstance(payload, dict) else {}
        if isinstance(progress, dict):
            if "formal_rl_env_step" in progress:
                return int(progress["formal_rl_env_step"])
            if "train_env_step" in progress:
                return int(progress["train_env_step"])
            action_repeat = int(progress.get("action_repeat", self.action_repeat))
        else:
            action_repeat = int(self.action_repeat)
        return int(payload.get("train_step", 0)) * action_repeat

    def _allow_boundary_contract_migration(self, payload):
        del payload
        # A contract mismatch means replay, latent, critics and safety targets no
        # longer describe the same MDP. Random-boundary migration is disabled.
        return False

    def _validate_checkpoint_contract(self, payload, path):
        checkpoint_hash = self._checkpoint_contract_hash(payload)
        if not checkpoint_hash:
            raise RuntimeError(
                "Checkpoint has no reward/cost contract snapshot; refusing to resume. "
                f"checkpoint={path}. Start a new run with "
                "--training-start-mode restart_from_collection or use a new --run-name."
            )
        if checkpoint_hash != self.training_contract_hash:
            checkpoint_contract = payload.get("training_contract")
            if self._formal_contract_semantically_compatible(checkpoint_contract):
                print(
                    "Formal RL checkpoint contract full hash changed but semantic "
                    f"resume view matches; checkpoint={path} "
                    f"saved_hash={checkpoint_hash} current_hash={self.training_contract_hash}"
                )
            else:
                if self._allow_boundary_contract_migration(payload):
                    print(
                        "Formal RL checkpoint contract migrated at random boundary; "
                        f"checkpoint={path} saved_hash={checkpoint_hash} "
                        f"current_hash={self.training_contract_hash} "
                        f"boundary_env_step={self._checkpoint_env_step(payload)}"
                    )
                    checkpoint_phase = str(payload.get("phase", ""))
                    if self.training_phase == "formal_rl" and (
                        "formal" in checkpoint_phase or "rl" in checkpoint_phase
                    ):
                        self._validate_formal_env_model_snapshot(payload, path)
                    return
                raise RuntimeError(self._contract_mismatch_message(path, checkpoint_hash))
        checkpoint_phase = str(payload.get("phase", ""))
        if self.training_phase == "formal_rl" and (
            "formal" in checkpoint_phase or "rl" in checkpoint_phase
        ):
            self._validate_formal_env_model_snapshot(payload, path)

    def _optimizer_to_device(self, optimizer):
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(self.algo.device)

    def _move_buffer_to_device(self):
        buffer = self.algo.buffer
        buffer.device = self.algo.device
        for name in ("action_", "reward_", "done_", "cost_"):
            value = getattr(buffer, name, None)
            if torch.is_tensor(value):
                setattr(buffer, name, value.to(self.algo.device))

    def _algo_checkpoint_state(self):
        model_names = (
            "latent",
            "actor",
            "critic",
            "critic_target",
            "safety_critic",
            "safety_critic_target",
        )
        optimizer_names = (
            "optim_actor",
            "optim_critic",
            "optim_safety_critic",
            "optim_alpha",
            "optim_lagrange",
            "optim_latent",
        )
        scheduler_names = (
            "sched_actor",
            "sched_critic",
            "sched_safety_critic",
            "sched_alpha",
            "sched_lagrange",
            "sched_latent",
        )
        state = {
            "models": {
                name: getattr(self.algo, name).state_dict()
                for name in model_names
                if hasattr(self.algo, name)
            },
            "optimizers": {
                name: getattr(self.algo, name).state_dict()
                for name in optimizer_names
                if hasattr(self.algo, name)
            },
            "schedulers": {
                name: getattr(self.algo, name).state_dict()
                for name in scheduler_names
                if hasattr(self.algo, name)
            },
            "buffer": self.algo.buffer,
            "learning_steps_sac": self.algo.learning_steps_sac,
            "formal_online_sac_updates": int(
                getattr(self.algo, "formal_online_sac_updates", 0)
            ),
            "learning_steps_latent": self.algo.learning_steps_latent,
            "random_action": np.array(self.algo.random_action, copy=True),
            "epoch_costreturns": list(self.algo.epoch_costreturns),
            "epoch_rewardreturns": list(self.algo.epoch_rewardreturns),
            "episode_costreturn": self.algo.episode_costreturn,
            "episode_rewardreturn": self.algo.episode_rewardreturn,
            "lastcost": getattr(self.algo, "lastcost", None),
            "episode_length": getattr(self.algo, "episode_length", 0),
            "cost_rate_ema": getattr(self.algo, "cost_rate_ema", None),
            "lagrange_observed_cost_rate": getattr(
                self.algo, "lagrange_observed_cost_rate", None
            ),
            "last_episode_cost_rate": getattr(self.algo, "last_episode_cost_rate", None),
            "total_reward_ema": self._total_reward_ema,
        }
        if hasattr(self.algo, "log_alpha"):
            state["log_alpha"] = self.algo.log_alpha.detach().clone()
        if hasattr(self.algo, "raw_lag"):
            state["raw_lag"] = self.algo.raw_lag.detach().clone()
        return state

    def _restore_models(self, state):
        for name, model_state in state.get("models", {}).items():
            if hasattr(self.algo, name):
                getattr(self.algo, name).load_state_dict(model_state)

    def _restore_trainable_scalars(self, state):
        if "log_alpha" in state and hasattr(self.algo, "log_alpha"):
            self.algo.log_alpha.data.copy_(state["log_alpha"].to(self.algo.device))
        if "raw_lag" in state and hasattr(self.algo, "raw_lag"):
            self.algo.raw_lag.data.copy_(state["raw_lag"].to(self.algo.device))
        with torch.no_grad():
            if hasattr(self.algo, "log_alpha"):
                self.algo.alpha = self.algo.log_alpha.exp()
        if hasattr(self.algo, "raw_lag"):
            self.algo.lagrange = torch.nn.functional.softplus(self.algo.raw_lag)
            clamp_lagrange = getattr(self.algo, "_clamp_lagrange", None)
            if clamp_lagrange is not None:
                clamp_lagrange()

    def _restore_optimizers(self, state):
        for name, optimizer_state in state.get("optimizers", {}).items():
            if hasattr(self.algo, name):
                optimizer = getattr(self.algo, name)
                optimizer.load_state_dict(optimizer_state)
                self._optimizer_to_device(optimizer)

    def _restore_schedulers(self, state):
        for name, scheduler_state in state.get("schedulers", {}).items():
            if hasattr(self.algo, name):
                getattr(self.algo, name).load_state_dict(scheduler_state)

    def _restore_buffer(self, state):
        if "buffer" in state:
            self.algo.buffer = state["buffer"]
            self._move_buffer_to_device()

    def _restore_training_counters(self, state):
        self.algo.learning_steps_sac = state.get("learning_steps_sac", self.algo.learning_steps_sac)
        self.algo.formal_online_sac_updates = int(
            state.get(
                "formal_online_sac_updates",
                getattr(self.algo, "formal_online_sac_updates", 0),
            )
        )
        self.algo.learning_steps_latent = state.get("learning_steps_latent", self.algo.learning_steps_latent)
        self.algo.random_action = state.get("random_action", self.algo.random_action)
        self.algo.epoch_costreturns = state.get("epoch_costreturns", self.algo.epoch_costreturns)
        self.algo.epoch_rewardreturns = state.get("epoch_rewardreturns", self.algo.epoch_rewardreturns)
        self.algo.episode_costreturn = state.get("episode_costreturn", self.algo.episode_costreturn)
        self.algo.episode_rewardreturn = state.get("episode_rewardreturn", self.algo.episode_rewardreturn)
        if hasattr(self.algo, "episode_length"):
            self.algo.episode_length = state.get("episode_length", self.algo.episode_length)
        if state.get("cost_rate_ema") is not None and hasattr(self.algo, "cost_rate_ema"):
            self.algo.cost_rate_ema = state["cost_rate_ema"]
        if (
            state.get("lagrange_observed_cost_rate") is not None
            and hasattr(self.algo, "lagrange_observed_cost_rate")
        ):
            self.algo.lagrange_observed_cost_rate = state["lagrange_observed_cost_rate"]
        if (
            state.get("last_episode_cost_rate") is not None
            and hasattr(self.algo, "last_episode_cost_rate")
        ):
            self.algo.last_episode_cost_rate = state["last_episode_cost_rate"]
        if state.get("lastcost") is not None:
            self.algo.lastcost = state["lastcost"]
        self._total_reward_ema = state.get(
            "total_reward_ema",
            getattr(self, "_total_reward_ema", None),
        )

    def _reset_latent_state(self):
        if hasattr(self.algo, "z1"):
            self.algo.z1 = None
        if hasattr(self.algo, "z2"):
            self.algo.z2 = None

    def _restore_algo_state(self, state):
        self._restore_models(state)
        self._restore_trainable_scalars(state)
        self._restore_optimizers(state)
        self._restore_schedulers(state)
        self._enforce_formal_optimizer_learning_rates()
        self._restore_buffer(state)
        self._restore_training_counters(state)
        self._reset_latent_state()
        if self.training_phase == "formal_rl":
            self._freeze_formal_rl_latent_model()

    def _restore_random_state(self, payload):
        if "np_random_state" in payload:
            np.random.set_state(payload["np_random_state"])
        if "torch_random_state" in payload:
            torch.set_rng_state(payload["torch_random_state"].cpu())
        cuda_states = payload.get("torch_cuda_random_state_all")
        if torch.cuda.is_available() and cuda_states:
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])

    def _checkpoint_replay_samples(self, payload):
        buffer = payload.get("algo", {}).get("buffer")
        if buffer is None:
            return 0
        return int(getattr(buffer, "_n", 0))

    def _current_replay_samples(self):
        return int(getattr(getattr(self.algo, "buffer", None), "_n", 0))

    def _checkpoint_needs_replay_samples(self, payload):
        final_train_step = self.num_steps // self.action_repeat
        collection_step = int(payload.get("collection_step", 0))
        latent_pretrain_step = int(payload.get("latent_pretrain_step", 0))
        train_step = int(payload.get("train_step", 0))
        collection_done = collection_step >= self.initial_collection_steps
        latent_done = latent_pretrain_step >= self.initial_learning_steps
        train_done = train_step >= final_train_step
        return collection_done and (not latent_done or not train_done)

    def _checkpoint_is_usable(self, payload):
        if not self._checkpoint_needs_replay_samples(payload):
            return True
        if self._checkpoint_replay_samples(payload) > 0:
            return True
        return self._hydrate_checkpoint_replay_buffer(payload)

    def _replay_buffer_samples(self, payload):
        buffer = payload.get("buffer")
        if buffer is None:
            return int(payload.get("replay_samples", 0))
        return int(getattr(buffer, "_n", 0))

    def _replay_buffer_archive_candidates(self):
        candidates = [self.replay_buffer_path]
        for root, _, files in os.walk(self.replay_buffer_archive_dir):
            for name in files:
                if name.endswith(".pt"):
                    candidates.append(os.path.join(root, name))
        candidates = [path for path in candidates if os.path.exists(path)]
        candidates.sort(key=os.path.getmtime, reverse=True)
        return candidates

    def _replay_buffer_satisfies_checkpoint(self, buffer_payload, checkpoint_payload):
        if self._replay_buffer_samples(buffer_payload) <= 0:
            return False
        checkpoint_contract_hash = self._checkpoint_contract_hash(checkpoint_payload)
        buffer_contract_hash = buffer_payload.get("training_contract_hash")
        if checkpoint_contract_hash and buffer_contract_hash != checkpoint_contract_hash:
            return False
        required_collection = min(
            int(checkpoint_payload.get("collection_step", 0)),
            self.initial_collection_steps,
        )
        buffer_collection = int(buffer_payload.get("collection_step", 0))
        if required_collection >= self.initial_collection_steps:
            return buffer_collection >= self.initial_collection_steps
        return buffer_collection >= required_collection

    def _hydrate_checkpoint_replay_buffer(self, payload):
        if self._checkpoint_replay_samples(payload) > 0:
            return True
        if not self._checkpoint_needs_replay_samples(payload):
            return True
        for path in self._replay_buffer_archive_candidates():
            buffer_payload = self._torch_load_replay_buffer_path(path)
            if not self._replay_buffer_satisfies_checkpoint(buffer_payload, payload):
                continue
            payload.setdefault("algo", {})["buffer"] = buffer_payload["buffer"]
            payload["replay_buffer_samples"] = self._replay_buffer_samples(buffer_payload)
            payload["replay_buffer_path"] = path
            payload.setdefault("progress", {})["latest_replay_buffer"] = path
            print(f"Restore replay buffer snapshot: {path}")
            return True
        return False

    def _checkpoint_archive_candidates(self):
        candidates = [self.checkpoint_path]
        for root, _, files in os.walk(self.checkpoint_archive_dir):
            for name in files:
                if name.endswith(".pt"):
                    candidates.append(os.path.join(root, name))
        candidates = [path for path in candidates if os.path.exists(path)]
        candidates.sort(key=os.path.getmtime, reverse=True)
        return candidates

    def _load_checkpoint_if_available(self):
        if not self.resume_training:
            return None
        candidates = self._checkpoint_archive_candidates()
        if not candidates:
            return None
        payload = None
        for path in candidates:
            candidate = self._torch_load_path(path)
            self._validate_checkpoint_contract(candidate, path)
            if self._checkpoint_is_usable(candidate):
                payload = candidate
                if path != self.checkpoint_path:
                    shutil.copy2(path, self.checkpoint_path)
                break
            print(
                "Skip unusable checkpoint: "
                f"{path} replay_samples={self._checkpoint_replay_samples(candidate)}"
            )
        if payload is None:
            print("No usable checkpoint with replay samples was found; restarting collection.")
            return None
        self._restore_algo_state(payload["algo"])
        self._prepare_formal_actor_recovery_state_from_envmodel()
        self._restore_random_state(payload)
        self.log = payload.get("log", self.log)
        progress = payload.get("progress", {}) or {}
        self.collection_route_coverage_success_seen = bool(
            progress.get(
                "collection_route_coverage_success_seen",
                self.collection_route_coverage_success_seen,
            )
        )
        self.collection_route_coverage_extra_steps = int(
            progress.get(
                "collection_route_coverage_extra_steps",
                self.collection_route_coverage_extra_steps,
            )
        )
        self.collection_route_coverage_failed = bool(
            progress.get(
                "collection_route_coverage_failed",
                self.collection_route_coverage_failed,
            )
        )
        print(
            "Resume checkpoint: "
            f"phase={payload.get('phase')} "
            f"collection={payload.get('collection_step', 0)} "
            f"latent={payload.get('latent_pretrain_step', 0)} "
            f"train={payload.get('train_step', 0)}"
        )
        return payload

    def _phase_progress_value(self, phase, collection_step, latent_pretrain_step, train_step):
        if "latent" in phase:
            return latent_pretrain_step
        if "formal" in phase or "rl" in phase:
            return train_step * self.action_repeat
        return collection_step

    def _phase_folder(self, phase):
        for suffix in ("_complete", "_exception"):
            phase = phase.replace(suffix, "")
        return phase

    def _checkpoint_archive_path(self, phase, collection_step, latent_pretrain_step, train_step):
        progress_value = self._phase_progress_value(
            phase,
            collection_step,
            latent_pretrain_step,
            train_step,
        )
        filename = f"{self._phase_folder(phase)}_step_{int(progress_value):08d}.pt"
        return os.path.join(self.checkpoint_archive_dir, filename)

    def _replay_buffer_archive_path(self, phase, collection_step, latent_pretrain_step, train_step):
        progress_value = self._phase_progress_value(
            phase,
            collection_step,
            latent_pretrain_step,
            train_step,
        )
        filename = f"{self._phase_folder(phase)}_step_{int(progress_value):08d}.pt"
        return os.path.join(self.replay_buffer_archive_dir, filename)

    def _prune_checkpoint_archives(self):
        paths = [
            os.path.join(self.checkpoint_archive_dir, name)
            for name in os.listdir(self.checkpoint_archive_dir)
            if name.endswith(".pt")
        ]
        paths.sort(key=os.path.getmtime)
        for path in paths[:-self.checkpoint_keep]:
            try:
                os.remove(path)
            except OSError:
                pass

    def _prune_replay_buffer_archives(self):
        paths = [
            os.path.join(self.replay_buffer_archive_dir, name)
            for name in os.listdir(self.replay_buffer_archive_dir)
            if name.endswith(".pt")
        ]
        paths.sort(key=os.path.getmtime)
        for path in paths[:-self.checkpoint_keep]:
            try:
                os.remove(path)
            except OSError:
                pass

    def _save_replay_buffer_snapshot(self, phase, collection_step, latent_pretrain_step, train_step):
        replay_samples = self._current_replay_samples()
        if replay_samples <= 0:
            return None
        payload = {
            "version": 1,
            "phase": phase,
            "collection_step": int(collection_step),
            "latent_pretrain_step": int(latent_pretrain_step),
            "train_step": int(train_step),
            "training_contract_hash": self.training_contract_hash,
            "replay_samples": replay_samples,
            "buffer": self.algo.buffer,
        }
        self._atomic_torch_save(payload, self.replay_buffer_path)
        archive_path = self._replay_buffer_archive_path(
            phase,
            collection_step,
            latent_pretrain_step,
            train_step,
        )
        if self._copy_archive_or_warn(
            self.replay_buffer_path, archive_path, "replay_buffer"
        ):
            self._prune_replay_buffer_archives()
        return self.replay_buffer_path

    def _checkpoint_every(self, total_steps):
        if self.checkpoint_interval and self.checkpoint_interval > 0:
            return self.checkpoint_interval
        total_steps = max(1, int(total_steps))
        return max(1, min(5000, total_steps // 20 or 1))

    def _checkpoint_due(self, progress, total_steps):
        return progress >= total_steps or progress % self._checkpoint_every(total_steps) == 0

    def _write_progress(self, phase, collection_step, latent_pretrain_step, train_step, episode_t):
        formal_rl_env_step = int(train_step * self.action_repeat)
        global_actor_step = int(collection_step + train_step)
        global_env_step = int(global_actor_step * self.action_repeat)
        progress = {
            "phase": phase,
            "collection_step": int(collection_step),
            "initial_collection_steps": int(self.initial_collection_steps),
            "collection_curriculum_plan": self.collection_curriculum_plan,
            "collection_route_coverage_success_seen": bool(
                self.collection_route_coverage_success_seen
            ),
            "collection_route_coverage_extra_steps": int(
                self.collection_route_coverage_extra_steps
            ),
            "collection_route_coverage_failed": bool(
                self.collection_route_coverage_failed
            ),
            "latent_pretrain_step": int(latent_pretrain_step),
            "initial_learning_steps": int(self.initial_learning_steps),
            "train_step": int(train_step),
            "train_env_step": formal_rl_env_step,
            "formal_rl_step": int(train_step),
            "formal_rl_env_step": formal_rl_env_step,
            "global_actor_step": global_actor_step,
            "global_env_step": global_env_step,
            "num_steps": int(self.num_steps),
            "episode_t": int(episode_t),
            "action_repeat": int(self.action_repeat),
            "latest_checkpoint": self.checkpoint_path,
            "latest_replay_buffer": self.replay_buffer_path,
            "replay_buffer_samples": self._current_replay_samples(),
            "latest_model_dir": self.model_dir,
            "latest_env_model_dir": self.env_model_dir,
            "training_contract_hash": self.training_contract_hash,
            "training_contract": self.training_contract_path,
            "training_context": self.training_context_path,
            "result_log": self.csv_path,
        }
        self._atomic_json_save(progress, self.progress_path)
        return progress

    def _environment_model_paths(self, model_dir=None):
        model_name = LATENT_MODEL_FILE
        model_dir = os.path.abspath(model_dir or self.env_model_dir)
        model_path = os.path.join(model_dir, model_name)
        replay_buffer_path = os.path.join(model_dir, "replay_buffer.pt")
        metadata_path = os.path.join(model_dir, "metadata.json")
        return model_name, model_dir, model_path, replay_buffer_path, metadata_path

    def _environment_model_component_paths(self, model_dir=None):
        _, model_dir, _, _, _ = self._environment_model_paths(model_dir)
        return {
            "latent": os.path.join(model_dir, LATENT_MODEL_FILE),
            "actor": os.path.join(model_dir, ACTOR_MODEL_FILE),
            "critic": os.path.join(model_dir, CRITIC_MODEL_FILE),
            "safety_critic": os.path.join(model_dir, SAFETY_CRITIC_MODEL_FILE),
        }

    def _environment_model_handoff_path(self, model_dir=None):
        _, model_dir, _, _, _ = self._environment_model_paths(model_dir)
        return os.path.join(model_dir, "handoff_checkpoint.pt")

    def _metadata_positive_int(self, metadata, key):
        try:
            value = int(metadata.get(key, 0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Formal RL envmodel metadata has invalid {key}: {metadata.get(key)!r}"
            ) from exc
        if value <= 0:
            raise RuntimeError(
                f"Formal RL envmodel metadata requires {key} > 0; got {value}"
            )
        return value

    def _same_real_path(self, actual, expected):
        return os.path.realpath(os.path.abspath(actual)) == os.path.realpath(
            os.path.abspath(expected)
        )

    def _validate_formal_env_model_metadata(
        self,
        metadata,
        model_dir,
        model_path,
        replay_buffer_path,
    ):
        if not isinstance(metadata, dict):
            raise RuntimeError("Formal RL envmodel metadata.json must be a JSON object.")
        phase = str(metadata.get("phase", ""))
        if phase != "latent_pretraining_complete":
            raise RuntimeError(
                "Formal RL requires envmodel metadata phase=latent_pretraining_complete; "
                f"got {phase!r}"
            )
        if not metadata.get("training_contract_hash"):
            raise RuntimeError("Formal RL envmodel metadata has no training_contract_hash.")
        expected_paths = {
            "model_dir": model_dir,
            "model_path": model_path,
            "replay_buffer_path": replay_buffer_path,
        }
        for key, expected in expected_paths.items():
            value = metadata.get(key)
            if value and not self._same_real_path(value, expected):
                raise RuntimeError(
                    f"Formal RL envmodel metadata {key} mismatch: "
                    f"expected={expected} actual={value}"
                )
        return {
            "collection_step": self._metadata_positive_int(metadata, "collection_step"),
            "latent_pretrain_step": self._metadata_positive_int(
                metadata,
                "latent_pretrain_step",
            ),
            "replay_samples": self._metadata_positive_int(metadata, "replay_samples"),
        }

    def _validate_formal_env_model_replay_payload(
        self,
        replay_payload,
        metadata,
        metadata_hash,
        replay_buffer_path,
    ):
        if not isinstance(replay_payload, dict):
            raise RuntimeError(
                f"Formal RL replay buffer payload must be a dict: {replay_buffer_path}"
            )
        if "buffer" not in replay_payload:
            raise RuntimeError(
                f"Formal RL replay buffer payload has no buffer: {replay_buffer_path}"
            )
        replay_hash = replay_payload.get("training_contract_hash")
        if not replay_hash:
            raise RuntimeError(
                "Formal RL replay buffer has no training_contract_hash; "
                f"source={replay_buffer_path}"
            )
        if metadata_hash and replay_hash != metadata_hash:
            raise RuntimeError(
                "Formal RL replay buffer contract differs from environment model metadata; "
                f"source={replay_buffer_path} replay_hash={replay_hash} "
                f"metadata_hash={metadata_hash}"
            )
        if replay_hash != self.training_contract_hash and not self.console_progress_only:
            print(
                "Formal RL replay buffer full hash differs, semantic contract was "
                "validated against envmodel metadata; "
                f"source={replay_buffer_path} replay_hash={replay_hash} "
                f"current_hash={self.training_contract_hash}"
            )
        replay_samples = self._replay_buffer_samples(replay_payload)
        metadata_samples = int(metadata.get("replay_samples", 0))
        if replay_samples <= 0:
            raise RuntimeError(
                "Formal ego RL requires replay_buffer.pt with at least one replay sample."
            )
        if replay_samples != metadata_samples:
            raise RuntimeError(
                "Formal RL replay sample count differs from metadata: "
                f"metadata={metadata_samples} replay={replay_samples}"
            )
        buffer = replay_payload["buffer"]
        required_attrs = ("cost_", "sample_sac", "sample_latent")
        missing_attrs = [name for name in required_attrs if not hasattr(buffer, name)]
        if missing_attrs:
            raise RuntimeError(
                "Formal RL requires a cost-aware replay buffer; "
                f"missing_attrs={missing_attrs} source={replay_buffer_path}"
            )
        buffer_samples = int(getattr(buffer, "_n", 0))
        if buffer_samples != replay_samples:
            raise RuntimeError(
                "Formal RL replay payload sample count differs from buffer._n: "
                f"payload={replay_samples} buffer={buffer_samples}"
            )
        return replay_samples

    def _freeze_formal_rl_latent_model(self):
        if not self.freeze_latent_during_formal_rl:
            return
        self.algo.latent.eval()
        for parameter in self.algo.latent.parameters():
            parameter.requires_grad_(False)
        self._runtime_event(
            "formal_latent_frozen",
            {"latent_trainable": False},
        )

    def _save_environment_model(self, phase, collection_step, latent_pretrain_step, train_step):
        (
            model_name,
            model_dir,
            model_path,
            replay_buffer_path,
            metadata_path,
        ) = self._environment_model_paths()
        os.makedirs(model_dir, exist_ok=True)
        component_paths = self._environment_model_component_paths(model_dir)
        for component_name, component_path in component_paths.items():
            self._atomic_torch_save(
                getattr(self.algo, component_name).state_dict(),
                component_path,
            )
        replay_samples = self._current_replay_samples()
        replay_payload = {
            "version": 1,
            "phase": phase,
            "collection_step": int(collection_step),
            "latent_pretrain_step": int(latent_pretrain_step),
            "train_step": int(train_step),
            "training_contract_hash": self.training_contract_hash,
            "replay_samples": replay_samples,
            "buffer": self.algo.buffer,
        }
        self._atomic_torch_save(replay_payload, replay_buffer_path)
        handoff_path = self._environment_model_handoff_path(model_dir)
        handoff_payload = {
            "version": 1,
            "phase": phase,
            "collection_step": int(collection_step),
            "latent_pretrain_step": int(latent_pretrain_step),
            "train_step": int(train_step),
            "training_contract_hash": self.training_contract_hash,
            "training_context": self.training_context,
            "replay_samples": replay_samples,
            "algo": self._algo_checkpoint_state(),
            "np_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "torch_cuda_random_state_all": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None,
        }
        self._atomic_torch_save(handoff_payload, handoff_path)
        metadata = {
            "phase": phase,
            "model_name": model_name,
            "model_dir": model_dir,
            "model_path": model_path,
            "replay_buffer_path": replay_buffer_path,
            "handoff_checkpoint_path": handoff_path,
            "component_paths": component_paths,
            "replay_samples": replay_samples,
            "collection_step": int(collection_step),
            "latent_pretrain_step": int(latent_pretrain_step),
            "train_step": int(train_step),
            "source_log_dir": self.log_dir,
            "training_contract_hash": self.training_contract_hash,
            "carla_environment_signature_sha256": (
                self.training_context.get("carla_environment_signature_sha256")
                if isinstance(self.training_context, dict)
                else None
            ),
            "trained_components": ["latent"],
            "transferred_components": [
                "latent",
                "actor",
                "critic",
                "safety_critic",
                "critic_target",
                "safety_critic_target",
                "optimizers",
                "schedulers",
            ],
            "parameter_handoff": "full_algo_state_matches_single_process_flow",
        }
        self._atomic_json_save(metadata, metadata_path)
        print(
            "Environment model saved: "
            f"name={model_name} dir={model_dir} replay_samples={replay_samples}"
        )
        self._runtime_event(
            "environment_model_saved",
            {
                "phase": phase,
                "model_dir": model_dir,
                "model_path": model_path,
                "replay_buffer_path": replay_buffer_path,
                "handoff_checkpoint_path": handoff_path,
                "component_paths": component_paths,
                "metadata_path": metadata_path,
                "replay_samples": replay_samples,
                "collection_step": int(collection_step),
                "latent_pretrain_step": int(latent_pretrain_step),
                "train_step": int(train_step),
            },
        )

    def _announce_formal_rl_environment_model(self):
        model_name, model_dir, model_path, _, _ = self._environment_model_paths(
            self.env_model_source_dir
        )
        source = model_path if os.path.exists(model_path) else "checkpoint latent state"
        print(
            "# Formal ego RL uses environment model: "
            f"name={model_name} dir={model_dir} source={source}"
        )

    def _load_environment_model_for_formal_rl(self):
        (
            model_name,
            model_dir,
            model_path,
            replay_buffer_path,
            metadata_path,
        ) = self._environment_model_paths(self.env_model_source_dir)
        component_paths = self._environment_model_component_paths(self.env_model_source_dir)
        handoff_path = self._environment_model_handoff_path(self.env_model_source_dir)
        missing = [
            path
            for path in (
                *component_paths.values(),
                replay_buffer_path,
                handoff_path,
                metadata_path,
            )
            if not os.path.exists(path)
        ]
        if missing:
            raise RuntimeError(
                "Formal ego RL requires a complete environment model directory. "
                f"missing={missing}"
            )
        metadata = self._load_json_file(metadata_path)
        metadata_steps = self._validate_formal_env_model_metadata(
            metadata,
            model_dir,
            model_path,
            replay_buffer_path,
        )
        metadata_hash = self._validate_env_model_semantic_contract(metadata, metadata_path)

        replay_payload = self._torch_load_env_model_path(replay_buffer_path, model_dir)
        replay_samples = self._validate_formal_env_model_replay_payload(
            replay_payload,
            metadata,
            metadata_hash,
            replay_buffer_path,
        )
        handoff_payload = self._torch_load_env_model_path(handoff_path, model_dir)
        if not isinstance(handoff_payload, dict):
            raise RuntimeError(
                f"Formal RL handoff checkpoint must be a dict: {handoff_path}"
            )
        handoff_hash = handoff_payload.get("training_contract_hash")
        if metadata_hash and handoff_hash != metadata_hash:
            raise RuntimeError(
                "Formal RL handoff checkpoint contract differs from envmodel metadata; "
                f"source={handoff_path} handoff_hash={handoff_hash} "
                f"metadata_hash={metadata_hash}"
            )
        handoff_algo = handoff_payload.get("algo")
        if not isinstance(handoff_algo, dict):
            raise RuntimeError(
                f"Formal RL handoff checkpoint has no algo state: {handoff_path}"
            )
        fresh_learning_state = self._snapshot_formal_control_state()
        self._restore_algo_state(handoff_algo)
        self._reset_formal_learning_state_after_handoff(fresh_learning_state)
        self._reset_formal_entropy_temperature_for_restart()
        self._reset_formal_policy_exploration_for_restart()
        self._capture_formal_actor_recovery_state("envmodel_handoff")
        self._restore_random_state(handoff_payload)
        self.algo.buffer = replay_payload["buffer"]
        self._move_buffer_to_device()
        if bool(getattr(self, "_formal_env_model_reward_cost_override_allowed", False)):
            self._reset_formal_replay_buffer_after_reward_override()
        self._reset_latent_state()
        collection_step = metadata_steps["collection_step"]
        latent_pretrain_step = metadata_steps["latent_pretrain_step"]
        if not self.console_progress_only:
            print(
                "# Loaded formal RL environment model: "
                f"name={model_name} dir={model_dir} replay_samples={replay_samples}"
            )
        self._runtime_event(
            "environment_model_loaded",
            {
                "model_dir": model_dir,
                "model_path": model_path,
                "replay_buffer_path": replay_buffer_path,
                "handoff_checkpoint_path": handoff_path,
                "component_paths": component_paths,
                "metadata_path": metadata_path,
                "replay_samples": replay_samples,
                "collection_step": collection_step,
                "latent_pretrain_step": latent_pretrain_step,
            },
        )
        return collection_step, latent_pretrain_step

    def _prune_model_snapshots(self, phase):
        phase_dir = os.path.join(self.model_root_dir, self._phase_folder(phase))
        if not os.path.isdir(phase_dir):
            return
        dirs = [
            os.path.join(phase_dir, name)
            for name in os.listdir(phase_dir)
            if os.path.isdir(os.path.join(phase_dir, name))
        ]
        dirs.sort(key=os.path.getmtime)
        for path in dirs[:-self.checkpoint_keep]:
            shutil.rmtree(path, ignore_errors=True)

    def _save_checkpoint(self, phase, collection_step, latent_pretrain_step, train_step, episode_t):
        self._flush_csv_buffers()
        self._remember_progress(phase, collection_step, latent_pretrain_step, train_step, episode_t)
        replay_buffer_path = self._save_replay_buffer_snapshot(
            phase,
            collection_step,
            latent_pretrain_step,
            train_step,
        )
        progress = self._write_progress(phase, collection_step, latent_pretrain_step, train_step, episode_t)
        payload = {
            "version": 1,
            "phase": phase,
            "collection_step": int(collection_step),
            "latent_pretrain_step": int(latent_pretrain_step),
            "train_step": int(train_step),
            "episode_t": int(episode_t),
            "log": self.log,
            "progress": progress,
            "training_contract": self.training_contract,
            "training_contract_hash": self.training_contract_hash,
            "training_context": self.training_context,
            "formal_env_model": self._current_formal_env_model_snapshot()
            if self.training_phase == "formal_rl"
            else {},
            "algo": self._algo_checkpoint_state(),
            "replay_buffer_path": replay_buffer_path,
            "replay_buffer_samples": self._current_replay_samples(),
            "np_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "torch_cuda_random_state_all": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None,
        }
        if self._checkpoint_needs_replay_samples(payload) and self._checkpoint_replay_samples(payload) <= 0:
            raise RuntimeError("Refuse to save checkpoint without replay buffer after collection.")
        self._atomic_torch_save(payload, self.checkpoint_path)
        archive_path = self._checkpoint_archive_path(
            phase,
            collection_step,
            latent_pretrain_step,
            train_step,
        )
        if self._copy_archive_or_warn(self.checkpoint_path, archive_path, "checkpoint"):
            self._prune_checkpoint_archives()
        self.algo.save_model(self.model_dir)

        progress_value = self._phase_progress_value(
            phase, collection_step, latent_pretrain_step, train_step
        )
        snapshot_dir = os.path.join(
            self.model_root_dir,
            self._phase_folder(phase),
            f"step_{int(progress_value):08d}",
        )
        self.algo.save_model(snapshot_dir)
        self._prune_model_snapshots(phase)
        self._runtime_event(
            "checkpoint_saved",
            {
                "phase": phase,
                "checkpoint_path": self.checkpoint_path,
                "checkpoint_archive_path": archive_path,
                "model_dir": self.model_dir,
                "model_snapshot_dir": snapshot_dir,
                "replay_buffer_path": replay_buffer_path,
                "collection_step": int(collection_step),
                "latent_pretrain_step": int(latent_pretrain_step),
                "train_step": int(train_step),
                "episode_t": int(episode_t),
                "progress": progress,
            },
        )

    def _remember_progress(self, phase, collection_step, latent_pretrain_step, train_step, episode_t):
        self._runtime_progress = {
            "phase": phase,
            "collection_step": collection_step,
            "latent_pretrain_step": latent_pretrain_step,
            "train_step": train_step,
            "episode_t": episode_t,
        }

    def _reset_training_episode(self):
        state, _ = self.env.reset()
        self.ob.reset_episode(state)
        if hasattr(self.algo.buffer, "buff"):
            self.algo.buffer.buff.reset()
        self.algo.buffer.reset_episode(state)
        self._reset_latent_state()
        if hasattr(self.algo, "_reset_random_action"):
            self.algo._reset_random_action()
        return 0

    def _initial_phase_steps(self, checkpoint, final_train_step):
        if checkpoint is None:
            return 0, 0, 0
        collection_step = min(
            int(checkpoint.get("collection_step", 0)),
            self.initial_collection_steps,
        )
        latent_pretrain_step = min(
            int(checkpoint.get("latent_pretrain_step", 0)),
            self.initial_learning_steps,
        )
        phase = str(checkpoint.get("phase", ""))
        train_step = int(checkpoint.get("train_step", 0)) if "formal" in phase else 0
        train_step = min(max(train_step, 0), final_train_step)
        return collection_step, latent_pretrain_step, train_step

    def _collection_policy_name(self):
        collection_policy = "policy" if self.collect_with_policy else "route-guided curriculum policy"
        if not self.collect_with_policy and not getattr(self.env, "route_guided_collection", False):
            collection_policy = "random policy"
        return collection_policy

    def _run_collection_phase(self, collection_step, latent_pretrain_step, train_step, t):
        if self.training_phase == "formal_rl":
            raise RuntimeError(
                "formal_rl 入口禁止进入环境采集阶段；请确认运行的是 train_ego_rl.py，"
                "不是 train_env_model.py。"
            )
        planned_total = max(0, int(self.initial_collection_steps))
        coverage_required = self._collection_coverage_required()
        max_extra_strict_steps = (
            self._collection_max_extra_strict_steps() if coverage_required else 0
        )
        final_limit = planned_total + max_extra_strict_steps
        if collection_step >= planned_total:
            if not coverage_required or self.collection_route_coverage_success_seen:
                return collection_step, t
            if collection_step >= final_limit:
                self.collection_route_coverage_failed = True
                raise RuntimeError(
                    "collection_route_coverage_failed: strict route PID did not reach "
                    f"destination within planned={planned_total} "
                    f"extra={max_extra_strict_steps} collection steps."
                )
        self._set_collection_mode(True)
        collection_policy = self._collection_policy_name()
        print(f"# Collect trajectories using {collection_policy}.")
        if self.collection_curriculum_plan:
            print(
                "Collection curriculum: "
                f"explore={self.collection_curriculum_plan.get('explore_steps', 0)} "
                f"mixed={self.collection_curriculum_plan.get('mixed_steps', 0)} "
                f"strict={self.collection_curriculum_plan.get('strict_route_steps', 0)} "
                f"extra_strict_max={max_extra_strict_steps}"
            )
        bar = tqdm(
            range(collection_step + 1, final_limit + 1),
            desc=f"Collect trajectories using {collection_policy}.",
            initial=collection_step,
            total=final_limit,
        )
        extra_announced = False
        for step in bar:
            if step > planned_total:
                if not coverage_required or self.collection_route_coverage_success_seen:
                    break
                if not extra_announced:
                    extra_announced = True
                    print(
                        "Strict route coverage not completed at planned limit; "
                        f"extend strict collection by up to {max_extra_strict_steps} steps."
                    )
                phase = "environment_collection_strict_extra"
                progress_step = planned_total
            else:
                phase = "environment_collection"
                progress_step = step - 1
            self._set_collection_progress(progress_step, planned_total)
            self._remember_progress(
                phase,
                collection_step,
                latent_pretrain_step,
                train_step,
                t,
            )
            t = self.algo.step(
                self.env,
                self.ob,
                t,
                not self.collect_with_policy,
                self.writer,
            )
            collection_step = step
            info = getattr(self.algo, "last_info", {}) or {}
            if self._strict_route_success_info(info):
                self.collection_route_coverage_success_seen = True
            self.collection_route_coverage_extra_steps = max(
                0,
                collection_step - planned_total,
            )
            self._record_collection_step_info(collection_step)
            self._runtime_training_step(
                phase,
                {
                    "collection_step": int(collection_step),
                    "latent_pretrain_step": int(latent_pretrain_step),
                    "train_step": int(train_step),
                    "episode_t": int(t),
                    "collection_curriculum_plan": self.collection_curriculum_plan,
                    "collection_route_coverage_success_seen": bool(
                        self.collection_route_coverage_success_seen
                    ),
                    "collection_route_coverage_extra_steps": int(
                        self.collection_route_coverage_extra_steps
                    ),
                    "info": info,
                    "episode_summary": getattr(
                        self.algo, "last_episode_summary", None
                    ),
                },
            )
            self._remember_progress(
                phase,
                collection_step,
                latent_pretrain_step,
                train_step,
                t,
            )
            if self._checkpoint_due(collection_step, final_limit):
                self._save_checkpoint(
                    phase,
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )
            if (
                collection_step >= planned_total
                and (not coverage_required or self.collection_route_coverage_success_seen)
            ):
                break
        if coverage_required and not self.collection_route_coverage_success_seen:
            self.collection_route_coverage_failed = True
            self._save_checkpoint(
                "collection_route_coverage_failed",
                collection_step,
                latent_pretrain_step,
                train_step,
                t,
            )
            raise RuntimeError(
                "collection_route_coverage_failed: strict route PID did not reach "
                f"destination within planned={planned_total} "
                f"extra={max_extra_strict_steps} collection steps."
            )
        self._save_checkpoint(
            "environment_collection_complete",
            collection_step,
            latent_pretrain_step,
            train_step,
            t,
        )
        return collection_step, t

    def _run_latent_pretraining_phase(
        self,
        collection_step,
        latent_pretrain_step,
        train_step,
        t,
    ):
        if self.training_phase == "formal_rl":
            raise RuntimeError("formal_rl 入口禁止进入环境模型训练阶段。")
        self._set_collection_mode(False)
        replay_samples = self._current_replay_samples()
        if self.initial_learning_steps > 0 and replay_samples <= 0:
            raise RuntimeError(
                "Latent pretraining requires replay buffer sequences, but replay_samples=0. "
                "Increase collection steps or ensure episodes reach num_sequences transitions."
            )
        batch_size_latent = int(getattr(self.algo, "batch_size_latent", 0) or 0)
        if (
            self.initial_learning_steps > 0
            and batch_size_latent > 0
            and replay_samples < batch_size_latent
        ):
            print(
                "Latent pretraining warning: "
                f"replay_samples={replay_samples} < batch_size_latent={batch_size_latent}; "
                "sampling will reuse sequences."
            )
        if latent_pretrain_step >= self.initial_learning_steps:
            self._save_environment_model(
                "latent_pretraining_complete",
                collection_step,
                latent_pretrain_step,
                train_step,
            )
            return latent_pretrain_step
        print("# Updating latent variable model.")
        bar = tqdm(
            range(latent_pretrain_step + 1, self.initial_learning_steps + 1),
            desc="Updating latent variable model.",
            initial=latent_pretrain_step,
            total=self.initial_learning_steps,
        )
        for step in bar:
            self._remember_progress(
                "latent_pretraining",
                collection_step,
                latent_pretrain_step,
                train_step,
                t,
            )
            self.algo.update_latent(self.writer)
            latent_pretrain_step = step
            self._runtime_training_step(
                "latent_pretraining",
                {
                    "collection_step": int(collection_step),
                    "latent_pretrain_step": int(latent_pretrain_step),
                    "train_step": int(train_step),
                    "episode_t": int(t),
                    "learning_steps_latent": int(
                        getattr(self.algo, "learning_steps_latent", 0)
                    ),
                    "replay_buffer_samples": self._current_replay_samples(),
                },
            )
            self._remember_progress(
                "latent_pretraining",
                collection_step,
                latent_pretrain_step,
                train_step,
                t,
            )
            if self._checkpoint_due(latent_pretrain_step, self.initial_learning_steps):
                self._save_checkpoint(
                    "latent_pretraining",
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )
        self._save_checkpoint(
            "latent_pretraining_complete",
            collection_step,
            latent_pretrain_step,
            train_step,
            t,
        )
        self._save_environment_model(
            "latent_pretraining_complete",
            collection_step,
            latent_pretrain_step,
            train_step,
        )
        return latent_pretrain_step

    def _record_train_scalars(self, step_env):
        epoch_costreturns = self.algo.epoch_costreturns or [0.0]
        epoch_rewardreturns = self.algo.epoch_rewardreturns or [0.0]
        mean_reward = float(np.mean(epoch_rewardreturns))
        mean_cost = float(np.mean(epoch_costreturns))
        self.writer.add_scalar(
            "diagnostics/cost_diagnostic_train",
            mean_cost,
            global_step=step_env,
        )
        self.writer.add_scalar(
            "return/train",
            mean_reward,
            global_step=step_env,
        )
        self.writer.add_scalar(
            "total_reward/train",
            mean_reward,
            global_step=step_env,
        )
        self.algo.epoch_costreturns = [0]
        self.algo.epoch_rewardreturns = [0]

    def _record_collection_step_info(self, collection_step):
        info = getattr(self.algo, "last_info", {}) or {}
        if not info:
            return
        phase_code = {
            "pure_random": 0.0,
            "explore": 1.0,
            "mixed": 2.0,
            "route_dominant": 3.0,
            "recovery": 4.0,
            "strict_route": 5.0,
        }.get(str(info.get("collection_phase", "")), -1.0)
        recovery_reason_code = {
            "": 0.0,
            "route_deviation": 1.0,
            "yaw_error": 2.0,
            "low_speed_no_progress": 3.0,
        }.get(str(info.get("collection_recovery_reason", "")), -1.0)
        terminal_reason_code = {
            "": 0.0,
            "success": 1.0,
            "collision": 2.0,
            "route_deviation": 3.0,
            "solid_or_offroad_wheel": 4.0,
            "solid_line_touch": 4.25,
            "solid_or_offroad_route_deviation": 4.5,
            "off_drivable_road": 5.0,
            "timeout": 6.0,
            "collection_stalled": 7.0,
            "carla_timeout": 8.0,
            "env_step_error": 9.0,
        }.get(str(info.get("terminal_reason", "")), -1.0)
        scalars = {
            "collection/route_guided_used": float(info.get("route_guided_used", False)),
            "collection/actor_used": float(info.get("actor_used", False)),
            "collection/front_vehicle": float(info.get("route_guided_front_vehicle", False)),
            "collection/ignored_start_front_vehicle": float(
                info.get("route_guided_ignored_start_front_vehicle", False)
            ),
            "collection/speed_mps": info.get("route_guided_speed_mps"),
            "collection/distance_to_destination": info.get("route_guided_distance_to_destination"),
            "collection/route_length": info.get("route_guided_route_length"),
            "collection/target_path_distance": info.get("route_guided_target_path_distance"),
            "collection/pid_throttle": info.get("route_guided_control_throttle"),
            "collection/pid_brake": info.get("route_guided_control_brake"),
            "collection/pid_steer": info.get("route_guided_control_steer"),
            "collection/replay_accel": info.get("replay_action_accel"),
            "collection/replay_steer": info.get("replay_action_steer"),
            "collection/executed_accel": info.get("executed_action_accel"),
            "collection/executed_steer": info.get("executed_action_steer"),
            "collection/anti_stall_forced": float(info.get("anti_stall_forced", False)),
            "collection/curriculum_progress": info.get("collection_progress_fraction"),
            "collection/progress_total": info.get("collection_progress_total"),
            "collection/explore_steps": self._collection_plan_value("explore_steps", 0),
            "collection/mixed_steps": self._collection_plan_value("mixed_steps", 0),
            "collection/strict_route_steps": self._collection_plan_value(
                "strict_route_steps", 0
            ),
            "collection/strict_start_step": self._collection_plan_value(
                "strict_start_step", 0
            ),
            "collection/route_weight": info.get("collection_route_weight"),
            "collection/random_weight": info.get("collection_random_weight"),
            "collection/action_noise_scale": info.get("collection_action_noise_scale"),
            "collection/random_burst": float(info.get("collection_random_burst", False)),
            "collection/phase_code": phase_code,
            "collection/route_coverage_success_seen": float(
                self.collection_route_coverage_success_seen
            ),
            "collection/route_coverage_extra_steps": float(
                self.collection_route_coverage_extra_steps
            ),
            "collection/route_coverage_failed": float(
                self.collection_route_coverage_failed
            ),
            "collection/strict_route_active": float(
                info.get("collection_strict_route_active", False)
            ),
            "collection/recovery_active": float(
                info.get("collection_recovery_active", False)
            ),
            "collection/stalled_steps": info.get("collection_stalled_consecutive_steps"),
            "collection/low_speed_no_progress": float(
                info.get("collection_low_speed_no_progress_active", False)
            ),
            "collection/low_speed_brake_suppressed": float(
                info.get("collection_low_speed_brake_suppressed", False)
            ),
            "collection/recovery_reason_code": recovery_reason_code,
            "collection/route_deviation_active": float(
                info.get("route_deviation", False)
            ),
            "collection/route_deviation_distance": info.get(
                "route_deviation_distance"
            ),
            "collection/terminal_reason_code": terminal_reason_code,
            "collection/boundary_terminal_active": float(
                info.get("boundary_terminal_active", False)
            ),
        }
        for tag, value in scalars.items():
            if value is not None:
                self.writer.add_scalar(tag, float(value), collection_step)

    @staticmethod
    def _monitor_float(value, default=0.0):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return float(default)
        if not np.isfinite(value):
            return float(default)
        return float(value)

    @classmethod
    def _monitor_vector_xy(cls, payload):
        payload = payload or {}
        return np.array(
            [
                cls._monitor_float(payload.get("x", 0.0)),
                cls._monitor_float(payload.get("y", 0.0)),
            ],
            dtype=np.float32,
        )

    @classmethod
    def _monitor_control_signature(cls, snapshot):
        control = snapshot.get("control") or {}
        return (
            round(cls._monitor_float(control.get("throttle", 0.0)), 2),
            round(cls._monitor_float(control.get("brake", 0.0)), 2),
            round(cls._monitor_float(control.get("steer", 0.0)), 2),
            bool(control.get("reverse", False)),
        )

    @classmethod
    def _monitor_front_ttc(cls, snapshots):
        ego = next((item for item in snapshots if item.get("role") == "ego"), None)
        if not ego:
            return None
        transform = ego.get("transform") or {}
        location = cls._monitor_vector_xy(transform.get("location") or {})
        rotation = transform.get("rotation") or {}
        yaw = np.deg2rad(cls._monitor_float(rotation.get("yaw", 0.0)))
        forward = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
        lateral = np.array([-forward[1], forward[0]], dtype=np.float32)
        ego_speed = float(np.dot(cls._monitor_vector_xy(ego.get("velocity")), forward))
        min_ttc = None
        for snapshot in snapshots:
            if snapshot.get("role") == "ego":
                continue
            other_transform = snapshot.get("transform") or {}
            rel = cls._monitor_vector_xy(other_transform.get("location")) - location
            longitudinal = float(np.dot(rel, forward))
            lateral_distance = abs(float(np.dot(rel, lateral)))
            if longitudinal <= 0.0 or lateral_distance > 3.5:
                continue
            other_speed = float(
                np.dot(cls._monitor_vector_xy(snapshot.get("velocity")), forward)
            )
            closing_speed = ego_speed - other_speed
            if closing_speed <= 0.1:
                continue
            ttc = longitudinal / closing_speed
            min_ttc = ttc if min_ttc is None else min(min_ttc, ttc)
        return min_ttc

    def _write_csv_rows(self, path, fields, rows):
        write_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if write_header:
                writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fields})

    def _flush_csv_buffer(self, path):
        buffers = getattr(self, "_csv_row_buffers", None)
        if not buffers or path not in buffers:
            return
        fields, rows = buffers[path]
        if not rows:
            return
        buffers[path] = (fields, [])
        self._write_csv_rows(path, fields, rows)

    def _flush_csv_buffers(self):
        buffers = getattr(self, "_csv_row_buffers", None)
        if not buffers:
            return
        for path in list(buffers):
            self._flush_csv_buffer(path)

    def _append_csv_row(self, path, fields, row):
        buffers = getattr(self, "_csv_row_buffers", None)
        if buffers is None:
            self._write_csv_rows(path, fields, [row])
            return
        field_tuple = tuple(fields)
        if path not in buffers:
            buffers[path] = (field_tuple, [])
        stored_fields, rows = buffers[path]
        if tuple(stored_fields) != field_tuple:
            self._flush_csv_buffer(path)
            buffers[path] = (field_tuple, [])
            rows = buffers[path][1]
        rows.append(dict(row))
        if len(rows) >= int(getattr(self, "_csv_buffer_flush_rows", 1)):
            self._flush_csv_buffer(path)

    def _record_formal_vehicle_snapshot(self, step_env, snapshots, summary):
        interval = max(1, int(self._vehicle_snapshot_interval_env_steps))
        if int(step_env) % interval != 0:
            return
        payload = {
            "formal_env_step": int(step_env),
            "summary": summary,
            "vehicles": snapshots,
        }
        with open(self.formal_vehicle_snapshot_path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    payload,
                    default=str,
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            f.write("\n")

    def _record_formal_vehicle_monitor(self, step_env, info):
        if self.training_phase != "formal_rl":
            return None
        vehicle_snapshots = getattr(self.env, "_vehicle_snapshots", None)
        if vehicle_snapshots is None:
            return None
        try:
            snapshots = list(vehicle_snapshots())
        except Exception as exc:
            self._runtime_event(
                "formal_vehicle_monitor_failed",
                {"formal_rl_env_step": int(step_env), "error": str(exc)},
            )
            return None

        current_ids = set()
        counts = {
            "left": 0,
            "right": 0,
            "straight": 0,
            "accelerating": 0,
            "decelerating": 0,
            "braking": 0,
            "stopped": 0,
        }
        anomalies = []
        min_ttc = self._monitor_front_ttc(snapshots)
        for snapshot in snapshots:
            vehicle_id = int(snapshot.get("id", -1))
            if vehicle_id < 0:
                continue
            current_ids.add(vehicle_id)
            motion = snapshot.get("motion") or {}
            turn_state = str(motion.get("turn_state", ""))
            speed_state = str(motion.get("speed_state", ""))
            if turn_state in ("left", "right", "straight"):
                counts[turn_state] += 1
            if speed_state in ("accelerating", "decelerating", "braking", "stopped"):
                counts[speed_state] += 1

            speed_mps = self._monitor_float(snapshot.get("speed_mps", 0.0))
            signature = self._monitor_control_signature(snapshot)
            state = self._vehicle_monitor_state.setdefault(
                vehicle_id,
                {
                    "static_steps": 0,
                    "repeated_control_steps": 0,
                    "last_control_signature": None,
                },
            )
            state["static_steps"] = (
                int(state["static_steps"]) + 1 if speed_mps < 0.05 else 0
            )
            state["repeated_control_steps"] = (
                int(state["repeated_control_steps"]) + 1
                if state["last_control_signature"] == signature
                else 0
            )
            state["last_control_signature"] = signature

            reasons = []
            if not bool(snapshot.get("is_alive", True)):
                reasons.append("not_alive")
            if "snapshot_error" in snapshot:
                reasons.append("snapshot_error")
            if int(state["static_steps"]) >= int(self._vehicle_static_anomaly_steps):
                reasons.append("static_too_long")
            if int(state["repeated_control_steps"]) >= int(
                self._vehicle_repeat_anomaly_steps
            ):
                reasons.append("repeated_control_too_long")
            if min_ttc is not None and min_ttc < 1.0 and snapshot.get("role") == "ego":
                reasons.append("front_ttc_below_1s")
            if reasons:
                anomalies.append(
                    {
                        "formal_env_step": int(step_env),
                        "episode_index": info.get("episode_index", ""),
                        "episode_step": info.get("episode_step", ""),
                        "vehicle_id": vehicle_id,
                        "role": snapshot.get("role", ""),
                        "type_id": snapshot.get("type_id", ""),
                        "reason": "|".join(reasons),
                        "speed_mps": speed_mps,
                        "turn_state": turn_state,
                        "speed_state": speed_state,
                        "static_steps": int(state["static_steps"]),
                        "repeated_control_steps": int(state["repeated_control_steps"]),
                        "ttc": "" if min_ttc is None else float(min_ttc),
                    }
                )

        for stale_id in set(self._vehicle_monitor_state) - current_ids:
            self._vehicle_monitor_state.pop(stale_id, None)

        summary = {
            "formal_env_step": int(step_env),
            "episode_index": info.get("episode_index", ""),
            "episode_step": info.get("episode_step", ""),
            "vehicle_count": len(snapshots),
            "ego_count": sum(1 for item in snapshots if item.get("role") == "ego"),
            "npc_count": sum(1 for item in snapshots if item.get("role") != "ego"),
            "alive_count": sum(1 for item in snapshots if item.get("is_alive", True)),
            "left_count": counts["left"],
            "right_count": counts["right"],
            "straight_count": counts["straight"],
            "accelerating_count": counts["accelerating"],
            "decelerating_count": counts["decelerating"],
            "braking_count": counts["braking"],
            "stopped_count": counts["stopped"],
            "static_vehicle_count": sum(
                1
                for state in self._vehicle_monitor_state.values()
                if int(state.get("static_steps", 0))
                >= int(self._vehicle_static_anomaly_steps)
            ),
            "repeated_control_vehicle_count": sum(
                1
                for state in self._vehicle_monitor_state.values()
                if int(state.get("repeated_control_steps", 0))
                >= int(self._vehicle_repeat_anomaly_steps)
            ),
            "min_front_ttc": "" if min_ttc is None else float(min_ttc),
            "anomaly_count": len(anomalies),
            "anomaly_vehicle_ids": "|".join(
                str(item["vehicle_id"]) for item in anomalies
            ),
        }
        self._append_csv_row(
            self.formal_vehicle_monitor_path,
            self._formal_vehicle_monitor_fields,
            summary,
        )
        for anomaly in anomalies:
            self._append_csv_row(
                self.formal_vehicle_anomaly_path,
                self._formal_vehicle_anomaly_fields,
                anomaly,
            )
        self._record_formal_vehicle_snapshot(step_env, snapshots, summary)
        return summary

    def _write_formal_step_debug(self, step_env, info):
        if not info:
            return
        self._ensure_formal_step_debug_schema()
        row = {}
        for field in self._formal_step_debug_fields:
            if field == "formal_env_step":
                value = int(step_env)
            elif field == "terminal":
                value = bool(info.get("terminal_reason"))
            elif field == "replay_buffer_samples":
                value = len(self.algo.buffer)
            else:
                value = info.get(field, "")
            if isinstance(value, np.generic):
                value = value.item()
            row[field] = value
        self._append_csv_row(
            self.formal_step_debug_path,
            self._formal_step_debug_fields,
            row,
        )

    def _ensure_formal_step_debug_schema(self):
        if (
            not os.path.exists(self.formal_step_debug_path)
            or os.path.getsize(self.formal_step_debug_path) == 0
        ):
            return
        try:
            with open(self.formal_step_debug_path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
        except (OSError, StopIteration, csv.Error):
            header = []
        if tuple(header) == tuple(self._formal_step_debug_fields):
            return
        archive_path = f"{self.formal_step_debug_path}.schema-{int(time())}.bak"
        os.replace(self.formal_step_debug_path, archive_path)
        self._runtime_event(
            "formal_step_debug_schema_rotated",
            {
                "old_path": archive_path,
                "new_path": self.formal_step_debug_path,
            },
        )

    def _record_train_step_info(self, step_env):
        info = getattr(self.algo, "last_info", {}) or {}
        now = time()
        elapsed = max(1e-9, now - self._last_env_speed_time)
        step_delta = max(0, int(step_env) - int(self._last_env_speed_step))
        steps_per_second = float(step_delta) / elapsed
        self._last_env_speed_time = now
        self._last_env_speed_step = int(step_env)
        if isinstance(info, dict):
            info["env_step_wall_time_s"] = float(elapsed)
            info["env_steps_per_second"] = steps_per_second
            info["high_level_steps_per_second"] = steps_per_second / max(
                1,
                int(self.action_repeat),
            )
        self._write_formal_step_debug(step_env, info)
        vehicle_summary = self._record_formal_vehicle_monitor(step_env, info)
        episode_summary = getattr(self.algo, "last_episode_summary", None)
        scalar_due = (
            int(step_env) % int(self._formal_scalar_interval_env_steps) == 0
            or bool(episode_summary)
        )
        if not scalar_due:
            return
        self.writer.add_scalar(
            "control/route_guided_used_train",
            float(info.get("route_guided_used", False)),
            step_env,
        )
        self.writer.add_scalar(
            "control/actor_used_train",
            float(info.get("actor_used", False)),
            step_env,
        )
        scalars = {
            "control/policy_raw_accel_train": info.get("policy_raw_action_accel"),
            "control/policy_raw_steer_train": info.get("policy_raw_action_steer"),
            "control/scaled_accel_train": info.get("scaled_action_accel"),
            "control/scaled_steer_train": info.get("scaled_action_steer"),
            "control/requested_accel_train": info.get("requested_action_accel"),
            "control/requested_steer_train": info.get("requested_action_steer"),
            "control/smoothed_accel_train": info.get("smoothed_action_accel"),
            "control/smoothed_steer_train": info.get("smoothed_action_steer"),
            "control/replay_accel_train": info.get("replay_action_accel"),
            "control/replay_steer_train": info.get("replay_action_steer"),
            "control/throttle_train": info.get("control_throttle"),
            "control/brake_train": info.get("control_brake"),
            "control/steer_train": info.get("control_steer"),
            "control/anti_stall_forced_train": float(info.get("anti_stall_forced", False)),
            "control/anti_stall_active_train": float(info.get("anti_stall_active", False)),
            "reward/task_reward_train": info.get("task_reward"),
            "reward/total_reward_train": info.get("total_reward"),
            "reward/cost_penalty_train": info.get("cost_penalty"),
            "diagnostics/cost_diagnostic_step": info.get("cost_diagnostic"),
            "control/throttle_before_envelope_train": info.get("throttle_before_envelope"),
            "control/throttle_after_envelope_train": info.get("throttle_after_envelope"),
            "control/formal_throttle_cap_train": info.get("formal_throttle_cap"),
            "control/zero_throttle_rate": info.get("zero_throttle_rate"),
            "control/empty_control_rate": info.get("empty_control_rate"),
            "control/formal_emergency_blocked_train": float(
                info.get("formal_emergency_blocked", False)
            ),
            "env/formal_emergency_front_distance": info.get(
                "formal_emergency_front_distance"
            ),
            "env/formal_emergency_distance": info.get("formal_emergency_distance"),
            "control/formal_actor_only_envelope_active_train": float(
                info.get("formal_actor_only_envelope_active", False)
            ),
            "control/formal_actor_only_throttle_cap_train": info.get(
                "formal_actor_only_throttle_cap"
            ),
            "control/formal_actor_only_brake_request_train": info.get(
                "formal_actor_only_brake_request"
            ),
            "control/formal_actor_health_guard_action_prior_active_train": float(
                info.get("formal_actor_health_guard_action_prior_active", False)
            ),
            "action/steer_abs_mean": abs(float(info.get("control_steer", 0.0))),
            "action/throttle_mean": info.get("control_throttle"),
            "action/brake_mean": info.get("control_brake"),
            "control/min_moving_forced_train": float(info.get("min_moving_forced", False)),
            "env/speed_mps_train": info.get("speed_mps"),
            "env/ego_turning_left_train": float(info.get("ego_is_turning_left", False)),
            "env/ego_turning_right_train": float(info.get("ego_is_turning_right", False)),
            "env/ego_straight_train": float(info.get("ego_is_straight", False)),
            "env/ego_accelerating_train": float(info.get("ego_is_accelerating", False)),
            "env/ego_decelerating_train": float(info.get("ego_is_decelerating", False)),
            "env/ego_braking_train": float(info.get("ego_is_braking", False)),
            "env/ego_stopped_train": float(info.get("ego_is_stopped", False)),
            "env/ego_longitudinal_accel_mps2": info.get(
                "ego_longitudinal_accel_mps2"
            ),
            "env/ego_yaw_rate_deg_s": info.get("ego_yaw_rate_deg_s"),
            "env/target_speed_mps_train": info.get("target_speed_mps"),
            "env/max_allowed_speed_mps_train": info.get("max_allowed_speed_mps"),
            "env/max_speed_violation_train": float(
                info.get("max_speed_violation", False)
            ),
            "env/max_speed_violation_mps_train": info.get("max_speed_violation_mps"),
            "env/adaptive_target_speed_train": info.get("adaptive_target_speed"),
            "env/nearby_npc_count_train": info.get("nearby_npc_count"),
            "env/front_vehicle_distance_train": info.get("front_vehicle_distance"),
            "env/front_ttc_train": info.get("front_ttc"),
            "env/route_curvature_train": info.get("route_curvature"),
            "env/adaptive_steer_limit_train": info.get("adaptive_steer_limit"),
            "env/adaptive_throttle_cap_train": info.get("adaptive_throttle_cap"),
            "env/adaptive_safety_distance_train": info.get("adaptive_safety_distance"),
            "env/spawned_npc_vehicles_train": info.get("spawned_npc_vehicles"),
            "env/requested_npc_vehicles_train": info.get("requested_npc_vehicles"),
            "env/target_npc_vehicles_train": info.get("target_npc_vehicles"),
            "env/traffic_pressure_train": info.get("traffic_pressure"),
            "env/lateral_distance_train": info.get("lateral_distance"),
            "env/yaw_error_train": info.get("yaw_error"),
            "env/distance_to_destination_train": info.get("distance_to_destination"),
            "env/front_vehicle_train": float(info.get("front_vehicle", False)),
            "env/local_waypoints_train": info.get("local_waypoints"),
            "env/reset_fail_count": info.get("reset_fail_count"),
            "env/destroy_timeout_count": info.get("destroy_timeout_count"),
            "env/carla_timeout_count": info.get("carla_timeout_count"),
            "env/offroad_consecutive_steps": info.get("offroad_consecutive_steps"),
            "env/route_deviation_consecutive_steps": info.get("route_deviation_consecutive_steps"),
            "env/stuck_consecutive_steps": info.get("stuck_consecutive_steps"),
            "env/emergency_blocked_consecutive_steps": info.get(
                "emergency_blocked_consecutive_steps"
            ),
            "env/progress_stall_consecutive_steps": info.get("progress_stall_consecutive_steps"),
            "env/zero_throttle_consecutive_steps": info.get("zero_throttle_consecutive_steps"),
            "env/empty_control_consecutive_steps": info.get("empty_control_consecutive_steps"),
            "env/steps_per_second": steps_per_second,
            "env/high_level_steps_per_second": info.get(
                "high_level_steps_per_second"
            ),
            "runtime/env_step_wall_time_s": info.get("env_step_wall_time_s"),
            "runtime/cuda_memory_allocated_mb": info.get(
                "cuda_memory_allocated_mb"
            ),
            "runtime/cuda_memory_reserved_mb": info.get("cuda_memory_reserved_mb"),
            "runtime/cuda_max_memory_allocated_mb": info.get(
                "cuda_max_memory_allocated_mb"
            ),
            "runtime/process_cpu_percent_cores": info.get(
                "process_cpu_percent_cores"
            ),
            "runtime/process_cpu_percent_total": info.get(
                "process_cpu_percent_total"
            ),
            "runtime/system_load_1m_percent": info.get("system_load_1m_percent"),
            "runtime/torch_cpu_threads": info.get("torch_cpu_threads"),
            "runtime/gpu_util_percent": info.get("gpu_util_percent"),
            "runtime/gpu_memory_util_percent": info.get("gpu_memory_util_percent"),
            "runtime/gpu_memory_used_mb": info.get("gpu_memory_used_mb"),
            "runtime/gpu_memory_total_mb": info.get("gpu_memory_total_mb"),
            "runtime/gpu_power_draw_w": info.get("gpu_power_draw_w"),
            "runtime/gpu_power_limit_w": info.get("gpu_power_limit_w"),
            "env/offroad_terminal_grace_steps": info.get("offroad_terminal_grace_steps"),
            "env/route_deviation_terminal_grace_steps": info.get("route_deviation_terminal_grace_steps"),
            "env/formal_curriculum_total_steps": info.get("formal_curriculum_total_steps"),
            "train/lagrange": getattr(getattr(self.algo, "lagrange", None), "item", lambda: None)(),
            "train/lag_observed_cost_rate": getattr(
                self.algo, "lagrange_observed_cost_rate", None
            ),
            "train/target_cost_rate": getattr(self.algo, "target_cost_rate", None),
            "train/formal_updates_this_step": info.get("formal_updates_this_step"),
            "train/formal_train_steps_per_iter": info.get("formal_train_steps_per_iter"),
            "train/formal_update_interval_env_steps": info.get(
                "formal_update_interval_env_steps"
            ),
            "train/formal_actor_update_start_steps": info.get(
                "formal_actor_update_start_steps"
            ),
            "train/formal_actor_update_interval": info.get(
                "formal_actor_update_interval"
            ),
            "train/formal_actor_q_loss_scale": info.get(
                "formal_actor_q_loss_scale"
            ),
            "train/formal_actor_updated_this_step": float(
                info.get("formal_actor_updated_this_step", False)
            ),
            "train/learning_steps_sac": info.get("learning_steps_sac"),
            "train/learning_steps_latent": info.get("learning_steps_latent"),
            "train/actor_lr": info.get("actor_lr"),
            "train/critic_lr": info.get("critic_lr"),
            "train/safety_critic_lr": info.get("safety_critic_lr"),
            "train/alpha_lr": info.get("alpha_lr"),
            "train/lagrange_lr": info.get("lagrange_lr"),
            "train/latent_lr": info.get("latent_lr"),
            "loss/actor_live": info.get("loss_actor"),
            "loss/actor_base_live": info.get("loss_actor_base"),
            "loss/actor_prior_live": info.get("loss_actor_prior"),
            "loss/alpha_live": info.get("loss_alpha"),
            "stats/alpha_live": info.get("stats_alpha"),
            "stats/entropy_live": info.get("stats_entropy"),
            "loss/critic_live": info.get("loss_critic"),
            "loss/kld_live": info.get("loss_latent_kld"),
            "loss/reward_live": info.get("loss_latent_reward"),
            "loss/image_live": info.get("loss_latent_image"),
            "loss/cost_live": info.get("loss_latent_cost"),
        }
        steer_limit = float(info.get("formal_max_steer", 1.0) or 1.0)
        scalars["action/steer_saturation_rate"] = float(
            abs(float(info.get("control_steer", 0.0))) >= 0.98 * max(1e-6, steer_limit)
        )
        scalars["policy/action_warmup_fraction"] = info.get(
            "policy_action_warmup_fraction"
        )
        scalars["policy/steer_limit"] = info.get("policy_steer_limit")
        scalars["policy/steer_limited"] = float(
            info.get("policy_steer_limited", False)
        )
        scalars["policy/throttle_limited"] = float(
            info.get("policy_throttle_limited", False)
        )
        scalars["policy/start_accel_floor"] = info.get("policy_start_accel_floor")
        scalars["policy/start_accel_floor_raw"] = info.get(
            "policy_start_accel_floor_raw"
        )
        scalars["policy/start_accel_floor_applied"] = float(
            info.get("policy_start_accel_floor_applied", False)
        )
        self._formal_action_window.append(scalars["action/steer_saturation_rate"])
        if self._formal_action_window:
            scalars["diagnostics/steer_saturation_rate_500"] = float(
                np.mean(self._formal_action_window)
            )
        for tag, value in scalars.items():
            if value is not None:
                self.writer.add_scalar(tag, float(value), step_env)
        if vehicle_summary:
            self.writer.add_scalar(
                "vehicle_monitor/anomaly_count",
                float(vehicle_summary["anomaly_count"]),
                step_env,
            )
            self.writer.add_scalar(
                "vehicle_monitor/static_vehicle_count",
                float(vehicle_summary["static_vehicle_count"]),
                step_env,
            )
            self.writer.add_scalar(
                "vehicle_monitor/repeated_control_vehicle_count",
                float(vehicle_summary["repeated_control_vehicle_count"]),
                step_env,
            )
        if not episode_summary:
            return
        self.writer.add_scalar("episode/length_train", episode_summary["length"], step_env)
        self.writer.add_scalar("episode/length", episode_summary["length"], step_env)
        self.writer.add_scalar("episode/success_train", episode_summary["success"], step_env)
        self.writer.add_scalar("episode/success", episode_summary["success"], step_env)
        self.writer.add_scalar("episode/collision_train", episode_summary["collision"], step_env)
        self.writer.add_scalar("episode/collision_count", episode_summary["collision"], step_env)
        self.writer.add_scalar("episode/timeout_train", episode_summary["timeout"], step_env)
        self.writer.add_scalar("episode/offroad_train", episode_summary["offroad"], step_env)
        self.writer.add_scalar("episode/offroad_count", episode_summary["offroad"], step_env)
        self.writer.add_scalar(
            "episode/solid_or_offroad_wheel_count",
            episode_summary.get("solid_or_offroad_wheel", 0.0),
            step_env,
        )
        self.writer.add_scalar("episode/stuck_count", episode_summary.get("stuck", 0.0), step_env)
        self.writer.add_scalar(
            "episode/idle_no_action_stuck_count",
            episode_summary.get("idle_no_action_stuck", 0.0),
            step_env,
        )
        self.writer.add_scalar(
            "episode/route_deviation_count",
            episode_summary.get("route_deviation", 0.0),
            step_env,
        )
        if episode_summary.get("cost_rate") is not None:
            self.writer.add_scalar("episode/cost_rate", episode_summary["cost_rate"], step_env)
        reward_return = episode_summary.get("reward_return")
        cost_return = episode_summary.get("cost_return")
        if reward_return is not None:
            self.writer.add_scalar("episode/reward_return_train", reward_return, step_env)
            self.writer.add_scalar("episode/reward_return", reward_return, step_env)
            self.writer.add_scalar("episode/total_reward_return", reward_return, step_env)
            beta = 2.0 / float(self.total_reward_ema_window + 1)
            if self._total_reward_ema is None:
                self._total_reward_ema = float(reward_return)
            else:
                self._total_reward_ema = (
                    (1.0 - beta) * float(self._total_reward_ema)
                    + beta * float(reward_return)
                )
            self.writer.add_scalar(
                "episode/total_reward_ema",
                float(self._total_reward_ema),
                step_env,
            )
        if cost_return is not None:
            self.writer.add_scalar("episode/cost_return_train", cost_return, step_env)
            self.writer.add_scalar("episode/cost_return", cost_return, step_env)
        terminal_reason = str(
            episode_summary.get("terminal_reason")
            or info.get("terminal_reason")
            or "unknown"
        )
        low_progress_terminal = terminal_reason in {
            "low_progress_stuck",
            "actor_brake_no_progress_stuck",
            "idle_no_action_stuck",
        }
        self._formal_episode_window.append(
            {
                "length": float(episode_summary["length"]),
                "reward": float(0.0 if reward_return is None else reward_return),
                "cost": float(0.0 if cost_return is None else cost_return),
                "offroad": float(episode_summary.get("offroad", 0.0)),
                "collision": float(episode_summary.get("collision", 0.0)),
                "solid": float(episode_summary.get("solid_or_offroad_wheel", 0.0)),
                "route_deviation": float(
                    episode_summary.get("route_deviation", 0.0)
                ),
                "stuck": float(episode_summary.get("stuck", 0.0)),
                "idle_no_action_stuck": float(
                    episode_summary.get("idle_no_action_stuck", 0.0)
                ),
                "low_progress": float(low_progress_terminal),
                "terminal_reason": terminal_reason,
            }
        )
        if self._formal_episode_window:
            window = list(self._formal_episode_window)
            self.writer.add_scalar(
                "diagnostics/episode_length_median_50",
                float(np.median([item["length"] for item in window])),
                step_env,
            )
            self.writer.add_scalar(
                "diagnostics/reward_return_mean_50",
                float(np.mean([item["reward"] for item in window])),
                step_env,
            )
            self.writer.add_scalar(
                "diagnostics/total_reward_mean_50",
                float(np.mean([item["reward"] for item in window])),
                step_env,
            )
            self.writer.add_scalar(
                "diagnostics/cost_return_mean_50",
                float(np.mean([item["cost"] for item in window])),
                step_env,
            )
            self.writer.add_scalar(
                "diagnostics/offroad_collision_rate_50",
                float(
                    np.mean(
                        [
                            max(
                                item["offroad"],
                                item["collision"],
                                item["solid"],
                                item.get("route_deviation", 0.0),
                            )
                            for item in window
                        ]
                    )
                ),
                step_env,
            )
            min_recovery_episodes = max(
                1,
                int(getattr(self, "_formal_failure_recovery_min_episodes", 30)),
            )
            if len(window) >= min_recovery_episodes:
                recent_window = window[-min(30, len(window)) :]
                recent_count = len(recent_window)
                median_length = float(np.median([item["length"] for item in recent_window]))
                bad_rate = float(
                    np.mean(
                        [
                            max(
                                item["offroad"],
                                item["collision"],
                                item["solid"],
                                item.get("route_deviation", 0.0),
                                item.get("stuck", 0.0),
                                item.get("idle_no_action_stuck", 0.0),
                                item.get("low_progress", 0.0),
                                float(
                                    str(item.get("terminal_reason") or "")
                                    in {
                                        "low_progress_stuck",
                                        "actor_brake_no_progress_stuck",
                                        "idle_no_action_stuck",
                                    }
                                ),
                            )
                            for item in recent_window
                        ]
                    )
                )
                if (
                    bad_rate >= self._formal_failure_recovery_bad_rate_threshold
                    and median_length
                    <= self._formal_failure_recovery_median_length_threshold
                ):
                    terminal_reason_counts = {}
                    for item in recent_window:
                        reason = str(item.get("terminal_reason") or "unknown")
                        terminal_reason_counts[reason] = (
                            terminal_reason_counts.get(reason, 0) + 1
                        )
                    signature = tuple(sorted(terminal_reason_counts.items()))
                    last_step = int(
                        getattr(self, "_last_formal_failure_warning_step", -10**12)
                    )
                    interval = int(
                        getattr(
                            self,
                            "_formal_failure_warning_interval_env_steps",
                            1000,
                        )
                    )
                    warning_due = (
                        int(step_env) - last_step >= interval
                        or signature
                        != getattr(
                            self,
                            "_last_formal_failure_warning_signature",
                            None,
                        )
                    )
                    if warning_due:
                        self._last_formal_failure_warning_step = int(step_env)
                        self._last_formal_failure_warning_signature = signature
                        debug_path = os.path.abspath(self.formal_step_debug_path)
                        recovery_active = self._activate_formal_failure_recovery(
                            step_env,
                            bad_rate,
                            median_length,
                            terminal_reason_counts,
                        )
                        payload = {
                            "step_env": int(step_env),
                            "bad_rate_recent": bad_rate,
                            "median_length_recent": median_length,
                            "recent_episode_count": recent_count,
                            "terminal_reason_counts_recent": terminal_reason_counts,
                            "formal_step_debug_path": debug_path,
                            "recovery_active": bool(recovery_active),
                            "recovery_until_env_step": int(
                                self._formal_failure_recovery_until_env_step
                            ),
                        }
                        self._runtime_event(
                            "formal_rl_early_failure_warning",
                            payload,
                        )
                        print(
                            "Formal RL early failure warning: "
                            f"bad_rate_recent={bad_rate:.3f} "
                            f"median_length_recent={median_length:.1f} "
                            f"recent_episodes={recent_count} "
                            f"terminal_reason_counts={terminal_reason_counts}. "
                            "Recovery active="
                            f"{recovery_active} until_env_step="
                            f"{self._formal_failure_recovery_until_env_step}; "
                            f"debug={debug_path}"
                        )
        if reward_return is not None:
            self._update_formal_reward_window(
                step_env,
                reward_return,
                episode_summary.get("length"),
            )

    def _formal_runtime_training_step_due(
        self,
        step_env,
        episode_summary,
    ):
        if episode_summary:
            return True
        interval = max(int(self.algo.record_interval), int(self.action_repeat), 1)
        return int(step_env) % interval == 0

    def _update_formal_reward_window(
        self,
        step_env,
        reward_return,
        episode_length=None,
    ):
        if not self.show_formal_reward_window:
            return
        try:
            total_reward_value = float(reward_return)
        except (TypeError, ValueError):
            return
        if not np.isfinite(total_reward_value):
            return
        try:
            episode_length_value = float(episode_length)
        except (TypeError, ValueError):
            episode_length_value = float("nan")
        self._formal_total_reward_history.append(
            (int(step_env), total_reward_value, episode_length_value)
        )
        history = self._formal_total_reward_history[-500:]
        x_values = np.array([step for step, _, _ in history], dtype=np.float32)
        total_rewards = np.array([reward for _, reward, _ in history], dtype=np.float32)
        episode_lengths = np.array(
            [length for _, _, length in history],
            dtype=np.float32,
        )

        width, height = 920, 520
        left, right = 78, width - 34
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)

        cv2.putText(
            canvas,
            "Formal RL Episode Total Reward and Episode Length",
            (left, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )

        self._draw_episode_curve(
            canvas,
            x_values=x_values,
            values=total_rewards,
            left=left,
            right=right,
            top=58,
            bottom=258,
            color=(30, 110, 220),
            label="Total reward return",
            last_value=total_reward_value,
            y_axis_label="Total reward return (reward)",
            x_axis_label="Formal env step",
            moving_average_label="Moving average reward (20 episodes)",
        )
        finite_lengths = np.isfinite(episode_lengths)
        if np.any(finite_lengths):
            latest_length = float(episode_lengths[np.where(finite_lengths)[0][-1]])
            self._draw_episode_curve(
                canvas,
                x_values=x_values[finite_lengths],
                values=episode_lengths[finite_lengths],
                left=left,
                right=right,
                top=330,
                bottom=478,
                color=(20, 145, 75),
                label="Episode length",
                last_value=latest_length,
                y_axis_label="Episode length (env steps)",
                x_axis_label="Formal env step",
                moving_average_label=None,
            )

        self._publish_formal_reward_canvas(canvas)
        self._formal_reward_window_ready = True

    def _publish_formal_reward_canvas(self, canvas):
        display_manager = getattr(getattr(self, "env", None), "display_manager", None)
        setter = getattr(display_manager, "set_overlay_image", None)
        display_active = False
        if display_manager is not None:
            display_active = (
                getattr(display_manager, "render_enabled", lambda: False)()
                or getattr(display_manager, "process_render_enabled", lambda: False)()
            )
        if setter is not None:
            setter(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        if display_active and setter is not None:
            if getattr(display_manager, "process_render_enabled", lambda: False)():
                try:
                    display_manager.render()
                except Exception:
                    pass
            return
        if self._publish_formal_reward_pygame_canvas(canvas):
            return
        try:
            cv2.imshow(self._formal_reward_window_name, canvas)
            cv2.waitKey(1)
        except Exception as exc:
            if not getattr(self, "_formal_reward_window_error_logged", False):
                self._formal_reward_window_error_logged = True
                runtime_event = getattr(self, "_runtime_event", None)
                if callable(runtime_event):
                    runtime_event(
                        "formal_reward_window_unavailable",
                        {"error": str(exc)},
                    )

    def _publish_formal_reward_pygame_canvas(self, canvas):
        if bool(getattr(self, "_formal_reward_pygame_closed", False)):
            return False
        try:
            pygame = getattr(self, "_formal_reward_pygame_module", None)
            if pygame is None:
                import pygame as pygame_module

                pygame_module.init()
                pygame_module.font.init()
                self._formal_reward_pygame_module = pygame_module
                pygame = pygame_module
            height, width = canvas.shape[:2]
            display = getattr(self, "_formal_reward_pygame_display", None)
            if display is None or display.get_size() != (width, height):
                display = pygame.display.set_mode((width, height), pygame.SHOWN)
                pygame.display.set_caption(self._formal_reward_window_name)
                self._formal_reward_pygame_display = display
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._formal_reward_pygame_closed = True
                    return False
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            surface = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
            display.blit(surface, (0, 0))
            pygame.display.update()
            return True
        except Exception as exc:
            if not getattr(self, "_formal_reward_pygame_error_logged", False):
                self._formal_reward_pygame_error_logged = True
                runtime_event = getattr(self, "_runtime_event", None)
                if callable(runtime_event):
                    runtime_event(
                        "formal_reward_pygame_window_unavailable",
                        {"error": str(exc)},
                    )
            return False

    @staticmethod
    def _moving_average(values, window=20):
        values = np.asarray(values, dtype=np.float32)
        if len(values) < 2:
            return values
        window = max(1, min(int(window), len(values)))
        kernel = np.ones(window, dtype=np.float32) / float(window)
        return np.convolve(values, kernel, mode="valid")

    def _draw_episode_curve(
        self,
        canvas,
        x_values,
        values,
        left,
        right,
        top,
        bottom,
        color,
        label,
        last_value,
        y_axis_label="Total reward",
        x_axis_label="Formal env step",
        moving_average_label="Moving average",
    ):
        x_values = np.asarray(x_values, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)
        if len(x_values) != len(values):
            x_values = np.arange(len(values), dtype=np.float32)
        cv2.rectangle(canvas, (left, top), (right, bottom), (210, 210, 210), 1)
        x_min = float(np.min(x_values)) if len(x_values) else 0.0
        x_max = float(np.max(x_values)) if len(x_values) else 1.0
        if abs(x_max - x_min) < 1e-6:
            x_max = x_min + 1.0
        y_min = float(np.min(values))
        y_max = float(np.max(values))
        if abs(y_max - y_min) < 1e-6:
            pad = max(1.0, abs(y_max) * 0.1)
            y_min -= pad
            y_max += pad
        else:
            pad = max(1e-6, (y_max - y_min) * 0.08)
            y_min -= pad
            y_max += pad

        points = []
        for x_value, value in zip(x_values, values):
            x_ratio = (float(x_value) - x_min) / (x_max - x_min)
            x = int(left + (right - left) * x_ratio)
            y_ratio = (float(value) - y_min) / (y_max - y_min)
            y = int(bottom - (bottom - top) * y_ratio)
            points.append((x, y))
        if len(points) == 1:
            cv2.circle(canvas, points[0], 4, color, -1)
        else:
            cv2.polylines(canvas, [np.array(points, dtype=np.int32)], False, color, 2)

        mean_values = self._moving_average(values)
        if len(mean_values) >= 2:
            mean_points = []
            mean_offset = len(values) - len(mean_values)
            for index, value in enumerate(mean_values):
                x_index = index + mean_offset
                x_value = float(x_values[x_index])
                x_ratio = (x_value - x_min) / (x_max - x_min)
                x = int(left + (right - left) * x_ratio)
                y_ratio = (float(value) - y_min) / (y_max - y_min)
                y = int(bottom - (bottom - top) * y_ratio)
                mean_points.append((x, y))
            cv2.polylines(
                canvas,
                [np.array(mean_points, dtype=np.int32)],
                False,
                (30, 30, 30),
                1,
            )

        cv2.putText(
            canvas,
            label if not moving_average_label else f"{label} | {moving_average_label}",
            (left, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            x_axis_label,
            (int((left + right) / 2) - 72, bottom + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (60, 60, 60),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            y_axis_label,
            (8, int((top + bottom) / 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (60, 60, 60),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"last={last_value:.3f} min={y_min:.3f} max={y_max:.3f}",
            (left + 160, top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (60, 60, 60),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{y_max:.2f}",
            (8, top + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{y_min:.2f}",
            (8, bottom),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{int(x_min)}",
            (left, bottom + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{int(x_max)}",
            (right - 62, bottom + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )

    def close_visualization_windows(self):
        self._close_formal_reward_pygame_window()
        if not (self.show_opencv_display or self.show_formal_reward_window):
            return
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    def _close_formal_reward_pygame_window(self):
        pygame = getattr(self, "_formal_reward_pygame_module", None)
        if pygame is None:
            return
        try:
            pygame.display.quit()
        except Exception:
            pass
        self._formal_reward_pygame_display = None

    def _run_formal_offline_warmup(self):
        updates = int(self.formal_offline_warmup_updates)
        if updates <= 0:
            return
        replay_samples = self._current_replay_samples()
        batch_size_sac = int(getattr(self.algo, "batch_size_sac", 0))
        required_samples = max(batch_size_sac, 1)
        if replay_samples < required_samples:
            raise RuntimeError(
                "formal offline warmup requires enough envmodel replay samples: "
                f"replay_samples={replay_samples} < required={required_samples}"
            )
        if not self.console_progress_only:
            print(
                "# Formal offline warmup: "
                f"updates={updates} replay_samples={replay_samples}"
            )
        self._runtime_event(
            "formal_offline_warmup_start",
            {"updates": updates, "replay_samples": replay_samples},
        )
        if self.console_progress_only:
            warmup_steps = range(1, updates + 1)
            bar = None
        else:
            bar = tqdm(
                range(1, updates + 1),
                desc="Formal offline warmup",
                total=updates,
                unit="update",
                dynamic_ncols=True,
                mininterval=5.0,
            )
            warmup_steps = bar
        for update in warmup_steps:
            self.algo.update_sac(self.writer)
            self._runtime_training_step(
                "formal_offline_warmup",
                {
                    "warmup_update": int(update),
                    "warmup_updates": int(updates),
                    "learning_steps_sac": int(getattr(self.algo, "learning_steps_sac", 0)),
                    "replay_buffer_samples": replay_samples,
                },
            )
            if bar is not None:
                bar.set_postfix_str(
                    f"sac_step={self.algo.learning_steps_sac}",
                    refresh=False,
                )
            if update % max(1, self.algo.record_interval) == 0:
                self.writer.add_scalar(
                    "formal/offline_warmup_update",
                    update,
                    self.algo.learning_steps_sac,
                )
        self.writer.flush()
        self._runtime_event(
            "formal_offline_warmup_complete",
            {"updates": updates, "learning_steps_sac": int(self.algo.learning_steps_sac)},
        )

    def _reset_formal_replay_buffer_after_reward_override(self):
        if self.training_phase != "formal_rl":
            return
        buffer = getattr(self.algo, "buffer", None)
        if buffer is None:
            return
        previous_samples = int(getattr(buffer, "_n", 0))
        if previous_samples <= 0:
            return
        buffer._n = 0
        buffer._p = 0
        if hasattr(buffer, "rng"):
            buffer.rng = None
        sequence_buffer = getattr(buffer, "buff", None)
        if sequence_buffer is not None and hasattr(sequence_buffer, "reset"):
            sequence_buffer.reset()
        print(
            "# Formal replay buffer reset: reward/cost contract changed; "
            f"discarded_envmodel_samples={previous_samples}"
        )
        self._runtime_event(
            "formal_replay_buffer_reset",
            {
                "reason": "reward_cost_contract_override",
                "discarded_envmodel_samples": previous_samples,
            },
        )

    def _run_formal_bc_warmup(self):
        updates = int(self.formal_bc_warmup_updates)
        if updates <= 0:
            return
        replay_samples = self._current_replay_samples()
        batch_size_sac = int(getattr(self.algo, "batch_size_sac", 0))
        required_samples = max(batch_size_sac, 1)
        if replay_samples < required_samples:
            raise RuntimeError(
                "formal BC warmup requires enough envmodel replay samples: "
                f"replay_samples={replay_samples} < required={required_samples}"
            )
        if not hasattr(self.algo, "update_actor_bc"):
            raise RuntimeError("formal BC warmup requires algo.update_actor_bc().")
        if not self.console_progress_only:
            print(
                "# Formal actor BC warmup: "
                f"updates={updates} replay_samples={replay_samples}"
            )
        self._runtime_event(
            "formal_bc_warmup_start",
            {"updates": updates, "replay_samples": replay_samples},
        )
        if self.console_progress_only:
            warmup_steps = range(1, updates + 1)
            bar = None
        else:
            bar = tqdm(
                range(1, updates + 1),
                desc="Formal actor BC warmup",
                total=updates,
                unit="update",
                dynamic_ncols=True,
                mininterval=5.0,
            )
            warmup_steps = bar
        for update in warmup_steps:
            loss = self.algo.update_actor_bc(self.writer)
            self._runtime_training_step(
                "formal_bc_warmup",
                {
                    "warmup_update": int(update),
                    "warmup_updates": int(updates),
                    "bc_loss": float(loss),
                    "replay_buffer_samples": replay_samples,
                },
            )
            if bar is not None:
                bar.set_postfix_str(f"bc_loss={float(loss):.5f}", refresh=False)
            if update % max(1, self.algo.record_interval) == 0:
                self.writer.add_scalar("formal/bc_warmup_update", update, update)
        self.writer.flush()
        self._capture_formal_actor_recovery_state("formal_bc_warmup_complete")
        self._runtime_event(
            "formal_bc_warmup_complete",
            {"updates": updates},
        )

    def _run_formal_critic_warmup(self):
        updates = int(self.formal_critic_warmup_updates)
        if updates <= 0:
            return
        replay_samples = self._current_replay_samples()
        batch_size_sac = int(getattr(self.algo, "batch_size_sac", 0))
        required_samples = max(batch_size_sac, 1)
        if replay_samples < required_samples:
            raise RuntimeError(
                "formal critic warmup requires enough envmodel replay samples: "
                f"replay_samples={replay_samples} < required={required_samples}"
            )
        if not hasattr(self.algo, "update_critics_only"):
            raise RuntimeError("formal critic warmup requires algo.update_critics_only().")
        if not self.console_progress_only:
            print(
                "# Formal critic warmup: "
                f"updates={updates} replay_samples={replay_samples}"
            )
        self._runtime_event(
            "formal_critic_warmup_start",
            {"updates": updates, "replay_samples": replay_samples},
        )
        if self.console_progress_only:
            warmup_steps = range(1, updates + 1)
            bar = None
        else:
            bar = tqdm(
                range(1, updates + 1),
                desc="Formal critic warmup",
                total=updates,
                unit="update",
                dynamic_ncols=True,
                mininterval=5.0,
            )
            warmup_steps = bar
        for update in warmup_steps:
            self.algo.update_critics_only(self.writer)
            self._runtime_training_step(
                "formal_critic_warmup",
                {
                    "warmup_update": int(update),
                    "warmup_updates": int(updates),
                    "learning_steps_sac": int(getattr(self.algo, "learning_steps_sac", 0)),
                    "replay_buffer_samples": replay_samples,
                },
            )
            if bar is not None:
                bar.set_postfix_str(
                    f"sac_step={self.algo.learning_steps_sac}",
                    refresh=False,
                )
            if update % max(1, self.algo.record_interval) == 0:
                self.writer.add_scalar(
                    "formal/critic_warmup_update",
                    update,
                    self.algo.learning_steps_sac,
                )
        self.writer.flush()
        self._runtime_event(
            "formal_critic_warmup_complete",
            {"updates": updates, "learning_steps_sac": int(self.algo.learning_steps_sac)},
        )

    def _run_formal_rl_phase(
        self,
        collection_step,
        latent_pretrain_step,
        train_step,
        final_train_step,
        t,
    ):
        if self.training_phase == "env_model":
            raise RuntimeError("env_model 入口禁止进入正式 RL 阶段。")
        if train_step >= final_train_step:
            return train_step, t
        self._set_collection_mode(False)
        if not self.console_progress_only:
            if self.freeze_latent_during_formal_rl:
                print("# Updating actor, critic, safe critic; latent model is frozen.")
            else:
                print("# Updating latent, actor, critic, safe critic, model.")
        train_total = max(1, final_train_step * self.action_repeat)
        formal_start_time = time()
        if self.console_progress_only:
            formal_steps = range(train_step + 1, final_train_step + 1)
            bar = None
        else:
            bar = tqdm(
                range(train_step + 1, final_train_step + 1),
                desc="Formal RL training",
                initial=train_step,
                total=final_train_step,
                unit="step",
                dynamic_ncols=True,
                mininterval=5.0,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
            )
            formal_steps = bar
        pending_formal_updates = 0
        for step in formal_steps:
            self._remember_progress(
                "formal_rl_training",
                collection_step,
                latent_pretrain_step,
                train_step,
                t,
            )
            self._set_formal_curriculum_step((step - 1) * self.action_repeat)
            if hasattr(self.algo, "set_formal_env_step"):
                self.algo.set_formal_env_step((step - 1) * self.action_repeat)
            step_env = step * self.action_repeat
            previous_step_env = (step - 1) * self.action_repeat
            self._apply_formal_failure_recovery_state(previous_step_env)
            formal_random_active = (
                previous_step_env
                < self.formal_initial_random_exploration_steps
            )
            scheduled_updates_this_step = self._formal_train_update_count(
                previous_step_env,
                step_env,
                formal_random_active,
            )
            boundary_updates = self._formal_random_replay_boundary_update_count(
                previous_step_env,
                formal_random_active,
            )
            if boundary_updates > 0:
                print(
                    "# Formal random replay boundary update: "
                    f"updates={boundary_updates} "
                    f"formal_env_step={previous_step_env}"
                )
                self._runtime_event(
                    "formal_random_replay_boundary_update",
                    {
                        "formal_rl_env_step": int(previous_step_env),
                        "updates": int(boundary_updates),
                        "formal_random_exploration_steps": int(
                            self.formal_initial_random_exploration_steps
                        ),
                        "train_steps_per_iter": int(self.train_steps_per_iter),
                        "env_steps_per_train_step": int(
                            self.env_steps_per_train_step
                        ),
                    },
                )
                self._run_formal_training_updates(
                    t,
                    boundary_updates,
                    update_actor=False,
                )
            set_formal_random = getattr(
                self.algo,
                "set_formal_random_exploration_active",
                None,
            )
            set_actor_guard_action = getattr(
                self.algo,
                "set_formal_actor_health_guard_active",
                None,
            )
            if set_formal_random is not None:
                set_formal_random(formal_random_active)
            if set_actor_guard_action is not None:
                _, actor_guard_active, _ = self._formal_actor_health_guard_state()
                set_actor_guard_action(actor_guard_active)
            try:
                t = self.algo.step(self.env, self.ob, t, False, self.writer)
            except Exception as exc:
                self._record_train_step_info(step_env)
                self._runtime_training_step(
                    "formal_rl_training_exception",
                    {
                        "formal_rl_step": int(step),
                        "formal_rl_env_step": int(step_env),
                        "formal_updates_this_step": int(scheduled_updates_this_step),
                        "formal_pending_updates": int(pending_formal_updates),
                        "formal_train_steps_per_iter": int(self.train_steps_per_iter),
                        "formal_update_interval_env_steps": int(
                            self.env_steps_per_train_step
                        ),
                        "collection_step": int(collection_step),
                        "latent_pretrain_step": int(latent_pretrain_step),
                        "episode_t": int(t),
                        "error": str(exc),
                        "info": getattr(self.algo, "last_info", {}) or {},
                        "episode_summary": getattr(
                            self.algo, "last_episode_summary", None
                        ),
                    },
                )
                self._save_checkpoint(
                    "formal_rl_training_exception",
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )
                raise
            finally:
                if set_formal_random is not None:
                    set_formal_random(False)
                if set_actor_guard_action is not None:
                    set_actor_guard_action(False)
            self._update_formal_actor_health(getattr(self.algo, "last_info", {}) or {})
            actor_update_allowed, _, _ = self._formal_actor_health_guard_state()
            pending_formal_updates += int(scheduled_updates_this_step)
            burst_env_steps = max(
                int(self.action_repeat),
                int(getattr(self, "formal_update_burst_env_steps", self.action_repeat)),
            )
            burst_due = (
                pending_formal_updates > 0
                and (
                    step_env % burst_env_steps == 0
                    or step >= final_train_step
                    or step_env % self.eval_interval == 0
                    or self._checkpoint_due(step_env, train_total)
                )
            )
            updates_this_step = 0
            if burst_due:
                updates_this_step = self._run_formal_training_updates(
                    t,
                    pending_formal_updates,
                    update_actor=actor_update_allowed,
                )
                pending_formal_updates = 0

            train_step = step
            info = self._annotate_formal_learning_info(
                getattr(self.algo, "last_info", {}) or {},
                updates_this_step,
                scheduled_updates_this_step,
                pending_formal_updates,
                current_step_env=step_env,
            )
            if isinstance(info, dict):
                self.algo.last_info = info
            self._remember_progress(
                "formal_rl_training",
                collection_step,
                latent_pretrain_step,
                train_step,
                t,
            )
            if hasattr(self, "progress_path"):
                self._write_progress(
                    "formal_rl_training",
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )
            self._record_train_step_info(step_env)
            episode_summary = getattr(self.algo, "last_episode_summary", None)
            if self._formal_runtime_training_step_due(step_env, episode_summary):
                self._runtime_training_step(
                    "formal_rl_training",
                    {
                        "formal_rl_step": int(train_step),
                        "formal_rl_env_step": int(step_env),
                        "collection_step": int(collection_step),
                        "latent_pretrain_step": int(latent_pretrain_step),
                        "episode_t": int(t),
                        "learning_steps_sac": int(getattr(self.algo, "learning_steps_sac", 0)),
                        "learning_steps_latent": int(
                            getattr(self.algo, "learning_steps_latent", 0)
                        ),
                        "formal_updates_this_step": int(updates_this_step),
                        "formal_train_steps_per_iter": int(self.train_steps_per_iter),
                        "formal_update_interval_env_steps": int(
                            self.env_steps_per_train_step
                        ),
                        "info": info,
                        "episode_summary": episode_summary,
                    },
                )
            global_env_step = (collection_step + step) * self.action_repeat
            if bar is not None:
                bar.set_postfix_str(
                    f"formal_env_step={step_env} global_env_step={global_env_step}",
                    refresh=False,
                )
            self._print_formal_console_progress(step_env, train_total, formal_start_time)
            if step_env % self.eval_interval == 0:
                self.evaluate(step_env)
                self.algo.save_model(self.model_dir)
            if (
                (not formal_random_active)
                and step_env % 1000 == 0
                and int(getattr(self.algo, "learning_steps_sac", 0)) > 0
            ):
                scheds = list(self.algo.scheds)
                if self.freeze_latent_during_formal_rl and scheds:
                    scheds = scheds[:-1]
                for sched in scheds:
                    if self._scheduler_ready_to_step(sched):
                        sched.step()
            if (not formal_random_active) and step_env % self.algo.record_interval == 0:
                self._record_train_scalars(step_env)
            if self._checkpoint_due(step_env, train_total):
                self._save_checkpoint(
                    "formal_rl_training",
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )
        self._save_checkpoint(
            "formal_rl_training_complete",
            collection_step,
            latent_pretrain_step,
            train_step,
            t,
        )
        self._print_formal_console_progress(train_total, train_total, formal_start_time, force=True)
        return train_step, t

    def _save_emergency_checkpoint(self):
        progress = getattr(self, "_runtime_progress", None)
        if progress is None:
            return
        self._runtime_event("emergency_checkpoint_start", dict(progress))
        self._save_checkpoint(
            f"{progress['phase']}_exception",
            progress["collection_step"],
            progress["latent_pretrain_step"],
            progress["train_step"],
            progress["episode_t"],
        )
        self._runtime_event("emergency_checkpoint_complete", dict(progress))

    def train(self):
        self._runtime_event(
            "trainer_train_start",
            {
                "num_steps": int(self.num_steps),
                "initial_collection_steps": int(self.initial_collection_steps),
                "collection_curriculum_plan": self.collection_curriculum_plan,
                "initial_learning_steps": int(self.initial_learning_steps),
                "action_repeat": int(self.action_repeat),
            },
        )
        try:
            self._train_impl()
            self._runtime_event("trainer_train_complete")
        except BaseException as exc:
            self._runtime_exception("trainer_train_exception", exc)
            raise
        finally:
            try:
                self._flush_csv_buffers()
            except (OSError, RuntimeError, ValueError) as flush_exc:
                print(f"Failed to flush CSV buffers: {flush_exc}", file=sys.stderr)
            logger = current_run_logger() or self.runtime_logger
            if logger is not None:
                logger.flush()

    def _train_impl(self):
        self.start_time = time()
        self._last_env_speed_time = self.start_time
        self._last_env_speed_step = 0
        self._validate_existing_training_contract_file()
        self._validate_existing_training_context_file()
        checkpoint = self._load_checkpoint_if_available()
        self._write_training_contract_snapshot()
        self._write_training_context_snapshot()
        final_train_step = self.num_steps // self.action_repeat

        if self.training_phase == "formal_rl":
            if not self.console_progress_only:
                print("# Enter formal RL branch: skip environment collection and latent pretraining.")
            checkpoint_phase = str(checkpoint.get("phase", "")) if checkpoint else ""
            resume_formal_rl = "formal" in checkpoint_phase or "rl" in checkpoint_phase
            if resume_formal_rl:
                collection_step, latent_pretrain_step, train_step = (
                    self._initial_phase_steps(checkpoint, final_train_step)
                )
                t = int(checkpoint.get("episode_t", 0))
                if not self.console_progress_only:
                    print(
                        "# Resume formal ego RL checkpoint: "
                        f"formal_rl_step={train_step} "
                        f"formal_env_step={train_step * self.action_repeat}"
                    )
            else:
                collection_step, latent_pretrain_step = (
                    self._load_environment_model_for_formal_rl()
                )
                train_step = 0
                t = 0
            if (
                collection_step < self.initial_collection_steps
                or latent_pretrain_step < self.initial_learning_steps
            ):
                raise RuntimeError(
                    "formal_rl 入口只能使用已完成的环境模型："
                    f"collection={collection_step}/{self.initial_collection_steps} "
                    f"latent={latent_pretrain_step}/{self.initial_learning_steps}"
                )
            if not self.console_progress_only:
                self._announce_formal_rl_environment_model()
            if train_step == 0:
                if not self.console_progress_only:
                    print(
                        "# Formal ego RL starts from step 1; "
                        "environment collection steps are not counted. "
                        "formal_rl_step=0"
                    )
                self._run_formal_bc_warmup()
                self._run_formal_critic_warmup()
                self._run_formal_offline_warmup()
            self._set_collection_mode(False)
            t = self._reset_training_episode()
            self._remember_progress(
                "formal_rl_training",
                collection_step,
                latent_pretrain_step,
                train_step,
                t,
            )
            try:
                self._run_formal_rl_phase(
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    final_train_step,
                    t,
                )
            except Exception:
                try:
                    self._save_emergency_checkpoint()
                except (OSError, RuntimeError, ValueError) as save_exc:
                    print(f"Failed to save emergency checkpoint: {save_exc}")
                raise
            finally:
                try:
                    self._flush_csv_buffers()
                except (OSError, RuntimeError, ValueError) as flush_exc:
                    print(f"Failed to flush CSV buffers: {flush_exc}", file=sys.stderr)
                self.writer.flush()
                sleep(1)
            return

        checkpoint_phase = str(checkpoint.get("phase", "")) if checkpoint else ""
        resume_formal_rl = "formal" in checkpoint_phase or "rl" in checkpoint_phase
        collection_step, latent_pretrain_step, train_step = self._initial_phase_steps(
            checkpoint,
            final_train_step,
        )
        t = int(checkpoint.get("episode_t", 0)) if checkpoint else 0
        self._remember_progress(
            "environment_collection",
            collection_step,
            latent_pretrain_step,
            train_step,
            t,
        )

        try:
            if collection_step < self.initial_collection_steps:
                self._set_collection_mode(True)
                t = self._reset_training_episode()
                self._remember_progress(
                    "environment_collection",
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )
                collection_step, t = self._run_collection_phase(
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )
            self._set_collection_mode(False)
            latent_pretrain_step = self._run_latent_pretraining_phase(
                collection_step,
                latent_pretrain_step,
                train_step,
                t,
            )
            if self.training_phase == "env_model":
                print("# Environment model training complete; skip formal ego RL.")
                return
            if not resume_formal_rl:
                train_step = 0
            if train_step < final_train_step:
                self._announce_formal_rl_environment_model()
                if train_step == 0:
                    print(
                        "# Formal ego RL starts from step 1; "
                        "environment collection steps are not counted. "
                        "formal_rl_step=0"
                    )
                    self._run_formal_bc_warmup()
                    self._run_formal_critic_warmup()
                    self._run_formal_offline_warmup()
                self._set_collection_mode(False)
                t = self._reset_training_episode()
                self._remember_progress(
                    "formal_rl_training",
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )
                self._run_formal_rl_phase(
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    final_train_step,
                    t,
                )
            else:
                print(
                    "Checkpoint already complete: "
                    f"formal_rl_step={train_step}/{final_train_step} "
                    f"env_step={train_step * self.action_repeat}/{self.num_steps}. "
                    "No remaining training steps."
                )
        except Exception:
            try:
                self._save_emergency_checkpoint()
            except (OSError, RuntimeError, ValueError) as save_exc:
                print(f"Failed to save emergency checkpoint: {save_exc}")
            raise
        finally:
            try:
                self._flush_csv_buffers()
            except (OSError, RuntimeError, ValueError) as flush_exc:
                print(f"Failed to flush CSV buffers: {flush_exc}", file=sys.stderr)
            self.writer.flush()
            sleep(1)
    
    def debug_save_obs(self, state, name, step=0):
        self.writer.add_image(f"observation_{name}", state.astype(np.uint8), global_step=step)

    def _current_observation_image(self):
        im_camera = self.ob_test.state["camera"][0][-1]
        im_lidar = self.ob_test.state["lidar"][0][-1]
        im_birdeye = self.ob_test.state["birdeye"][0][-1]
        return np.concatenate([im_camera, im_lidar, im_birdeye], axis=2).astype("uint8")

    def _current_reconstruction(self):
        rec_camera, rec_lidar, rec_birdeye = sample_reproduction_sensors(
            self.algo.latent,
            self.algo.device,
            self.ob_test.state,
            np.array([self.ob_test._action]),
        )
        reconstruction = np.concatenate(
            [rec_camera[0][-1], rec_lidar[0][-1], rec_birdeye[0][-1]],
            axis=2,
        )
        return (reconstruction * 255).astype("uint8")

    def _append_eval_video_frame(self, obs_list, recons_list):
        obs_list.append(self._current_observation_image())
        recons_list.append(self._current_reconstruction())

    def _dump_eval_reconstruction(self, step_env):
        eval_img = np.concatenate(
            [self._current_observation_image(), self._current_reconstruction()],
            axis=1,
        )
        self.debug_save_obs(eval_img, "original_vs_reconstruction", step_env)

    def _playback_frame(self, state):
        row_segment = np.ones((3, 64, 2)) * 255
        img = np.concatenate(
            [
                state['camera'],
                row_segment,
                state['lidar'],
                row_segment,
                state['birdeye'],
            ],
            axis=2,
        ) / 255.0
        rec_camera, rec_lidar, rec_birdeye = sample_reproduction_sensors(
            self.algo.latent,
            self.algo.device,
            self.ob_test.state,
            np.array([self.ob_test._action]),
        )
        rec = np.concatenate(
            [
                rec_camera[0][-1],
                row_segment,
                rec_lidar[0][-1],
                row_segment,
                rec_birdeye[0][-1],
            ],
            axis=2,
        )
        col_segment = np.ones((3, 2, 64 * 3 + 2 * 2)) * 255
        return np.concatenate([img, col_segment, rec], axis=1)

    def _show_playback_frame(self, img_concat):
        if not self.show_opencv_display:
            return False
        img_size = 128
        img_concat = img_concat.transpose((1, 2, 0))[:, :, ::-1]
        cv2.imshow('Playback', cv2.resize(img_concat, (img_size * 3 + 4, img_size * 2 + 2)))
        return cv2.waitKey(1) & 0xFF == ord('q')

    def _evaluate_episode(self, record_video, step_env, video_spf):
        if hasattr(self.env_test, "set_collection_mode"):
            self.env_test.set_collection_mode(False)
        self._reset_latent_state()
        state, _ = self.env_test.reset()
        self.ob_test.reset_episode(state)
        episode_return = 0.0
        cost_return = 0.0
        eval_step = 0
        route_guided_steps = 0.0
        actor_steps = 0.0
        last_info = {}
        steps_until_dump_obs = 20
        obs_list = []
        recons_list = []

        while True:
            action = self.algo.exploit(self.ob_test)
            if record_video and eval_step % video_spf == 0:
                self._append_eval_video_frame(obs_list, recons_list)
            if steps_until_dump_obs == 0:
                self._dump_eval_reconstruction(step_env)
            steps_until_dump_obs -= 1

            state, reward, done, trunc, info = self.env_test.step(action)
            if info.get("route_guided_used", False):
                raise RuntimeError("Evaluation used route-guided PID despite actor-only mode.")
            last_info = info
            cost = info["cost"]
            self.ob_test.append(state, action)
            episode_return += reward
            cost_return += cost
            eval_step += 1
            route_guided_steps += float(info.get("route_guided_used", False))
            actor_steps += float(info.get("actor_used", False))

            if self._show_playback_frame(self._playback_frame(state)):
                break
            max_eval_steps = getattr(self.env_test, "_max_episode_steps", self.env._max_episode_steps)
            if done or trunc or eval_step > max_eval_steps:
                break
        episode_length = max(1, eval_step)
        stats = {
            "success": float(last_info.get("is_success", False)),
            "collision": float(last_info.get("is_collision", False)),
            "timeout": float(last_info.get("is_timeout", False)),
            "offroad": float(last_info.get("is_offroad", False)),
            "length": float(eval_step),
            "route_guided_used_rate": route_guided_steps / episode_length,
            "actor_used_rate": actor_steps / episode_length,
        }
        return episode_return, cost_return, obs_list, recons_list, stats

    def _write_eval_video(self, obs_list, recons_list, step_env, video_fps):
        if not obs_list or not recons_list:
            return
        video = np.concatenate([obs_list, recons_list], axis=2)
        self.writer.add_video("video/eval", [video], global_step=step_env, fps=video_fps)

    def _log_evaluation(self, step_env, reward_returns, cost_returns, eval_stats):
        self.log["step"].append(step_env)
        mean_reward_return = np.mean(reward_returns)
        mean_cost_return = np.mean(cost_returns)
        median_reward_return = np.median(reward_returns)
        median_cost_return = np.median(cost_returns)
        self.log["return"].append(mean_reward_return)
        self.log["cost"].append(mean_cost_return)
        pd.DataFrame(self.log).to_csv(self.csv_path, index=False)

        self.writer.add_scalar("return/test", mean_reward_return, step_env)
        self.writer.add_scalar("return/test_median", median_reward_return, step_env)
        self.writer.add_histogram("return/test_hist", np.array(reward_returns), step_env)
        self.writer.add_scalar("cost/test", mean_cost_return, step_env)
        self.writer.add_scalar("cost/test_median", median_cost_return, step_env)
        self.writer.add_histogram("cost/test_hist", np.array(cost_returns), step_env)
        self.writer.add_scalar("eval/success_rate", np.mean([s["success"] for s in eval_stats]), step_env)
        self.writer.add_scalar("eval/collision_rate", np.mean([s["collision"] for s in eval_stats]), step_env)
        self.writer.add_scalar("eval/timeout_rate", np.mean([s["timeout"] for s in eval_stats]), step_env)
        self.writer.add_scalar("eval/offroad_rate", np.mean([s["offroad"] for s in eval_stats]), step_env)
        self.writer.add_scalar("eval/avg_episode_length", np.mean([s["length"] for s in eval_stats]), step_env)
        self.writer.add_scalar(
            "eval/route_guided_used_rate",
            np.mean([s["route_guided_used_rate"] for s in eval_stats]),
            step_env,
        )
        if not self.console_progress_only:
            print(
                f"Steps: {step_env:<6}   Return: {mean_reward_return:<5.1f} "
                f"CostRet: {mean_cost_return:<5.1f}   Time: {self.time}"
            )

    def evaluate(self, step_env):
        if hasattr(self.env_test, "set_collection_mode"):
            self.env_test.set_collection_mode(False)
        reward_returns = []
        cost_returns = []
        eval_stats = []
        obs_list = []
        recons_list = []
        video_spf = 4 // self.action_repeat
        video_fps = 25 / video_spf

        for episode_index in range(self.num_eval_episodes):
            result = self._evaluate_episode(episode_index == 0, step_env, video_spf)
            episode_return, cost_return, episode_obs, episode_recons, stats = result
            if episode_index == 0:
                obs_list = episode_obs
                recons_list = episode_recons
            reward_returns.append(episode_return)
            cost_returns.append(cost_return)
            eval_stats.append(stats)

        if self.show_opencv_display:
            cv2.destroyAllWindows()
        self._reset_latent_state()
        self._write_eval_video(obs_list, recons_list, step_env, video_fps)
        self._log_evaluation(step_env, reward_returns, cost_returns, eval_stats)

    def play(self, num_play_episodes=1):
        if hasattr(self.env_test, "set_collection_mode"):
            self.env_test.set_collection_mode(False)

        for _ in range(num_play_episodes):

            self._reset_latent_state()

            state, _ = self.env_test.reset()
            self.ob_test.reset_episode(state)

            while True:
                
                action = self.algo.exploit(self.ob_test) #exploit
                state, _, done, trunc, info = self.env_test.step(action)
                if info.get("route_guided_used", False):
                    raise RuntimeError("Playback used route-guided PID despite actor-only mode.")
                self.ob_test.append(state, action)
                if self._show_playback_frame(self._playback_frame(state)):
                    break
                if done or trunc:
                    break

        if self.show_opencv_display:
            cv2.destroyAllWindows()

    @property
    def time(self):
        return str(timedelta(seconds=int(time() - self.start_time)))
