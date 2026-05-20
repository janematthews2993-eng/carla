# ruff: noqa: E402
"""统一管理 CARLA 环境参数。

本文件只保存两个入口脚本共用的环境契约参数。
采集步数、训练步数、窗口按钮等运行配置分别写在 train_env_model.py 和 train_ego_rl.py 顶端。
正式 RL 必须锁定到现有 envmodel 的训练契约：20 m/s、budget=75、95 NPC。
"""

import json
import os

from train_safe import (
    ROUNDABOUT_DESTINATION as TRAIN_SAFE_ROUNDABOUT_DESTINATION,
    ROUNDABOUT_START as TRAIN_SAFE_ROUNDABOUT_START,
    params as TRAIN_SAFE_ENVIRONMENT_PARAMS,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ========================= 用户环境参数配置区 =========================
# 现有环境模型目录：正式 RL 只读取这里的 latent.pth、replay_buffer.pt、metadata.json。
USER_ENV_MODEL_PARENT_DIR = PROJECT_ROOT
USER_ENV_MODEL_NAME = "envmodel"
USER_ENV_MODEL_DIR = os.path.join(USER_ENV_MODEL_PARENT_DIR, USER_ENV_MODEL_NAME)

# CARLA 固定路径。
USER_CARLA_ROOT = "/home/li/桌面/CARLA_0.9.16"

# envmodel 契约锁：禁止旧契约静默通过。
USER_ENV_MODEL_CONTRACT_SCHEMA_VERSION = 2
USER_ALLOW_LEGACY_ENV_MODEL_CONTRACT = False

# 交通流参数：必须和现有 envmodel 源训练上下文一致。
USER_NPC_VEHICLES = 95
USER_MINIMUM_SPAWNED_NPC_VEHICLES = 1
USER_NPC_SPAWN_MODE = "base1"
USER_NPC_BASE1_SPAWN_RADIUS_M = 100.0
USER_NPC_SPAWN_EXCLUSION_RADIUS = 8.0
USER_NPC_RANDOMIZE_EACH_EPISODE = False
USER_TM_DISTANCE = 3.0
USER_TM_HYBRID_PHYSICS = False
USER_TM_HYBRID_RADIUS = 70.0
USER_TM_SPEED_DIFFERENCE = -40.0
USER_TM_DISABLE_AUTO_LANE_CHANGE = True

# Ego 速度契约：20 m/s = 72 km/h；不能改成 20 km/h，除非重新训练 envmodel。
USER_EGO_TARGET_SPEED_MPS = 20.0
USER_EGO_TARGET_SPEED_KMH = USER_EGO_TARGET_SPEED_MPS * 3.6
USER_EGO_MAX_ALLOWED_SPEED_MPS = 20.0
USER_COST_DESIRED_SPEED_MPS = 20.0

# 环岛路线：必须和 envmodel 源 reward_cost_contract.json 一致。
USER_ROUNDABOUT_ROUTE = {
    "start": list(TRAIN_SAFE_ROUNDABOUT_START),
    "destination": list(TRAIN_SAFE_ROUNDABOUT_DESTINATION),
}

# 正式 RL actor-only 控制：禁止 PID、anti-stall 强制油门和转向安全接管。
USER_FORMAL_MAX_STEER = 0.3
USER_FORMAL_MAX_STEER_CONTROL_DELTA = 0.03
USER_FORMAL_RL_DISABLE_ANTI_STALL = True
USER_FORMAL_STEER_SAFETY_CLAMP = False
USER_ADAPTIVE_CONTROL_ENABLED = False
USER_FORMAL_CURRICULUM_ENABLED = False
USER_FORMAL_NPC_CURRICULUM_ENABLED = False
USER_FORMAL_NPC_WARMUP_VEHICLES = USER_NPC_VEHICLES
USER_FORMAL_CURRICULUM_WARMUP_STEPS = 30000
USER_FORMAL_CURRICULUM_INITIAL_GRACE_MULTIPLIER = 1.0
USER_FORMAL_CURRICULUM_INITIAL_THROTTLE_CAP = 1.0
USER_FORMAL_STEER_SATURATION_THROTTLE_CAP = 1.0

# 只保留物理边界和最高速度刹车；不替 actor 选择路线或油门。
USER_CONTROL_SMOOTHING_ALPHA = 0.55
USER_MAX_ACCEL_DELTA = 0.9
USER_MAX_STEER_DELTA = 0.12
USER_MAX_STEER_CONTROL_DELTA = 0.05
USER_MAX_THROTTLE_DELTA = 0.18
USER_MAX_BRAKE_DELTA = 0.06
USER_FORMAL_BRAKE_DEADBAND = 0.75
USER_FORMAL_MAX_BRAKE = 0.25
USER_FORMAL_MIN_EGO_SPEED = 4.0
USER_FORMAL_ANTI_STALL_SPEED = 1.2
USER_FORMAL_MIN_MOVING_THROTTLE = 0.28
USER_FORMAL_ANTI_STALL_THROTTLE = 0.45
USER_RESET_START_SPEED = 3.0

# 终止规则：任意轮子到实线外/路外立即终止并写入 replay。
USER_FORMAL_TERMINATE_ON_SOLID_OR_OFFROAD = True
USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS = 0
USER_OFFROAD_TERMINAL_GRACE_STEPS = 0
USER_TERMINATE_ON_OFFROAD = True
USER_TERMINATE_ON_ROUTE_DEVIATION = True
USER_ROUTE_DEVIATION_TERMINAL_DISTANCE_M = 4.8
USER_ROUTE_DEVIATION_GRACE_STEPS = 16
USER_FORMAL_IDLE_STUCK_GRACE_STEPS = 40
USER_FORMAL_EMERGENCY_BLOCKED_GRACE_STEPS = 12

# route-guided PID 只允许在 envmodel collection 阶段使用。
USER_ROUTE_GUIDED_COLLECTION = True
USER_ROUTE_GUIDED_LOOKAHEAD = 5
USER_ROUTE_GUIDED_TARGET_DISTANCE = 6.0
USER_ROUTE_GUIDED_REPLAN_INTERVAL = 5
USER_ROUTE_GUIDED_REPLAN_DISTANCE = 2.0
USER_ROUTE_GUIDED_MAX_STEER = 0.85
USER_ROUTE_GUIDED_MIN_START_THROTTLE = 0.7
USER_ROUTE_GUIDED_RESET_WARMUP_TICKS = 20
USER_ROUTE_GUIDED_STRICT_CONTROL = True
USER_FORCE_ROUTE_GUIDED_PID_CONTROL = False
USER_ROUTE_REFERENCE_START_TO_DESTINATION = True
USER_COLLECTION_PID_NOISE = True
USER_COLLECTION_STEER_NOISE_STD = 0.03
USER_COLLECTION_ACCEL_NOISE_STD = 0.05
USER_COLLECTION_NOISE_DECAY_STEPS = 5000

# 传感器、显示和调试线。
USER_IMAGE_SIZE = 64
USER_IMAGE_NOISE = 0.4
USER_DRAW_GLOBAL_ROUTE_BLUE_LINE = False
USER_GLOBAL_ROUTE_BLUE_LINE_LIFE_TIME = 1.0
USER_GLOBAL_ROUTE_BLUE_LINE_THICKNESS = 0.15

USER_SCENARIO_OVERRIDES = {"roundabout": USER_ROUNDABOUT_ROUTE}


def clone_config_value(value):
    if isinstance(value, dict):
        return {key: clone_config_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_config_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_config_value(item) for item in value)
    return value


def _runtime_value(runtime_config, key):
    if runtime_config is None or key not in runtime_config:
        raise KeyError(f"入口脚本缺少运行配置：{key}")
    return runtime_config[key]


def _base_environment_params(runtime_config):
    environment_params = {
        key: clone_config_value(value)
        for key, value in TRAIN_SAFE_ENVIRONMENT_PARAMS.items()
    }
    environment_params.update(
        {
            "number_of_vehicles": USER_NPC_VEHICLES,
            "minimum_spawned_npc_vehicles": USER_MINIMUM_SPAWNED_NPC_VEHICLES,
            "number_of_walkers": 0,
            "town": "Town03",
            "npc_spawn_mode": USER_NPC_SPAWN_MODE,
            "npc_base1_spawn_radius_m": USER_NPC_BASE1_SPAWN_RADIUS_M,
            "npc_spawn_exclusion_radius": USER_NPC_SPAWN_EXCLUSION_RADIUS,
            "tm_randomize_seed_per_reset": USER_NPC_RANDOMIZE_EACH_EPISODE,
            "tm_distance": USER_TM_DISTANCE,
            "tm_hybrid_physics": USER_TM_HYBRID_PHYSICS,
            "tm_hybrid_radius": USER_TM_HYBRID_RADIUS,
            "tm_speed_difference": USER_TM_SPEED_DIFFERENCE,
            "tm_disable_auto_lane_change": USER_TM_DISABLE_AUTO_LANE_CHANGE,
            "desired_speed": USER_EGO_TARGET_SPEED_KMH,
            "pid_target_speed_kmh": USER_EGO_TARGET_SPEED_KMH,
            "target_speed_mps": USER_EGO_TARGET_SPEED_MPS,
            "max_allowed_speed_mps": USER_EGO_MAX_ALLOWED_SPEED_MPS,
            "cost_desired_speed_mps": USER_COST_DESIRED_SPEED_MPS,
            "speed_reward_band_mps": 4.0 / 3.6,
            "control_smoothing_alpha": USER_CONTROL_SMOOTHING_ALPHA,
            "max_accel_delta": USER_MAX_ACCEL_DELTA,
            "max_steer_delta": USER_MAX_STEER_DELTA,
            "max_steer_control_delta": USER_MAX_STEER_CONTROL_DELTA,
            "max_throttle_delta": USER_MAX_THROTTLE_DELTA,
            "max_brake_delta": USER_MAX_BRAKE_DELTA,
            "brake_deadband": USER_FORMAL_BRAKE_DEADBAND,
            "max_brake": USER_FORMAL_MAX_BRAKE,
            "formal_max_steer": USER_FORMAL_MAX_STEER,
            "formal_max_steer_control_delta": USER_FORMAL_MAX_STEER_CONTROL_DELTA,
            "min_ego_speed": USER_FORMAL_MIN_EGO_SPEED,
            "anti_stall_speed": USER_FORMAL_ANTI_STALL_SPEED,
            "min_moving_throttle": USER_FORMAL_MIN_MOVING_THROTTLE,
            "anti_stall_throttle": USER_FORMAL_ANTI_STALL_THROTTLE,
            "reset_start_speed": USER_RESET_START_SPEED,
            "formal_rl_disable_anti_stall": USER_FORMAL_RL_DISABLE_ANTI_STALL,
            "formal_pid_forbidden": True,
            "anti_stall_pid_free": True,
            "steer_safety_clamp": USER_FORMAL_STEER_SAFETY_CLAMP,
            "adaptive_control_enabled": USER_ADAPTIVE_CONTROL_ENABLED,
            "adaptive_reference_npc_vehicles": USER_NPC_VEHICLES,
            "formal_terminate_on_solid_or_offroad": (
                USER_FORMAL_TERMINATE_ON_SOLID_OR_OFFROAD
            ),
            "solid_or_offroad_terminal_grace_steps": (
                USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS
            ),
            "terminate_on_offroad": USER_TERMINATE_ON_OFFROAD,
            "offroad_terminal_grace_steps": USER_OFFROAD_TERMINAL_GRACE_STEPS,
            "terminate_on_route_deviation": USER_TERMINATE_ON_ROUTE_DEVIATION,
            "route_deviation_terminal_distance": (
                USER_ROUTE_DEVIATION_TERMINAL_DISTANCE_M
            ),
            "route_deviation_grace_steps": USER_ROUTE_DEVIATION_GRACE_STEPS,
            "stuck_terminal_grace_steps": USER_FORMAL_IDLE_STUCK_GRACE_STEPS,
            "emergency_blocked_stuck_grace_steps": (
                USER_FORMAL_EMERGENCY_BLOCKED_GRACE_STEPS
            ),
            "formal_curriculum_enabled": USER_FORMAL_CURRICULUM_ENABLED,
            "formal_curriculum_warmup_steps": USER_FORMAL_CURRICULUM_WARMUP_STEPS,
            "formal_curriculum_initial_grace_multiplier": (
                USER_FORMAL_CURRICULUM_INITIAL_GRACE_MULTIPLIER
            ),
            "formal_npc_curriculum_enabled": USER_FORMAL_NPC_CURRICULUM_ENABLED,
            "formal_npc_warmup_vehicles": USER_FORMAL_NPC_WARMUP_VEHICLES,
            "formal_npc_curriculum_warmup_steps": USER_FORMAL_CURRICULUM_WARMUP_STEPS,
            "formal_curriculum_initial_throttle_cap": (
                USER_FORMAL_CURRICULUM_INITIAL_THROTTLE_CAP
            ),
            "formal_steer_saturation_throttle_cap": (
                USER_FORMAL_STEER_SATURATION_THROTTLE_CAP
            ),
            "physics_ticks_per_step": _runtime_value(
                runtime_config, "physics_ticks_per_step"
            ),
            "sensor_wait_timeout": _runtime_value(
                runtime_config, "sensor_wait_timeout"
            ),
            "carla_no_rendering_mode": _runtime_value(
                runtime_config, "carla_no_rendering_mode"
            ),
            "route_guided_collection": USER_ROUTE_GUIDED_COLLECTION,
            "route_guided_lookahead": USER_ROUTE_GUIDED_LOOKAHEAD,
            "route_guided_target_distance": USER_ROUTE_GUIDED_TARGET_DISTANCE,
            "route_guided_replan_interval": USER_ROUTE_GUIDED_REPLAN_INTERVAL,
            "route_guided_replan_distance": USER_ROUTE_GUIDED_REPLAN_DISTANCE,
            "route_guided_max_steer": USER_ROUTE_GUIDED_MAX_STEER,
            "route_guided_min_start_throttle": USER_ROUTE_GUIDED_MIN_START_THROTTLE,
            "route_guided_reset_warmup_ticks": USER_ROUTE_GUIDED_RESET_WARMUP_TICKS,
            "route_guided_strict_control": USER_ROUTE_GUIDED_STRICT_CONTROL,
            "route_reference_start_to_destination": (
                USER_ROUTE_REFERENCE_START_TO_DESTINATION
            ),
            "force_route_guided_pid_control": USER_FORCE_ROUTE_GUIDED_PID_CONTROL,
            "collection_pid_noise": USER_COLLECTION_PID_NOISE,
            "collection_steer_noise_std": USER_COLLECTION_STEER_NOISE_STD,
            "collection_accel_noise_std": USER_COLLECTION_ACCEL_NOISE_STD,
            "collection_noise_decay_steps": USER_COLLECTION_NOISE_DECAY_STEPS,
            "draw_global_route_blue_line": USER_DRAW_GLOBAL_ROUTE_BLUE_LINE,
            "global_route_blue_line_life_time": (
                USER_GLOBAL_ROUTE_BLUE_LINE_LIFE_TIME
            ),
            "global_route_blue_line_thickness": (
                USER_GLOBAL_ROUTE_BLUE_LINE_THICKNESS
            ),
            "max_time_episode": _runtime_value(runtime_config, "max_episode_steps"),
            "start": USER_ROUNDABOUT_ROUTE["start"].copy(),
            "destination": USER_ROUNDABOUT_ROUTE["destination"].copy(),
            "allow_legacy_env_model_contract": USER_ALLOW_LEGACY_ENV_MODEL_CONTRACT,
        }
    )
    return environment_params


def make_environment_params(phase, runtime_config):
    environment_params = _base_environment_params(runtime_config)
    if phase == "env_model":
        environment_params["enable_display"] = bool(
            _runtime_value(runtime_config, "show_pygame_window")
        )
        environment_params["show_opencv_display"] = False
    elif phase == "formal_rl":
        environment_params["enable_display"] = bool(
            _runtime_value(runtime_config, "show_pygame_window")
        )
        environment_params["show_opencv_display"] = False
        environment_params["force_route_guided_pid_control"] = False
    else:
        raise ValueError(f"未知训练阶段：{phase}")
    return environment_params


def make_algorithm_config(phase, runtime_config):
    config = {
        "domain_name": "Carla",
        "task_name": "Sensors",
        "action_repeat": _runtime_value(runtime_config, "action_repeat"),
        "image_size": USER_IMAGE_SIZE,
        "image_noise": USER_IMAGE_NOISE,
        "seed": _runtime_value(runtime_config, "seed"),
        "num_sequences": _runtime_value(runtime_config, "num_sequences"),
        "gamma_c": _runtime_value(runtime_config, "gamma_c"),
        "buffer_size": _runtime_value(runtime_config, "buffer_size"),
        "feature_dim": _runtime_value(runtime_config, "feature_dim"),
        "z1_dim": _runtime_value(runtime_config, "z1_dim"),
        "z2_dim": _runtime_value(runtime_config, "z2_dim"),
        "hidden_units": _runtime_value(runtime_config, "hidden_units"),
        "batch_size_latent": _runtime_value(runtime_config, "batch_size_latent"),
        "batch_size_sac": _runtime_value(runtime_config, "batch_size_sac"),
        "lr_sac": _runtime_value(runtime_config, "lr_sac"),
        "lr_latent": _runtime_value(runtime_config, "lr_latent"),
        "start_alpha": _runtime_value(runtime_config, "start_alpha"),
        "budget": _runtime_value(runtime_config, "budget"),
        "num_steps": _runtime_value(runtime_config, "num_steps"),
        "max_episode_steps": _runtime_value(runtime_config, "max_episode_steps"),
        "eval_interval": _runtime_value(runtime_config, "eval_interval"),
        "record_interval": _runtime_value(runtime_config, "record_interval"),
        "num_eval_episodes": _runtime_value(runtime_config, "num_eval_episodes"),
        "grad_clip_norm": _runtime_value(runtime_config, "grad_clip_norm"),
        "tau": _runtime_value(runtime_config, "tau"),
        "train_steps_per_iter": _runtime_value(
            runtime_config, "train_steps_per_iter"
        ),
        "env_steps_per_train_step": _runtime_value(
            runtime_config, "env_steps_per_train_step"
        ),
    }
    if phase == "env_model":
        config.update(
            {
                "start_lagrange": _runtime_value(runtime_config, "start_lagrange"),
                "initial_collection_steps": _runtime_value(
                    runtime_config, "initial_collection_steps"
                ),
                "initial_learning_steps": _runtime_value(
                    runtime_config, "initial_learning_steps"
                ),
                "collect_with_policy": False,
                "formal_offline_warmup_updates": 0,
                "freeze_latent_during_formal_rl": False,
            }
        )
    elif phase == "formal_rl":
        config.update(
            {
                "start_lagrange": _runtime_value(runtime_config, "start_lagrange"),
                "initial_collection_steps": 0,
                "initial_learning_steps": 0,
                "collect_with_policy": False,
                "formal_offline_warmup_updates": _runtime_value(
                    runtime_config, "formal_offline_warmup_updates"
                ),
                "freeze_latent_during_formal_rl": (
                    _runtime_value(runtime_config, "freeze_latent_during_formal_rl")
                ),
            }
        )
    else:
        raise ValueError(f"未知训练阶段：{phase}")
    return config


def _common_cli_defaults(phase, env_params, runtime_config):
    return {
        "domain_name": "Carla",
        "task_name": "Sensors",
        "num_steps": _runtime_value(runtime_config, "num_steps"),
        "max_episode_steps": _runtime_value(runtime_config, "max_episode_steps"),
        "eval_interval": _runtime_value(runtime_config, "eval_interval"),
        "record_interval": _runtime_value(runtime_config, "record_interval"),
        "num_eval_episodes": _runtime_value(runtime_config, "num_eval_episodes"),
        "seed": _runtime_value(runtime_config, "seed"),
        "buffer_size": _runtime_value(runtime_config, "buffer_size"),
        "cpu_threads": None,
        "cuda": True,
        "play": False,
        "play_episodes": 50,
        "scenario": "roundabout",
        "model_dir": None,
        "output_root": _runtime_value(runtime_config, "output_root"),
        "env_model_dir": USER_ENV_MODEL_DIR,
        "run_name": _runtime_value(runtime_config, "run_name"),
        "lock_npc_vehicles_to_user_config": True,
        "checkpoint_interval": _resolved_checkpoint_interval(runtime_config),
        "checkpoint_keep": _runtime_value(runtime_config, "checkpoint_keep"),
        "export_tensorboard_images": _runtime_value(
            runtime_config, "export_tensorboard_images"
        ),
        "tensorboard_image_format": _runtime_value(
            runtime_config, "tensorboard_image_format"
        ),
        "tensorboard_image_dir_name": _runtime_value(
            runtime_config, "tensorboard_image_dir_name"
        ),
        "port": env_params["port"],
        "town": env_params["town"],
        "num_vehicles": USER_NPC_VEHICLES,
        "tm_distance": env_params["tm_distance"],
        "tm_hybrid_physics": env_params["tm_hybrid_physics"],
        "tm_hybrid_radius": env_params["tm_hybrid_radius"],
        "tm_speed_difference": env_params["tm_speed_difference"],
        "desired_speed": env_params["desired_speed"],
        "cost_desired_speed_mps": env_params["cost_desired_speed_mps"],
        "control_smoothing_alpha": env_params["control_smoothing_alpha"],
        "max_accel_delta": env_params["max_accel_delta"],
        "max_steer_delta": env_params["max_steer_delta"],
        "brake_deadband": env_params["brake_deadband"],
        "max_brake": env_params["max_brake"],
        "max_throttle_delta": env_params["max_throttle_delta"],
        "max_brake_delta": env_params["max_brake_delta"],
        "max_steer_control_delta": env_params["max_steer_control_delta"],
        "formal_max_steer": env_params["formal_max_steer"],
        "formal_max_steer_control_delta": env_params[
            "formal_max_steer_control_delta"
        ],
        "min_ego_speed": env_params["min_ego_speed"],
        "anti_stall_speed": env_params["anti_stall_speed"],
        "min_moving_throttle": env_params["min_moving_throttle"],
        "anti_stall_throttle": env_params["anti_stall_throttle"],
        "reset_start_speed": env_params["reset_start_speed"],
        "physics_ticks_per_step": env_params["physics_ticks_per_step"],
        "sensor_wait_timeout": env_params["sensor_wait_timeout"],
        "carla_no_rendering_mode": env_params["carla_no_rendering_mode"],
        "npc_spawn_exclusion_radius": env_params["npc_spawn_exclusion_radius"],
        "route_guided_collection": env_params["route_guided_collection"],
        "route_guided_lookahead": env_params["route_guided_lookahead"],
        "route_guided_target_distance": env_params["route_guided_target_distance"],
        "route_guided_replan_interval": env_params["route_guided_replan_interval"],
        "route_guided_replan_distance": env_params["route_guided_replan_distance"],
        "route_guided_max_steer": env_params["route_guided_max_steer"],
        "route_guided_min_start_throttle": env_params[
            "route_guided_min_start_throttle"
        ],
        "route_guided_reset_warmup_ticks": env_params[
            "route_guided_reset_warmup_ticks"
        ],
        "route_guided_strict_control": env_params["route_guided_strict_control"],
        "force_route_guided_pid_control": env_params[
            "force_route_guided_pid_control"
        ],
        "collection_pid_noise": env_params["collection_pid_noise"],
        "collection_steer_noise_std": env_params["collection_steer_noise_std"],
        "collection_accel_noise_std": env_params["collection_accel_noise_std"],
        "collection_noise_decay_steps": env_params["collection_noise_decay_steps"],
        "draw_global_route_blue_line": env_params["draw_global_route_blue_line"],
        "global_route_blue_line_life_time": env_params[
            "global_route_blue_line_life_time"
        ],
        "global_route_blue_line_thickness": env_params[
            "global_route_blue_line_thickness"
        ],
        "terminate_on_offroad": env_params["terminate_on_offroad"],
        "terminate_on_route_deviation": env_params["terminate_on_route_deviation"],
        "route_deviation_terminal_distance": env_params[
            "route_deviation_terminal_distance"
        ],
        "formal_curriculum_enabled": env_params["formal_curriculum_enabled"],
        "formal_curriculum_warmup_steps": env_params[
            "formal_curriculum_warmup_steps"
        ],
        "offroad_terminal_grace_steps": env_params["offroad_terminal_grace_steps"],
        "route_deviation_grace_steps": env_params["route_deviation_grace_steps"],
        "show_all_visualization_pages": False,
        "enable_display": env_params["enable_display"],
        "show_opencv_display": False,
        "show_formal_reward_window": bool(
            _runtime_value(runtime_config, "show_reward_cost_window")
        )
        if phase == "formal_rl"
        else False,
        "carla_root": USER_CARLA_ROOT,
        "auto_start_carla": _runtime_value(runtime_config, "auto_start_carla"),
        "keep_carla_alive": False,
        "carla_start_timeout": 180,
        "carla_quality_level": None,
        "carla_render_offscreen": not bool(
            _runtime_value(runtime_config, "show_carla_ue4_window")
        ),
        "carla_sound": False,
        "carla_res_x": 1024,
        "carla_res_y": 576,
        "console_progress_only": _runtime_value(
            runtime_config, "console_progress_only"
        ),
        "entrypoint_training_phase": phase,
        "training_phase": phase,
    }


def make_cli_defaults(phase, runtime_config):
    env_params = make_environment_params(phase, runtime_config)
    defaults = _common_cli_defaults(phase, env_params, runtime_config)
    if phase == "env_model":
        defaults.update(
            {
                "initial_collection_steps": _runtime_value(
                    runtime_config, "initial_collection_steps"
                ),
                "initial_learning_steps": _runtime_value(
                    runtime_config, "initial_learning_steps"
                ),
                "training_start_mode": "restart_from_collection",
                "resume_training": False,
                "entrypoint_script": "train_env_model.py",
            }
        )
    elif phase == "formal_rl":
        run_name, training_start_mode, resume_training = resolve_formal_run_defaults(
            runtime_config
        )
        defaults.update(
            {
                "initial_collection_steps": 0,
                "initial_learning_steps": 0,
                "run_name": run_name,
                "training_start_mode": training_start_mode,
                "resume_training": resume_training,
                "entrypoint_script": "train_ego_rl.py",
                "show_formal_reward_window": bool(
                    _runtime_value(runtime_config, "show_reward_cost_window")
                ),
            }
        )
    else:
        raise ValueError(f"未知训练阶段：{phase}")
    return defaults


def _resolved_checkpoint_interval(runtime_config):
    checkpoint_interval = _runtime_value(runtime_config, "checkpoint_interval")
    if checkpoint_interval and checkpoint_interval > 0:
        return int(checkpoint_interval)
    num_steps = int(_runtime_value(runtime_config, "num_steps"))
    action_repeat = int(_runtime_value(runtime_config, "action_repeat"))
    return max(action_repeat, min(5000, max(1, num_steps // 20)))


def _selected_training_start_mode(runtime_config):
    button = _runtime_value(runtime_config, "rl_training_start_button")
    options = _runtime_value(runtime_config, "rl_training_start_button_options")
    if isinstance(button, str):
        stripped = button.strip()
        if stripped.isdigit():
            button = int(stripped)
        elif stripped in options.values():
            return stripped
    if button in options:
        return options[button]
    raise ValueError("USER_RL_TRAINING_START_BUTTON 只能配置为 1 或 2。")


def _training_progress_env_step(progress):
    if "formal_rl_env_step" in progress:
        return int(progress["formal_rl_env_step"])
    if "train_env_step" in progress:
        return int(progress["train_env_step"])
    return int(progress.get("train_step", 0)) * int(progress.get("action_repeat", 1))


def _progress_is_unfinished(progress, runtime_config):
    if not progress:
        return True
    return _training_progress_env_step(progress) < int(
        _runtime_value(runtime_config, "num_steps")
    )


def _progress_is_formal_rl(progress):
    return "formal" in str(progress.get("phase", "")) or "rl" in str(
        progress.get("phase", "")
    )


def _run_name_matches_user_prefix(run_name, runtime_config):
    user_run_name = _runtime_value(runtime_config, "run_name")
    return run_name == user_run_name or run_name.startswith(f"{user_run_name}-")


def _latest_unfinished_run_name(runtime_config):
    scenario_root = os.path.join(_runtime_value(runtime_config, "output_root"), "roundabout")
    if not os.path.isdir(scenario_root):
        return None
    candidates = []
    for run_name in os.listdir(scenario_root):
        if not _run_name_matches_user_prefix(run_name, runtime_config):
            continue
        run_dir = os.path.join(scenario_root, run_name)
        progress_path = os.path.join(run_dir, "results", "progress.json")
        checkpoint_path = os.path.join(run_dir, "checkpoints", "latest.pt")
        if not os.path.isdir(run_dir) or not os.path.exists(checkpoint_path):
            continue
        try:
            with open(progress_path, encoding="utf-8") as f:
                progress = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if _progress_is_formal_rl(progress) and _progress_is_unfinished(
            progress, runtime_config
        ):
            candidates.append((os.path.getmtime(checkpoint_path), run_name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def resolve_formal_run_defaults(runtime_config):
    start_mode = _selected_training_start_mode(runtime_config)
    if start_mode in ("restart_formal_rl", "restart_from_collection"):
        return _runtime_value(runtime_config, "run_name"), "restart_from_collection", False
    if start_mode == "resume_latest_unfinished":
        run_name = _latest_unfinished_run_name(runtime_config)
        if run_name is not None:
            return run_name, "resume_latest", True
        return _runtime_value(runtime_config, "run_name"), "restart_from_collection", False
    raise ValueError(f"未知正式 RL 训练启动模式：{start_mode}")


def environment_model_required_paths():
    return [
        os.path.join(USER_ENV_MODEL_DIR, "latent.pth"),
        os.path.join(USER_ENV_MODEL_DIR, "replay_buffer.pt"),
        os.path.join(USER_ENV_MODEL_DIR, "metadata.json"),
    ]


def load_environment_model_metadata():
    required_paths = environment_model_required_paths()
    missing = [path for path in required_paths if not os.path.exists(path)]
    if missing:
        raise RuntimeError(f"formal RL 缺少环境模型产物：{missing}")
    with open(required_paths[-1], encoding="utf-8") as f:
        return json.load(f)


def environment_model_source_dir(metadata):
    source_log_dir = metadata.get("source_log_dir")
    if not source_log_dir:
        raise RuntimeError("环境模型 metadata 缺少 source_log_dir。")
    if not os.path.isabs(source_log_dir):
        source_log_dir = os.path.join(PROJECT_ROOT, source_log_dir)
    return source_log_dir


def load_environment_model_contract(metadata):
    path = os.path.join(environment_model_source_dir(metadata), "reward_cost_contract.json")
    if not os.path.exists(path):
        raise RuntimeError(f"环境模型训练契约不存在：{path}")
    with open(path, encoding="utf-8") as f:
        contract = json.load(f)
    metadata_hash = metadata.get("training_contract_hash")
    contract_hash = contract.get("sha256")
    if metadata_hash and contract_hash != metadata_hash:
        raise RuntimeError(
            "环境模型 metadata 与 reward_cost_contract hash 不一致："
            f"{metadata_hash} != {contract_hash}"
        )
    wrapper = contract.get("environment", {})
    env_contract = wrapper.get("environment", {})
    if (
        int(wrapper.get("schema_version", 0)) < USER_ENV_MODEL_CONTRACT_SCHEMA_VERSION
        or int(env_contract.get("schema_version", 0))
        < USER_ENV_MODEL_CONTRACT_SCHEMA_VERSION
    ):
        raise RuntimeError("环境模型契约版本过旧，禁止 legacy 契约静默进入正式 RL。")
    return contract


def load_environment_model_context(metadata):
    path = os.path.join(environment_model_source_dir(metadata), "training_context.json")
    if not os.path.exists(path):
        raise RuntimeError(f"环境模型训练上下文不存在：{path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def apply_environment_model_contract(env_params, contract):
    wrapper = contract["environment"]
    action_space = wrapper["agent_action_space"]
    env_contract = wrapper["environment"]
    env_params["replay_action_source"] = action_space["replay_action_source"]
    env_params["continuous_accel_range"] = [
        float(action_space["raw_low"][0]),
        float(action_space["raw_high"][0]),
    ]
    env_params["continuous_steer_range"] = [
        float(action_space["raw_low"][1]),
        float(action_space["raw_high"][1]),
    ]
    env_params["cost_desired_speed_mps"] = float(
        env_contract["cost"]["fast"]["desired_speed_mps"]
    )
    env_params["max_allowed_speed_mps"] = float(
        env_contract["cost"]["fast"]["desired_speed_mps"]
    )
    env_params["target_speed_mps"] = float(
        env_contract["cost"]["fast"]["desired_speed_mps"]
    )
    env_params["desired_speed"] = env_params["target_speed_mps"] * 3.6
    env_params["pid_target_speed_kmh"] = env_params["desired_speed"]
    env_params["max_time_episode"] = int(env_contract["terminal"]["max_time_episode"])


def _same_value(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return bool(left) is bool(right)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 1e-9
    return left == right


def _compare_key(mismatches, key, actual, expected):
    if not _same_value(actual, expected):
        mismatches.append(f"{key}: formal={actual!r} envmodel={expected!r}")


def validate_formal_rl_locked_to_envmodel(env_params, algo_config, contract, context):
    wrapper = contract["environment"]
    env_contract = wrapper["environment"]
    safety = contract["algorithm_safety"]
    scenario = contract["scenario"]
    conditions = context.get("external_training_conditions", {})
    mismatches = []

    _compare_key(mismatches, "action_repeat", algo_config["action_repeat"], safety["action_repeat"])
    _compare_key(mismatches, "budget", algo_config["budget"], safety["budget"])
    _compare_key(mismatches, "gamma_c", algo_config["gamma_c"], safety["gamma_c"])
    _compare_key(mismatches, "town", env_params["town"], scenario["town"])
    _compare_key(mismatches, "start", env_params["start"], scenario["start"])
    _compare_key(mismatches, "destination", env_params["destination"], scenario["destination"])
    _compare_key(
        mismatches,
        "cost_desired_speed_mps",
        env_params["cost_desired_speed_mps"],
        env_contract["cost"]["fast"]["desired_speed_mps"],
    )
    _compare_key(
        mismatches,
        "max_time_episode",
        env_params["max_time_episode"],
        env_contract["terminal"]["max_time_episode"],
    )
    _compare_key(
        mismatches,
        "replay_action_source",
        env_params["replay_action_source"],
        wrapper["agent_action_space"]["replay_action_source"],
    )

    for key in (
        "number_of_vehicles",
        "tm_distance",
        "tm_hybrid_physics",
        "tm_hybrid_radius",
        "tm_speed_difference",
        "tm_disable_auto_lane_change",
        "npc_spawn_exclusion_radius",
        "route_guided_collection",
        "route_guided_lookahead",
        "route_guided_target_distance",
        "route_guided_replan_interval",
        "route_guided_replan_distance",
        "route_guided_max_steer",
        "route_guided_min_start_throttle",
        "route_guided_reset_warmup_ticks",
        "route_guided_strict_control",
        "route_reference_start_to_destination",
        "collection_pid_noise",
        "collection_steer_noise_std",
        "collection_accel_noise_std",
        "collection_noise_decay_steps",
        "control_smoothing_alpha",
        "max_accel_delta",
        "max_steer_delta",
        "formal_max_steer",
        "formal_max_steer_control_delta",
        "brake_deadband",
        "max_brake",
        "physics_ticks_per_step",
        "sensor_wait_timeout",
        "carla_no_rendering_mode",
    ):
        if key in conditions:
            _compare_key(mismatches, key, env_params.get(key), conditions[key])

    expected_actor_only = {
        "formal_pid_forbidden": True,
        "formal_rl_disable_anti_stall": True,
        "steer_safety_clamp": False,
        "adaptive_control_enabled": False,
        "formal_curriculum_enabled": False,
        "formal_npc_curriculum_enabled": False,
        "formal_terminate_on_solid_or_offroad": True,
        "solid_or_offroad_terminal_grace_steps": 0,
    }
    for key, expected in expected_actor_only.items():
        _compare_key(mismatches, key, env_params.get(key), expected)

    if mismatches:
        raise RuntimeError("正式 RL 与 envmodel 契约不一致：" + "; ".join(mismatches))
