# ruff: noqa: E402

# ========================= 用户配置区：最常用参数，必须放在最前面 =========================
# 已训练环境模型所在路径和模型名：正式训练会读取
# /home/li/桌面/safe-e2e-driving-main/envmodel 下的 latent.pth、replay_buffer.pt、metadata.json。
USER_ENV_MODEL_PARENT_DIR = "/home/li/桌面/safe-e2e-driving-main"
USER_ENV_MODEL_NAME = "envmodel"
USER_ENV_MODEL_DIR = (
    f"{USER_ENV_MODEL_PARENT_DIR.rstrip('/')}/{USER_ENV_MODEL_NAME.strip('/')}"
)

# 正式 RL 总环境步数：actor、critic、安全 critic、lagrange 和 latent 会一起更新。
USER_NUM_STEPS = 300000

# CARLA 主界面开关：True 打开 CARLA UE4 主窗口；False 使用离屏渲染。
USER_SHOW_CARLA_WINDOW = False

# pygame 传感器窗口开关：True 打开 pygame 观测窗口；False 关闭 pygame 窗口。
USER_SHOW_PYGAME_WINDOW = True

# 正式 RL 全程 NPC 车辆数量唯一入口；只改这里，命令行和环境模型配置不会覆盖它。
USER_NPC_VEHICLES = 10

# 正式 RL 训练启动按钮：只改下面这个数字。
# 1 = restart_from_collection：重新开始整个正式 RL 训练。
# 2 = resume_latest_unfinished：自动读取最近未完成的正式 RL 断点继续训练。
USER_RL_TRAINING_START_BUTTON = 1
USER_RL_TRAINING_START_BUTTON_OPTIONS = {
    1: "restart_from_collection",
    2: "resume_latest_unfinished",
}

# ========================= 用户配置区：环境模型契约参数 =========================
# 环境模型采集步数：必须小于等于已训练环境模型 metadata.json 中的 collection_step。
# 低于 train_env_model.py 正式门槛的旧弱 envmodel 会被自动重建。
USER_INITIAL_COLLECTION_STEPS = 40000

# 环境模型预训练步数：必须小于等于已训练环境模型 metadata.json 中的 latent_pretrain_step。
# 低于 train_env_model.py 正式门槛的旧弱 envmodel 会被自动重建。
USER_INITIAL_LEARNING_STEPS = 50000

# train_ego_rl.py 发现弱 envmodel、旧契约或 hash 不匹配时自动重建环境模型。
USER_AUTO_REBUILD_ENV_MODEL = True

# replay 有效序列数最低门槛；低于该值会自动重建 envmodel。
USER_ENV_MODEL_MIN_REPLAY_SAMPLES = 1280

# 当前 reward/cost/action 契约版本；低于该版本的旧 envmodel 会自动重建。
USER_ENV_MODEL_CONTRACT_SCHEMA_VERSION = 5

# 禁止旧 reward/cost/action 契约直接进入 formal RL。
USER_ALLOW_LEGACY_ENV_MODEL_CONTRACT = False

# CARLA 根目录：固定使用 CARLA 0.9.16。
USER_CARLA_ROOT = "/home/li/桌面/CARLA_0.9.16"

# Ego 训练目标速度：单位 km/h；20 m/s 只作为超速 cost 阈值。
USER_EGO_TARGET_SPEED_KMH = 36.0
USER_COST_DESIRED_SPEED_MPS = 20.0

# 训练输出根目录：正式 RL 的全部日志、模型权重、快照和断点都会写入这里。
USER_OUTPUT_ROOT = "/home/li/桌面/safe-e2e-driving-main/training_runs"

# 训练运行名称：新训练目录为 training_runs/roundabout/<名称>-restart-时间戳。
USER_RUN_NAME = "active"

# 断点保存间隔：0 表示按 USER_NUM_STEPS 自动设置；正整数表示按环境步固定间隔保存。
USER_CHECKPOINT_INTERVAL = 0

# 每个阶段保留的断点数量：latest 断点始终保留。
USER_CHECKPOINT_KEEP = 5

# TensorBoard 图片导出开关：True 在训练完成后导出图片；False 只保留事件文件。
USER_EXPORT_TENSORBOARD_IMAGES = True

# TensorBoard 图片格式：只能使用 png 或 jpg。
USER_TENSORBOARD_IMAGE_FORMAT = "png"

# TensorBoard 图片导出目录名：位于当前训练 run 目录下。
USER_TENSORBOARD_IMAGE_DIR_NAME = "tensorboard_images"

# ========================= 用户配置区：正式 RL 算法参数 =========================
# Formal RL 控制安全夹紧：禁止 PID，只允许对 actor 输出做物理安全约束。
USER_FORMAL_MAX_STEER = 0.42
USER_FORMAL_MAX_STEER_CONTROL_DELTA = 0.05
USER_FORMAL_BRAKE_DEADBAND = 0.25
USER_FORMAL_MAX_BRAKE = 0.35
USER_FORMAL_MIN_EGO_SPEED = 4.0
USER_FORMAL_ANTI_STALL_SPEED = 1.2
USER_FORMAL_MIN_MOVING_THROTTLE = 0.34
USER_FORMAL_ANTI_STALL_THROTTLE = 0.52
USER_FORMAL_STEER_SAFETY_CLAMP = True
USER_FORMAL_STEER_SAFETY_LATERAL_M = 0.60
USER_FORMAL_STEER_SAFETY_YAW_RAD = 0.25
USER_FORMAL_EMERGENCY_BLOCKED_GRACE_STEPS = 12

# 正式 RL 终止规则：actor-only 训练中保留高精度轮胎越界和无动作静止终止。
USER_FORMAL_CURRICULUM_ENABLED = True
USER_FORMAL_CURRICULUM_WARMUP_STEPS = 30000
USER_FORMAL_CURRICULUM_INITIAL_GRACE_MULTIPLIER = 3.0
USER_FORMAL_CURRICULUM_INITIAL_THROTTLE_CAP = 0.72
USER_FORMAL_STEER_SATURATION_THROTTLE_CAP = 0.50
USER_FORMAL_OFFLINE_WARMUP_UPDATES = 3000
USER_FORMAL_TERMINATE_ON_SOLID_OR_OFFROAD = True
USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS = 4
USER_FORMAL_IDLE_STUCK_GRACE_STEPS = 40
USER_OFFROAD_TERMINAL_GRACE_STEPS = 4
USER_ROUTE_DEVIATION_GRACE_STEPS = 8
USER_MAX_EPISODE_STEPS = 500

# formal 阶段启用固定全局路线早停，避免 actor 长时间偏离路线后继续采样坏轨迹。
USER_TERMINATE_ON_OFFROAD = True
USER_TERMINATE_ON_ROUTE_DEVIATION = True
USER_ROUTE_DEVIATION_TERMINAL_DISTANCE_M = 4.8

# 任务域名称：只影响日志和环境名称。
USER_DOMAIN_NAME = "Carla"

# 任务名称：只影响日志和环境名称。
USER_TASK_NAME = "Sensors"

# 动作重复次数：每个策略动作重复执行多少个 CARLA 环境步。
USER_ACTION_REPEAT = 4

# Formal RL 性能参数：保留传感器渲染，但减少每个策略动作内部 CARLA tick 和等待时间。
USER_PHYSICS_TICKS_PER_STEP = 1
USER_SENSOR_WAIT_TIMEOUT = 0.5

# 图像输入尺寸：camera、lidar、birdeye 都会缩放到该尺寸。
USER_IMAGE_SIZE = 64

# 图像噪声强度：latent 模型训练时使用。
USER_IMAGE_NOISE = 0.4

# 随机种子：控制 PyTorch、buffer 和策略初始化。
USER_SEED = 0

# latent 时序长度：训练 latent 模型时采样的序列长度。
USER_NUM_SEQUENCES = 10

# 安全 cost 折扣因子：用于安全 critic。
USER_GAMMA_C = 0.995

# replay buffer 容量：必须大于环境模型 replay_buffer 的有效样本规模。
USER_BUFFER_SIZE = 2 * 10**5

# 编码特征维度：必须和已训练 latent.pth 的结构一致。
USER_FEATURE_DIM = 256

# latent z1 维度：必须和已训练 latent.pth 的结构一致。
USER_Z1_DIM = 32

# latent z2 维度：必须和已训练 latent.pth 的结构一致。
USER_Z2_DIM = 256

# MLP 隐藏层宽度：必须和策略、critic、latent 相关网络结构一致。
USER_HIDDEN_UNITS = (256, 256)

# latent batch 大小：正式 RL 中继续更新 latent 时使用。
USER_BATCH_SIZE_LATENT = 32

# SAC batch 大小：正式 RL 中更新 actor、critic、安全 critic 时使用。
USER_BATCH_SIZE_SAC = 128

# SAC 学习率：actor、critic、安全 critic 使用。
USER_LR_SAC = 1e-4

# latent 学习率：latent 环境模型继续更新时使用。
USER_LR_LATENT = 1e-4

# 初始熵系数：控制 SAC 探索强度。
USER_START_ALPHA = 4e-3

# 初始安全拉格朗日乘子：控制安全约束强度。
USER_START_LAGRANGE = 0.1

# 安全预算：cost 约束目标。
USER_BUDGET = 10

# 评估间隔：按环境步计数。
USER_EVAL_INTERVAL = 25 * 10**3

# 训练标量记录间隔：按环境步计数。
USER_RECORD_INTERVAL = 10**3

# 每次评估回合数：正式训练中周期性评估使用。
USER_NUM_EVAL_EPISODES = 10

# 梯度裁剪范数：防止梯度爆炸。
USER_GRAD_CLIP_NORM = 40.0

# 目标网络软更新系数。
USER_TAU = 5e-3

# 每轮训练更新步数：保留与 train_env_model.py 一致。
USER_TRAIN_STEPS_PER_ITER = 100

# 每次训练更新对应的环境步数：保留与 train_env_model.py 一致。
USER_ENV_STEPS_PER_TRAIN_STEP = 100


import json
import os
import sys
from contextlib import contextmanager
from copy import deepcopy

import train_env_model as env_model_config
from gym_carla.envs.carla_env import CarlaEnv
from train_safe_common import cli

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ROUNDABOUT_SCENARIO = "roundabout"
FORMAL_RL_ENTRYPOINT_SCRIPT = "train_ego_rl.py"
FORMAL_RL_TRAINING_PHASE = "formal_rl"
LOCKED_FORMAL_CLI_OPTIONS = {
    "--num-vehicles",
    "--npc-spawn-exclusion-radius",
    "--formal-max-steer",
    "--formal-max-steer-control-delta",
    "--max-steer-delta",
    "--max-steer-control-delta",
}
LOCKED_FORMAL_CLI_PREFIXES = ("--tm-", "--no-tm-")
NPC_DISTRIBUTION_CONSTANTS = (
    ("NPC_ROUNDABOUT_ANGLE_BINS", "USER_NPC_ROUNDABOUT_ANGLE_BINS"),
    (
        "NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M",
        "USER_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M",
    ),
    ("NPC_ROUNDABOUT_INNER_RADIUS_M", "USER_NPC_ROUNDABOUT_INNER_RADIUS_M"),
    ("NPC_ROUNDABOUT_OUTER_RADIUS_M", "USER_NPC_ROUNDABOUT_OUTER_RADIUS_M"),
    (
        "NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M",
        "USER_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M",
    ),
    ("NPC_MAP_ROUTE_RADIUS_M", "USER_NPC_MAP_ROUTE_RADIUS_M"),
)
NPC_ENV_MODEL_PARAM_KEYS = (
    "npc_spawn_exclusion_radius",
    "tm_randomize_seed_per_reset",
    "tm_distance",
    "tm_hybrid_physics",
    "tm_hybrid_radius",
    "tm_speed_difference",
    "tm_disable_auto_lane_change",
)
USER_NPC_SPAWN_EXCLUSION_RADIUS = float(
    env_model_config.USER_NPC_SPAWN_EXCLUSION_RADIUS
)
USER_NPC_RANDOMIZE_EACH_EPISODE = bool(env_model_config.USER_NPC_RANDOMIZE_EACH_EPISODE)
USER_NPC_ROUNDABOUT_ANGLE_BINS = int(env_model_config.USER_NPC_ROUNDABOUT_ANGLE_BINS)
USER_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M = float(
    env_model_config.USER_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M
)
USER_NPC_ROUNDABOUT_INNER_RADIUS_M = float(
    env_model_config.USER_NPC_ROUNDABOUT_INNER_RADIUS_M
)
USER_NPC_ROUNDABOUT_OUTER_RADIUS_M = float(
    env_model_config.USER_NPC_ROUNDABOUT_OUTER_RADIUS_M
)
USER_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M = float(
    env_model_config.USER_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M
)
USER_NPC_MAP_ROUTE_RADIUS_M = float(env_model_config.USER_NPC_MAP_ROUTE_RADIUS_M)
USER_TM_DISTANCE = float(env_model_config.USER_ENVIRONMENT_PARAMS["tm_distance"])
USER_TM_HYBRID_PHYSICS = bool(
    env_model_config.USER_ENVIRONMENT_PARAMS["tm_hybrid_physics"]
)
USER_TM_HYBRID_RADIUS = float(
    env_model_config.USER_ENVIRONMENT_PARAMS["tm_hybrid_radius"]
)
USER_TM_SPEED_DIFFERENCE = float(
    env_model_config.USER_ENVIRONMENT_PARAMS["tm_speed_difference"]
)
USER_TM_DISABLE_AUTO_LANE_CHANGE = bool(
    env_model_config.USER_ENVIRONMENT_PARAMS["tm_disable_auto_lane_change"]
)
USER_ADAPTIVE_CONTROL_ENABLED = True
USER_FORMAL_NPC_WARMUP_VEHICLES = USER_NPC_VEHICLES
FORMAL_NPC_CURRICULUM_ENABLED = False
FORMAL_NPC_CURRICULUM_WARMUP_STEPS = USER_FORMAL_CURRICULUM_WARMUP_STEPS
RESTART_FROM_ENV_MODEL = USER_RL_TRAINING_START_BUTTON_OPTIONS[1]
RESUME_LATEST_UNFINISHED = USER_RL_TRAINING_START_BUTTON_OPTIONS[2]
USER_FORMAL_RL_CONSOLE_PROGRESS_ONLY = True

# 文件用途：正式训练 ego 强化学习策略，只执行 formal RL 阶段。
# 核心原则：顶部 USER_* 是唯一用户配置区；未显式覆盖的参数继承 train_env_model.py。


def _make_user_algorithm_config():
    # 从环境模型训练配置继承底座，再用顶部正式 RL 配置覆盖。
    config = deepcopy(env_model_config.USER_ALGORITHM_CONFIG)
    config.update(
        {
            "domain_name": USER_DOMAIN_NAME,
            "task_name": USER_TASK_NAME,
            "action_repeat": USER_ACTION_REPEAT,
            "image_size": USER_IMAGE_SIZE,
            "image_noise": USER_IMAGE_NOISE,
            "seed": USER_SEED,
            "num_sequences": USER_NUM_SEQUENCES,
            "gamma_c": USER_GAMMA_C,
            "buffer_size": USER_BUFFER_SIZE,
            "feature_dim": USER_FEATURE_DIM,
            "z1_dim": USER_Z1_DIM,
            "z2_dim": USER_Z2_DIM,
            "hidden_units": USER_HIDDEN_UNITS,
            "batch_size_latent": USER_BATCH_SIZE_LATENT,
            "batch_size_sac": USER_BATCH_SIZE_SAC,
            "lr_sac": USER_LR_SAC,
            "lr_latent": USER_LR_LATENT,
            "start_alpha": USER_START_ALPHA,
            "start_lagrange": USER_START_LAGRANGE,
            "budget": USER_BUDGET,
            "max_episode_steps": USER_MAX_EPISODE_STEPS,
            "num_steps": USER_NUM_STEPS,
            "initial_collection_steps": USER_INITIAL_COLLECTION_STEPS,
            "initial_learning_steps": USER_INITIAL_LEARNING_STEPS,
            "collect_with_policy": False,
            "eval_interval": USER_EVAL_INTERVAL,
            "record_interval": USER_RECORD_INTERVAL,
            "num_eval_episodes": USER_NUM_EVAL_EPISODES,
            "grad_clip_norm": USER_GRAD_CLIP_NORM,
            "tau": USER_TAU,
            "train_steps_per_iter": USER_TRAIN_STEPS_PER_ITER,
            "env_steps_per_train_step": USER_ENV_STEPS_PER_TRAIN_STEP,
            "formal_offline_warmup_updates": USER_FORMAL_OFFLINE_WARMUP_UPDATES,
        }
    )
    return config


def _validated_user_npc_vehicles():
    npc_vehicles = int(USER_NPC_VEHICLES)
    if npc_vehicles < 0:
        raise ValueError("USER_NPC_VEHICLES 必须是大于等于 0 的整数。")
    return npc_vehicles


class _SilentFormalRlConsole:
    def write(self, text):
        return len(text)

    def flush(self):
        return None

    def isatty(self):
        return False


class EnvironmentModelNotReady(RuntimeError):
    """Raised when formal RL needs a freshly trained environment model."""


@contextmanager
def _formal_rl_progress_only_console():
    if not USER_FORMAL_RL_CONSOLE_PROGRESS_ONLY:
        yield
        return
    stdout, stderr = sys.stdout, sys.stderr
    silent = _SilentFormalRlConsole()
    try:
        sys.stdout = silent
        sys.stderr = silent
        yield
    finally:
        sys.stdout = stdout
        sys.stderr = stderr


def _npc_density_ratio():
    reference_npc_vehicles = max(1, int(env_model_config.USER_NPC_VEHICLES))
    return min(1.5, float(_validated_user_npc_vehicles()) / reference_npc_vehicles)


def _adaptive_formal_control_params():
    density = _npc_density_ratio()
    low_density = max(0.0, (0.35 - density) / 0.35)
    high_density = max(0.0, (density - 0.65) / 0.85)
    return {
        "min_ego_speed": float(
            max(3.5, USER_FORMAL_MIN_EGO_SPEED + 1.0 * low_density - 1.2 * high_density)
        ),
        "anti_stall_speed": float(
            max(1.2, USER_FORMAL_ANTI_STALL_SPEED - 0.4 * high_density)
        ),
        "min_moving_throttle": float(
            min(
                0.55,
                max(
                    0.25,
                    USER_FORMAL_MIN_MOVING_THROTTLE
                    + 0.06 * low_density
                    - 0.10 * high_density,
                ),
            )
        ),
        "anti_stall_throttle": float(
            min(
                0.78,
                max(
                    0.42,
                    USER_FORMAL_ANTI_STALL_THROTTLE
                    + 0.04 * low_density
                    - 0.18 * high_density,
                ),
            )
        ),
        "max_brake": float(
            min(
                0.35,
                max(USER_FORMAL_MAX_BRAKE, USER_FORMAL_MAX_BRAKE + 0.06 * high_density),
            )
        ),
    }


def _make_user_environment_params():
    # 从环境模型训练环境继承底座；NPC/TM 配置只允许与 train_env_model.py 一致。
    params = deepcopy(env_model_config.USER_ENVIRONMENT_PARAMS)
    npc_vehicles = _validated_user_npc_vehicles()
    params["number_of_vehicles"] = npc_vehicles
    params["minimum_spawned_npc_vehicles"] = 1 if npc_vehicles > 0 else 0
    params["npc_spawn_exclusion_radius"] = USER_NPC_SPAWN_EXCLUSION_RADIUS
    params["tm_randomize_seed_per_reset"] = USER_NPC_RANDOMIZE_EACH_EPISODE
    params["tm_distance"] = USER_TM_DISTANCE
    params["tm_hybrid_physics"] = USER_TM_HYBRID_PHYSICS
    params["tm_hybrid_radius"] = USER_TM_HYBRID_RADIUS
    params["tm_speed_difference"] = USER_TM_SPEED_DIFFERENCE
    params["tm_disable_auto_lane_change"] = USER_TM_DISABLE_AUTO_LANE_CHANGE
    params["enable_display"] = USER_SHOW_PYGAME_WINDOW
    params["desired_speed"] = USER_EGO_TARGET_SPEED_KMH
    params["pid_target_speed_kmh"] = USER_EGO_TARGET_SPEED_KMH
    params["cost_desired_speed_mps"] = USER_COST_DESIRED_SPEED_MPS
    params["formal_rl_disable_anti_stall"] = False
    params["formal_pid_forbidden"] = True
    params["anti_stall_pid_free"] = True
    params["steer_safety_clamp"] = USER_FORMAL_STEER_SAFETY_CLAMP
    params["steer_safety_lateral_threshold"] = USER_FORMAL_STEER_SAFETY_LATERAL_M
    params["steer_safety_yaw_threshold"] = USER_FORMAL_STEER_SAFETY_YAW_RAD
    params["formal_max_steer"] = USER_FORMAL_MAX_STEER
    params["formal_max_steer_control_delta"] = USER_FORMAL_MAX_STEER_CONTROL_DELTA
    params["emergency_blocked_stuck_grace_steps"] = (
        USER_FORMAL_EMERGENCY_BLOCKED_GRACE_STEPS
    )
    params["brake_deadband"] = USER_FORMAL_BRAKE_DEADBAND
    params["physics_ticks_per_step"] = USER_PHYSICS_TICKS_PER_STEP
    params["sensor_wait_timeout"] = USER_SENSOR_WAIT_TIMEOUT
    params.update(_adaptive_formal_control_params())
    params["adaptive_control_enabled"] = USER_ADAPTIVE_CONTROL_ENABLED
    params["adaptive_reference_npc_vehicles"] = max(
        1, int(env_model_config.USER_NPC_VEHICLES)
    )
    params["formal_terminate_on_solid_or_offroad"] = (
        USER_FORMAL_TERMINATE_ON_SOLID_OR_OFFROAD
    )
    params["solid_or_offroad_terminal_grace_steps"] = (
        USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS
    )
    params["stuck_terminal_grace_steps"] = USER_FORMAL_IDLE_STUCK_GRACE_STEPS
    params["terminate_on_route_deviation"] = USER_TERMINATE_ON_ROUTE_DEVIATION
    params["terminate_on_offroad"] = USER_TERMINATE_ON_OFFROAD
    params["route_deviation_terminal_distance"] = (
        USER_ROUTE_DEVIATION_TERMINAL_DISTANCE_M
    )
    params["formal_curriculum_enabled"] = USER_FORMAL_CURRICULUM_ENABLED
    params["formal_curriculum_warmup_steps"] = USER_FORMAL_CURRICULUM_WARMUP_STEPS
    params["formal_curriculum_initial_grace_multiplier"] = (
        USER_FORMAL_CURRICULUM_INITIAL_GRACE_MULTIPLIER
    )
    params["formal_npc_curriculum_enabled"] = FORMAL_NPC_CURRICULUM_ENABLED
    params["formal_npc_warmup_vehicles"] = USER_FORMAL_NPC_WARMUP_VEHICLES
    params["formal_npc_curriculum_warmup_steps"] = FORMAL_NPC_CURRICULUM_WARMUP_STEPS
    params["formal_curriculum_initial_throttle_cap"] = (
        USER_FORMAL_CURRICULUM_INITIAL_THROTTLE_CAP
    )
    params["formal_steer_saturation_throttle_cap"] = (
        USER_FORMAL_STEER_SATURATION_THROTTLE_CAP
    )
    params["offroad_terminal_grace_steps"] = USER_OFFROAD_TERMINAL_GRACE_STEPS
    params["route_deviation_grace_steps"] = USER_ROUTE_DEVIATION_GRACE_STEPS
    params["max_time_episode"] = USER_MAX_EPISODE_STEPS
    params["allow_legacy_env_model_contract"] = USER_ALLOW_LEGACY_ENV_MODEL_CONTRACT
    return params


def _selected_training_start_mode():
    button = USER_RL_TRAINING_START_BUTTON
    if isinstance(button, str):
        stripped = button.strip()
        if stripped.isdigit():
            button = int(stripped)
        elif stripped in USER_RL_TRAINING_START_BUTTON_OPTIONS.values():
            return stripped
    if button in USER_RL_TRAINING_START_BUTTON_OPTIONS:
        return USER_RL_TRAINING_START_BUTTON_OPTIONS[button]
    raise ValueError("USER_RL_TRAINING_START_BUTTON 只能配置为 1 或 2。")


def _training_progress_env_step(progress):
    if "formal_rl_env_step" in progress:
        return int(progress["formal_rl_env_step"])
    if "train_env_step" in progress:
        return int(progress["train_env_step"])
    return int(progress.get("train_step", 0)) * int(progress.get("action_repeat", 1))


def _progress_is_unfinished(progress):
    if not progress:
        return True
    return _training_progress_env_step(progress) < int(USER_NUM_STEPS)


def _progress_is_formal_rl(progress):
    return "formal" in str(progress.get("phase", "")) or "rl" in str(
        progress.get("phase", "")
    )


def _run_name_matches_user_prefix(run_name):
    return run_name == USER_RUN_NAME or run_name.startswith(f"{USER_RUN_NAME}-")


def _latest_unfinished_run_name():
    scenario_root = os.path.join(USER_OUTPUT_ROOT, ROUNDABOUT_SCENARIO)
    if not os.path.isdir(scenario_root):
        return None
    candidates = []
    for run_name in os.listdir(scenario_root):
        if not _run_name_matches_user_prefix(run_name):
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
        if _progress_is_formal_rl(progress) and _progress_is_unfinished(progress):
            candidates.append((os.path.getmtime(checkpoint_path), run_name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _resolved_training_start_defaults():
    start_mode = _selected_training_start_mode()
    if start_mode == RESTART_FROM_ENV_MODEL:
        return USER_RUN_NAME, "restart_from_collection", False
    if start_mode == RESUME_LATEST_UNFINISHED:
        run_name = _latest_unfinished_run_name()
        if run_name is not None:
            return run_name, "resume_latest", True
        return USER_RUN_NAME, "restart_from_collection", False
    raise ValueError(f"未知正式 RL 训练启动模式：{start_mode}")


def _resolved_checkpoint_interval():
    if USER_CHECKPOINT_INTERVAL and USER_CHECKPOINT_INTERVAL > 0:
        return int(USER_CHECKPOINT_INTERVAL)
    return max(USER_ACTION_REPEAT, min(5000, max(1, USER_NUM_STEPS // 20)))


def _validated_formal_rl_cli_defaults():
    defaults = deepcopy(USER_CLI_DEFAULTS)
    start_mode = defaults["training_start_mode"]
    if start_mode not in ("restart_from_collection", "resume_latest"):
        raise RuntimeError(f"正式 RL 启动模式非法：{start_mode}")
    defaults["entrypoint_script"] = FORMAL_RL_ENTRYPOINT_SCRIPT
    defaults["entrypoint_training_phase"] = FORMAL_RL_TRAINING_PHASE
    defaults["training_phase"] = FORMAL_RL_TRAINING_PHASE
    defaults["lock_npc_vehicles_to_user_config"] = True
    return defaults


def _formal_rl_algorithm_config():
    config = deepcopy(USER_ALGORITHM_CONFIG)
    config["collect_with_policy"] = False
    return config


def _print_formal_rl_startup_banner(cli_defaults):
    print("=" * 72)
    print(f"ENTRYPOINT={FORMAL_RL_ENTRYPOINT_SCRIPT}")
    print(f"TRAINING_PHASE={FORMAL_RL_TRAINING_PHASE}")
    print(f"NUM_STEPS={USER_NUM_STEPS}")
    print(f"NPC_VEHICLES={_validated_user_npc_vehicles()}")
    print(f"NPC_DENSITY_RATIO={_npc_density_ratio():.3f}")
    print(
        "TM_CONFIG="
        f"distance={USER_ENVIRONMENT_PARAMS['tm_distance']}, "
        f"speed_difference={USER_ENVIRONMENT_PARAMS['tm_speed_difference']}, "
        f"hybrid={USER_ENVIRONMENT_PARAMS['tm_hybrid_physics']}, "
        f"hybrid_radius={USER_ENVIRONMENT_PARAMS['tm_hybrid_radius']}, "
        f"disable_auto_lane_change={USER_ENVIRONMENT_PARAMS['tm_disable_auto_lane_change']}"
    )
    print(
        "ADAPTIVE_CONTROL="
        f"enabled={USER_ENVIRONMENT_PARAMS['adaptive_control_enabled']}, "
        f"min_ego_speed={USER_ENVIRONMENT_PARAMS['min_ego_speed']:.2f}, "
        f"min_moving_throttle={USER_ENVIRONMENT_PARAMS['min_moving_throttle']:.2f}, "
        f"anti_stall_throttle={USER_ENVIRONMENT_PARAMS['anti_stall_throttle']:.2f}, "
        "blocked_grace="
        f"{USER_ENVIRONMENT_PARAMS['emergency_blocked_stuck_grace_steps']}, "
        "npc_warmup="
        f"{USER_ENVIRONMENT_PARAMS['formal_npc_warmup_vehicles']}->"
        f"{USER_ENVIRONMENT_PARAMS['number_of_vehicles']}, "
        "throttle_cap="
        f"{USER_ENVIRONMENT_PARAMS['formal_curriculum_initial_throttle_cap']:.2f}, "
        f"max_brake={USER_ENVIRONMENT_PARAMS['max_brake']:.2f}"
    )
    print(f"ENV_MODEL_PARENT_DIR={USER_ENV_MODEL_PARENT_DIR}")
    print(f"ENV_MODEL_NAME={USER_ENV_MODEL_NAME}")
    print(f"ENV_MODEL_DIR={USER_ENV_MODEL_DIR}")
    print(f"TRAINING_START_MODE={cli_defaults['training_start_mode']}")
    print(f"FORMAL_OFFLINE_WARMUP_UPDATES={USER_FORMAL_OFFLINE_WARMUP_UPDATES}")
    print(f"EXPECTED_FORMAL_RL_PROGRESS_TOTAL={USER_NUM_STEPS // USER_ACTION_REPEAT}")
    print("=" * 72)


def _make_user_cli_defaults():
    # 从环境模型训练 CLI 继承底座，再用顶部正式 RL 配置覆盖。
    defaults = deepcopy(env_model_config.USER_CLI_DEFAULTS)
    defaults.pop("num_vehicles", None)
    adaptive_control = _adaptive_formal_control_params()
    run_name, training_start_mode, resume_training = _resolved_training_start_defaults()
    defaults.update(
        {
            "domain_name": USER_DOMAIN_NAME,
            "task_name": USER_TASK_NAME,
            "initial_collection_steps": USER_INITIAL_COLLECTION_STEPS,
            "initial_learning_steps": USER_INITIAL_LEARNING_STEPS,
            "num_steps": USER_NUM_STEPS,
            "max_episode_steps": USER_MAX_EPISODE_STEPS,
            "eval_interval": USER_EVAL_INTERVAL,
            "record_interval": USER_RECORD_INTERVAL,
            "num_eval_episodes": USER_NUM_EVAL_EPISODES,
            "seed": USER_SEED,
            "buffer_size": USER_BUFFER_SIZE,
            "cpu_threads": None,
            "cuda": True,
            "play": False,
            "play_episodes": 50,
            "scenario": "roundabout",
            "model_dir": None,
            "output_root": USER_OUTPUT_ROOT,
            "env_model_dir": USER_ENV_MODEL_DIR,
            "run_name": run_name,
            "training_start_mode": training_start_mode,
            "resume_training": resume_training,
            "checkpoint_interval": _resolved_checkpoint_interval(),
            "checkpoint_keep": USER_CHECKPOINT_KEEP,
            "export_tensorboard_images": USER_EXPORT_TENSORBOARD_IMAGES,
            "tensorboard_image_format": USER_TENSORBOARD_IMAGE_FORMAT,
            "tensorboard_image_dir_name": USER_TENSORBOARD_IMAGE_DIR_NAME,
            "desired_speed": USER_EGO_TARGET_SPEED_KMH,
            "cost_desired_speed_mps": USER_COST_DESIRED_SPEED_MPS,
            "formal_max_steer": USER_FORMAL_MAX_STEER,
            "formal_max_steer_control_delta": USER_FORMAL_MAX_STEER_CONTROL_DELTA,
            "brake_deadband": USER_FORMAL_BRAKE_DEADBAND,
            "max_brake": adaptive_control["max_brake"],
            "min_ego_speed": adaptive_control["min_ego_speed"],
            "anti_stall_speed": adaptive_control["anti_stall_speed"],
            "min_moving_throttle": adaptive_control["min_moving_throttle"],
            "anti_stall_throttle": adaptive_control["anti_stall_throttle"],
            "emergency_blocked_stuck_grace_steps": (
                USER_FORMAL_EMERGENCY_BLOCKED_GRACE_STEPS
            ),
            "physics_ticks_per_step": USER_PHYSICS_TICKS_PER_STEP,
            "sensor_wait_timeout": USER_SENSOR_WAIT_TIMEOUT,
            "terminate_on_offroad": USER_TERMINATE_ON_OFFROAD,
            "terminate_on_route_deviation": USER_TERMINATE_ON_ROUTE_DEVIATION,
            "formal_terminate_on_solid_or_offroad": (
                USER_FORMAL_TERMINATE_ON_SOLID_OR_OFFROAD
            ),
            "solid_or_offroad_terminal_grace_steps": (
                USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS
            ),
            "stuck_terminal_grace_steps": USER_FORMAL_IDLE_STUCK_GRACE_STEPS,
            "formal_curriculum_enabled": USER_FORMAL_CURRICULUM_ENABLED,
            "formal_curriculum_warmup_steps": USER_FORMAL_CURRICULUM_WARMUP_STEPS,
            "formal_curriculum_initial_grace_multiplier": (
                USER_FORMAL_CURRICULUM_INITIAL_GRACE_MULTIPLIER
            ),
            "formal_npc_curriculum_enabled": FORMAL_NPC_CURRICULUM_ENABLED,
            "formal_npc_warmup_vehicles": USER_FORMAL_NPC_WARMUP_VEHICLES,
            "formal_npc_curriculum_warmup_steps": (FORMAL_NPC_CURRICULUM_WARMUP_STEPS),
            "formal_curriculum_initial_throttle_cap": (
                USER_FORMAL_CURRICULUM_INITIAL_THROTTLE_CAP
            ),
            "formal_steer_saturation_throttle_cap": (
                USER_FORMAL_STEER_SATURATION_THROTTLE_CAP
            ),
            "route_deviation_terminal_distance": (
                USER_ROUTE_DEVIATION_TERMINAL_DISTANCE_M
            ),
            "offroad_terminal_grace_steps": USER_OFFROAD_TERMINAL_GRACE_STEPS,
            "route_deviation_grace_steps": USER_ROUTE_DEVIATION_GRACE_STEPS,
            "port": USER_ENVIRONMENT_PARAMS["port"],
            "town": USER_ENVIRONMENT_PARAMS["town"],
            "tm_distance": USER_ENVIRONMENT_PARAMS["tm_distance"],
            "tm_hybrid_physics": USER_ENVIRONMENT_PARAMS["tm_hybrid_physics"],
            "tm_hybrid_radius": USER_ENVIRONMENT_PARAMS["tm_hybrid_radius"],
            "tm_speed_difference": USER_ENVIRONMENT_PARAMS["tm_speed_difference"],
            "npc_spawn_exclusion_radius": USER_ENVIRONMENT_PARAMS[
                "npc_spawn_exclusion_radius"
            ],
            "carla_root": USER_CARLA_ROOT,
            "auto_start_carla": True,
            "keep_carla_alive": False,
            "carla_start_timeout": 180,
            "carla_quality_level": None,
            "carla_sound": False,
            "console_progress_only": USER_FORMAL_RL_CONSOLE_PROGRESS_ONLY,
            "formal_offline_warmup_updates": USER_FORMAL_OFFLINE_WARMUP_UPDATES,
        }
    )
    # 内部窗口映射：用户只改顶部两个窗口按钮；OpenCV 播放窗口固定关闭。
    defaults["carla_render_offscreen"] = not USER_SHOW_CARLA_WINDOW
    defaults["show_all_visualization_pages"] = False
    defaults["enable_display"] = USER_SHOW_PYGAME_WINDOW
    defaults["show_opencv_display"] = False
    return defaults


def _configure_roundabout_npc_distribution():
    # 正式 RL 的 NPC 分布规则从本文件顶部配置生效。
    CarlaEnv.NPC_ROUNDABOUT_ANGLE_BINS = USER_NPC_ROUNDABOUT_ANGLE_BINS
    CarlaEnv.NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M = (
        USER_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M
    )
    CarlaEnv.NPC_ROUNDABOUT_INNER_RADIUS_M = USER_NPC_ROUNDABOUT_INNER_RADIUS_M
    CarlaEnv.NPC_ROUNDABOUT_OUTER_RADIUS_M = USER_NPC_ROUNDABOUT_OUTER_RADIUS_M
    CarlaEnv.NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M = (
        USER_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M
    )
    CarlaEnv.NPC_MAP_ROUTE_RADIUS_M = USER_NPC_MAP_ROUTE_RADIUS_M


USER_ALGORITHM_CONFIG = _make_user_algorithm_config()
USER_ENVIRONMENT_PARAMS = _make_user_environment_params()
USER_CLI_DEFAULTS = _make_user_cli_defaults()

# 正式 RL 路线必须继承环境模型训练路线，避免同一个 latent 模型被用于不同任务路线。
USER_SCENARIO_OVERRIDES = deepcopy(env_model_config.USER_SCENARIO_OVERRIDES)


def _environment_model_required_paths():
    return [
        os.path.join(USER_ENV_MODEL_DIR, "latent.pth"),
        os.path.join(USER_ENV_MODEL_DIR, "replay_buffer.pt"),
        os.path.join(USER_ENV_MODEL_DIR, "metadata.json"),
    ]


def _load_environment_model_metadata():
    required_paths = _environment_model_required_paths()
    missing = [path for path in required_paths if not os.path.exists(path)]
    if missing:
        raise EnvironmentModelNotReady(
            f"formal RL 缺少环境模型产物，先运行 train_env_model.py。missing={missing}"
        )
    with open(required_paths[-1], encoding="utf-8") as f:
        return json.load(f)


def _environment_model_contract_path(metadata):
    source_log_dir = metadata.get("source_log_dir")
    if not source_log_dir:
        raise RuntimeError("环境模型 metadata 缺少 source_log_dir，无法校验训练契约。")
    if not os.path.isabs(source_log_dir):
        source_log_dir = os.path.join(PROJECT_ROOT, source_log_dir)
    return os.path.join(source_log_dir, "reward_cost_contract.json")


def _load_environment_model_contract(metadata):
    contract_path = _environment_model_contract_path(metadata)
    if not os.path.exists(contract_path):
        raise EnvironmentModelNotReady(f"环境模型训练契约不存在：{contract_path}")
    with open(contract_path, encoding="utf-8") as f:
        contract = json.load(f)
    metadata_hash = metadata.get("training_contract_hash")
    contract_hash = contract.get("sha256")
    if metadata_hash and contract_hash != metadata_hash:
        raise EnvironmentModelNotReady(
            "环境模型 metadata 与 reward_cost_contract hash 不一致："
            f"{metadata_hash} != {contract_hash}"
        )
    return contract


def _environment_model_replay_action_source(contract):
    return contract["environment"]["agent_action_space"]["replay_action_source"]


def _validate_environment_model_ready():
    metadata = _load_environment_model_metadata()
    collection_step = int(metadata.get("collection_step", 0))
    latent_pretrain_step = int(metadata.get("latent_pretrain_step", 0))
    replay_samples = int(metadata.get("replay_samples", 0))
    failures = []
    if collection_step < USER_INITIAL_COLLECTION_STEPS:
        failures.append(
            f"环境模型采集步数不足：{collection_step} < {USER_INITIAL_COLLECTION_STEPS}"
        )
    if latent_pretrain_step < USER_INITIAL_LEARNING_STEPS:
        failures.append(
            "环境模型预训练步数不足："
            f"{latent_pretrain_step} < {USER_INITIAL_LEARNING_STEPS}"
        )
    if replay_samples <= 0:
        failures.append("环境模型 replay_buffer 无有效样本。")
    elif replay_samples < USER_ENV_MODEL_MIN_REPLAY_SAMPLES:
        failures.append(
            "环境模型 replay_buffer 有效序列不足："
            f"{replay_samples} < {USER_ENV_MODEL_MIN_REPLAY_SAMPLES}"
        )
    if failures:
        raise EnvironmentModelNotReady("；".join(failures))
    return metadata


def _apply_environment_model_runtime_contract(metadata):
    contract = _load_environment_model_contract(metadata)
    wrapper_contract = contract.get("environment", {})
    env_contract = wrapper_contract.get("environment", {})
    required_schema = int(USER_ENV_MODEL_CONTRACT_SCHEMA_VERSION)
    if (
        int(wrapper_contract.get("schema_version", 0)) < required_schema
        or int(env_contract.get("schema_version", 0)) < required_schema
    ):
        if not USER_ALLOW_LEGACY_ENV_MODEL_CONTRACT:
            raise EnvironmentModelNotReady(
                "环境模型 reward/cost 契约版本过旧；本次修复已改奖励函数，"
                "必须先重新运行 train_env_model.py 生成新的 envmodel。"
            )
        print(
            "WARNING: 使用旧 envmodel 契约直接进入 formal RL；"
            "train_ego_rl.py 不会自动进入环境采集。"
        )
    USER_ENVIRONMENT_PARAMS["replay_action_source"] = (
        _environment_model_replay_action_source(contract)
    )


def _rebuild_environment_model():
    env_model_config.USER_ENV_MODEL_DIR = USER_ENV_MODEL_DIR
    env_model_config.USER_CARLA_ROOT = USER_CARLA_ROOT
    env_model_config.USER_CLI_DEFAULTS["env_model_dir"] = USER_ENV_MODEL_DIR
    env_model_config.USER_CLI_DEFAULTS["carla_root"] = USER_CARLA_ROOT
    env_model_config.USER_CLI_DEFAULTS["cuda"] = True
    env_model_config.main(argv=[])


def _prepare_environment_model():
    try:
        metadata = _validate_environment_model_ready()
        _apply_environment_model_runtime_contract(metadata)
        return metadata
    except EnvironmentModelNotReady as exc:
        if not USER_AUTO_REBUILD_ENV_MODEL:
            raise
        print(f"环境模型不可用，自动重训 envmodel：{exc}")
        _rebuild_environment_model()
        metadata = _validate_environment_model_ready()
        _apply_environment_model_runtime_contract(metadata)
        return metadata


def _same_config_value(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return bool(left) is bool(right)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 1e-9
    return left == right


def _validate_locked_formal_rl_environment():
    mismatches = []
    npc_vehicles = _validated_user_npc_vehicles()
    if USER_ENVIRONMENT_PARAMS.get("number_of_vehicles") != npc_vehicles:
        mismatches.append(
            "number_of_vehicles: "
            f"formal={USER_ENVIRONMENT_PARAMS.get('number_of_vehicles')!r} "
            f"USER_NPC_VEHICLES={npc_vehicles!r}"
        )

    for key in NPC_ENV_MODEL_PARAM_KEYS:
        formal_value = USER_ENVIRONMENT_PARAMS.get(key)
        env_model_value = env_model_config.USER_ENVIRONMENT_PARAMS.get(key)
        if not _same_config_value(formal_value, env_model_value):
            mismatches.append(
                f"{key}: formal={formal_value!r} env_model={env_model_value!r}"
            )

    for carla_attr, config_attr in NPC_DISTRIBUTION_CONSTANTS:
        left = getattr(CarlaEnv, carla_attr)
        right = globals()[config_attr]
        if not _same_config_value(left, right):
            mismatches.append(f"{carla_attr}: formal={left!r} USER_CONFIG={right!r}")

    expected_controls = {
        "formal_pid_forbidden": True,
        "formal_rl_disable_anti_stall": False,
        "steer_safety_clamp": USER_FORMAL_STEER_SAFETY_CLAMP,
        "adaptive_control_enabled": USER_ADAPTIVE_CONTROL_ENABLED,
        "formal_max_steer": USER_FORMAL_MAX_STEER,
        "formal_max_steer_control_delta": USER_FORMAL_MAX_STEER_CONTROL_DELTA,
        "emergency_blocked_stuck_grace_steps": (
            USER_FORMAL_EMERGENCY_BLOCKED_GRACE_STEPS
        ),
        "physics_ticks_per_step": USER_PHYSICS_TICKS_PER_STEP,
        "sensor_wait_timeout": USER_SENSOR_WAIT_TIMEOUT,
        "formal_curriculum_enabled": USER_FORMAL_CURRICULUM_ENABLED,
        "formal_curriculum_warmup_steps": USER_FORMAL_CURRICULUM_WARMUP_STEPS,
        "formal_curriculum_initial_grace_multiplier": (
            USER_FORMAL_CURRICULUM_INITIAL_GRACE_MULTIPLIER
        ),
        "formal_npc_curriculum_enabled": FORMAL_NPC_CURRICULUM_ENABLED,
        "formal_npc_warmup_vehicles": USER_FORMAL_NPC_WARMUP_VEHICLES,
        "formal_npc_curriculum_warmup_steps": (FORMAL_NPC_CURRICULUM_WARMUP_STEPS),
        "formal_curriculum_initial_throttle_cap": (
            USER_FORMAL_CURRICULUM_INITIAL_THROTTLE_CAP
        ),
        "formal_steer_saturation_throttle_cap": (
            USER_FORMAL_STEER_SATURATION_THROTTLE_CAP
        ),
        "formal_terminate_on_solid_or_offroad": (
            USER_FORMAL_TERMINATE_ON_SOLID_OR_OFFROAD
        ),
        "solid_or_offroad_terminal_grace_steps": (
            USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS
        ),
        "stuck_terminal_grace_steps": USER_FORMAL_IDLE_STUCK_GRACE_STEPS,
        "terminate_on_offroad": USER_TERMINATE_ON_OFFROAD,
        "terminate_on_route_deviation": USER_TERMINATE_ON_ROUTE_DEVIATION,
        "offroad_terminal_grace_steps": USER_OFFROAD_TERMINAL_GRACE_STEPS,
        "route_deviation_grace_steps": USER_ROUTE_DEVIATION_GRACE_STEPS,
        "max_time_episode": USER_MAX_EPISODE_STEPS,
    }
    for key, expected in expected_controls.items():
        actual = USER_ENVIRONMENT_PARAMS.get(key)
        if not _same_config_value(actual, expected):
            mismatches.append(f"{key}: formal={actual!r} expected={expected!r}")

    scalar_ranges = {
        "formal_max_steer": (0.05, 0.50),
        "formal_max_steer_control_delta": (0.005, 0.12),
        "min_ego_speed": (0.0, 12.0),
        "min_moving_throttle": (0.0, 0.75),
        "anti_stall_throttle": (0.0, 0.90),
        "max_brake": (0.0, 0.35),
    }
    for key, (lower, upper) in scalar_ranges.items():
        value = float(USER_ENVIRONMENT_PARAMS.get(key, 0.0))
        if value < lower or value > upper:
            mismatches.append(
                f"{key}: formal={value!r} expected_range=[{lower}, {upper}]"
            )

    if mismatches:
        raise RuntimeError(
            "正式 RL 环境/NPC/控制配置不满足用户配置安全契约：" + "; ".join(mismatches)
        )


def _reject_cli_formal_locked_overrides(argv):
    cli_args = sys.argv[1:] if argv is None else list(argv)
    for arg in cli_args:
        option = arg.split("=", 1)[0]
        if option in LOCKED_FORMAL_CLI_OPTIONS or option.startswith(
            LOCKED_FORMAL_CLI_PREFIXES
        ):
            raise RuntimeError(
                "train_ego_rl.py 的正式 RL NPC/TM/转向安全参数只能从文件顶部 USER_* 配置，"
                f"请删除命令行覆盖并修改顶部配置：{option}"
            )


def main(argv=None):
    _reject_cli_formal_locked_overrides(argv)
    _prepare_environment_model()
    with _formal_rl_progress_only_console():
        _configure_roundabout_npc_distribution()
        _validate_locked_formal_rl_environment()
        cli_defaults = _validated_formal_rl_cli_defaults()
        algo_config = _formal_rl_algorithm_config()
        _print_formal_rl_startup_banner(cli_defaults)
        cli(
            argv=argv,
            training_phase=FORMAL_RL_TRAINING_PHASE,
            default_overrides=cli_defaults,
            scenario_overrides=USER_SCENARIO_OVERRIDES,
            env_param_overrides=USER_ENVIRONMENT_PARAMS,
            algo_config_overrides=algo_config,
        )


if __name__ == "__main__":
    main()
