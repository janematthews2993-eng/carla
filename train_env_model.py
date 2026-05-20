# ruff: noqa: E402

# 环境采集阶段总步数：用route-guided PID采集环岛经验并写入replay buffer。
USER_INITIAL_COLLECTION_STEPS = 40000

# 环境模型预训练步数：只用已采集数据训练SLAC latent环境模型。
USER_INITIAL_LEARNING_STEPS = 50000

# formal RL总环境步数：本文件只训练环境模型，保留该值用于配置一致性，实际formal阶段会跳过。
USER_NUM_STEPS = 300000

# 是否打开CARLA主窗口：True显示CARLA UE4窗口；False使用离屏渲染，更稳定更快。
USER_SHOW_CARLA_WINDOW = False

# 是否打开pygame传感器窗口：True显示训练观测窗口；False关闭额外pygame窗口。
USER_SHOW_PYGAME_WINDOW = False

# NPC车辆数量唯一入口：只改这里；命令行不会覆盖本文件的NPC数量。
USER_NPC_VEHICLES = 50

from train_safe import (
    ROUNDABOUT_DESTINATION as TRAIN_SAFE_ROUNDABOUT_DESTINATION,
    ROUNDABOUT_START as TRAIN_SAFE_ROUNDABOUT_START,
    params as TRAIN_SAFE_ENVIRONMENT_PARAMS,
)
from train_safe_common import cli

# 文件用途：训练环岛环境模型，只执行环境采集和latent环境模型预训练。
# 用户配置入口：只需要修改下方 USER_* 常量和字典；命令行参数仍可覆盖同名默认值。
# 固定约束：CARLA=/home/li/桌面/CARLA_0.9.16，训练环境=/home/li/桌面/safe_e2e_env，GPU固定为0。
# 输出产物：USER_ENV_MODEL_DIR 下保存 latent.pth、replay_buffer.pt、metadata.json。

_BASE1_NPC_SPAWN_MODE = "base1"
_BASE1_NPC_SPAWN_RADIUS_M = 100.0
_BASE1_NPC_SPAWN_EXCLUSION_RADIUS = 0.0
_BASE1_NPC_RANDOMIZE_EACH_EPISODE = False
_BASE1_TM_DISTANCE = 3.0
_BASE1_TM_HYBRID_PHYSICS = False
_BASE1_TM_HYBRID_RADIUS = 70.0
_BASE1_TM_SPEED_DIFFERENCE = -40.0
_BASE1_TM_DISABLE_AUTO_LANE_CHANGE = True
LOCKED_ENV_MODEL_CLI_OPTIONS = {
    "--num-vehicles",
    "--npc-spawn-exclusion-radius",
}
LOCKED_ENV_MODEL_CLI_PREFIXES = ("--tm-", "--no-tm-")

# ========================= 本文件可直接修改的环境模型训练配置 =========================
# 环境模型产物目录：第一阶段训练完成后写入这里。
USER_ENV_MODEL_DIR = "/home/li/桌面/safe-e2e-driving-main/envmodel"
# CARLA根目录：固定使用0.9.16，不要改成其他版本。
USER_CARLA_ROOT = "/home/li/桌面/CARLA_0.9.16"

# 环岛路线：start是ego初始点，destination是环岛任务终点。
USER_ROUNDABOUT_ROUTE = {
    # 起点：[x, y, z, pitch, roll, yaw]，yaw必须和CARLA出生点方向一致。
    "start": list(TRAIN_SAFE_ROUNDABOUT_START),
    # 终点：[x, y, z, pitch, roll, yaw]。
    "destination": list(TRAIN_SAFE_ROUNDABOUT_DESTINATION),
}


def _clone_config_value(value):
    if isinstance(value, dict):
        return {key: _clone_config_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_config_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_config_value(item) for item in value)
    return value


def _make_user_environment_params():
    # 严格复用train_safe.py底座；NPC数量只由顶部USER_NPC_VEHICLES控制。
    environment_params = {
        key: _clone_config_value(value)
        for key, value in TRAIN_SAFE_ENVIRONMENT_PARAMS.items()
    }
    environment_params["number_of_vehicles"] = USER_NPC_VEHICLES
    environment_params["minimum_spawned_npc_vehicles"] = 1 if USER_NPC_VEHICLES > 0 else 0
    environment_params["npc_spawn_mode"] = _BASE1_NPC_SPAWN_MODE
    environment_params["npc_base1_spawn_radius_m"] = _BASE1_NPC_SPAWN_RADIUS_M
    environment_params["npc_spawn_exclusion_radius"] = _BASE1_NPC_SPAWN_EXCLUSION_RADIUS
    environment_params["tm_randomize_seed_per_reset"] = _BASE1_NPC_RANDOMIZE_EACH_EPISODE
    environment_params["tm_distance"] = _BASE1_TM_DISTANCE
    environment_params["tm_hybrid_physics"] = _BASE1_TM_HYBRID_PHYSICS
    environment_params["tm_hybrid_radius"] = _BASE1_TM_HYBRID_RADIUS
    environment_params["tm_speed_difference"] = _BASE1_TM_SPEED_DIFFERENCE
    environment_params["tm_disable_auto_lane_change"] = _BASE1_TM_DISABLE_AUTO_LANE_CHANGE
    # pygame窗口显示仍由本文件顶部用户开关控制，不改变NPC相关配置。
    environment_params["enable_display"] = USER_SHOW_PYGAME_WINDOW
    return environment_params


def _configure_roundabout_npc_distribution():
    # NPC生成固定为 /home/li/桌面/base1 兼容规则；这里不再覆盖环岛分布参数。
    return None


def _reject_env_model_locked_overrides(argv):
    import sys

    cli_args = sys.argv[1:] if argv is None else list(argv)
    for arg in cli_args:
        option = arg.split("=", 1)[0]
        if option in LOCKED_ENV_MODEL_CLI_OPTIONS or option.startswith(
            LOCKED_ENV_MODEL_CLI_PREFIXES
        ):
            raise RuntimeError(
                "train_env_model.py 的 NPC 数量和 base1 交通参数只能从文件顶部/固定配置生效，"
                f"请删除命令行覆盖：{option}"
            )


# 算法参数：控制SLAC latent模型、SAC、安全critic、buffer和训练步数。
USER_ALGORITHM_CONFIG = {
    # 任务标识：只影响日志和环境名称。
    "domain_name": "Carla",
    "task_name": "Sensors",
    # 时序建模：action_repeat影响每个RL动作重复的环境步，num_sequences影响latent序列长度。
    "action_repeat": 4,
    "image_size": 64,
    "image_noise": 0.4,
    "seed": 0,
    "num_sequences": 10,
    # 安全折扣和buffer容量：buffer_size必须足够覆盖采集样本。
    "gamma_c": 0.995,
    "buffer_size": 2 * 10**5,
    # latent和策略网络结构：保持和原算法一致。
    "feature_dim": 256,
    "z1_dim": 32,
    "z2_dim": 256,
    "hidden_units": (256, 256),
    # batch和学习率：latent预训练主要使用batch_size_latent/lr_latent。
    "batch_size_latent": 32,
    "batch_size_sac": 128,
    "lr_sac": 1e-4,
    "lr_latent": 1e-4,
    # 熵系数、安全拉格朗日和安全预算。
    "start_alpha": 4e-3,
    "start_lagrange": 0.02,
    "budget": 75,
    # 训练调度：本文件只使用initial_collection_steps和initial_learning_steps，formal阶段会跳过。
    "num_steps": USER_NUM_STEPS,
    "initial_learning_steps": USER_INITIAL_LEARNING_STEPS,
    "initial_collection_steps": USER_INITIAL_COLLECTION_STEPS,
    "collect_with_policy": False,
    # 评估/记录/梯度参数：保留完整配置，便于和formal脚本一致。
    "eval_interval": 25 * 10**3,
    "record_interval": 10**3,
    "num_eval_episodes": 10,
    "grad_clip_norm": 40.0,
    "tau": 5e-3,
    "train_steps_per_iter": 100,
    "env_steps_per_train_step": 100,
}

# CARLA环境参数：直接继承train_safe.py源配置，保证NPC和交通流参数完全一致。
USER_ENVIRONMENT_PARAMS = _make_user_environment_params()

# 命令行默认值：这里覆盖parser默认值；用户仍可在启动命令中传入同名参数覆盖。
USER_CLI_DEFAULTS = {
    # 算法/训练步数默认值。
    "domain_name": "Carla",
    "task_name": "Sensors",
    "initial_collection_steps": USER_INITIAL_COLLECTION_STEPS,
    "initial_learning_steps": USER_INITIAL_LEARNING_STEPS,
    "num_steps": USER_NUM_STEPS,
    "eval_interval": 25 * 10**3,
    "record_interval": 10**3,
    "num_eval_episodes": 10,
    "seed": 0,
    "buffer_size": 2 * 10**5,
    # 运行设备：必须CUDA，项目禁止CPU回退。
    "cpu_threads": None,
    "cuda": True,
    # 播放相关参数：本文件不支持--play，保留是为了parser完整。
    "play": False,
    "play_episodes": 50,
    "scenario": "roundabout",
    "model_dir": None,
    # 输出路径和续训策略。
    "output_root": "training_runs",
    "env_model_dir": USER_ENV_MODEL_DIR,
    "run_name": "active",
    "training_start_mode": "restart_from_collection",
    "resume_training": None,
    "lock_npc_vehicles_to_user_config": True,
    "checkpoint_interval": 0,
    "checkpoint_keep": 5,
    # TensorBoard导出。
    "export_tensorboard_images": True,
    "tensorboard_image_format": "png",
    "tensorboard_image_dir_name": "tensorboard_images",
    # CARLA和交通流命令行默认值。
    "port": USER_ENVIRONMENT_PARAMS["port"],
    "town": USER_ENVIRONMENT_PARAMS["town"],
    "num_vehicles": USER_NPC_VEHICLES,
    "tm_distance": USER_ENVIRONMENT_PARAMS["tm_distance"],
    "tm_hybrid_physics": USER_ENVIRONMENT_PARAMS["tm_hybrid_physics"],
    "tm_hybrid_radius": USER_ENVIRONMENT_PARAMS["tm_hybrid_radius"],
    "tm_speed_difference": USER_ENVIRONMENT_PARAMS["tm_speed_difference"],
    "desired_speed": USER_ENVIRONMENT_PARAMS["desired_speed"],
    "cost_desired_speed_mps": USER_ENVIRONMENT_PARAMS["cost_desired_speed_mps"],
    # ego控制命令行默认值。
    "control_smoothing_alpha": USER_ENVIRONMENT_PARAMS["control_smoothing_alpha"],
    "max_accel_delta": USER_ENVIRONMENT_PARAMS["max_accel_delta"],
    "max_steer_delta": USER_ENVIRONMENT_PARAMS["max_steer_delta"],
    "brake_deadband": USER_ENVIRONMENT_PARAMS["brake_deadband"],
    "max_brake": USER_ENVIRONMENT_PARAMS["max_brake"],
    "max_throttle_delta": USER_ENVIRONMENT_PARAMS["max_throttle_delta"],
    "max_brake_delta": USER_ENVIRONMENT_PARAMS["max_brake_delta"],
    "max_steer_control_delta": USER_ENVIRONMENT_PARAMS["max_steer_control_delta"],
    "formal_max_steer": USER_ENVIRONMENT_PARAMS["formal_max_steer"],
    "formal_max_steer_control_delta": USER_ENVIRONMENT_PARAMS[
        "formal_max_steer_control_delta"
    ],
    "min_ego_speed": USER_ENVIRONMENT_PARAMS["min_ego_speed"],
    "anti_stall_speed": USER_ENVIRONMENT_PARAMS["anti_stall_speed"],
    "min_moving_throttle": USER_ENVIRONMENT_PARAMS["min_moving_throttle"],
    "anti_stall_throttle": USER_ENVIRONMENT_PARAMS["anti_stall_throttle"],
    "reset_start_speed": USER_ENVIRONMENT_PARAMS["reset_start_speed"],
    # 仿真、传感器和采集策略命令行默认值。
    "physics_ticks_per_step": USER_ENVIRONMENT_PARAMS["physics_ticks_per_step"],
    "sensor_wait_timeout": USER_ENVIRONMENT_PARAMS["sensor_wait_timeout"],
    "carla_no_rendering_mode": USER_ENVIRONMENT_PARAMS["carla_no_rendering_mode"],
    "npc_spawn_exclusion_radius": USER_ENVIRONMENT_PARAMS[
        "npc_spawn_exclusion_radius"
    ],
    "route_guided_collection": USER_ENVIRONMENT_PARAMS["route_guided_collection"],
    "route_guided_lookahead": USER_ENVIRONMENT_PARAMS["route_guided_lookahead"],
    "route_guided_target_distance": USER_ENVIRONMENT_PARAMS[
        "route_guided_target_distance"
    ],
    "route_guided_replan_interval": USER_ENVIRONMENT_PARAMS[
        "route_guided_replan_interval"
    ],
    "route_guided_replan_distance": USER_ENVIRONMENT_PARAMS[
        "route_guided_replan_distance"
    ],
    "route_guided_max_steer": USER_ENVIRONMENT_PARAMS["route_guided_max_steer"],
    "route_guided_min_start_throttle": USER_ENVIRONMENT_PARAMS[
        "route_guided_min_start_throttle"
    ],
    "route_guided_reset_warmup_ticks": USER_ENVIRONMENT_PARAMS[
        "route_guided_reset_warmup_ticks"
    ],
    "route_guided_strict_control": USER_ENVIRONMENT_PARAMS[
        "route_guided_strict_control"
    ],
    "force_route_guided_pid_control": USER_ENVIRONMENT_PARAMS[
        "force_route_guided_pid_control"
    ],
    "collection_pid_noise": USER_ENVIRONMENT_PARAMS["collection_pid_noise"],
    "collection_steer_noise_std": USER_ENVIRONMENT_PARAMS[
        "collection_steer_noise_std"
    ],
    "collection_accel_noise_std": USER_ENVIRONMENT_PARAMS[
        "collection_accel_noise_std"
    ],
    "collection_noise_decay_steps": USER_ENVIRONMENT_PARAMS[
        "collection_noise_decay_steps"
    ],
    # 调试显示和终止规则。
    "draw_global_route_blue_line": USER_ENVIRONMENT_PARAMS[
        "draw_global_route_blue_line"
    ],
    "global_route_blue_line_life_time": USER_ENVIRONMENT_PARAMS[
        "global_route_blue_line_life_time"
    ],
    "global_route_blue_line_thickness": USER_ENVIRONMENT_PARAMS[
        "global_route_blue_line_thickness"
    ],
    "terminate_on_offroad": USER_ENVIRONMENT_PARAMS["terminate_on_offroad"],
    "show_all_visualization_pages": USER_SHOW_PYGAME_WINDOW,
    "enable_display": USER_SHOW_PYGAME_WINDOW,
    "show_opencv_display": USER_SHOW_PYGAME_WINDOW,
    # CARLA启动参数：固定根目录，CARLA主窗口由USER_SHOW_CARLA_WINDOW控制。
    "carla_root": USER_CARLA_ROOT,
    "auto_start_carla": True,
    "keep_carla_alive": False,
    "carla_start_timeout": 180,
    "carla_quality_level": None,
    "carla_render_offscreen": not USER_SHOW_CARLA_WINDOW,
    "carla_sound": False,
    "carla_res_x": 1024,
    "carla_res_y": 576,
}

# 场景覆盖：把本文件顶部的环岛路线写入公共训练入口。
USER_SCENARIO_OVERRIDES = {"roundabout": USER_ROUNDABOUT_ROUTE}


def main(argv=None):
    # 执行入口：把本文件的全部USER_*配置交给公共训练逻辑。
    _reject_env_model_locked_overrides(argv)
    _configure_roundabout_npc_distribution()
    cli(
        argv=argv,
        training_phase="env_model",
        default_overrides=USER_CLI_DEFAULTS,
        scenario_overrides=USER_SCENARIO_OVERRIDES,
        env_param_overrides=USER_ENVIRONMENT_PARAMS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
    )


if __name__ == "__main__":
    main()
