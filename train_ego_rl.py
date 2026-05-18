# ruff: noqa: E402

# formal ego RL总环境步数：actor、critic、安全critic、lagrange和latent会一起更新。
USER_NUM_STEPS = 300000

# 环境模型采集步数：formal阶段不重新采集，但该值必须和第一阶段环境模型契约一致。
USER_INITIAL_COLLECTION_STEPS = 500

# 环境模型预训练步数：formal阶段不预训练，但该值必须和第一阶段环境模型契约一致。
USER_INITIAL_LEARNING_STEPS = 500

# 是否打开CARLA主窗口：True显示CARLA UE4窗口；False使用离屏渲染，更稳定更快。
USER_SHOW_CARLA_WINDOW = False

# 是否打开pygame传感器窗口：True显示训练观测窗口；False关闭额外pygame窗口。
USER_SHOW_PYGAME_WINDOW = True

USER_NPC_VEHICLES = 100  # NPC车辆数量：只改这个数字即可配置环岛周围车辆数量。
# NPC生成排除半径：只保护ego出生点近距离区域，避免大半径把环岛一整块区域排除掉。
USER_NPC_SPAWN_EXCLUSION_RADIUS = 8.0
# NPC每回合随机化：让Traffic Manager每回合使用不同随机种子，NPC路径和起始位置更分散。
USER_NPC_RANDOMIZE_EACH_EPISODE = True
# 环岛NPC角度分区数：数值越大，NPC越倾向覆盖完整环岛各个方向。
USER_NPC_ROUNDABOUT_ANGLE_BINS = 32
# 环岛密集生成间距：放大间距可减少局部扎堆，让100辆车沿整个环岛展开。
USER_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M = 4.5
# 环岛候选点半径：扩大内外圈候选区域，使NPC覆盖环岛内圈、外圈、入口和出口附近。
USER_NPC_ROUNDABOUT_INNER_RADIUS_M = 12.0
USER_NPC_ROUNDABOUT_OUTER_RADIUS_M = 72.0
USER_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M = 84.0
# 路线附近补充候选半径：补足环岛入口、出口、并线区域，避免只占据环岛一侧。
USER_NPC_MAP_ROUTE_RADIUS_M = 42.0

from copy import deepcopy

from gym_carla.envs.carla_env import CarlaEnv
from train_safe import (
    ROUNDABOUT_DESTINATION as TRAIN_SAFE_ROUNDABOUT_DESTINATION,
    ROUNDABOUT_START as TRAIN_SAFE_ROUNDABOUT_START,
    params as TRAIN_SAFE_ENVIRONMENT_PARAMS,
)
from train_safe_common import cli


# 文件用途：正式训练ego强化学习策略，只执行formal RL阶段。
# 用户配置入口：只需要修改下方 USER_* 常量和字典；命令行参数仍可覆盖同名默认值。
# 固定约束：CARLA=/home/li/桌面/CARLA_0.9.16，训练环境=/home/li/桌面/safe_e2e_env，GPU固定为0。
# 输入产物：USER_ENV_MODEL_DIR 必须已有 latent.pth、replay_buffer.pt、metadata.json。

# ========================= 本文件可直接修改的ego正式强化学习配置 =========================
# formal RL只会从这个目录加载第一阶段产物：latent.pth、replay_buffer.pt、metadata.json。
USER_ENV_MODEL_DIR = "/home/li/桌面/safe-e2e-driving-main/envmodel"
# CARLA根目录：固定使用0.9.16，不要改成其他版本。
USER_CARLA_ROOT = "/home/li/桌面/CARLA_0.9.16"

# 环岛路线：必须和环境模型训练阶段一致，否则会触发契约不匹配或训练失真。
USER_ROUNDABOUT_ROUTE = {
    # 起点：[x, y, z, pitch, roll, yaw]，yaw必须和CARLA出生点方向一致。
    "start": list(TRAIN_SAFE_ROUNDABOUT_START),
    # 终点：[x, y, z, pitch, roll, yaw]。
    "destination": list(TRAIN_SAFE_ROUNDABOUT_DESTINATION),
}


def _make_user_environment_params():
    # 严格复用train_safe.py；NPC数量只由顶部USER_NPC_VEHICLES通过CLI默认值覆盖。
    environment_params = deepcopy(TRAIN_SAFE_ENVIRONMENT_PARAMS)
    # 让NPC主要覆盖环岛内外圈各个角度区域，而不是被ego起点大半径排除到局部区域。
    environment_params["number_of_vehicles"] = USER_NPC_VEHICLES
    environment_params["npc_spawn_exclusion_radius"] = USER_NPC_SPAWN_EXCLUSION_RADIUS
    environment_params["tm_randomize_seed_per_reset"] = USER_NPC_RANDOMIZE_EACH_EPISODE
    # pygame窗口显示仍由本文件顶部用户开关控制，不改变NPC相关配置。
    environment_params["enable_display"] = USER_SHOW_PYGAME_WINDOW
    return environment_params


def _configure_roundabout_npc_distribution():
    # 入口级覆盖环岛NPC候选点规则：生成点更多、更宽、更均匀，每回合随机挑选不同位置。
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


# 算法参数：formal RL会从环境模型初始化latent，然后继续按原SLAC流程更新latent/SAC/安全critic。
USER_ALGORITHM_CONFIG = {
    # 任务标识：只影响日志和环境名称。
    "domain_name": "Carla",
    "task_name": "Sensors",
    # 时序建模：必须和第一阶段环境模型训练保持一致。
    "action_repeat": 4,
    "image_size": 64,
    "image_noise": 0.4,
    "seed": 0,
    "num_sequences": 10,
    # 安全折扣和buffer容量：formal阶段会加载第一阶段replay buffer。
    "gamma_c": 0.995,
    "buffer_size": 2 * 10**5,
    # latent和策略网络结构：必须和保存的latent.pth一致。
    "feature_dim": 256,
    "z1_dim": 32,
    "z2_dim": 256,
    "hidden_units": (256, 256),
    # batch和学习率：formal阶段同时更新latent、actor、critic、安全critic。
    "batch_size_latent": 32,
    "batch_size_sac": 128,
    "lr_sac": 1e-4,
    "lr_latent": 1e-4,
    # 熵系数、安全拉格朗日和安全预算。
    "start_alpha": 4e-3,
    "start_lagrange": 0.02,
    "budget": 75,
    # 训练调度：formal阶段主要使用num_steps；initial_*用于契约和进度记录。
    "num_steps": USER_NUM_STEPS,
    "initial_learning_steps": USER_INITIAL_LEARNING_STEPS,
    "initial_collection_steps": USER_INITIAL_COLLECTION_STEPS,
    "collect_with_policy": False,
    # 评估/记录/梯度参数。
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
    # 输出路径和环境模型输入目录。
    "output_root": "training_runs",
    "env_model_dir": USER_ENV_MODEL_DIR,
    "run_name": "active",
    "training_start_mode": "restart_from_collection",
    "resume_training": None,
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
    # 仿真、传感器和采集契约参数命令行默认值。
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
    _configure_roundabout_npc_distribution()
    cli(
        argv=argv,
        training_phase="formal_rl",
        default_overrides=USER_CLI_DEFAULTS,
        scenario_overrides=USER_SCENARIO_OVERRIDES,
        env_param_overrides=USER_ENVIRONMENT_PARAMS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
    )


if __name__ == "__main__":
    main()
