# ruff: noqa: E402

# 环境采集阶段总步数：用route-guided PID采集环岛经验并写入replay buffer。
USER_INITIAL_COLLECTION_STEPS = 500

# 环境模型预训练步数：只用已采集数据训练SLAC latent环境模型。
USER_INITIAL_LEARNING_STEPS = 500

# formal RL总环境步数：本文件只训练环境模型，保留该值用于配置一致性，实际formal阶段会跳过。
USER_NUM_STEPS = 300000

# 是否打开CARLA主窗口：True显示CARLA UE4窗口；False使用离屏渲染，更稳定更快。
USER_SHOW_CARLA_WINDOW = False

# 是否打开pygame传感器窗口：True显示训练观测窗口；False关闭额外pygame窗口。
USER_SHOW_PYGAME_WINDOW = True

from train_safe_common import cli

# 文件用途：训练环岛环境模型，只执行环境采集和latent环境模型预训练。
# 用户配置入口：只需要修改下方 USER_* 常量和字典；命令行参数仍可覆盖同名默认值。
# 固定约束：CARLA=/home/li/桌面/CARLA_0.9.16，训练环境=/home/li/桌面/safe_e2e_env，GPU固定为0。
# 输出产物：USER_ENV_MODEL_DIR 下保存 latent.pth、replay_buffer.pt、metadata.json。

# ========================= 本文件可直接修改的环境模型训练配置 =========================
# 环境模型产物目录：第一阶段训练完成后写入这里。
USER_ENV_MODEL_DIR = "/home/li/桌面/safe-e2e-driving-main/envmodel"
# CARLA根目录：固定使用0.9.16，不要改成其他版本。
USER_CARLA_ROOT = "/home/li/桌面/CARLA_0.9.16"

# 环岛路线：start是ego初始点，destination是环岛任务终点。
USER_ROUNDABOUT_ROUTE = {
    # 起点：[x, y, z, pitch, roll, yaw]，yaw必须和CARLA出生点方向一致。
    "start": [35.548183, -7.843905, 0.275307, 0.0, 0.0, -179.144165],
    # 终点：[x, y, z, pitch, roll, yaw]。
    "destination": [-6.573557, 43.506363, 0.275307, 0.0, 0.0, 89.637466],
}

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

# CARLA环境参数：控制场景、交通流、传感器、PID采集、安全终止和可视化。
USER_ENVIRONMENT_PARAMS = {
    # 交通参与者：环岛NPC车和行人数量。
    "number_of_vehicles": 20,
    "number_of_walkers": 0,
    # CARLA基础环境：地图、时间步、动作范围、ego车型和RPC端口。
    "town": "Town03",
    "dt": 0.1,
    "continuous_accel_range": [-3.0, 3.0],
    "continuous_steer_range": [-0.5, 0.5],
    "ego_vehicle_filter": "vehicle.lincoln*",
    "port": 2000,
    "env_mode": "train",
    # episode和速度目标：采集阶段PID使用km/h，cost超速阈值使用m/s。
    "max_time_episode": 500,
    "max_past_step": 1,
    "desired_speed": 36.0,
    "pid_target_speed_kmh": 36.0,
    "cost_desired_speed_mps": 20.0,
    "max_ego_spawn_times": 10,
    # 观测和BEV栅格：保持和原网络输入一致。
    "spectator": True,
    "obs_size": 256,
    "grid_size": [2, 3],
    "obs_range": 40,
    "d_behind": 8,
    "distances_from_start": 20,
    # Traffic Manager：控制NPC车距、混合物理、速度差和换道。
    "tm_distance": 3.0,
    "tm_hybrid_physics": False,
    "tm_hybrid_radius": 70.0,
    "tm_speed_difference": -40.0,
    "tm_disable_auto_lane_change": True,
    # ego控制平滑：限制加速度、转向、油门和刹车突变。
    "control_smoothing_alpha": 0.55,
    "max_accel_delta": 0.9,
    "max_steer_delta": 0.12,
    "brake_deadband": 0.75,
    "max_brake": 0.25,
    "max_throttle_delta": 0.18,
    "max_brake_delta": 0.06,
    "max_steer_control_delta": 0.05,
    "formal_max_steer": 0.30,
    "formal_max_steer_control_delta": 0.03,
    # 防停滞：用于低速起步和异常停滞恢复。
    "min_ego_speed": 5.0,
    "anti_stall_speed": 2.0,
    "min_moving_throttle": 0.45,
    "anti_stall_throttle": 0.85,
    "formal_rl_disable_anti_stall": True,
    "reset_start_speed": 3.0,
    # 仿真和传感器：physics_ticks_per_step越小越快，no_rendering会让相机为空。
    "physics_ticks_per_step": 2,
    "sensor_wait_timeout": 1.0,
    "carla_no_rendering_mode": False,
    "npc_spawn_exclusion_radius": 45.0,
    # 环境模型采集策略：本文件使用route-guided PID采集完整环岛轨迹。
    "route_guided_collection": True,
    "route_guided_lookahead": 5,
    "route_guided_target_distance": 6.0,
    "route_guided_replan_interval": 5,
    "route_guided_replan_distance": 2.0,
    "route_guided_max_steer": 0.85,
    "route_guided_min_start_throttle": 0.70,
    "route_guided_reset_warmup_ticks": 20,
    "route_guided_strict_control": True,
    "route_reference_start_to_destination": True,
    "force_route_guided_pid_control": False,
    # 采集噪声：给PID控制加入小扰动，增加环境模型训练样本覆盖。
    "collection_pid_noise": True,
    "collection_steer_noise_std": 0.03,
    "collection_accel_noise_std": 0.05,
    "collection_noise_decay_steps": 5000,
    # 调试蓝线和终止规则。
    "draw_global_route_blue_line": False,
    "global_route_blue_line_life_time": 1.0,
    "global_route_blue_line_thickness": 0.15,
    "terminate_on_offroad": True,
    # pygame传感器窗口显示：True会打开额外窗口，训练更慢。
    "enable_display": USER_SHOW_PYGAME_WINDOW,
}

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
    "checkpoint_interval": 0,
    "checkpoint_keep": 5,
    # TensorBoard导出。
    "export_tensorboard_images": True,
    "tensorboard_image_format": "png",
    "tensorboard_image_dir_name": "tensorboard_images",
    # CARLA和交通流命令行默认值。
    "port": 2000,
    "town": "Town03",
    "num_vehicles": 20,
    "tm_distance": 3.0,
    "tm_hybrid_physics": False,
    "tm_hybrid_radius": 70.0,
    "tm_speed_difference": -40.0,
    "desired_speed": 36.0,
    "cost_desired_speed_mps": 20.0,
    # ego控制命令行默认值。
    "control_smoothing_alpha": 0.55,
    "max_accel_delta": 0.9,
    "max_steer_delta": 0.12,
    "brake_deadband": 0.75,
    "max_brake": 0.25,
    "max_throttle_delta": 0.18,
    "max_brake_delta": 0.06,
    "max_steer_control_delta": 0.05,
    "formal_max_steer": 0.30,
    "formal_max_steer_control_delta": 0.03,
    "min_ego_speed": 5.0,
    "anti_stall_speed": 2.0,
    "min_moving_throttle": 0.45,
    "anti_stall_throttle": 0.85,
    "reset_start_speed": 3.0,
    # 仿真、传感器和采集策略命令行默认值。
    "physics_ticks_per_step": 2,
    "sensor_wait_timeout": 1.0,
    "carla_no_rendering_mode": False,
    "npc_spawn_exclusion_radius": 45.0,
    "route_guided_collection": True,
    "route_guided_lookahead": 5,
    "route_guided_target_distance": 6.0,
    "route_guided_replan_interval": 5,
    "route_guided_replan_distance": 2.0,
    "route_guided_max_steer": 0.85,
    "route_guided_min_start_throttle": 0.70,
    "route_guided_reset_warmup_ticks": 20,
    "route_guided_strict_control": True,
    "force_route_guided_pid_control": False,
    "collection_pid_noise": True,
    "collection_steer_noise_std": 0.03,
    "collection_accel_noise_std": 0.05,
    "collection_noise_decay_steps": 5000,
    # 调试显示和终止规则。
    "draw_global_route_blue_line": False,
    "global_route_blue_line_life_time": 1.0,
    "global_route_blue_line_thickness": 0.15,
    "terminate_on_offroad": True,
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
