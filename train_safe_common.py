# ruff: noqa: E402
import argparse
import hashlib
import os
from datetime import datetime

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
_CPU_THREADS = str(os.cpu_count() or 1)
for _THREAD_ENV in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_THREAD_ENV, _CPU_THREADS)

import json

import torch

from carla_server import DEFAULT_CARLA_ROOT, managed_carla_server
from configuration import get_default_config
from slac.algo import LatentPolicySafetyCriticSlac
from slac.env import make_carla
from slac.trainer import Trainer, TrainerSettings

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ========================= 用户可直接修改的核心训练配置 =========================
# NPC 车辆数量：环岛训练中的周围车辆数量；
# 适当增加可提高交通密度，但过大将明显拖慢 CARLA。
USER_NPC_VEHICLES = 20

# ego 路线引导 PID 目标速度：单位 m/s，仅用于 initial collection。
USER_EGO_TARGET_SPEED_MPS = 10.0

# 安全 cost 的超速阈值：单位 m/s。
USER_COST_DESIRED_SPEED_MPS = 20.0

# NPC Traffic Manager 速度差百分比：负数表示超过道路限速，数值越负 NPC 越快。
# 例如 -40 表示目标速度约为当前道路限速的 140%。
USER_TRAFFIC_MANAGER_SPEED_DIFFERENCE = -40.0

# 调试开关：只允许在 collection_mode=True 时强制 route-guided PID。
# formal RL/eval 阶段由 collection_mode 兜底禁止 PID 接管。
USER_FORCE_ROUTE_GUIDED_PID_CONTROL = False

# 环境信息采集阶段总步数：
# 训练正式开始前，使用路线引导策略采集经验并写入 replay buffer；论文复现默认 5000。
USER_INITIAL_COLLECTION_STEPS = 500

# 潜变量模型预训练阶段更新步数：不继续运行 CARLA，只用已采集数据训练 SLAC latent model。
USER_INITIAL_LEARNING_STEPS = 500

# 单回合最大步数：一个 episode 最多运行多少个环境步，达到后强制结束并进入下一回合。
USER_MAX_TIME_EPISODE = 500

# 正式强化学习训练阶段总环境步数：
# actor、critic、safety critic、lagrange、latent model 一起更新。
USER_NUM_STEPS = 300000

USER_TRAINING_OUTPUT_ROOT = "training_runs"  # 训练结果、模型和断点的保存根目录。
USER_ENV_MODEL_DIR = "envmodel"  # 环境 latent model 训练完成后的固定保存目录。
DEFAULT_ENV_MODEL_DIR = os.path.join(PROJECT_ROOT, USER_ENV_MODEL_DIR)

# 训练运行名称：默认 active 会固定写入 training_runs/<场景>/active，便于下次自动续训。
USER_TRAINING_RUN_NAME = "active"

# 训练启动模式：
# "resume_latest"：默认，读取当前 run 最新 checkpoint，并只继续剩余训练步数。
# "restart_from_collection"：新建一个 restart run，从 initial collection 重新跑完整流程。
# restart_from_collection 会先训练 envmodel/latent.pth，再从 formal_rl_step=1 开始 ego RL。
USER_TRAINING_START_MODE = "restart_from_collection"

# 旧开关保留给 CLI/兼容代码；实际默认值由 USER_TRAINING_START_MODE 决定。
USER_RESUME_TRAINING = USER_TRAINING_START_MODE == "resume_latest"

# 断点保存间隔：0 表示按当前阶段总步数自动切分；需要更密集保存可改成具体步数。
USER_CHECKPOINT_INTERVAL = 0

# 每个阶段保留多少个模型快照；latest checkpoint 始终保留用于续训。
USER_CHECKPOINT_KEEP = 5

# 是否在训练正常结束后，把 TensorBoard 事件文件中的图像、曲线和直方图导出为 PNG/JPG。
# 该后处理不参与环境交互、ego 控制、replay buffer 或网络参数更新。
USER_EXPORT_TENSORBOARD_IMAGES = True
USER_TENSORBOARD_IMAGE_FORMAT = "png"
USER_TENSORBOARD_IMAGE_DIR_NAME = "tensorboard_images"

# 是否显示整个训练过程中的可视化页面，默认关闭以提高训练速度。
# False：CARLA 离屏渲染，不显示 pygame 传感器窗口，不显示 OpenCV 回放窗口。
# True：训练仍保持 CARLA 离屏以避免 UE4 窗口崩溃，显示 pygame 传感器窗口和 OpenCV 回放窗口。
USER_SHOW_ALL_VISUALIZATION_PAGES = False

# 是否启用 CARLA 无渲染模式。
# False：保留 camera/LiDAR/BEV 传感器渲染，符合论文复现；仍默认使用 RenderOffScreen 不显示窗口。
# True：最快，但 GPU camera 会返回空画面，不用于论文 RGB 图像训练结果。
USER_CARLA_NO_RENDERING_MODE = False

# 是否在 CARLA 主界面画出 ego 当前点到终点的实时全局规划蓝线。
USER_DRAW_GLOBAL_ROUTE_BLUE_LINE = False

# 每个环境步内部推进多少个 CARLA 物理 tick；数值越小训练越快。
# 2 是速度和车辆物理稳定性的折中；如只追求最快可改为 1。
USER_PHYSICS_TICKS_PER_STEP = 1
USER_SENSOR_WAIT_TIMEOUT = 0.5

# 环境采集阶段是否严格直接执行全局路线 PID 控制，避免再次动作平滑导致转向滞后。
USER_ROUTE_GUIDED_STRICT_CONTROL = True
USER_ROUTE_GUIDED_TARGET_DISTANCE = 6.0
USER_ROUTE_GUIDED_MAX_STEER = 0.85
USER_ROUTE_GUIDED_MIN_START_THROTTLE = 0.70
USER_ROUTE_GUIDED_RESET_WARMUP_TICKS = 20
USER_NPC_SPAWN_EXCLUSION_RADIUS = 45.0

# 参考路线必须固定为配置起点到配置终点；禁止训练中改成 ego 当前位置到终点。
USER_ROUTE_REFERENCE_START_TO_DESTINATION = True

USER_COLLECTION_PID_NOISE = True
USER_COLLECTION_STEER_NOISE_STD = 0.03
USER_COLLECTION_ACCEL_NOISE_STD = 0.05
USER_COLLECTION_NOISE_DECAY_STEPS = 5000

# 蓝线保留时间：每次采集动作都会重画；时间太短会闪烁，太长会残留旧路线。
USER_GLOBAL_ROUTE_BLUE_LINE_LIFE_TIME = 1.0

# 蓝线粗细：只影响 CARLA 主界面调试显示，不影响训练算法。
USER_GLOBAL_ROUTE_BLUE_LINE_THICKNESS = 0.15

# 正式 RL 阶段不使用 PID；限制 actor 的实际转向，降低早期策略右打满导致出路。
USER_FORMAL_MAX_STEER = 0.42
USER_FORMAL_MAX_STEER_CONTROL_DELTA = 0.05
USER_FORMAL_CURRICULUM_ENABLED = True
USER_FORMAL_CURRICULUM_WARMUP_STEPS = 30000
USER_FORMAL_CURRICULUM_INITIAL_GRACE_MULTIPLIER = 3.0
USER_FORMAL_NPC_CURRICULUM_ENABLED = True
USER_FORMAL_NPC_WARMUP_VEHICLES = 0
USER_FORMAL_NPC_CURRICULUM_WARMUP_STEPS = 30000
USER_FORMAL_CURRICULUM_INITIAL_THROTTLE_CAP = 0.55
USER_FORMAL_STEER_SATURATION_THROTTLE_CAP = 0.35
USER_OFFROAD_TERMINAL_GRACE_STEPS = 6
USER_ROUTE_DEVIATION_GRACE_STEPS = 8
USER_MAX_EPISODE_STEPS = 500

# User-editable roundabout route from Town03 spawn points.
# Format: [x, y, z, pitch, roll, yaw]. Keep yaw aligned with the CARLA spawn
# point direction; setting yaw to 0 makes the ego vehicle face the wrong way.
ROUNDABOUT_START = [
    35.548183,
    -7.843905,
    0.275307,
    0.0,
    0.0,
    -179.144165,
]  # spawn_points[247]
ROUNDABOUT_DESTINATION = [
    -6.573557,
    43.506363,
    0.275307,
    0.0,
    0.0,
    89.637466,
]  # spawn_points[213]

params = {
    "number_of_vehicles": USER_NPC_VEHICLES,  # number of surounding vehicles
    "number_of_walkers": 0,  # number of surounding walkers
    "town": "Town03",  # which town to simulate
    "dt": 0.1,  # time interval between two frames
    "continuous_accel_range": [-3.0, 3.0],  # continuous acceleration range
    "continuous_steer_range": [-0.5, 0.5],  # continuous steering angle range
    "ego_vehicle_filter": "vehicle.lincoln*",  # filter for defining ego vehicle
    "port": 2000,  # CARLA service's port
    "env_mode": "train",  # mode of env (collect/train/evaluate)
    "max_time_episode": USER_MAX_TIME_EPISODE,
    "max_past_step": 1,
    "desired_speed": USER_EGO_TARGET_SPEED_MPS,
    "pid_target_speed_mps": USER_EGO_TARGET_SPEED_MPS,
    "cost_desired_speed_mps": USER_COST_DESIRED_SPEED_MPS,
    "max_ego_spawn_times": 10,  # maximum times to spawn ego vehicle
    "spectator": True,  # spectator
    "obs_size": 256,  # obs size pixel: [256 * 3, 256 * 2]
    "grid_size": [2, 3],  # grid size:
    "obs_range": 40,  # obs_range (meter)
    "d_behind": 8,  # distance behind the ego vehicle (meter)
    "distances_from_start": 20,  # norm distance from start to destination (m)
    "tm_distance": 3.0,
    "tm_hybrid_physics": False,
    "tm_hybrid_radius": 70.0,
    "tm_speed_difference": USER_TRAFFIC_MANAGER_SPEED_DIFFERENCE,
    "tm_disable_auto_lane_change": True,
    "control_smoothing_alpha": 0.55,
    "max_accel_delta": 0.9,
    "max_steer_delta": 0.12,
    "brake_deadband": 0.75,
    "max_brake": 0.25,
    "max_throttle_delta": 0.18,
    "max_brake_delta": 0.06,
    "max_steer_control_delta": 0.05,
    "formal_max_steer": USER_FORMAL_MAX_STEER,
    "formal_max_steer_control_delta": USER_FORMAL_MAX_STEER_CONTROL_DELTA,
    "min_ego_speed": 4.0,
    "anti_stall_speed": 1.2,
    "min_moving_throttle": 0.28,
    "anti_stall_throttle": 0.45,
    "formal_rl_disable_anti_stall": False,
    "formal_pid_forbidden": True,
    "anti_stall_pid_free": True,
    "emergency_blocked_stuck_grace_steps": 12,
    "reset_start_speed": 3.0,
    "physics_ticks_per_step": USER_PHYSICS_TICKS_PER_STEP,
    "sensor_wait_timeout": USER_SENSOR_WAIT_TIMEOUT,
    "adaptive_control_enabled": False,
    "carla_no_rendering_mode": USER_CARLA_NO_RENDERING_MODE,
    "npc_spawn_exclusion_radius": USER_NPC_SPAWN_EXCLUSION_RADIUS,
    "route_guided_collection": True,
    "route_guided_lookahead": 5,
    "route_guided_target_distance": USER_ROUTE_GUIDED_TARGET_DISTANCE,
    "route_guided_replan_interval": 5,
    "route_guided_replan_distance": 2.0,
    "route_guided_max_steer": USER_ROUTE_GUIDED_MAX_STEER,
    "route_guided_min_start_throttle": USER_ROUTE_GUIDED_MIN_START_THROTTLE,
    "route_guided_reset_warmup_ticks": USER_ROUTE_GUIDED_RESET_WARMUP_TICKS,
    "route_guided_strict_control": USER_ROUTE_GUIDED_STRICT_CONTROL,
    "route_reference_start_to_destination": USER_ROUTE_REFERENCE_START_TO_DESTINATION,
    "force_route_guided_pid_control": USER_FORCE_ROUTE_GUIDED_PID_CONTROL,
    "collection_pid_noise": USER_COLLECTION_PID_NOISE,
    "collection_steer_noise_std": USER_COLLECTION_STEER_NOISE_STD,
    "collection_accel_noise_std": USER_COLLECTION_ACCEL_NOISE_STD,
    "collection_noise_decay_steps": USER_COLLECTION_NOISE_DECAY_STEPS,
    "draw_global_route_blue_line": USER_DRAW_GLOBAL_ROUTE_BLUE_LINE,
    "global_route_blue_line_life_time": USER_GLOBAL_ROUTE_BLUE_LINE_LIFE_TIME,
    "global_route_blue_line_thickness": USER_GLOBAL_ROUTE_BLUE_LINE_THICKNESS,
    "terminate_on_offroad": True,
    "terminate_on_route_deviation": True,
    "route_deviation_terminal_distance": 4.8,
    "formal_curriculum_enabled": USER_FORMAL_CURRICULUM_ENABLED,
    "formal_curriculum_warmup_steps": USER_FORMAL_CURRICULUM_WARMUP_STEPS,
    "formal_curriculum_initial_grace_multiplier": (
        USER_FORMAL_CURRICULUM_INITIAL_GRACE_MULTIPLIER
    ),
    "formal_npc_curriculum_enabled": USER_FORMAL_NPC_CURRICULUM_ENABLED,
    "formal_npc_warmup_vehicles": USER_FORMAL_NPC_WARMUP_VEHICLES,
    "formal_npc_curriculum_warmup_steps": USER_FORMAL_NPC_CURRICULUM_WARMUP_STEPS,
    "formal_curriculum_initial_throttle_cap": (
        USER_FORMAL_CURRICULUM_INITIAL_THROTTLE_CAP
    ),
    "formal_steer_saturation_throttle_cap": (
        USER_FORMAL_STEER_SATURATION_THROTTLE_CAP
    ),
    "offroad_terminal_grace_steps": USER_OFFROAD_TERMINAL_GRACE_STEPS,
    "route_deviation_grace_steps": USER_ROUTE_DEVIATION_GRACE_STEPS,
    # NOTE Task1:Roundabout
    "start": ROUNDABOUT_START.copy(),  # start waypoint
    "destination": ROUNDABOUT_DESTINATION.copy(),  # destination
    # NOTE Task2:Ramp merge
    # 'start': [-102.6, 22.6, 0.6,0.0, 0.0, 135],# start waypoint
    # 'destination': [-153, 102, 0.6,0.0, 0.0, 90],# destination
    # NOTE Task3:Intersection
    # 'start': [-35.0,-135.0, 0.6, 0.0, 0.0, 0.0],
    # 'destination': [10.7,-178, 0.6, 0.0, 0.0, -90.0],
    "enable_display": USER_SHOW_ALL_VISUALIZATION_PAGES,  # 是否显示 pygame 传感器窗口。
}


SCENARIOS = {
    "roundabout": {
        "start": ROUNDABOUT_START.copy(),
        "destination": ROUNDABOUT_DESTINATION.copy(),
        "model_dir": "./models/model_roundabout",
    },
    "merge": {
        "start": [-102.6, 22.6, 0.6, 0.0, 0.0, 135.0],
        "destination": [-153.0, 102.0, 0.6, 0.0, 0.0, 90.0],
        "model_dir": "./models/model_merge",
    },
    "intersection": {
        "start": [-35.0, -135.0, 0.6, 0.0, 0.0, 0.0],
        "destination": [10.7, -178.0, 0.6, 0.0, 0.0, -90.0],
        "model_dir": "./models/model_intersection",
    },
}


def _require_gpu_device(args):
    if not args.cuda:
        raise RuntimeError(
            "--no-cuda is disabled: this project is permanently configured to run on GPU."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required but unavailable. Fix the NVIDIA driver first; CPU fallback is disabled."
        )
    torch.cuda.set_device(0)
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(f"Using CUDA GPU 0: {name}, capability={capability[0]}.{capability[1]}")
    return torch.device("cuda:0")


def _configure_training_performance(args):
    threads = args.cpu_threads or os.cpu_count() or 1
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(max(1, min(4, threads)))
    except RuntimeError:
        pass
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(
        f"Training performance: cpu_threads={torch.get_num_threads()}, cudnn_benchmark=True, matmul_precision=high"
    )


def _apply_visualization_defaults(args):
    if getattr(args, "training_phase", "full") == "env_model":
        if args.enable_display is None:
            args.enable_display = args.show_all_visualization_pages
        if args.show_opencv_display is None:
            args.show_opencv_display = False
        if args.carla_render_offscreen is None:
            args.carla_render_offscreen = not args.show_all_visualization_pages
        return
    if args.carla_no_rendering_mode:
        if args.enable_display is None:
            args.enable_display = False
        if args.show_opencv_display is None:
            args.show_opencv_display = False
        if args.carla_render_offscreen is None:
            args.carla_render_offscreen = True
        return
    if not args.play:
        if args.enable_display is None:
            args.enable_display = args.show_all_visualization_pages
        if args.show_opencv_display is None:
            args.show_opencv_display = args.show_all_visualization_pages
        if args.carla_render_offscreen is None:
            args.carla_render_offscreen = True
        return
    if args.enable_display is None:
        args.enable_display = args.show_all_visualization_pages
    if args.show_opencv_display is None:
        args.show_opencv_display = args.show_all_visualization_pages
    if args.carla_render_offscreen is None:
        args.carla_render_offscreen = not args.show_all_visualization_pages


def _scenario_names(args):
    if args.scenario == "all":
        if not args.play:
            raise ValueError("--scenario all is only supported with --play")
        if args.model_dir is not None:
            raise ValueError("--model_dir cannot be combined with --scenario all")
        return ["roundabout", "merge", "intersection"]
    return [args.scenario]


def _make_env_params(args, scenario):
    env_params = dict(params)
    env_param_overrides = getattr(args, "env_param_overrides", {}) or {}
    env_params.update(env_param_overrides)
    scenario_config = dict(SCENARIOS[scenario])
    scenario_overrides = getattr(args, "scenario_overrides", {}) or {}
    scenario_config.update(scenario_overrides.get(scenario, {}))
    env_params.update(
        {
            "start": list(scenario_config["start"]),
            "destination": list(scenario_config["destination"]),
        }
    )
    env_params["port"] = args.port
    env_params["town"] = args.town
    env_params["enable_display"] = args.enable_display
    env_params["env_mode"] = "evaluate" if args.play else "train"
    if getattr(args, "lock_npc_vehicles_to_user_config", False):
        if "number_of_vehicles" not in env_param_overrides:
            raise RuntimeError("正式 RL 缺少 USER_NPC_VEHICLES 对应的车辆数量配置。")
        env_params["number_of_vehicles"] = int(env_param_overrides["number_of_vehicles"])
    else:
        env_params["number_of_vehicles"] = args.num_vehicles
    env_params["tm_distance"] = args.tm_distance
    env_params["tm_hybrid_physics"] = args.tm_hybrid_physics
    env_params["tm_hybrid_radius"] = args.tm_hybrid_radius
    env_params["tm_speed_difference"] = args.tm_speed_difference
    env_params["tm_disable_auto_lane_change"] = bool(
        env_params.get(
            "tm_disable_auto_lane_change",
            params["tm_disable_auto_lane_change"],
        )
    )
    env_params["desired_speed"] = args.desired_speed
    env_params["pid_target_speed_mps"] = args.desired_speed
    env_params["cost_desired_speed_mps"] = args.cost_desired_speed_mps
    env_params["control_smoothing_alpha"] = args.control_smoothing_alpha
    env_params["max_accel_delta"] = args.max_accel_delta
    env_params["max_steer_delta"] = args.max_steer_delta
    env_params["brake_deadband"] = args.brake_deadband
    env_params["max_brake"] = args.max_brake
    env_params["max_throttle_delta"] = args.max_throttle_delta
    env_params["max_brake_delta"] = args.max_brake_delta
    env_params["max_steer_control_delta"] = args.max_steer_control_delta
    env_params["formal_max_steer"] = args.formal_max_steer
    env_params["formal_max_steer_control_delta"] = args.formal_max_steer_control_delta
    env_params["min_ego_speed"] = args.min_ego_speed
    env_params["anti_stall_speed"] = args.anti_stall_speed
    env_params["min_moving_throttle"] = args.min_moving_throttle
    env_params["anti_stall_throttle"] = args.anti_stall_throttle
    env_params["reset_start_speed"] = args.reset_start_speed
    env_params["physics_ticks_per_step"] = args.physics_ticks_per_step
    env_params["sensor_wait_timeout"] = args.sensor_wait_timeout
    env_params["carla_no_rendering_mode"] = args.carla_no_rendering_mode
    env_params["npc_spawn_exclusion_radius"] = args.npc_spawn_exclusion_radius
    env_params["route_guided_collection"] = args.route_guided_collection
    env_params["route_guided_lookahead"] = args.route_guided_lookahead
    env_params["route_guided_target_distance"] = args.route_guided_target_distance
    env_params["route_guided_replan_interval"] = args.route_guided_replan_interval
    env_params["route_guided_replan_distance"] = args.route_guided_replan_distance
    env_params["route_guided_max_steer"] = args.route_guided_max_steer
    env_params["route_guided_min_start_throttle"] = args.route_guided_min_start_throttle
    env_params["route_guided_reset_warmup_ticks"] = args.route_guided_reset_warmup_ticks
    env_params["route_guided_strict_control"] = args.route_guided_strict_control
    env_params["force_route_guided_pid_control"] = args.force_route_guided_pid_control
    env_params["collection_pid_noise"] = args.collection_pid_noise
    env_params["collection_steer_noise_std"] = args.collection_steer_noise_std
    env_params["collection_accel_noise_std"] = args.collection_accel_noise_std
    env_params["collection_noise_decay_steps"] = args.collection_noise_decay_steps
    env_params["draw_global_route_blue_line"] = args.draw_global_route_blue_line
    env_params["global_route_blue_line_life_time"] = (
        args.global_route_blue_line_life_time
    )
    env_params["global_route_blue_line_thickness"] = (
        args.global_route_blue_line_thickness
    )
    env_params["terminate_on_offroad"] = args.terminate_on_offroad
    env_params["terminate_on_route_deviation"] = args.terminate_on_route_deviation
    env_params["route_deviation_terminal_distance"] = (
        args.route_deviation_terminal_distance
    )
    env_params["formal_curriculum_enabled"] = args.formal_curriculum_enabled
    env_params["formal_curriculum_warmup_steps"] = args.formal_curriculum_warmup_steps
    env_params["offroad_terminal_grace_steps"] = args.offroad_terminal_grace_steps
    env_params["route_deviation_grace_steps"] = args.route_deviation_grace_steps
    return env_params


def _make_config(args):
    config = get_default_config()
    config.update(getattr(args, "algo_config_overrides", {}) or {})
    config["domain_name"] = args.domain_name
    config["task_name"] = args.task_name
    config["initial_collection_steps"] = args.initial_collection_steps
    config["initial_learning_steps"] = args.initial_learning_steps
    config["num_steps"] = args.num_steps
    config["eval_interval"] = args.eval_interval
    config["record_interval"] = args.record_interval
    config["num_eval_episodes"] = args.num_eval_episodes
    config["seed"] = args.seed
    config["buffer_size"] = args.buffer_size
    config["max_episode_steps"] = args.max_episode_steps
    return config


def _json_ready(payload):
    return json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _canonical_json(payload):
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_payload(payload):
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _with_contract_hash(payload):
    contract = _json_ready(payload)
    contract["sha256"] = _sha256_payload(contract)
    return contract


def _float_list(values):
    return [float(value) for value in values]


def _make_training_contract(env, env_params, config, scenario):
    contract_provider = getattr(env, "reward_cost_contract", None)
    if contract_provider is None:
        raise RuntimeError("Environment does not expose a reward/cost contract.")
    contract = {
        "schema_version": 1,
        "scenario": {
            "name": scenario,
            "town": env_params["town"],
            "start": _float_list(env_params["start"]),
            "destination": _float_list(env_params["destination"]),
        },
        "environment": contract_provider(),
        "algorithm_safety": {
            "action_repeat": int(config["action_repeat"]),
            "budget": float(config["budget"]),
            "gamma_c": float(config["gamma_c"]),
        },
    }
    return _with_contract_hash(contract)


def _make_training_context(args, env_params, config, scenario, log_dir, resume_training):
    return _json_ready(
        {
            "schema_version": 1,
            "scenario": scenario,
            "log_dir": log_dir,
            "runtime": {
                "entrypoint_script": str(
                    getattr(args, "entrypoint_script", "unknown")
                ),
                "entrypoint_training_phase": str(
                    getattr(args, "entrypoint_training_phase", "unknown")
                ),
                "training_phase": str(getattr(args, "training_phase", "full")),
                "training_start_mode": str(args.training_start_mode),
                "resume_training": bool(resume_training),
                "lock_npc_vehicles_to_user_config": bool(
                    getattr(args, "lock_npc_vehicles_to_user_config", False)
                ),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "required_device": "cuda:0",
                "venv": "/home/li/桌面/safe_e2e_env",
                "carla_root": str(args.carla_root),
                "carla_version": "0.9.16",
                "port": int(args.port),
                "town": args.town,
            },
            "training_schedule": {
                "initial_collection_steps": int(config["initial_collection_steps"]),
                "initial_learning_steps": int(config["initial_learning_steps"]),
                "num_steps": int(config["num_steps"]),
                "eval_interval": int(config["eval_interval"]),
                "record_interval": int(config["record_interval"]),
                "num_eval_episodes": int(config["num_eval_episodes"]),
                "buffer_size": int(config["buffer_size"]),
                "max_episode_steps": int(config.get("max_episode_steps", 500)),
                "formal_offline_warmup_updates": int(
                    config.get("formal_offline_warmup_updates", 0)
                ),
                "freeze_latent_during_formal_rl": bool(
                    config.get("freeze_latent_during_formal_rl", False)
                ),
                "raw_max_time_episode": int(env_params["max_time_episode"]),
                "seed": int(config["seed"]),
            },
            "external_training_conditions": {
                "number_of_vehicles": int(env_params["number_of_vehicles"]),
                "number_of_walkers": int(env_params["number_of_walkers"]),
                "tm_distance": float(env_params["tm_distance"]),
                "tm_hybrid_physics": bool(env_params["tm_hybrid_physics"]),
                "tm_hybrid_radius": float(env_params["tm_hybrid_radius"]),
                "tm_speed_difference": float(env_params["tm_speed_difference"]),
                "tm_target_speed_mps": (
                    None
                    if env_params.get("tm_target_speed_mps") is None
                    else float(env_params["tm_target_speed_mps"])
                ),
                "tm_disable_auto_lane_change": bool(
                    env_params["tm_disable_auto_lane_change"]
                ),
                "tm_random_seed": int(env_params.get("tm_random_seed", 0)),
                "tm_randomize_seed_per_reset": bool(
                    env_params.get("tm_randomize_seed_per_reset", False)
                ),
                "npc_spawn_exclusion_radius": float(
                    env_params["npc_spawn_exclusion_radius"]
                ),
                "minimum_spawned_npc_vehicles": int(
                    env_params.get("minimum_spawned_npc_vehicles", 0)
                ),
                "npc_spawn_mode": str(env_params.get("npc_spawn_mode", "base1")),
                "npc_base1_spawn_radius_m": float(
                    env_params.get("npc_base1_spawn_radius_m", 100.0)
                ),
                "route_guided_collection": bool(env_params["route_guided_collection"]),
                "route_guided_lookahead": int(env_params["route_guided_lookahead"]),
                "route_guided_target_distance": float(
                    env_params["route_guided_target_distance"]
                ),
                "route_guided_replan_interval": int(
                    env_params["route_guided_replan_interval"]
                ),
                "route_guided_replan_distance": float(
                    env_params["route_guided_replan_distance"]
                ),
                "route_guided_max_steer": float(env_params["route_guided_max_steer"]),
                "route_guided_min_start_throttle": float(
                    env_params["route_guided_min_start_throttle"]
                ),
                "route_guided_reset_warmup_ticks": int(
                    env_params["route_guided_reset_warmup_ticks"]
                ),
                "route_guided_strict_control": bool(
                    env_params["route_guided_strict_control"]
                ),
                "route_reference_start_to_destination": bool(
                    env_params.get("route_reference_start_to_destination", True)
                ),
                "collection_pid_noise": bool(env_params["collection_pid_noise"]),
                "collection_steer_noise_std": float(
                    env_params["collection_steer_noise_std"]
                ),
                "collection_accel_noise_std": float(
                    env_params["collection_accel_noise_std"]
                ),
                "collection_noise_decay_steps": int(
                    env_params["collection_noise_decay_steps"]
                ),
                "control_smoothing_alpha": float(env_params["control_smoothing_alpha"]),
                "max_accel_delta": float(env_params["max_accel_delta"]),
                "max_steer_delta": float(env_params["max_steer_delta"]),
                "formal_max_steer": float(env_params["formal_max_steer"]),
                "formal_max_steer_control_delta": float(
                    env_params["formal_max_steer_control_delta"]
                ),
                "brake_deadband": float(env_params["brake_deadband"]),
                "max_brake": float(env_params["max_brake"]),
                "formal_rl_actor_only": True,
                "formal_pid_forbidden": bool(
                    env_params.get("formal_pid_forbidden", False)
                ),
                "formal_rl_disable_anti_stall": bool(
                    env_params.get("formal_rl_disable_anti_stall", False)
                ),
                "anti_stall_pid_free": bool(
                    env_params.get("anti_stall_pid_free", False)
                ),
                "emergency_blocked_stuck_grace_steps": int(
                    env_params.get("emergency_blocked_stuck_grace_steps", 0)
                ),
                "stuck_speed_threshold": float(
                    env_params.get("stuck_speed_threshold", 0.35)
                ),
                "stuck_progress_epsilon": float(
                    env_params.get("stuck_progress_epsilon", 0.03)
                ),
                "steer_safety_clamp": bool(
                    env_params.get("steer_safety_clamp", False)
                ),
                "steer_safety_lateral_threshold": float(
                    env_params.get("steer_safety_lateral_threshold", 0.0)
                ),
                "steer_safety_yaw_threshold": float(
                    env_params.get("steer_safety_yaw_threshold", 0.0)
                ),
                "terminate_on_route_deviation": bool(
                    env_params.get("terminate_on_route_deviation", False)
                ),
                "route_deviation_terminal_distance": float(
                    env_params.get("route_deviation_terminal_distance", 0.0)
                ),
                "formal_curriculum_enabled": bool(
                    env_params.get("formal_curriculum_enabled", False)
                ),
                "formal_curriculum_warmup_steps": int(
                    env_params.get("formal_curriculum_warmup_steps", 0)
                ),
                "formal_curriculum_initial_grace_multiplier": float(
                    env_params.get("formal_curriculum_initial_grace_multiplier", 1.0)
                ),
                "formal_npc_curriculum_enabled": bool(
                    env_params.get("formal_npc_curriculum_enabled", False)
                ),
                "formal_npc_warmup_vehicles": int(
                    env_params.get("formal_npc_warmup_vehicles", 0)
                ),
                "formal_npc_curriculum_warmup_steps": int(
                    env_params.get("formal_npc_curriculum_warmup_steps", 0)
                ),
                "formal_curriculum_initial_throttle_cap": float(
                    env_params.get("formal_curriculum_initial_throttle_cap", 1.0)
                ),
                "formal_steer_saturation_throttle_cap": float(
                    env_params.get("formal_steer_saturation_throttle_cap", 1.0)
                ),
                "adaptive_reference_npc_vehicles": int(
                    env_params.get("adaptive_reference_npc_vehicles", 95)
                ),
                "offroad_terminal_grace_steps": int(
                    env_params.get("offroad_terminal_grace_steps", 0)
                ),
                "route_deviation_grace_steps": int(
                    env_params.get("route_deviation_grace_steps", 0)
                ),
                "physics_ticks_per_step": int(env_params["physics_ticks_per_step"]),
                "sensor_wait_timeout": float(env_params["sensor_wait_timeout"]),
                "carla_no_rendering_mode": bool(env_params["carla_no_rendering_mode"]),
                "enable_display": bool(env_params["enable_display"]),
                "show_opencv_display": bool(args.show_opencv_display),
                "show_formal_reward_window": bool(args.show_formal_reward_window),
                "allow_legacy_env_model_contract": bool(
                    env_params.get("allow_legacy_env_model_contract", False)
                ),
            },
        }
    )


def _apply_training_start_mode(args):
    if args.play:
        return
    if getattr(args, "training_phase", "full") == "env_model":
        args.training_start_mode = "restart_from_collection"
        args.resume_training = False
        return
    if args.resume_training is not None:
        args.training_start_mode = (
            "resume_latest" if args.resume_training else "restart_from_collection"
        )
        return
    if args.training_start_mode == "resume_latest":
        args.resume_training = True
    elif args.training_start_mode == "restart_from_collection":
        args.resume_training = False
    else:
        raise ValueError(f"Unknown training start mode: {args.training_start_mode}")


def _validate_split_training_entrypoint_args(args):
    phase = getattr(args, "training_phase", "full")
    if phase not in ("env_model", "formal_rl"):
        return
    if args.play:
        raise ValueError("Split training entrypoints do not support --play.")
    if args.scenario != "roundabout":
        raise ValueError("Split training entrypoints are fixed to --scenario roundabout.")
    if phase == "env_model":
        if args.training_start_mode != "restart_from_collection" or args.resume_training:
            raise ValueError("train_env_model.py must always start envmodel training fresh.")
        return
    if int(args.initial_collection_steps) != 0 or int(args.initial_learning_steps) != 0:
        raise ValueError(
            "train_ego_rl.py forbids environment collection and envmodel pretraining."
        )


def _validate_split_training_entrypoint_config(args, config):
    phase = getattr(args, "training_phase", "full")
    if phase == "env_model":
        if int(config.get("formal_offline_warmup_updates", 0)) != 0:
            raise ValueError("train_env_model.py forbids formal RL warmup config.")
        if bool(config.get("freeze_latent_during_formal_rl", False)):
            raise ValueError("train_env_model.py must not carry formal RL freeze config.")
        return
    if phase == "formal_rl":
        if int(config["initial_collection_steps"]) != 0:
            raise ValueError("train_ego_rl.py forbids environment collection.")
        if int(config["initial_learning_steps"]) != 0:
            raise ValueError("train_ego_rl.py forbids envmodel pretraining.")
        if bool(config.get("collect_with_policy", False)):
            raise ValueError("train_ego_rl.py forbids envmodel data collection policy.")
        if not bool(config.get("freeze_latent_during_formal_rl", False)):
            raise ValueError("train_ego_rl.py must freeze latent/envmodel parameters.")


def _training_run_name(args):
    run_name = args.run_name.strip() or USER_TRAINING_RUN_NAME
    return run_name


def _timestamped_restart_log_dir(args, scenario, run_name):
    return os.path.join(
        args.output_root,
        scenario,
        f"{run_name}-restart-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
    )


def _load_training_progress(log_dir):
    progress_path = os.path.join(log_dir, "results", "progress.json")
    if not os.path.exists(progress_path):
        return None
    try:
        with open(progress_path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Training progress ignored: path={progress_path} error={exc}")
        return None


def _progress_train_env_step(progress):
    if "train_env_step" in progress:
        return int(progress["train_env_step"])
    return int(progress.get("train_step", 0)) * int(progress.get("action_repeat", 1))


def _progress_is_completed_for_target(progress, num_steps):
    phase = str(progress.get("phase", ""))
    if phase != "formal_rl_training_complete":
        return False
    return _progress_train_env_step(progress) >= int(num_steps)


def _resolve_training_log_dir(args, scenario):
    run_name = _training_run_name(args)
    if args.play:
        return os.path.join(args.output_root, scenario, run_name), False

    if args.training_start_mode == "restart_from_collection" and not args.play:
        return _timestamped_restart_log_dir(args, scenario, run_name), False

    log_dir = os.path.join(args.output_root, scenario, run_name)
    resume_training = bool(args.resume_training)
    if resume_training:
        progress = _load_training_progress(log_dir)
        if progress and _progress_is_completed_for_target(progress, args.num_steps):
            restart_log_dir = _timestamped_restart_log_dir(args, scenario, run_name)
            print(
                "Completed run detected: "
                f"log_dir={log_dir} "
                f"phase={progress.get('phase')} "
                f"env_step={_progress_train_env_step(progress)}/{args.num_steps}. "
                f"Start fresh run: log_dir={restart_log_dir}"
            )
            return restart_log_dir, False

    if not resume_training and run_name == USER_TRAINING_RUN_NAME and not args.play:
        run_name = f"{run_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        log_dir = os.path.join(args.output_root, scenario, run_name)
    return log_dir, resume_training


def _export_tensorboard_images_after_training(args, log_dir):
    if not args.export_tensorboard_images:
        return
    summary_dir = os.path.join(log_dir, "summary")
    output_dir = os.path.join(log_dir, args.tensorboard_image_dir_name)
    try:
        from scripts.export_tensorboard_images import export_tensorboard_images

        counts = export_tensorboard_images(
            summary_dir,
            output_dir,
            image_format=args.tensorboard_image_format,
        )
    except Exception as exc:
        print(f"TensorBoard image export skipped: {exc}")
        return
    print(
        "TensorBoard images exported: "
        f"images={counts['images']} "
        f"scalar_plots={counts['scalar_plots']} "
        f"histogram_plots={counts['histogram_plots']} "
        f"dir={output_dir}"
    )


def _run_scenario(args, scenario, device):
    env_params = _make_env_params(args, scenario)
    config = _make_config(args)
    _validate_split_training_entrypoint_config(args, config)
    env_params["max_time_episode"] = int(config["max_episode_steps"])
    log_dir, resume_training = _resolve_training_log_dir(args, scenario)

    env = make_carla(
        env_name=f"{config['domain_name']}-{config['task_name']}",
        params=env_params,
        action_repeat=config["action_repeat"],
        image_size=config["image_size"],
    )

    env_test = env
    training_contract = _make_training_contract(env, env_params, config, scenario)
    training_context = _make_training_context(
        args, env_params, config, scenario, log_dir, resume_training
    )

    if not args.play:
        print(
            "Training start mode: "
            f"{args.training_start_mode} "
            f"resume_training={resume_training} "
            f"log_dir={log_dir}"
        )

    algo = LatentPolicySafetyCriticSlac(
        state_shape=env.observation_space.shape,
        action_shape=env.action_space.shape,
        action_repeat=config["action_repeat"],
        episode_horizon=env._max_episode_steps,
        device=device,
        seed=config["seed"],
        gamma_c=config["gamma_c"],
        batch_size_sac=config["batch_size_sac"],
        batch_size_latent=config["batch_size_latent"],
        num_sequences=config["num_sequences"],
        buffer_size=config["buffer_size"],
        lr_sac=config["lr_sac"],
        lr_latent=config["lr_latent"],
        feature_dim=config["feature_dim"],
        z1_dim=config["z1_dim"],
        z2_dim=config["z2_dim"],
        hidden_units=config["hidden_units"],
        tau=config["tau"],
        start_alpha=config["start_alpha"],
        start_lagrange=config["start_lagrange"],
        grad_clip_norm=config["grad_clip_norm"],
        image_noise=config["image_noise"],
        budget=config["budget"],
        record_interval=config["record_interval"],
        action_low=env.action_space.low,
        action_high=env.action_space.high,
    )

    trainer = Trainer(
        env=env,
        env_test=env_test,
        algo=algo,
        log_dir=log_dir,
        settings=TrainerSettings(
            seed=config["seed"],
            num_steps=config["num_steps"],
            initial_learning_steps=config["initial_learning_steps"],
            initial_collection_steps=config["initial_collection_steps"],
            collect_with_policy=config["collect_with_policy"],
            num_sequences=config["num_sequences"],
            eval_interval=config["eval_interval"],
            num_eval_episodes=config["num_eval_episodes"],
            action_repeat=config["action_repeat"],
            train_steps_per_iter=config["train_steps_per_iter"],
            env_steps_per_train_step=config["env_steps_per_train_step"],
            show_opencv_display=args.show_opencv_display,
            show_formal_reward_window=bool(args.show_formal_reward_window),
            resume_training=resume_training and not args.play,
            checkpoint_interval=args.checkpoint_interval,
            checkpoint_keep=args.checkpoint_keep,
            env_model_dir=args.env_model_dir,
            env_model_source_dir=getattr(args, "env_model_source_dir", None)
            or args.env_model_dir,
            training_phase=getattr(args, "training_phase", "full"),
            training_contract=training_contract,
            training_context=training_context,
            console_progress_only=bool(getattr(args, "console_progress_only", False)),
            formal_offline_warmup_updates=int(
                config.get("formal_offline_warmup_updates", 0)
            ),
            freeze_latent_during_formal_rl=bool(
                config.get("freeze_latent_during_formal_rl", False)
            ),
        ),
    )

    trainer.writer.add_text("scenario", scenario, 0)
    trainer.writer.add_text("output_dir", log_dir, 0)
    trainer.writer.add_text("algo_config", json.dumps(config), 0)
    trainer.writer.add_text("env_parms", json.dumps(env_params), 0)

    completed_training = False
    try:
        if args.play:
            model_dir = args.model_dir or os.path.join(log_dir, "models", "latest")
            if not os.path.exists(model_dir):
                model_dir = SCENARIOS[scenario]["model_dir"]
            print(f"Playing scenario={scenario} model_dir={model_dir}")
            algo.load_model(model_dir)
            env_test.action_repeat = config["action_repeat"]
            trainer.play(args.play_episodes)
        else:
            trainer.train()
            completed_training = True
    finally:
        trainer.env.close()
        if trainer.env_test is not trainer.env:
            trainer.env_test.close()
        trainer.writer.close()
    if completed_training:
        _export_tensorboard_images_after_training(args, log_dir)


def main(args):
    _apply_visualization_defaults(args)
    _apply_training_start_mode(args)
    _validate_split_training_entrypoint_args(args)
    scenarios = _scenario_names(args)
    _configure_training_performance(args)
    device = _require_gpu_device(args)
    render_offscreen = args.carla_render_offscreen
    carla_quality_level = args.carla_quality_level
    if carla_quality_level is None:
        carla_quality_level = "Low"

    with managed_carla_server(
        carla_root=args.carla_root,
        port=args.port,
        auto_start=args.auto_start_carla,
        keep_alive=args.keep_carla_alive,
        timeout=args.carla_start_timeout,
        quality_level=carla_quality_level,
        town=args.town,
        render_offscreen=render_offscreen,
        no_sound=not args.carla_sound,
        res_x=args.carla_res_x,
        res_y=args.carla_res_y,
    ):
        for scenario in scenarios:
            _run_scenario(args, scenario, device)


def build_parser(default_overrides=None):
    default_config = get_default_config()
    parser = argparse.ArgumentParser()
    lock_npc_vehicles_to_user_config = bool(
        default_overrides
        and default_overrides.get("lock_npc_vehicles_to_user_config", False)
    )
    parser.add_argument(
        "--domain_name",
        type=str,
        default=default_config["domain_name"],
        help="Name of the domain",
    )
    parser.add_argument(
        "--task_name",
        type=str,
        default=default_config["task_name"],
        help="Name of the task",
    )
    parser.add_argument(
        "--initial_collection_steps",
        type=int,
        default=USER_INITIAL_COLLECTION_STEPS,
        help="Number of initial collection steps",
    )
    parser.add_argument(
        "--initial_learning_steps",
        type=int,
        default=USER_INITIAL_LEARNING_STEPS,
        help="Number of initial learning steps",
    )
    parser.add_argument(
        "--num_steps", type=int, default=USER_NUM_STEPS, help="Number of training steps"
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=USER_MAX_EPISODE_STEPS,
        help="Formal RL high-level steps per episode before action repeat is applied",
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=default_config["eval_interval"],
        help="Evaluate interval steps",
    )
    parser.add_argument(
        "--record_interval",
        type=int,
        default=default_config["record_interval"],
        help="Record interval steps",
    )
    parser.add_argument(
        "--num_eval_episodes",
        type=int,
        default=default_config["num_eval_episodes"],
        help="Number of evaluate episodes",
    )
    parser.add_argument(
        "--seed", type=int, default=default_config["seed"], help="Random seed"
    )
    parser.add_argument(
        "--buffer_size",
        type=int,
        default=default_config["buffer_size"],
        help="Replay buffer size",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="CPU worker threads for PyTorch; default uses os.cpu_count()",
    )
    parser.add_argument(
        "--cuda",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require CUDA GPU; CPU fallback is disabled",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Load a model and evaluate instead of training",
    )
    parser.add_argument(
        "--play_episodes",
        type=int,
        default=50,
        help="Number of evaluation episodes for --play",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="roundabout",
        choices=["roundabout", "merge", "intersection", "all"],
        help="CARLA scenario route/model to use",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Override model directory for --play",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=USER_TRAINING_OUTPUT_ROOT,
        help="Root folder for results, models, TensorBoard logs, and checkpoints",
    )
    parser.add_argument(
        "--env-model-dir",
        type=str,
        default=DEFAULT_ENV_MODEL_DIR,
        help="Project-level directory for the trained environment latent model",
    )
    parser.add_argument(
        "--training-phase",
        type=str,
        default="full",
        choices=["full", "env_model", "formal_rl"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=USER_TRAINING_RUN_NAME,
        help="Training run folder name under output-root/scenario",
    )
    parser.add_argument(
        "--training-start-mode",
        type=str,
        default=USER_TRAINING_START_MODE,
        choices=["resume_latest", "restart_from_collection"],
        help=(
            "resume_latest resumes the latest checkpoint; "
            "restart_from_collection starts a fresh run from initial collection"
        ),
    )
    parser.add_argument(
        "--resume-training",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Legacy compatibility flag; when set, overrides training-start-mode",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=USER_CHECKPOINT_INTERVAL,
        help="Checkpoint interval; 0 uses an automatic per-stage interval",
    )
    parser.add_argument(
        "--checkpoint-keep",
        type=int,
        default=USER_CHECKPOINT_KEEP,
        help="Model snapshots kept per training phase",
    )
    parser.add_argument(
        "--export-tensorboard-images",
        action=argparse.BooleanOptionalAction,
        default=USER_EXPORT_TENSORBOARD_IMAGES,
        help="Export TensorBoard event images, scalar plots, and histogram plots to PNG/JPG after successful training",
    )
    parser.add_argument(
        "--tensorboard-image-format",
        type=str,
        default=USER_TENSORBOARD_IMAGE_FORMAT,
        choices=["png", "jpg"],
        help="Image format for exported TensorBoard plots",
    )
    parser.add_argument(
        "--tensorboard-image-dir-name",
        type=str,
        default=USER_TENSORBOARD_IMAGE_DIR_NAME,
        help="Folder name under each training run for exported TensorBoard images",
    )
    parser.add_argument(
        "--port", type=int, default=params["port"], help="CARLA RPC port"
    )
    parser.add_argument("--town", type=str, default=params["town"], help="CARLA town")
    parser.add_argument(
        "--num-vehicles",
        type=int,
        default=params["number_of_vehicles"],
        help=argparse.SUPPRESS
        if lock_npc_vehicles_to_user_config
        else "NPC vehicles for roundabout training",
    )
    parser.add_argument(
        "--tm-distance",
        type=float,
        default=params["tm_distance"],
        help="Traffic Manager leading-vehicle distance",
    )
    parser.add_argument(
        "--tm-hybrid-physics",
        action=argparse.BooleanOptionalAction,
        default=params["tm_hybrid_physics"],
        help="Use CARLA Traffic Manager hybrid physics",
    )
    parser.add_argument(
        "--tm-hybrid-radius",
        type=float,
        default=params["tm_hybrid_radius"],
        help="Traffic Manager hybrid physics radius around ego",
    )
    parser.add_argument(
        "--tm-speed-difference",
        type=float,
        default=params["tm_speed_difference"],
        help="Traffic Manager speed percentage difference; negative values make NPC vehicles faster",
    )
    parser.add_argument(
        "--desired-speed",
        type=float,
        default=params["desired_speed"],
        help="Ego route-guided PID target speed in m/s",
    )
    parser.add_argument(
        "--cost-desired-speed-mps",
        type=float,
        default=params["cost_desired_speed_mps"],
        help="Overspeed cost threshold in m/s",
    )
    parser.add_argument(
        "--control-smoothing-alpha",
        type=float,
        default=params["control_smoothing_alpha"],
        help="Ego action smoothing alpha; 0 disables smoothing",
    )
    parser.add_argument(
        "--max-accel-delta",
        type=float,
        default=params["max_accel_delta"],
        help="Maximum ego acceleration action change per CARLA tick",
    )
    parser.add_argument(
        "--max-steer-delta",
        type=float,
        default=params["max_steer_delta"],
        help="Maximum ego steering action change per CARLA tick",
    )
    parser.add_argument(
        "--brake-deadband",
        type=float,
        default=params["brake_deadband"],
        help="Raw acceleration deadband before brake is applied",
    )
    parser.add_argument(
        "--max-brake",
        type=float,
        default=params["max_brake"],
        help="Maximum ego brake command during training",
    )
    parser.add_argument(
        "--max-throttle-delta",
        type=float,
        default=params["max_throttle_delta"],
        help="Maximum throttle command change per physics tick",
    )
    parser.add_argument(
        "--max-brake-delta",
        type=float,
        default=params["max_brake_delta"],
        help="Maximum brake command change per physics tick",
    )
    parser.add_argument(
        "--max-steer-control-delta",
        type=float,
        default=params["max_steer_control_delta"],
        help="Maximum steer command change per physics tick",
    )
    parser.add_argument(
        "--formal-max-steer",
        type=float,
        default=params["formal_max_steer"],
        help="Maximum actual VehicleControl steer during formal RL/eval",
    )
    parser.add_argument(
        "--formal-max-steer-control-delta",
        type=float,
        default=params["formal_max_steer_control_delta"],
        help="Maximum actual steer command change per physics tick during formal RL/eval",
    )
    parser.add_argument(
        "--min-ego-speed",
        type=float,
        default=params["min_ego_speed"],
        help="Minimum free-flow ego speed target in m/s",
    )
    parser.add_argument(
        "--anti-stall-speed",
        type=float,
        default=params["anti_stall_speed"],
        help="Speed threshold in m/s that forces anti-stall throttle",
    )
    parser.add_argument(
        "--min-moving-throttle",
        type=float,
        default=params["min_moving_throttle"],
        help="Minimum throttle when ego is below free-flow speed",
    )
    parser.add_argument(
        "--anti-stall-throttle",
        type=float,
        default=params["anti_stall_throttle"],
        help="Throttle forced when ego is near standstill",
    )
    parser.add_argument(
        "--reset-start-speed",
        type=float,
        default=params["reset_start_speed"],
        help="Initial forward speed in m/s applied after reset to avoid spawn-time standstill",
    )
    parser.add_argument(
        "--physics-ticks-per-step",
        type=int,
        default=params["physics_ticks_per_step"],
        help="CARLA physics ticks per environment step",
    )
    parser.add_argument(
        "--sensor-wait-timeout",
        type=float,
        default=params["sensor_wait_timeout"],
        help="Seconds to wait for current-frame camera/LiDAR data",
    )
    parser.add_argument(
        "--carla-no-rendering-mode",
        action=argparse.BooleanOptionalAction,
        default=params["carla_no_rendering_mode"],
        help="Enable CARLA WorldSettings.no_rendering_mode for fastest training; GPU camera sensors return empty images",
    )
    parser.add_argument(
        "--npc-spawn-exclusion-radius",
        type=float,
        default=params["npc_spawn_exclusion_radius"],
        help="Meters around ego start kept free of spawned NPC vehicles",
    )
    parser.add_argument(
        "--route-guided-collection",
        action=argparse.BooleanOptionalAction,
        default=params["route_guided_collection"],
        help="Use the planned start-to-destination route for initial environment collection",
    )
    parser.add_argument(
        "--route-guided-lookahead",
        type=int,
        default=params["route_guided_lookahead"],
        help="Forward waypoint index used by the route-guided collection controller",
    )
    parser.add_argument(
        "--route-guided-target-distance",
        type=float,
        default=params["route_guided_target_distance"],
        help="Target waypoint distance in meters for route-guided PID collection",
    )
    parser.add_argument(
        "--route-guided-replan-interval",
        type=int,
        default=params["route_guided_replan_interval"],
        help="Environment steps between current-position replans during route-guided collection",
    )
    parser.add_argument(
        "--route-guided-replan-distance",
        type=float,
        default=params["route_guided_replan_distance"],
        help="Minimum ego movement in meters before refreshing the current-position route",
    )
    parser.add_argument(
        "--route-guided-max-steer",
        type=float,
        default=params["route_guided_max_steer"],
        help="Maximum actual VehicleControl steer used by route-guided PID collection",
    )
    parser.add_argument(
        "--route-guided-min-start-throttle",
        type=float,
        default=params["route_guided_min_start_throttle"],
        help="Minimum route-guided throttle while ego is starting from near standstill",
    )
    parser.add_argument(
        "--route-guided-reset-warmup-ticks",
        type=int,
        default=params["route_guided_reset_warmup_ticks"],
        help="Route-guided PID ticks applied before returning the initial collection observation",
    )
    parser.add_argument(
        "--route-guided-strict-control",
        action=argparse.BooleanOptionalAction,
        default=params["route_guided_strict_control"],
        help="Apply route-guided PID control directly during initial environment collection",
    )
    parser.add_argument(
        "--force-route-guided-pid-control",
        action=argparse.BooleanOptionalAction,
        default=params["force_route_guided_pid_control"],
        help="Debug only: force route-guided PID while collection_mode is enabled",
    )
    parser.add_argument(
        "--collection-pid-noise",
        action=argparse.BooleanOptionalAction,
        default=params["collection_pid_noise"],
        help="Add small exploration noise to route-guided PID during initial collection",
    )
    parser.add_argument(
        "--collection-steer-noise-std",
        type=float,
        default=params["collection_steer_noise_std"],
        help="Steer noise std for route-guided PID collection control",
    )
    parser.add_argument(
        "--collection-accel-noise-std",
        type=float,
        default=params["collection_accel_noise_std"],
        help="Throttle/brake noise std for route-guided PID collection control",
    )
    parser.add_argument(
        "--collection-noise-decay-steps",
        type=int,
        default=params["collection_noise_decay_steps"],
        help="Linear decay steps for route-guided PID collection noise",
    )
    parser.add_argument(
        "--draw-global-route-blue-line",
        action=argparse.BooleanOptionalAction,
        default=params["draw_global_route_blue_line"],
        help="Draw the live ego-to-destination global route as a blue debug line in CARLA",
    )
    parser.add_argument(
        "--global-route-blue-line-life-time",
        type=float,
        default=params["global_route_blue_line_life_time"],
        help="Seconds each live global-route blue line segment stays visible",
    )
    parser.add_argument(
        "--global-route-blue-line-thickness",
        type=float,
        default=params["global_route_blue_line_thickness"],
        help="CARLA debug thickness for the live global-route blue line",
    )
    parser.add_argument(
        "--terminate-on-offroad",
        action=argparse.BooleanOptionalAction,
        default=params["terminate_on_offroad"],
        help="End the episode as soon as ego leaves drivable road",
    )
    parser.add_argument(
        "--terminate-on-route-deviation",
        action=argparse.BooleanOptionalAction,
        default=params["terminate_on_route_deviation"],
        help="End the episode as soon as ego strays too far from the fixed global route",
    )
    parser.add_argument(
        "--route-deviation-terminal-distance",
        type=float,
        default=params["route_deviation_terminal_distance"],
        help="Maximum allowed XY distance in meters from ego to the fixed global route",
    )
    parser.add_argument(
        "--formal-curriculum-enabled",
        action=argparse.BooleanOptionalAction,
        default=params["formal_curriculum_enabled"],
        help="Use formal RL grace curriculum for offroad and route deviation terminals",
    )
    parser.add_argument(
        "--formal-curriculum-warmup-steps",
        type=int,
        default=params["formal_curriculum_warmup_steps"],
        help="Formal RL env steps used to anneal terminal grace",
    )
    parser.add_argument(
        "--offroad-terminal-grace-steps",
        type=int,
        default=params["offroad_terminal_grace_steps"],
        help="Initial consecutive offroad steps allowed before terminal",
    )
    parser.add_argument(
        "--route-deviation-grace-steps",
        type=int,
        default=params["route_deviation_grace_steps"],
        help="Initial consecutive route-deviation steps allowed before terminal",
    )
    parser.add_argument(
        "--show-all-visualization-pages",
        action=argparse.BooleanOptionalAction,
        default=USER_SHOW_ALL_VISUALIZATION_PAGES,
        help="Show CARLA UE4, pygame sensor, and OpenCV playback windows",
    )
    parser.add_argument(
        "--enable-display",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable the extra pygame sensor display window",
    )
    parser.add_argument(
        "--show-opencv-display",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable the extra OpenCV Playback window",
    )
    parser.add_argument(
        "--show-formal-reward-window",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show the formal RL per-episode reward/cost curve window",
    )
    parser.add_argument(
        "--carla-root",
        type=str,
        default=str(DEFAULT_CARLA_ROOT),
        help="CARLA 0.9.16 root",
    )
    parser.add_argument(
        "--auto-start-carla",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start CARLA server automatically",
    )
    parser.add_argument(
        "--keep-carla-alive",
        action="store_true",
        help="Do not stop CARLA if this command started it",
    )
    parser.add_argument(
        "--carla-start-timeout",
        type=int,
        default=180,
        help="Seconds to wait for CARLA startup",
    )
    parser.add_argument(
        "--carla-quality-level",
        type=str,
        default=None,
        choices=["Low", "Epic"],
        help="CARLA graphics quality",
    )
    parser.add_argument(
        "--carla-render-offscreen",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force CARLA offscreen rendering; defaults to the inverse of --show-all-visualization-pages",
    )
    parser.add_argument(
        "--carla-sound", action="store_true", help="Start CARLA without -nosound"
    )
    parser.add_argument(
        "--carla-res-x", type=int, default=1024, help="Visible CARLA window width"
    )
    parser.add_argument(
        "--carla-res-y", type=int, default=576, help="Visible CARLA window height"
    )
    if default_overrides:
        parser.set_defaults(**default_overrides)
    return parser


def cli(
    argv=None,
    training_phase="full",
    default_overrides=None,
    scenario_overrides=None,
    env_param_overrides=None,
    algo_config_overrides=None,
):
    parser = build_parser(default_overrides=default_overrides)
    args = parser.parse_args(argv)
    args.training_phase = training_phase
    args.env_model_source_dir = args.env_model_dir
    args.scenario_overrides = scenario_overrides or {}
    args.env_param_overrides = env_param_overrides or {}
    args.algo_config_overrides = algo_config_overrides or {}
    main(args)


if __name__ == "__main__":
    cli()
