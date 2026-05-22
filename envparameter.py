# ruff: noqa: E402
"""统一管理 CARLA 环境参数。

本文件是项目唯一的 CARLA 环境参数入口。
训练步数、启动模式、保存节奏和窗口显示按钮留在入口脚本；其余环境值都应从这里读取。
"""

import json
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# 用户环境参数配置区：CARLA 环境、车辆、速度、路线和终止参数只允许在本文件修改。
# ==============================================================================

# ------------------------------------------------------------------------------
# Ego 固定起点与终点：唯一用户配置入口，其他场景路线只允许从这里派生。
# ------------------------------------------------------------------------------
# 起点 spawn_points[247]，格式为 [x, y, z, pitch, roll, yaw]。
# z 和 yaw 使用 CARLA Town03 spawn point 的真实变换，避免车辆贴地或朝向错误。
USER_EGO_START_SPAWN_INDEX = 247
USER_EGO_START = [
    35.548183,
    -7.843905,
    0.275307,
    0.0,
    0.0,
    -179.144165,
]

# 终点 spawn_points[213]，格式为 [x, y, z, pitch, roll, yaw]。
# 终点 yaw 仅用于目标变换记录，路线规划仍以终点坐标作为全局目标。
USER_EGO_DESTINATION_SPAWN_INDEX = 213
USER_EGO_DESTINATION = [
    -6.573557,
    43.506363,
    0.275307,
    0.0,
    0.0,
    89.637466,
]

# ------------------------------------------------------------------------------
# 内部窗口默认值：用户不要在这里改窗口按钮，窗口按钮分别在三个训练入口脚本顶部配置。
# ------------------------------------------------------------------------------
DEFAULT_SHOW_CARLA_UE4_WINDOW = False  # 内部默认：关闭 CARLA UE4 主界面。
DEFAULT_SHOW_PYGAME_WINDOW = False  # 内部默认：关闭 pygame 传感器界面。
DEFAULT_SHOW_OPENCV_DISPLAY = False  # 内部默认：关闭 OpenCV 回放窗口。
DEFAULT_SHOW_FORMAL_REWARD_WINDOW = False  # 内部默认：关闭正式 RL reward/cost 曲线窗口。

# 内部总开关：只作为入口脚本未传入窗口配置时的兜底值，表示全部窗口同时开启。
DEFAULT_SHOW_ALL_VISUALIZATION_PAGES = (
    DEFAULT_SHOW_CARLA_UE4_WINDOW
    and DEFAULT_SHOW_PYGAME_WINDOW
    and DEFAULT_SHOW_OPENCV_DISPLAY
)

# pygame 显示内部兼容名：CARLA 环境实际读取 enable_display。
DEFAULT_ENABLE_DISPLAY = DEFAULT_SHOW_PYGAME_WINDOW

# ------------------------------------------------------------------------------
# CARLA 服务参数
# ------------------------------------------------------------------------------
USER_CARLA_PORT = 2000  # CARLA RPC 端口。
USER_CARLA_START_TIMEOUT = 180  # 等待 CARLA 服务启动的最长秒数。
USER_CARLA_RES_X = 1024  # CARLA 窗口横向分辨率。
USER_CARLA_RES_Y = 576  # CARLA 窗口纵向分辨率。
USER_CARLA_QUALITY_LEVEL = "Low"  # CARLA 图形质量等级。
USER_AUTO_START_CARLA = True  # 是否由训练脚本自动启动 CARLA。
USER_CONSOLE_PROGRESS_ONLY = False  # 是否只输出控制台简洁进度。
USER_CARLA_NO_RENDERING_MODE = False  # 是否启用 CARLA no_rendering_mode。
USER_PHYSICS_TICKS_PER_STEP = 1  # 每个环境 step 内推进的物理 tick 数。
USER_SENSOR_WAIT_TIMEOUT = 0.5  # 等待当前帧传感器数据的超时时间，单位秒。

# ------------------------------------------------------------------------------
# 基础任务与观测参数
# ------------------------------------------------------------------------------
USER_DOMAIN_NAME = "Carla"  # 训练域名称，保持 CARLA 环境标识。
USER_TASK_NAME = "Sensors"  # 任务名称，保持传感器观测任务标识。
USER_ACTION_REPEAT = 4  # 每个高层动作重复执行的 CARLA 控制步数。
USER_MAX_EPISODE_STEPS = 500  # 每回合高层决策步数上限，不包含 action repeat 展开。
USER_IMAGE_SIZE = 64  # 输入图像边长，所有训练入口统一读取该尺寸。
USER_IMAGE_NOISE = 0.4  # 图像扰动强度，供算法配置统一读取。

# ------------------------------------------------------------------------------
# 环境模型目录与契约参数
# ------------------------------------------------------------------------------
# 环境模型父目录：正式 RL 会在这个目录下查找 USER_ENV_MODEL_NAME。
USER_ENV_MODEL_PARENT_DIR = PROJECT_ROOT

# 环境模型目录名：目录内必须包含 latent.pth、replay_buffer.pt、metadata.json。
USER_ENV_MODEL_NAME = "envmodel"

# 环境模型完整路径：由父目录和目录名拼接得到，通常不需要手动改。
USER_ENV_MODEL_DIR = os.path.join(USER_ENV_MODEL_PARENT_DIR, USER_ENV_MODEL_NAME)

# CARLA 安装根目录：必须指向本机 CARLA 0.9.16。
USER_CARLA_ROOT = "/home/li/桌面/CARLA_0.9.16"

# envmodel 契约版本：正式 RL 只接受匹配该 schema 的环境模型契约。
USER_ENV_MODEL_CONTRACT_SCHEMA_VERSION = 2

# 是否允许旧版 envmodel 契约：False 表示旧契约直接报错，避免静默不一致。
USER_ALLOW_LEGACY_ENV_MODEL_CONTRACT = False

# ------------------------------------------------------------------------------
# NPC 车辆与 Traffic Manager 参数
# ------------------------------------------------------------------------------
# 交通流参数：按下载目录基线对齐。
# NPC 目标车辆数：不包含 ego 车，影响环境交通密度。
USER_NPC_VEHICLES = 100

# NPC 最少成功生成数：低于该数时 reset 失败并重试。
USER_MINIMUM_SPAWNED_NPC_VEHICLES = 1

# NPC 生成模式：使用 base1 规则保持与下载目录的随机生成行为一致。
USER_NPC_SPAWN_MODE = "base1"

# base1 模式优先生成半径：设为足够大，等价于优先遍历全图 spawn point。
USER_NPC_BASE1_SPAWN_RADIUS_M = 1000.0

# NPC 起点排除半径：仅保留最小避让半径，避免与 ego 初始点重叠。
USER_NPC_SPAWN_EXCLUSION_RADIUS = 2.0

# 是否每个 episode 随机 Traffic Manager 种子：False 更可复现。
USER_NPC_RANDOMIZE_EACH_EPISODE = False

# Traffic Manager 固定随机种子：USER_NPC_RANDOMIZE_EACH_EPISODE=False 时生效。
USER_TM_RANDOM_SEED = 0

# NPC 跟车距离：Traffic Manager 设置的前车安全距离，单位米。
USER_TM_DISTANCE = 2.0

# 是否启用 Traffic Manager 混合物理：True 可减少远处车辆物理开销。
USER_TM_HYBRID_PHYSICS = False

# 混合物理半径：启用混合物理时，ego 周围该半径内保留完整物理，单位米。
USER_TM_HYBRID_RADIUS = 70.0

# NPC 速度差百分比：下载目录不做额外提速，保持 0 以贴合基线行为。
USER_TM_SPEED_DIFFERENCE = 0.0

# envmodel 采集阶段 NPC 目标速度：单位 m/s。
USER_ENV_MODEL_COLLECTION_NPC_SPEED_MPS = 20.0

# 正式 RL 默认 NPC 绝对目标速度：None 表示不在基础配置中强制覆盖 NPC 速度。
USER_FORMAL_RL_NPC_TARGET_SPEED_MPS = None

# 是否禁止 NPC 自动变道：下载目录未显式禁用，保持默认变道行为。
USER_TM_DISABLE_AUTO_LANE_CHANGE = False

# ------------------------------------------------------------------------------
# Ego 速度、正式 RL 控制与安全包络参数
# ------------------------------------------------------------------------------
# envmodel 采集阶段 Ego PID 目标速度：单位 m/s。
USER_ENV_MODEL_COLLECTION_EGO_SPEED_MPS = 20.0

# 正式 RL 默认 Ego 目标速度：单位 m/s；正式运行时还会被 envmodel 契约锁定覆盖。
USER_FORMAL_RL_EGO_TARGET_SPEED_MPS = 20.0

# 正式 RL 默认 Ego 最大允许速度：超过该速度会触发速度相关约束/惩罚，单位 m/s。
USER_FORMAL_RL_EGO_MAX_ALLOWED_SPEED_MPS = 20.0

# 正式 RL 默认 cost 速度目标：正式运行时还会被 envmodel 契约锁定覆盖，单位 m/s。
USER_FORMAL_RL_COST_DESIRED_SPEED_MPS = 20.0

# 正式 RL actor-only 控制：禁止 PID、anti-stall 强制油门和转向安全接管。
# 正式 RL 最大转向幅度：对齐下载目录 PID 控制上限。
USER_FORMAL_MAX_STEER = 0.8

# 正式 RL 单步最大转向变化：对齐下载目录 PID 控制的 0.1 转向变化边界。
USER_FORMAL_MAX_STEER_CONTROL_DELTA = 0.1

# 是否禁用 anti-stall 强制油门：True 表示正式 RL 不替 actor 强行补油。
USER_FORMAL_RL_DISABLE_ANTI_STALL = True

# 是否启用转向安全夹紧：False 表示不替 actor 做转向安全接管。
USER_FORMAL_STEER_SAFETY_CLAMP = False

# 转向安全横向偏差阈值：启用转向安全夹紧时使用，单位米。
USER_STEER_SAFETY_LATERAL_THRESHOLD = 0.45

# 转向安全航向误差阈值：启用转向安全夹紧时使用，单位弧度。
USER_STEER_SAFETY_YAW_THRESHOLD = 0.22

# 是否启用自适应控制包络：False 表示不按路况动态收紧 actor 控制。
USER_ADAPTIVE_CONTROL_ENABLED = False

# 是否启用正式 RL 课程学习：False 表示全程使用固定正式环境。
USER_FORMAL_CURRICULUM_ENABLED = False

# 是否启用 NPC 数量课程学习：False 表示正式 RL 不逐步增加 NPC。
USER_FORMAL_NPC_CURRICULUM_ENABLED = False

# NPC 课程 warmup 初始车辆数：默认等于 USER_NPC_VEHICLES。
USER_FORMAL_NPC_WARMUP_VEHICLES = USER_NPC_VEHICLES

# 正式 RL 课程 warmup 步数：启用课程时控制过渡长度。
USER_FORMAL_CURRICULUM_WARMUP_STEPS = 30000

# NPC 数量课程 warmup 步数：启用 NPC 课程时控制车辆数过渡长度。
USER_FORMAL_NPC_CURRICULUM_WARMUP_STEPS = USER_FORMAL_CURRICULUM_WARMUP_STEPS

# 课程初期终止宽限倍率：启用课程时放大终止宽限。
USER_FORMAL_CURRICULUM_INITIAL_GRACE_MULTIPLIER = 1.0

# 课程初期油门上限：启用课程时限制 actor 油门。
USER_FORMAL_CURRICULUM_INITIAL_THROTTLE_CAP = 1.0

# 转向饱和时油门上限：用于限制大转向下的油门。
USER_FORMAL_STEER_SATURATION_THROTTLE_CAP = 1.0

# 只保留物理边界和最高速度刹车；不替 actor 选择路线或油门。
# 控制平滑系数：下载目录没有额外平滑，直接关闭。
USER_CONTROL_SMOOTHING_ALPHA = 0.0

# 单步最大加速度变化：保留宽松边界，避免与下载目录的直接控制冲突。
USER_MAX_ACCEL_DELTA = 1.0

# 单步最大转向变化：保留宽松边界。
USER_MAX_STEER_DELTA = 0.1

# 单步最大转向控制变化：控制层额外转向变化边界。
USER_MAX_STEER_CONTROL_DELTA = 0.1

# 单步最大油门变化：保留宽松边界。
USER_MAX_THROTTLE_DELTA = 1.0

# 单步最大刹车变化：保留宽松边界。
USER_MAX_BRAKE_DELTA = 1.0

# 刹车死区：下载目录未使用额外死区，保持 0。
USER_FORMAL_BRAKE_DEADBAND = 0.0

# 最大刹车值：对齐下载目录 PID 控制器默认值。
USER_FORMAL_MAX_BRAKE = 0.3

# 最低 ego 速度参考：用于低速/卡住判断，单位 m/s。
USER_FORMAL_MIN_EGO_SPEED = 4.0

# anti-stall 速度阈值：低于该速度可能触发卡住相关逻辑，单位 m/s。
USER_FORMAL_ANTI_STALL_SPEED = 1.2

# 最小移动油门参考：用于卡住/低速诊断，不直接替 actor 决策。
USER_FORMAL_MIN_MOVING_THROTTLE = 0.28

# anti-stall 油门参考：正式 RL 禁用强制 anti-stall 时仅保留为诊断/契约参数。
USER_FORMAL_ANTI_STALL_THROTTLE = 0.45

# reset 初始速度：环境 reset 后 ego 起步参考速度，单位 m/s。
USER_RESET_START_SPEED = 3.0

# ------------------------------------------------------------------------------
# 路线、场景与起终点参数
# ------------------------------------------------------------------------------
# 环岛路线：从顶部唯一 ego 起终点派生，禁止在这里重新写坐标。
USER_ROUNDABOUT_START = list(USER_EGO_START)
USER_ROUNDABOUT_DESTINATION = list(USER_EGO_DESTINATION)
USER_ROUNDABOUT_ROUTE = {
    # 起点坐标：固定为顶部 USER_EGO_START。
    "start": list(USER_ROUNDABOUT_START),
    # 终点坐标：固定为顶部 USER_EGO_DESTINATION。
    "destination": list(USER_ROUNDABOUT_DESTINATION),
}

# 变道/汇入场景路线：同样从顶部唯一 ego 起终点派生，避免场景切换覆盖 ego 路线。
USER_MERGE_START = list(USER_EGO_START)
USER_MERGE_DESTINATION = list(USER_EGO_DESTINATION)
USER_MERGE_ROUTE = {
    "start": list(USER_MERGE_START),
    "destination": list(USER_MERGE_DESTINATION),
}

# 十字路口场景路线：同样从顶部唯一 ego 起终点派生，避免场景切换覆盖 ego 路线。
USER_INTERSECTION_START = list(USER_EGO_START)
USER_INTERSECTION_DESTINATION = list(USER_EGO_DESTINATION)
USER_INTERSECTION_ROUTE = {
    "start": list(USER_INTERSECTION_START),
    "destination": list(USER_INTERSECTION_DESTINATION),
}

# 场景路线覆盖：所有场景都绑定顶部唯一 ego 起终点。
USER_SCENARIO_OVERRIDES = {
    "roundabout": USER_ROUNDABOUT_ROUTE,
    "merge": USER_MERGE_ROUTE,
    "intersection": USER_INTERSECTION_ROUTE,
}

# ------------------------------------------------------------------------------
# 终止条件参数
# ------------------------------------------------------------------------------
# 终止规则：任意轮子到实线外/路外立即终止并写入 replay。
# 是否在压实线或离路时终止：True 表示正式 RL 立即结束当前 episode。
USER_FORMAL_TERMINATE_ON_SOLID_OR_OFFROAD = True

# 压实线/离路终止宽限步数：0 表示无宽限。
USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS = 0

# 离路终止宽限步数：0 表示离路立即按终止处理。
USER_OFFROAD_TERMINAL_GRACE_STEPS = 0

# 是否启用离路终止：True 表示车辆离开道路即终止。
USER_TERMINATE_ON_OFFROAD = True

# 是否启用路线偏离终止：True 表示偏离参考路线过远会终止。
USER_TERMINATE_ON_ROUTE_DEVIATION = True

# 路线偏离终止距离阈值：超过该距离判定偏离，单位米。
USER_ROUTE_DEVIATION_TERMINAL_DISTANCE_M = 4.8

# 路线偏离终止宽限步数：连续偏离达到该步数才终止。
USER_ROUTE_DEVIATION_GRACE_STEPS = 16

# 怠速卡住终止宽限步数：连续低速/无进展达到该步数后终止。
USER_FORMAL_IDLE_STUCK_GRACE_STEPS = 40

# 卡住速度阈值：低于该速度并且路线进展不足时计入卡住，单位 m/s。
USER_STUCK_SPEED_THRESHOLD_MPS = 0.35

# 卡住进展阈值：单步路线进展不超过该值时视为无明显进展，单位米。
USER_STUCK_PROGRESS_EPSILON_M = 0.03

# 前方堵塞卡住终止宽限步数：紧急堵塞连续达到该步数后终止。
USER_FORMAL_EMERGENCY_BLOCKED_GRACE_STEPS = 12

# ------------------------------------------------------------------------------
# envmodel 采集阶段 route-guided 探索参数
# ------------------------------------------------------------------------------
# route-guided PID 只允许在 envmodel collection 阶段使用。
# envmodel 采集是否使用 route-guided PID：True 表示采集阶段用规则车采数据。
USER_ROUTE_GUIDED_COLLECTION = True

# route-guided 前视 waypoint 数：影响规则控制看多远。
USER_ROUTE_GUIDED_LOOKAHEAD = 5

# route-guided 目标距离：选择前方目标点的距离，单位米。
USER_ROUTE_GUIDED_TARGET_DISTANCE = 6.0

# route-guided 重规划间隔：每隔多少步重新规划局部路线。
USER_ROUTE_GUIDED_REPLAN_INTERVAL = 5

# route-guided 重规划距离阈值：偏离目标超过该距离时重规划，单位米。
USER_ROUTE_GUIDED_REPLAN_DISTANCE = 2.0

# route-guided 最大转向：限制采集阶段 PID 转向幅度。
USER_ROUTE_GUIDED_MAX_STEER = 0.85

# route-guided 起步最小油门：采集阶段起步时 PID 使用的最小油门。
USER_ROUTE_GUIDED_MIN_START_THROTTLE = 0.7

# route-guided reset 预热 tick：reset 后等待控制稳定的物理 tick 数。
USER_ROUTE_GUIDED_RESET_WARMUP_TICKS = 20

# route-guided 严格控制：True 表示采集阶段更严格按规则控制执行。
USER_ROUTE_GUIDED_STRICT_CONTROL = True

# 是否强制 route-guided PID：False 表示只在采集阶段按需要使用。
USER_FORCE_ROUTE_GUIDED_PID_CONTROL = False

# 路线参考是否固定为 start 到 destination：True 表示按配置路线采集。
USER_ROUTE_REFERENCE_START_TO_DESTINATION = True

# 采集阶段是否给 PID 动作加噪声：False 表示 ego 车速更稳定贴近 20 m/s。
USER_COLLECTION_PID_NOISE = False

# 采集阶段转向噪声标准差：影响 PID 转向扰动强度。
USER_COLLECTION_STEER_NOISE_STD = 0.03

# 采集阶段加速度噪声标准差：0.0 表示不额外扰动 20 m/s 速度控制。
USER_COLLECTION_ACCEL_NOISE_STD = 0.0

# 采集噪声衰减步数：控制采集噪声从初始值衰减的长度。
USER_COLLECTION_NOISE_DECAY_STEPS = 5000

# ------------------------------------------------------------------------------
# 调试路线显示参数
# ------------------------------------------------------------------------------
# 是否绘制全局路线蓝线：True 会在 CARLA 世界中画调试路线。
USER_DRAW_GLOBAL_ROUTE_BLUE_LINE = False

# 全局路线蓝线存在时间：单位秒。
USER_GLOBAL_ROUTE_BLUE_LINE_LIFE_TIME = 1.0

# 全局路线蓝线宽度：CARLA 调试线粗细。
USER_GLOBAL_ROUTE_BLUE_LINE_THICKNESS = 0.15


def get_comparison_environment_params():
    """comparison 专用派生配置；不作为训练入口的环境覆盖来源。"""
    comparison_params = get_base_environment_params()
    comparison_params["number_of_vehicles"] = 50
    comparison_params["max_ego_spawn_times"] = 12
    comparison_params["enable_display"] = False
    return comparison_params


params = {
    "number_of_vehicles": USER_NPC_VEHICLES,  # NPC 车辆数量。
    "number_of_walkers": 0,  # 行人数量，当前训练固定为 0。
    "town": "Town03",  # CARLA 地图名称。
    "dt": 0.1,  # 仿真时间步长，单位秒。
    "continuous_accel_range": [-3.0, 3.0],  # 连续加速度动作范围。
    "continuous_steer_range": [-0.5, 0.5],  # 连续转向动作范围。
    "ego_vehicle_filter": "vehicle.lincoln*",  # ego 车辆蓝图库过滤器。
    "port": USER_CARLA_PORT,  # CARLA RPC 端口。
    "env_mode": "train",  # 默认环境模式。
    "max_time_episode": USER_MAX_EPISODE_STEPS,  # 每回合最大高层步数。
    "max_past_step": 1,  # 历史观测步数。
    "desired_speed": USER_FORMAL_RL_EGO_TARGET_SPEED_MPS,  # ego 目标速度，单位 m/s。
    "max_ego_spawn_times": 10,  # ego 生成最大重试次数。
    "spectator": True,  # 是否启用 spectator 视角。
    "obs_size": 256,  # BEV/观测原始尺寸。
    "grid_size": [2, 3],  # BEV 网格尺寸。
    "obs_range": 40,  # 观测范围，单位米。
    "d_behind": 8,  # ego 后方观测距离，单位米。
    "distances_from_start": 20,  # 起点前方参考距离，单位米。
    "start": list(USER_EGO_START),  # 默认 ego 起点：固定为顶部唯一配置。
    "destination": list(USER_EGO_DESTINATION),  # 默认 ego 终点：固定为顶部唯一配置。
    "enable_display": DEFAULT_ENABLE_DISPLAY,  # 默认显示开关。
}


def clone_config_value(value):
    if isinstance(value, dict):
        return {key: clone_config_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_config_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_config_value(item) for item in value)
    return value


def get_base_environment_params():
    return clone_config_value(params)


def get_locked_environment_params():
    return _base_environment_params(None)


def _runtime_value(runtime_config, key):
    if runtime_config is None or key not in runtime_config:
        raise KeyError(f"入口脚本缺少运行配置：{key}")
    return runtime_config[key]


def _runtime_bool(runtime_config, key, default):
    """从入口脚本运行配置读取布尔值；未传入时使用内部默认值。"""
    if runtime_config is None or key not in runtime_config:
        return bool(default)
    return bool(runtime_config[key])


def _visualization_params(runtime_config=None):
    """组装入口脚本传入的窗口显示配置，避免 envparameter.py 覆盖入口按钮。"""
    show_carla_ue4_window = _runtime_bool(
        runtime_config, "show_carla_ue4_window", DEFAULT_SHOW_CARLA_UE4_WINDOW
    )
    show_pygame_window = _runtime_bool(
        runtime_config, "show_pygame_window", DEFAULT_SHOW_PYGAME_WINDOW
    )
    show_opencv_display = _runtime_bool(
        runtime_config, "show_opencv_display", DEFAULT_SHOW_OPENCV_DISPLAY
    )
    show_formal_reward_window = _runtime_bool(
        runtime_config, "show_reward_cost_window", DEFAULT_SHOW_FORMAL_REWARD_WINDOW
    )
    show_all_visualization_pages = (
        show_carla_ue4_window and show_pygame_window and show_opencv_display
    )
    return {
        "show_carla_ue4_window": show_carla_ue4_window,
        "show_pygame_window": show_pygame_window,
        "show_opencv_display": show_opencv_display,
        "show_formal_reward_window": show_formal_reward_window,
        "show_all_visualization_pages": show_all_visualization_pages,
        "enable_display": show_pygame_window or show_all_visualization_pages,
    }


def _set_ego_collection_speed_params(environment_params, speed_mps):
    """只设置采集阶段 Ego 控制速度，不覆盖 cost、终止阈值或正式 RL 契约速度。"""
    speed_mps = float(speed_mps)
    environment_params["desired_speed"] = speed_mps
    environment_params["pid_target_speed_mps"] = speed_mps
    environment_params["target_speed_mps"] = speed_mps


def _base_environment_params(runtime_config=None):
    environment_params = get_base_environment_params()
    visualization_params = _visualization_params(runtime_config)
    environment_params.update(
        {
            "number_of_vehicles": USER_NPC_VEHICLES,
            "minimum_spawned_npc_vehicles": USER_MINIMUM_SPAWNED_NPC_VEHICLES,
            "number_of_walkers": 0,
            "town": "Town03",
            "npc_spawn_mode": USER_NPC_SPAWN_MODE,
            "npc_base1_spawn_radius_m": USER_NPC_BASE1_SPAWN_RADIUS_M,
            "npc_spawn_exclusion_radius": USER_NPC_SPAWN_EXCLUSION_RADIUS,
            "tm_random_seed": USER_TM_RANDOM_SEED,
            "tm_randomize_seed_per_reset": USER_NPC_RANDOMIZE_EACH_EPISODE,
            "tm_distance": USER_TM_DISTANCE,
            "tm_hybrid_physics": USER_TM_HYBRID_PHYSICS,
            "tm_hybrid_radius": USER_TM_HYBRID_RADIUS,
            "tm_speed_difference": USER_TM_SPEED_DIFFERENCE,
            "tm_target_speed_mps": USER_FORMAL_RL_NPC_TARGET_SPEED_MPS,
            "tm_disable_auto_lane_change": USER_TM_DISABLE_AUTO_LANE_CHANGE,
            "desired_speed": USER_FORMAL_RL_EGO_TARGET_SPEED_MPS,
            "pid_target_speed_mps": USER_FORMAL_RL_EGO_TARGET_SPEED_MPS,
            "target_speed_mps": USER_FORMAL_RL_EGO_TARGET_SPEED_MPS,
            "max_allowed_speed_mps": USER_FORMAL_RL_EGO_MAX_ALLOWED_SPEED_MPS,
            "cost_desired_speed_mps": USER_FORMAL_RL_COST_DESIRED_SPEED_MPS,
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
            "steer_safety_lateral_threshold": (
                USER_STEER_SAFETY_LATERAL_THRESHOLD
            ),
            "steer_safety_yaw_threshold": USER_STEER_SAFETY_YAW_THRESHOLD,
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
            "stuck_speed_threshold": USER_STUCK_SPEED_THRESHOLD_MPS,
            "stuck_progress_epsilon": USER_STUCK_PROGRESS_EPSILON_M,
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
            "formal_npc_curriculum_warmup_steps": (
                USER_FORMAL_NPC_CURRICULUM_WARMUP_STEPS
            ),
            "formal_curriculum_initial_throttle_cap": (
                USER_FORMAL_CURRICULUM_INITIAL_THROTTLE_CAP
            ),
            "formal_steer_saturation_throttle_cap": (
                USER_FORMAL_STEER_SATURATION_THROTTLE_CAP
            ),
            "physics_ticks_per_step": USER_PHYSICS_TICKS_PER_STEP,
            "sensor_wait_timeout": USER_SENSOR_WAIT_TIMEOUT,
            "carla_no_rendering_mode": USER_CARLA_NO_RENDERING_MODE,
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
            "global_route_blue_line_life_time": (USER_GLOBAL_ROUTE_BLUE_LINE_LIFE_TIME),
            "global_route_blue_line_thickness": (USER_GLOBAL_ROUTE_BLUE_LINE_THICKNESS),
            "max_time_episode": USER_MAX_EPISODE_STEPS,
            "start": list(USER_EGO_START),
            "destination": list(USER_EGO_DESTINATION),
            "allow_legacy_env_model_contract": USER_ALLOW_LEGACY_ENV_MODEL_CONTRACT,
            "enable_display": visualization_params["enable_display"],
            "show_opencv_display": visualization_params["show_opencv_display"],
            "show_all_visualization_pages": visualization_params[
                "show_all_visualization_pages"
            ],
            "show_formal_reward_window": visualization_params[
                "show_formal_reward_window"
            ],
            "auto_start_carla": USER_AUTO_START_CARLA,
            "show_carla_ue4_window": visualization_params["show_carla_ue4_window"],
            "show_pygame_window": visualization_params["show_pygame_window"],
            "console_progress_only": USER_CONSOLE_PROGRESS_ONLY,
        }
    )
    return environment_params


def make_environment_params(phase, runtime_config=None):
    environment_params = _base_environment_params(runtime_config)
    if phase not in ("env_model", "formal_rl"):
        raise ValueError(f"未知训练阶段：{phase}")
    return environment_params


def make_algorithm_config(phase, runtime_config):
    config = {
        "domain_name": USER_DOMAIN_NAME,
        "task_name": USER_TASK_NAME,
        "action_repeat": USER_ACTION_REPEAT,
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
        "train_steps_per_iter": _runtime_value(runtime_config, "train_steps_per_iter"),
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
        "domain_name": USER_DOMAIN_NAME,
        "task_name": USER_TASK_NAME,
        "num_steps": _runtime_value(runtime_config, "num_steps"),
        "max_episode_steps": USER_MAX_EPISODE_STEPS,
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
        "formal_max_steer_control_delta": env_params["formal_max_steer_control_delta"],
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
        "force_route_guided_pid_control": env_params["force_route_guided_pid_control"],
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
        "formal_curriculum_warmup_steps": env_params["formal_curriculum_warmup_steps"],
        "offroad_terminal_grace_steps": env_params["offroad_terminal_grace_steps"],
        "route_deviation_grace_steps": env_params["route_deviation_grace_steps"],
        "show_all_visualization_pages": env_params["show_all_visualization_pages"],
        "enable_display": env_params["enable_display"],
        "show_opencv_display": env_params["show_opencv_display"],
        "show_formal_reward_window": env_params["show_formal_reward_window"],
        "carla_root": USER_CARLA_ROOT,
        "auto_start_carla": USER_AUTO_START_CARLA,
        "keep_carla_alive": False,
        "carla_start_timeout": USER_CARLA_START_TIMEOUT,
        "carla_quality_level": USER_CARLA_QUALITY_LEVEL,
        "carla_render_offscreen": not (
            env_params["show_carla_ue4_window"]
            or env_params["show_all_visualization_pages"]
        ),
        "carla_sound": False,
        "carla_res_x": USER_CARLA_RES_X,
        "carla_res_y": USER_CARLA_RES_Y,
        "console_progress_only": USER_CONSOLE_PROGRESS_ONLY,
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
    action_repeat = int(USER_ACTION_REPEAT)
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
    scenario_root = os.path.join(
        _runtime_value(runtime_config, "output_root"), "roundabout"
    )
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
        return (
            _runtime_value(runtime_config, "run_name"),
            "restart_from_collection",
            False,
        )
    if start_mode == "resume_latest_unfinished":
        run_name = _latest_unfinished_run_name(runtime_config)
        if run_name is not None:
            return run_name, "resume_latest", True
        return (
            _runtime_value(runtime_config, "run_name"),
            "restart_from_collection",
            False,
        )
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
    path = os.path.join(
        environment_model_source_dir(metadata), "reward_cost_contract.json"
    )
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
    env_params["desired_speed"] = env_params["target_speed_mps"]
    env_params["pid_target_speed_mps"] = env_params["target_speed_mps"]
    env_params["max_time_episode"] = int(env_contract["terminal"]["max_time_episode"])


def apply_environment_model_training_context(env_params, context):
    """只同步 envmodel 已记录的 NPC 绝对速度，避免正式 RL 手工配置覆盖训练交通速度。"""
    conditions = context.get("external_training_conditions", {})
    if "tm_target_speed_mps" in conditions:
        env_params["tm_target_speed_mps"] = clone_config_value(
            conditions["tm_target_speed_mps"]
        )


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

    _compare_key(
        mismatches,
        "action_repeat",
        algo_config["action_repeat"],
        safety["action_repeat"],
    )
    _compare_key(mismatches, "budget", algo_config["budget"], safety["budget"])
    _compare_key(mismatches, "gamma_c", algo_config["gamma_c"], safety["gamma_c"])
    _compare_key(mismatches, "town", env_params["town"], scenario["town"])
    _compare_key(mismatches, "start", env_params["start"], scenario["start"])
    _compare_key(
        mismatches, "destination", env_params["destination"], scenario["destination"]
    )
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
        "tm_target_speed_mps",
        "tm_disable_auto_lane_change",
        "tm_random_seed",
        "tm_randomize_seed_per_reset",
        "npc_spawn_exclusion_radius",
        "minimum_spawned_npc_vehicles",
        "npc_spawn_mode",
        "npc_base1_spawn_radius_m",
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
        "stuck_speed_threshold",
        "stuck_progress_epsilon",
        "emergency_blocked_stuck_grace_steps",
        "steer_safety_lateral_threshold",
        "steer_safety_yaw_threshold",
        "formal_curriculum_initial_grace_multiplier",
        "formal_npc_warmup_vehicles",
        "formal_npc_curriculum_warmup_steps",
        "formal_curriculum_initial_throttle_cap",
        "formal_steer_saturation_throttle_cap",
        "offroad_terminal_grace_steps",
        "route_deviation_grace_steps",
        "adaptive_reference_npc_vehicles",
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
