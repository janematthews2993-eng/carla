# ruff: noqa: E402
"""统一管理 CARLA 环境参数。

本文件是项目唯一的 CARLA 环境参数入口。
训练步数、启动模式和保存节奏留在入口脚本；CARLA 环境、车辆速度和显示窗口都应从这里读取。
"""

import hashlib
import json
import math
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# 窗口显示唯一配置入口：envmodel/formal RL 只允许修改下面 16 个 USER_* 参数。
# ==============================================================================

# envmodel 采集阶段 CARLA UE4 主界面显示开关。
USER_ENV_MODEL_SHOW_CARLA_UE4_WINDOW = False

# envmodel 采集阶段 pygame 传感器界面显示开关。
USER_ENV_MODEL_SHOW_PYGAME_WINDOW = False

# envmodel 采集阶段 OpenCV 训练图像回放窗口显示开关。
USER_ENV_MODEL_SHOW_OPENCV_DISPLAY = False

# envmodel 采集阶段 pygame 渲染模式：direct/process/off。
USER_ENV_MODEL_PYGAME_RENDER_MODE = "direct"

# envmodel 采集阶段 process 渲染目标 FPS 和有界发布队列长度。
USER_ENV_MODEL_PYGAME_PROCESS_FPS = 30.0
USER_ENV_MODEL_PYGAME_QUEUE_SIZE = 2

# envmodel 采集阶段只保留训练融合输入，减少同步传感器等待。
USER_ENV_MODEL_SPAWN_DISPLAY_SIDE_CAMERAS = False

# envmodel 阶段不显示正式 RL reward/cost 曲线窗口。
USER_ENV_MODEL_SHOW_FORMAL_REWARD_WINDOW = False

# 正式 RL 阶段 CARLA UE4 主界面显示开关。
USER_FORMAL_RL_SHOW_CARLA_UE4_WINDOW = False

# 正式 RL 阶段 pygame 传感器界面显示开关。
USER_FORMAL_RL_SHOW_PYGAME_WINDOW = True

# 正式 RL 阶段 OpenCV 训练图像回放窗口显示开关。
USER_FORMAL_RL_SHOW_OPENCV_DISPLAY = False

# 正式 RL 阶段打开传感器窗口；reward/episode 曲线叠加到同一 pygame 显示进程。
USER_FORMAL_RL_PYGAME_RENDER_MODE = "process"

# 正式 RL 阶段 process 渲染目标 FPS 和有界发布队列长度。
USER_FORMAL_RL_PYGAME_PROCESS_FPS = 45.0
USER_FORMAL_RL_PYGAME_QUEUE_SIZE = 4

# 正式 RL 只生成训练观测必需的中置 RGB、LiDAR、BEV；左右相机仅显示用，会拖慢同步 tick。
USER_FORMAL_RL_SPAWN_DISPLAY_SIDE_CAMERAS = False

# 正式 RL 阶段每回合 reward/cost 实时曲线窗口显示开关。
USER_FORMAL_RL_SHOW_REWARD_COST_WINDOW = True

# ==============================================================================
# 用户环境参数配置区：CARLA 环境、车辆、速度、路线和终止参数只允许在本文件修改。
# ==============================================================================

# ------------------------------------------------------------------------------
# Ego 固定起点与终点：唯一用户配置入口，其他场景路线只允许从这里派生。
# ------------------------------------------------------------------------------
# 起点使用用户指定的 Town03 全局坐标；所有场景只允许从这里派生，避免被覆盖。
USER_EGO_START_SPAWN_INDEX = None
USER_EGO_START_GLOBAL_XYZ = [
    42.595901,
    -4.344296,
    0.275307,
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


def _yaw_from_start_to_destination(start_xyz, destination):
    return math.degrees(
        math.atan2(
            float(destination[1]) - float(start_xyz[1]),
            float(destination[0]) - float(start_xyz[0]),
        )
    )


USER_EGO_START_YAW_DEG = _yaw_from_start_to_destination(
    USER_EGO_START_GLOBAL_XYZ,
    USER_EGO_DESTINATION,
)
USER_EGO_START = [
    *USER_EGO_START_GLOBAL_XYZ,
    0.0,
    0.0,
    USER_EGO_START_YAW_DEG,
]
USER_ALIGN_START_YAW_TO_ROAD = True  # 每次 reset 用道路切线覆盖 ego 初始朝向。

# ------------------------------------------------------------------------------
# 非 split 旧入口内部兜底；envmodel/formal RL 不读取这里。
# ------------------------------------------------------------------------------
DEFAULT_SHOW_CARLA_UE4_WINDOW = False  # 内部默认：关闭 CARLA UE4 主界面。
DEFAULT_SHOW_PYGAME_WINDOW = False  # 内部默认：关闭 pygame 传感器界面。
DEFAULT_SHOW_OPENCV_DISPLAY = False  # 内部默认：关闭 OpenCV 回放窗口。
DEFAULT_SHOW_FORMAL_REWARD_WINDOW = (
    False  # 内部默认：关闭正式 RL reward/cost 曲线窗口。
)

# 内部总开关：只作为入口脚本未传入窗口配置时的兜底值，表示全部窗口同时开启。
DEFAULT_SHOW_ALL_VISUALIZATION_PAGES = (
    DEFAULT_SHOW_CARLA_UE4_WINDOW
    and DEFAULT_SHOW_PYGAME_WINDOW
    and DEFAULT_SHOW_OPENCV_DISPLAY
)

# pygame 显示内部兼容名：CARLA 环境实际读取 enable_display。
DEFAULT_ENABLE_DISPLAY = DEFAULT_SHOW_PYGAME_WINDOW

# ------------------------------------------------------------------------------
# CARLA 服务与同步仿真参数
# ------------------------------------------------------------------------------
USER_CARLA_PORT = 2000  # CARLA RPC 端口。
USER_TRAFFIC_MANAGER_PORT = 8000  # Traffic Manager 端口，对齐下载目录默认值。
USER_CARLA_START_TIMEOUT = 180  # 等待 CARLA 服务启动的最长秒数。
USER_CARLA_CONNECT_TIMEOUT = 180  # 环境连接 CARLA 的最长秒数，禁止无限重试。
USER_CARLA_CLIENT_TIMEOUT = 30.0  # CARLA client RPC 超时时间，单位秒。
USER_CARLA_DESTROY_TIMEOUT = 10.0  # 批量销毁 actor 时的临时 RPC 超时时间，单位秒。
USER_CARLA_CONNECT_RETRY_SLEEP = 2.0  # CARLA 连接失败后的重试等待时间，单位秒。
USER_CARLA_RES_X = 1024  # CARLA 窗口横向分辨率。
USER_CARLA_RES_Y = 576  # CARLA 窗口纵向分辨率。
USER_CARLA_QUALITY_LEVEL = "Low"  # CARLA 图形质量等级。
USER_CARLA_SOUND = False  # 是否开启 CARLA 声音；默认关闭以固定训练运行方式。
USER_AUTO_START_CARLA = True  # 是否由训练脚本自动启动 CARLA。
USER_CONSOLE_PROGRESS_ONLY = False  # 是否只输出控制台简洁进度。
USER_CARLA_NO_RENDERING_MODE = False  # 是否启用 CARLA no_rendering_mode。
USER_ENV_DT = 0.1  # CARLA 同步仿真固定时间步长，单位秒，对齐下载目录。
USER_PHYSICS_TICKS_PER_STEP = 1  # 每个环境 step 内推进的物理 tick 数。
USER_ENABLE_PHYSICS_SUBSTEPPING = True  # 是否开启 CARLA 物理子步进。
USER_MAX_SUBSTEP_DELTA_TIME = 0.01  # 物理子步进最大时间间隔，单位秒。
USER_SENSOR_WAIT_TIMEOUT = 0.18  # 等待当前帧传感器数据的超时时间，单位秒。
USER_FORMAL_WAIT_FOR_DISPLAY_SIDE_CAMERAS = False  # 正式 RL 只等待训练观测用的 mid camera + lidar，左右相机仅用于显示。
USER_RESOURCE_CPU_AFFINITY_ENABLED = True  # 自动给训练进程和 CARLA 分配不同 CPU 核心组。
USER_TRAINING_CPU_AFFINITY = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
USER_CARLA_CPU_AFFINITY = [10, 11, 12, 13, 14, 15]
USER_TRAINING_CPU_THREADS = len(USER_TRAINING_CPU_AFFINITY)
USER_FORMAL_UPDATE_BURST_ENV_STEPS = 4  # 每个高层 step 后更新；每次更新数由 env_steps/train_steps 控制。
USER_FORMAL_VISUAL_PUMP_RENDER = True  # 更新 burst 间补泵 pygame，避免窗口长时间无响应。
USER_FORMAL_VISUAL_PUMP_MAX_FPS = 45.0  # 仅限重绘旧帧，不推进 CARLA，不改变训练数据。
USER_RESET_MAX_RETRIES = 3  # reset 失败后的最大重试次数。
USER_EGO_SPAWN_RETRY_SLEEP = 0.1  # ego 生成失败后的等待时间，单位秒。
USER_ENV_STEP_ERROR_SLEEP = 0.1  # 采集阶段 step 异常后的短暂等待时间，单位秒。

# ------------------------------------------------------------------------------
# 地图、任务与观测传感器参数
# ------------------------------------------------------------------------------
USER_DOMAIN_NAME = "Carla"  # 训练域名称，保持 CARLA 环境标识。
USER_TASK_NAME = "Sensors"  # 任务名称，保持传感器观测任务标识。
USER_ACTION_REPEAT = 4  # 每个高层动作重复执行的 CARLA 控制步数；对齐下载目录正式 RL。
USER_MAX_EPISODE_STEPS = 500  # 每回合高层决策步数上限，不包含 action repeat 展开。
USER_IMAGE_SIZE = 64  # 输入图像边长，所有训练入口统一读取该尺寸。
USER_IMAGE_NOISE = 0.4  # 图像扰动强度，供算法配置统一读取。
USER_TOWN = "Town03"  # CARLA 地图名称，对齐下载目录。
USER_ENV_MODE = "train"  # 默认环境模式，入口脚本会按训练/播放派生。
USER_EGO_VEHICLE_FILTER = "vehicle.lincoln*"  # ego 车辆蓝图库过滤器。
USER_MAX_EGO_SPAWN_TIMES = 10  # ego 生成最大重试次数，对齐下载目录。
USER_ENABLE_SPECTATOR = True  # 是否启用 spectator 俯视视角。
USER_OBS_SIZE = 256  # CARLA 原始观测图像尺寸。
USER_GRID_SIZE = [2, 3]  # pygame 显示网格尺寸。
USER_OBS_RANGE_M = 40  # BEV 观测范围，单位米。
USER_D_BEHIND_M = 8  # BEV 中 ego 后方显示距离，单位米。
USER_MAX_PAST_STEP = 1  # BEV 历史观测步数。
USER_DISTANCES_FROM_START_M = 20  # 起点到终点的最小距离约束，单位米。
USER_GLOBAL_ROUTE_SAMPLING_RESOLUTION_M = 1.0  # 全局路线采样分辨率，单位米。
USER_LOCAL_ROUTE_BUFFER_SIZE = 40  # 本地路线规划器 waypoint buffer 长度。
USER_CAMERA_Z_M = 2.1  # RGB/LiDAR 传感器安装高度，单位米。
USER_CAMERA_X_M = 0.0  # RGB/LiDAR 传感器前后偏移，单位米。
USER_CAMERA_LEFT_YAW_DEG = -90.0  # 左侧相机 yaw，单位度。
USER_CAMERA_MID_YAW_DEG = 0.0  # 中间相机 yaw，单位度。
USER_CAMERA_RIGHT_YAW_DEG = 90.0  # 右侧相机 yaw，单位度。
USER_LIDAR_YAW_DEG = 0.0  # LiDAR yaw，单位度。

# ------------------------------------------------------------------------------
# 环境模型目录与契约参数
# ------------------------------------------------------------------------------
# 环境模型父目录：正式 RL 会在这个目录下查找 USER_ENV_MODEL_NAME。
USER_ENV_MODEL_PARENT_DIR = PROJECT_ROOT

# 环境模型目录名：目录内必须包含 latent.pth、replay_buffer.pt、metadata.json。
USER_ENV_MODEL_NAME = "envmodel"

# 环境模型完整路径：由父目录和目录名拼接得到，通常不需要手动改。
USER_ENV_MODEL_DIR = os.path.join(USER_ENV_MODEL_PARENT_DIR, USER_ENV_MODEL_NAME)

# ------------------------------------------------------------------------------
# split 训练入口唯一运行/SLAC 契约参数
# ------------------------------------------------------------------------------
# train_env_model.py 与 train_ego_rl.py 禁止直接配置以下参数；只能从本文件读取。
USER_TRAINING_CONTRACT_SCHEMA_VERSION = 41
USER_TRAINING_RUN_NAME = "active"
USER_ENV_MODEL_RUN_NAME = "envmodel"
USER_TRAINING_OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "training_runs")
USER_ENV_MODEL_RUNTIME_LOG_ROOT = os.path.join(USER_ENV_MODEL_DIR, "runtime_logs")

USER_ENV_MODEL_INITIAL_COLLECTION_STEPS = 5000
USER_ENV_MODEL_INITIAL_LEARNING_STEPS = 5000
USER_FORMAL_RL_NUM_STEPS = 300000
# 5000 步采集配合下载版 10 帧 SLAC 序列时，短成功/碰撞回合会自然损失
# 每回合前 num_sequences-1 个过渡。这里按“可训练序列覆盖率”做硬门槛，
# 不能用固定 70% 误判高速参考路线采集不可用。
USER_ENV_MODEL_MIN_REPLAY_SAMPLE_RATIO = 0.50
USER_FORMAL_RL_TRAINING_START_BUTTON = 1
USER_FORMAL_RL_TRAINING_START_BUTTON_OPTIONS = {
    1: "restart_formal_rl",
    2: "resume_latest_unfinished",
}

USER_ENV_MODEL_EVAL_INTERVAL = 25 * 10**3
USER_FORMAL_RL_EVAL_INTERVAL = 25 * 10**3
USER_RECORD_INTERVAL = 10**3
USER_ENV_MODEL_NUM_EVAL_EPISODES = 3
USER_FORMAL_RL_NUM_EVAL_EPISODES = 2
USER_ENV_MODEL_CHECKPOINT_INTERVAL = 0
USER_FORMAL_RL_CHECKPOINT_INTERVAL = 2000
USER_CHECKPOINT_KEEP = 5
USER_EXPORT_TENSORBOARD_IMAGES = True
USER_TENSORBOARD_IMAGE_FORMAT = "png"
USER_TENSORBOARD_IMAGE_DIR_NAME = "tensorboard_images"

USER_SLAC_SEED = 0
USER_SLAC_NUM_SEQUENCES = 10
USER_SLAC_GAMMA_C = 0.995
USER_SLAC_BUFFER_SIZE = 2 * 10**5
USER_SLAC_FEATURE_DIM = 256
USER_SLAC_Z1_DIM = 32
USER_SLAC_Z2_DIM = 256
USER_SLAC_HIDDEN_UNITS = (256, 256)
USER_SLAC_BATCH_SIZE_LATENT = 32
USER_SLAC_BATCH_SIZE_SAC = 128
USER_SLAC_LR_SAC = 1.0e-4
USER_SLAC_FORMAL_ACTOR_LR_SCALE = 1.00
USER_SLAC_LR_LATENT = 1.0e-4
USER_SLAC_START_ALPHA = 4.0e-3
USER_SLAC_START_LAGRANGE = 2.0e-2
USER_SLAC_LR_LAGRANGE = 3.0e-4
USER_SLAC_BUDGET = 75.0
USER_SLAC_GRAD_CLIP_NORM = 40.0
USER_SLAC_TAU = 5.0e-3

# 正式训练配置：拆分入口仍保持下载版 SLAC 闭环。
# envmodel 阶段先采集+预训练 latent；formal 阶段必须继续用 actor replay
# 高频更新 latent，禁止退化成冻结 world model 的两阶段离线流程。
USER_SLAC_TRAIN_STEPS_PER_ITER = 1
USER_SLAC_ENV_STEPS_PER_TRAIN_STEP = USER_ACTION_REPEAT

USER_FORMAL_ENVMODEL_RESET_WARMUP = False
USER_FORMAL_INITIAL_RANDOM_EXPLORATION_STEPS = 0
USER_FORMAL_RANDOM_MIN_NORMALIZED_ACCEL = -1.00
USER_FORMAL_RANDOM_MAX_NORMALIZED_ACCEL = 1.00
USER_FORMAL_RANDOM_STEER_LIMIT = 1.00
USER_FORMAL_OFFLINE_WARMUP_UPDATES = 0
USER_FORMAL_BC_WARMUP_UPDATES = 256
USER_FORMAL_CRITIC_WARMUP_UPDATES = 128
USER_FORMAL_ACTION_WARMUP_STEPS = 0
USER_FORMAL_INITIAL_STEER_LIMIT_MIN = 0.02
USER_FORMAL_INITIAL_STEER_LIMIT = 1.00
USER_FORMAL_STEER_LIMIT = 1.00
USER_FORMAL_STEER_THROTTLE_THRESHOLD = 1.00
USER_FORMAL_STEER_THROTTLE_CAP = 1.00
USER_FORMAL_MIN_START_ACCEL = 0.00
USER_FORMAL_MIN_START_ACCEL_STEPS = 0
USER_FORMAL_ACTION_PRIOR_WEIGHT = 0.30
USER_FORMAL_BC_LOSS_WEIGHT = 0.35
USER_FORMAL_BC_ACCEL_LOSS_WEIGHT = 1.00
USER_FORMAL_BC_STEER_LOSS_WEIGHT = 1.25
USER_FORMAL_BC_QUALITY_WEIGHT_ENABLED = True
USER_FORMAL_BC_QUALITY_REWARD_SCALE = 20.0
USER_FORMAL_BC_QUALITY_REWARD_BONUS = 0.50
USER_FORMAL_BC_QUALITY_COST_SCALE = 25.0
USER_FORMAL_BC_QUALITY_MIN_WEIGHT = 0.10
USER_FORMAL_BC_QUALITY_MAX_WEIGHT = 1.50
USER_FORMAL_REPLAY_ACTION_PRIOR_MSE_WEIGHT = 0.35
USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_WEIGHT = 1.00
USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_CENTER_WEIGHT = 0.00
USER_FORMAL_ACTION_PRIOR_DECAY_START_STEPS = 0
USER_FORMAL_ACTION_PRIOR_DECAY_STEPS = 25000
USER_FORMAL_ACTION_PRIOR_RETENTION_FLOOR = 0.05
USER_FORMAL_ACTION_PRIOR_EARLY_BOOST = 1.20
USER_FORMAL_ACTION_PRIOR_GUARD_BOOST = 0.00
USER_FORMAL_ACTION_PRIOR_BC_SCALE = 0.25
USER_FORMAL_REPLAY_ACTION_PRIOR_EARLY_BOOST = 0.50
USER_FORMAL_ACTOR_COST_RAMP_START_STEPS = 0
USER_FORMAL_ACTOR_COST_RAMP_STEPS = 8000
USER_FORMAL_ACTOR_EARLY_LAGRANGE_CAP = 0.75
USER_FORMAL_ACTOR_FINAL_LAGRANGE_CAP = 2.00
USER_FORMAL_ACTOR_GUARD_LAGRANGE_CAP = 0.25
USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR = True
USER_FORMAL_ADAPTIVE_ACTION_ENVELOPE = False
USER_FREEZE_LATENT_DURING_FORMAL_RL = False
USER_FORMAL_ACTOR_UPDATE_START_STEPS = 0
USER_FORMAL_ACTOR_UPDATE_INTERVAL = 1
USER_FORMAL_CRITIC_UPDATE_INTERVAL = 1
USER_FORMAL_LATENT_UPDATE_INTERVAL = 1
USER_FORMAL_POLICY_LOG_STD_RESET = -1.00
USER_FORMAL_POLICY_MEAN_RESET = (0.55, 0.00)
USER_FORMAL_ACTOR_Q_LOSS_START_SCALE = 0.35
USER_FORMAL_ACTOR_Q_LOSS_RAMP_STEPS = 12000
USER_FORMAL_ACTOR_HEALTH_GUARD_ENABLED = False
USER_FORMAL_ACTOR_HEALTH_GUARD_WINDOW = 256
USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_SAMPLES = 96
USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_ACTOR_UPDATES = 8
USER_FORMAL_ACTOR_HEALTH_GUARD_BAD_TERMINAL_RATE = 0.85
USER_FORMAL_ACTOR_HEALTH_GUARD_SATURATED_ACTION_RATE = 0.45
USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_BAD_TERMINAL_RATE = 0.90
USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_TURN_RATE = 0.68
USER_FORMAL_ACTOR_HEALTH_GUARD_HIGH_THROTTLE_TURN_RATE = 0.60
USER_FORMAL_ACTOR_HEALTH_GUARD_COOLDOWN_SAC_STEPS = 1280
USER_FORMAL_ACTOR_HEALTH_GUARD_RECOVERY_UPDATE_BAD_RATE_LIMIT = 1.00
USER_FORMAL_CSV_FLUSH_ROWS = 256
USER_FORMAL_RESOURCE_MONITOR_INTERVAL_SECONDS = 5.0
USER_FORMAL_FAILURE_WARNING_INTERVAL_ENV_STEPS = 1000
USER_FORMAL_FAILURE_RECOVERY_ENABLED = True
USER_FORMAL_FAILURE_RECOVERY_MIN_EPISODES = 6
USER_FORMAL_FAILURE_RECOVERY_BAD_RATE_THRESHOLD = 0.90
USER_FORMAL_FAILURE_RECOVERY_MEDIAN_LENGTH_THRESHOLD = 80.0
USER_FORMAL_FAILURE_RECOVERY_COOLDOWN_ENV_STEPS = 4000
USER_FORMAL_FAILURE_RECOVERY_Q_LOSS_MULTIPLIER = 0.10
USER_FORMAL_FAILURE_RECOVERY_STEER_LIMIT_MULTIPLIER = 1.00
USER_FORMAL_FAILURE_RECOVERY_ACCEL_LIMIT_MULTIPLIER = 1.00
USER_FORMAL_FAILURE_RECOVERY_RESTORE_ACTOR = True
USER_FORMAL_LOW_PROGRESS_MIN_ACCEL = 0.00
USER_FORMAL_LOW_PROGRESS_SPEED_THRESHOLD_MPS = 0.00
USER_FORMAL_LOW_PROGRESS_PROGRESS_EPSILON_M = 0.10
USER_FORMAL_CONSOLE_PROGRESS_ONLY = True
USER_ENV_MODEL_CONSOLE_PROGRESS_ONLY = False

USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MIN = 0.80
USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MAX = 0.95
USER_FORMAL_ENVMODEL_STEER_LIMIT_QUANTILE = 0.95
USER_FORMAL_ENVMODEL_STEER_LIMIT_MIN = 0.48
USER_FORMAL_ENVMODEL_STEER_LIMIT_MAX = 0.58

# CARLA 安装根目录：必须指向本机 CARLA 0.9.16。
USER_CARLA_ROOT = "/home/li/桌面/CARLA_0.9.16"

# envmodel 契约版本：正式 RL 只接受匹配该 schema 的环境模型契约。
USER_ENV_MODEL_CONTRACT_SCHEMA_VERSION = 44

# 是否允许旧版 envmodel 契约：False 表示旧契约直接报错，避免静默不一致。
USER_ALLOW_LEGACY_ENV_MODEL_CONTRACT = False

# ------------------------------------------------------------------------------
# 下载目录车辆速度基线参数
# ------------------------------------------------------------------------------
# 速度匹配口径：下载目录速度监督按 km/h 数值记录，本项目内部统一使用 m/s。
USER_DOWNLOAD_SPEED_MATCH_MODE = "physical_equivalent_mps"

# 速度单位换算：下载目录 km/h -> 本项目 m/s。
USER_KMH_TO_MPS = 1.0 / 3.6

# ego 目标速度原始值：参考项目 desired_speed=20m/s，等效为 72km/h。
USER_DOWNLOAD_EGO_DESIRED_SPEED_KMH = 72.0

# 超速 cost 阈值原始值：参考项目 desired_speed + 1m/s，等效为 75.6km/h。
USER_DOWNLOAD_EGO_COST_SPEED_LIMIT_KMH = 75.6

# 下载目录 NPC 速度策略：使用 Traffic Manager 默认速度，不调用单车 set_desired_speed。
USER_DOWNLOAD_NPC_SPEED_POLICY = "traffic_manager_default_speed"

# 下载目录 NPC 速度差百分比：未显式设置额外提速或降速，等价为 0。
USER_DOWNLOAD_NPC_TM_SPEED_DIFFERENCE = 0.0

# 下载目录 NPC 绝对目标速度：None 表示不覆盖 Traffic Manager 默认速度。
USER_DOWNLOAD_NPC_TM_TARGET_SPEED_MPS = None

# 下载目录 NPC 忽略红灯比例：生成 NPC 后设置 80%。
USER_DOWNLOAD_NPC_TM_IGNORE_LIGHTS_PERCENTAGE = 80.0

# 下载目录 Traffic Manager 全局跟车距离：2.0m。
USER_DOWNLOAD_NPC_TM_DISTANCE_M = 2.0

# ------------------------------------------------------------------------------
# NPC 车辆与 Traffic Manager 参数
# ------------------------------------------------------------------------------
# 交通流参数：按下载目录基线对齐。
# NPC 目标车辆数：不包含 ego 车，影响环境交通密度。
USER_NPC_VEHICLES = 8

# NPC 最少成功生成数：保持交通交互，同时降低 reset 和同步仿真开销。
USER_MINIMUM_SPAWNED_NPC_VEHICLES = min(8, USER_NPC_VEHICLES)

# NPC 生成模式：使用 base1 规则保持与下载目录的随机生成行为一致。
USER_NPC_SPAWN_MODE = "base1"

# base1 模式优先生成半径：下载目录优先在 ego 起点 100m 内生成 NPC。
USER_NPC_BASE1_SPAWN_RADIUS_M = 100.0

# NPC 起点排除半径：短路线小样本训练需要排除起步近场冲突车。
USER_NPC_SPAWN_EXCLUSION_RADIUS = 12.0

# 是否每个 episode 随机 Traffic Manager 种子：True 避免同一批 NPC 固定堵死。
USER_NPC_RANDOMIZE_EACH_EPISODE = True

# Traffic Manager 固定随机种子：USER_NPC_RANDOMIZE_EACH_EPISODE=False 时生效。
USER_TM_RANDOM_SEED = 0

# NPC 跟车距离：环岛车辆比下载目录更集中，采集阶段需要更大安全间隔避免短回合碰撞。
USER_TM_DISTANCE = 8.0

# NPC 是否在 Traffic Manager 中启用 dormant respawn，对齐下载目录。
USER_TM_RESPAWN_DORMANT_VEHICLES = True

# 是否启用 Traffic Manager 混合物理：True 可减少远处车辆物理开销。
USER_TM_HYBRID_PHYSICS = True

# 混合物理半径：启用混合物理时，ego 周围该半径内保留完整物理，单位米。
USER_TM_HYBRID_RADIUS = 45.0

# NPC 速度差百分比：对齐下载目录默认速度，避免 NPC 过快追尾 ego 采集车。
USER_TM_SPEED_DIFFERENCE = USER_DOWNLOAD_NPC_TM_SPEED_DIFFERENCE

# 正式 RL 默认 NPC 绝对目标速度：None 表示不在基础配置中强制覆盖 NPC 速度。
USER_FORMAL_RL_NPC_TARGET_SPEED_MPS = USER_DOWNLOAD_NPC_TM_TARGET_SPEED_MPS

# 是否禁止 NPC 自动变道：环岛小样本采集禁用横向穿插，减少短回合碰撞。
USER_TM_DISABLE_AUTO_LANE_CHANGE = True

# NPC 忽略红灯比例：对齐下载目录，保持流动同时降低环岛极端穿插。
USER_TM_NPC_IGNORE_LIGHTS_PERCENTAGE = USER_DOWNLOAD_NPC_TM_IGNORE_LIGHTS_PERCENTAGE

# NPC 忽略交通标志比例：同红灯，减少环岛固定堵塞。
USER_TM_NPC_IGNORE_SIGNS_PERCENTAGE = 100.0

# NPC 路线生成基础间距，单位米。
USER_NPC_ROUTE_SPAWN_SPACING_M = 6.0

# NPC 环岛高密度生成间距，单位米。
USER_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M = 2.0

# NPC 环岛中高密度生成间距，单位米。
USER_NPC_ROUNDABOUT_MEDIUM_SPAWN_SPACING_M = 3.0

# NPC 环岛中密度生成间距，单位米。
USER_NPC_ROUNDABOUT_SPARSE_SPAWN_SPACING_M = 4.0

# NPC 环岛高密度车辆数阈值。
USER_NPC_ROUNDABOUT_DENSE_THRESHOLD = 90

# NPC 环岛中高密度车辆数阈值。
USER_NPC_ROUNDABOUT_MEDIUM_THRESHOLD = 60

# NPC 环岛中密度车辆数阈值。
USER_NPC_ROUNDABOUT_SPARSE_THRESHOLD = 40

# NPC 环岛内外半径与补充半径，单位米。
USER_NPC_ROUNDABOUT_INNER_RADIUS_M = 20.0
USER_NPC_ROUNDABOUT_OUTER_RADIUS_M = 55.0
USER_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M = 65.0

# NPC 环岛候选点角度桶数量。
USER_NPC_ROUNDABOUT_ANGLE_BINS = 16

# NPC 地图路线生成半径，单位米。
USER_NPC_MAP_ROUTE_RADIUS_M = 25.0

# NPC 是否避开 ego 全局路线生成：避免环境采集 PID 在短路线内反复撞上初始冲突车。
USER_NPC_ROUTE_KEEP_CLEAR_ENABLED = True

# NPC 避开 ego 全局路线的半径，单位米；只影响 spawn 候选，不限制 RL 动作。
USER_NPC_ROUTE_KEEP_CLEAR_RADIUS_M = 12.0

# ------------------------------------------------------------------------------
# Ego 速度、正式 RL 控制与安全包络参数
# ------------------------------------------------------------------------------
# Ego/PID 目标速度从下载速度契约换算为 m/s。
USER_FORMAL_RL_EGO_TARGET_SPEED_MPS = (
    USER_DOWNLOAD_EGO_DESIRED_SPEED_KMH * USER_KMH_TO_MPS
)

# Ego 最大允许速度接管：0 表示正式 RL 不做额外速度动作接管。
USER_FORMAL_RL_EGO_MAX_ALLOWED_SPEED_MPS = 0.0

# 下载目录超速 cost 余量由 cost 速度阈值和目标速度契约相减得到。
USER_COST_FAST_SPEED_MARGIN_MPS = (
    USER_DOWNLOAD_EGO_COST_SPEED_LIMIT_KMH - USER_DOWNLOAD_EGO_DESIRED_SPEED_KMH
) * USER_KMH_TO_MPS

# cost 速度阈值从下载目录超速阈值契约换算为 m/s。
USER_FORMAL_RL_COST_DESIRED_SPEED_MPS = (
    USER_DOWNLOAD_EGO_COST_SPEED_LIMIT_KMH * USER_KMH_TO_MPS
)

# 正式 RL actor-only 控制：参考项目原始执行范围为 [-0.5, 0.5]。
USER_FORMAL_MAX_STEER = 0.50

# 正式 RL 单步最大转向变化：不额外限制 actor 输出变化。
USER_FORMAL_MAX_STEER_CONTROL_DELTA = 1.00

# 是否禁用 anti-stall 强制油门：True 表示正式 RL 不替 actor 强行补油。
USER_FORMAL_RL_DISABLE_ANTI_STALL = False

# 是否启用正式 RL 超速物理限幅：actor 仍直接输出动作，只在执行层防止速度异常。
USER_FORMAL_SPEED_LIMIT_CONTROL_ENABLED = False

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
USER_FORMAL_STEER_SATURATION_THROTTLE_CAP = 1.00

# 只保留物理边界和最高速度刹车；不替 actor 选择路线或油门。
# 控制平滑系数：下载目录没有额外平滑，直接关闭。
USER_CONTROL_SMOOTHING_ALPHA = 0.0

# 单步最大加速度变化：保留宽松边界，避免与下载目录的直接控制冲突。
USER_MAX_ACCEL_DELTA = 1.0

# 单步最大转向变化：保留宽松边界。
USER_MAX_STEER_DELTA = 1.0

# 单步最大转向控制变化：控制层额外转向变化边界。
USER_MAX_STEER_CONTROL_DELTA = 1.0

# 单步最大油门变化：保留宽松边界。
USER_MAX_THROTTLE_DELTA = 1.0

# 单步最大刹车变化：保留宽松边界。
USER_MAX_BRAKE_DELTA = 1.0

# 刹车死区：下载目录未使用额外死区，保持 0。
USER_FORMAL_BRAKE_DEADBAND = 0.0

# 最大刹车值：对齐下载目录 PID 控制器默认值。
USER_FORMAL_MAX_BRAKE = 0.3

# 最低 ego 速度控制：正式 RL 禁用 anti-stall；采集阶段用它避免原地卡死。
USER_FORMAL_MIN_EGO_SPEED = 0.85

# anti-stall 速度控制：正式 RL 禁用 anti-stall；采集阶段用它起步补油。
USER_FORMAL_ANTI_STALL_SPEED = 0.45

# 最小移动油门控制：采集阶段低速补油。
USER_FORMAL_MIN_MOVING_THROTTLE = 0.30

# anti-stall 油门控制：采集阶段防止路中间停住。
USER_FORMAL_ANTI_STALL_THROTTLE = 0.42

# reset 初始速度：下载目录不注入初速度，0 表示不调用速度写入。
USER_RESET_START_SPEED = 0.0

# Ego 连续动作范围：加速度单位 m/s^2，转向为 CARLA steer 归一化值。
USER_CONTINUOUS_ACCEL_RANGE = [-3.0, 3.0]
USER_CONTINUOUS_STEER_RANGE = [-0.5, 0.5]

# replay 中动作的来源：记录最终实际执行动作，正式 RL 必须与 envmodel 一致。
USER_REPLAY_ACTION_SOURCE = "normalized_mean_executed_action_over_action_repeat"

# PID 参数：速度单位已统一为 m/s，纵向增益按下载目录旧速度接口等效换算。
USER_PID_LATERAL_CITY_ARGS = {
    "K_P": 0.58,
    "K_D": 0.02,
    "K_I": 0.5,
    "dt": 0.1,
}
USER_PID_LONGITUDINAL_CITY_ARGS = {
    "K_P": 0.54,
    "K_D": 0.18,
    "K_I": 0.252,
    "dt": 0.1,
}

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
# 终止规则：envmodel 采集和正式 RL 共用同一份边界终止契约。
# 离开可驾驶道路、偏离全局规划路线立即终止；实线触碰只记 cost/日志。
USER_FORMAL_TERMINATE_ON_OFFROAD = True
USER_FORMAL_TERMINATE_ON_SOLID_OR_OFFROAD = False
USER_FORMAL_TERMINATE_ON_ROUTE_DEVIATION = True

# 车轮实线/边界终止宽限步数：当前关闭实线终止，仅保留该字段参与契约校验。
USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS = 0

# 离路终止宽限步数：0 表示同一 env step 立即 done。
USER_OFFROAD_TERMINAL_GRACE_STEPS = 0

# 是否启用离路终止：True 表示车辆离开道路即终止。
USER_TERMINATE_ON_OFFROAD = True

# 是否启用路线偏离终止：True 表示偏离参考路线过远会终止。
USER_TERMINATE_ON_ROUTE_DEVIATION = True

# 路线偏离终止距离阈值：超过该距离立即终止当前回合，单位米。
USER_ROUTE_DEVIATION_TERMINAL_DISTANCE_M = 6.0

# 路线偏离终止宽限步数：0 表示超过阈值的同一个 env step 立即 done。
USER_ROUTE_DEVIATION_GRACE_STEPS = 0

# 怠速卡住终止宽限步数：连续低速/无进展达到该步数后终止。
USER_FORMAL_IDLE_STUCK_GRACE_STEPS = 96

# 卡住速度阈值：低于该速度并且路线进展不足时计入卡住，单位 m/s。
USER_STUCK_SPEED_THRESHOLD_MPS = 1.20

# 卡住进展阈值：单步路线进展不超过该值时视为无明显进展，单位米。
USER_STUCK_PROGRESS_EPSILON_M = 0.06

# 前方堵塞卡住终止宽限步数：紧急堵塞连续达到该步数后终止。
USER_FORMAL_EMERGENCY_BLOCKED_GRACE_STEPS = 24

# ------------------------------------------------------------------------------
# envmodel 采集阶段 route-guided 探索参数
# ------------------------------------------------------------------------------
# route-guided PID 只允许在 envmodel collection 阶段使用。
# envmodel 采集是否使用 route-guided PID：True 表示采集阶段用规则车采数据。
USER_ROUTE_GUIDED_COLLECTION = True

# route-guided 前视 waypoint 数：影响规则控制看多远。
USER_ROUTE_GUIDED_LOOKAHEAD = 8

# route-guided 目标距离：选择前方目标点的距离，单位米。
USER_ROUTE_GUIDED_TARGET_DISTANCE = 10.0

# route-guided 重规划间隔：每隔多少步重新规划局部路线。
USER_ROUTE_GUIDED_REPLAN_INTERVAL = 5

# route-guided 重规划距离阈值：偏离目标超过该距离时重规划，单位米。
USER_ROUTE_GUIDED_REPLAN_DISTANCE = 2.0

# route-guided 最大转向：限制采集阶段 PID 转向幅度。
USER_ROUTE_GUIDED_MAX_STEER = 0.50

# route-guided 起步最小油门：采集阶段低速时强制给油，防止路中间停住。
USER_ROUTE_GUIDED_MIN_START_THROTTLE = 0.42

# route-guided reset 预热 tick：reset 后等待控制稳定的物理 tick 数。
USER_ROUTE_GUIDED_RESET_WARMUP_TICKS = 6

# formal reset warmup 首帧速度上限：匹配 envmodel 首帧低速分布，正式 step 中再由 actor 加速。
USER_FORMAL_ENVMODEL_RESET_SPEED_CAP_MPS = 2.20

# route-guided 严格控制：False 表示采集用路线动作引导，但不覆盖随机探索动作。
USER_ROUTE_GUIDED_STRICT_CONTROL = False

# 是否强制 route-guided PID：False 表示只在采集阶段按需要使用。
USER_FORCE_ROUTE_GUIDED_PID_CONTROL = False

# 路线参考是否固定为 start 到 destination：True 表示按配置路线采集。
USER_ROUTE_REFERENCE_START_TO_DESTINATION = True

# 采集阶段是否给 PID 动作加噪声：True 表示沿全局路线保留小幅探索动作。
USER_COLLECTION_PID_NOISE = True

# 采集阶段转向噪声标准差：限制 ego 随机横摆，防止采集时冲出路线。
USER_COLLECTION_STEER_NOISE_STD = 0.025

# 采集阶段加速度噪声标准差：限制随机刹停。
USER_COLLECTION_ACCEL_NOISE_STD = 0.04

# 采集噪声衰减步数：0 表示全采集阶段保持大探索。
USER_COLLECTION_NOISE_DECAY_STEPS = 0

# 采集阶段是否使用均匀噪声：True 表示用有界扰动覆盖动作范围。
USER_COLLECTION_USE_UNIFORM_NOISE = True

# 采集阶段油门/刹车控制噪声幅度：从 train_env_model.py 迁入，统一在本文件修改。
USER_COLLECTION_ACCEL_NOISE_UNIFORM = 0.03

# 采集阶段转向控制噪声幅度：从 train_env_model.py 迁入，统一在本文件修改。
USER_COLLECTION_STEER_NOISE_UNIFORM = 0.03

# 采集阶段路线偏差安全护栏，单位米，超过后暂时减小探索噪声。
USER_COLLECTION_ROUTE_GUARD_DISTANCE_M = 1.5

# 采集阶段航向误差安全护栏，单位弧度，超过后暂时减小探索噪声。
USER_COLLECTION_ROUTE_GUARD_YAW_RAD = 0.45

# 采集课程：保留 route-guided 主分布，同时加入 actor-like 随机覆盖。
USER_COLLECTION_ROUTE_MIX_START = 0.75
USER_COLLECTION_ROUTE_MIX_END = 1.00
USER_COLLECTION_ROUTE_MIX_WARMUP_STEPS = USER_ENV_MODEL_INITIAL_COLLECTION_STEPS

# 采集三阶段比例：早期/中期覆盖 actor 动作空间，末期 strict route 保证路线覆盖。
# 真实步数由 train_env_model.py 的 USER_INITIAL_COLLECTION_STEPS 自动计算。
USER_COLLECTION_EXPLORE_FRACTION = 0.08
USER_COLLECTION_MIXED_FRACTION = 0.22
USER_COLLECTION_STRICT_ROUTE_FRACTION = 0.70

# 采集纯随机起步比例：少量覆盖原始动作空间，随后转入 route/random 混合。
USER_COLLECTION_PURE_RANDOM_FRACTION = 0.02

# 采集动作噪声：前期大探索，后期收敛到小扰动。
USER_COLLECTION_ACTION_NOISE_START = 0.10
USER_COLLECTION_ACTION_NOISE_END = 0.02

# 采集随机 burst：前期提高动作随机性，后期衰减为 0。
USER_COLLECTION_RANDOM_BURST_PROB_START = 0.02
USER_COLLECTION_RANDOM_BURST_PROB_END = 0.00

# 路线安全窗：只在偏离、偏航、低速都安全时放大局部随机探索。
USER_COLLECTION_SAFE_RANDOM_DEVIATION_M = 2.00
USER_COLLECTION_SAFE_RANDOM_YAW_RAD = 0.75
USER_COLLECTION_SAFE_RANDOM_MIN_SPEED_MPS = 1.00
USER_COLLECTION_SAFE_RANDOM_STEER_LIMIT = 0.25
USER_COLLECTION_SAFE_ACTION_NOISE_START = 0.08
USER_COLLECTION_SAFE_RANDOM_BURST_PROB_START = 0.02

# 采集末期是否强制执行 route-guided PID：True 表示末期忽略随机动作，保证完整路线采集。
USER_COLLECTION_STRICT_ROUTE_ENABLED = True

# 采集进度达到该比例后进入末期强制路线阶段；由末期 strict route 比例自动推导。
USER_COLLECTION_STRICT_ROUTE_START_FRACTION = (
    1.0 - USER_COLLECTION_STRICT_ROUTE_FRACTION
)

# 是否要求 strict route 阶段至少完整覆盖一次起点到终点。
USER_COLLECTION_ROUTE_COVERAGE_REQUIRED = True

# 覆盖不足时不额外延长采集；失败直接报错，保持 train_env_model.py 步数为硬上限。
USER_COLLECTION_ROUTE_COVERAGE_MAX_EXTRA_FRACTION = 0.00

# 覆盖不足时额外 strict route 采集最少步数；固定 0，避免 1000 显示/扩展为 2000。
USER_COLLECTION_ROUTE_COVERAGE_MIN_EXTRA_STEPS = 0

# 采集偏离恢复距离阈值：偏离全局路线超过该距离时临时 route PID 接管，单位米。
USER_COLLECTION_RECOVERY_ROUTE_DEVIATION_M = 1.50

# 采集偏航恢复阈值：车头方向偏离路线超过该角度时临时 route PID 接管，单位弧度。
USER_COLLECTION_RECOVERY_YAW_RAD = 0.45

# 采集低速恢复阈值：低于该速度且路线进展不足时认为可能停滞，单位 m/s。
USER_COLLECTION_RECOVERY_MIN_SPEED_MPS = 1.20

# 采集停滞进展阈值：单步路线进展小于该值且低速时计入停滞，单位米。
USER_COLLECTION_RECOVERY_PROGRESS_EPSILON_M = 0.06

# 采集停滞恢复宽限步数：连续低速无进展超过该值后 route PID 接管；0 表示立即接管。
USER_COLLECTION_RECOVERY_GRACE_STEPS = 0

# 采集恢复锁存步数：触发偏离/偏航/低速后，连续若干步使用 route PID 恢复。
USER_COLLECTION_RECOVERY_LATCH_STEPS = 24

# 采集恢复期最小油门：防止 PID 接管时车辆仍停在路中间。
USER_COLLECTION_RECOVERY_THROTTLE_FLOOR = 0.50

# 采集卡停终止宽限步数：连续低速无路线进展超过该值后终止本回合并写 collection_stalled；只在采集阶段生效。
USER_COLLECTION_STALLED_TERMINAL_GRACE_STEPS = 40

# 采集低速时是否抑制随机刹车：True 表示低速随机刹车不会让 ego 持续停在路中间。
USER_COLLECTION_SUPPRESS_RANDOM_BRAKE_WHEN_SLOW = True

# 采集低速防停最小油门：随机动作导致低速刹停时至少给到该油门。
USER_COLLECTION_MIN_THROTTLE_WHEN_SLOW = 0.50

# 采集随机动作允许的最小归一化加速度：限制随机动作直接打成强刹车。
USER_COLLECTION_MIN_NORMALIZED_ACCEL = 0.00

# 采集低速时随机动作允许的最小归一化加速度：低速阶段更强制向前恢复。
USER_COLLECTION_LOW_SPEED_MIN_NORMALIZED_ACCEL = 0.10

# 采集随机动作转向上限：只限制随机分量，不限制 strict route PID。
USER_COLLECTION_RANDOM_STEER_LIMIT = 0.25

# 采集 actor 动作刹车上限：非障碍场景只允许轻刹。
USER_COLLECTION_ACTION_BRAKE_CAP = 0.18

# 采集 PID 噪声额外刹车上限：保留原 PID 障碍刹车，不允许噪声制造强刹。
USER_COLLECTION_PID_NOISE_BRAKE_CAP = 0.18

# ------------------------------------------------------------------------------
# 调试路线显示参数
# ------------------------------------------------------------------------------
# 是否绘制全局路线蓝线：True 会在 CARLA 世界中画调试路线。
USER_DRAW_GLOBAL_ROUTE_BLUE_LINE = False

# 全局路线蓝线存在时间：单位秒。
USER_GLOBAL_ROUTE_BLUE_LINE_LIFE_TIME = 1.0

# 全局路线蓝线宽度：CARLA 调试线粗细。
USER_GLOBAL_ROUTE_BLUE_LINE_THICKNESS = 0.15

# ------------------------------------------------------------------------------
# reward / cost 契约参数
# ------------------------------------------------------------------------------
USER_DOWNLOAD_SUPERVISION_REWARD_COST = False  # 使用单一 dense total reward。
USER_REWARD_WAYPOINT_UPDATE = 1.00
USER_REWARD_STEP = -0.20
USER_REWARD_ROUTE_PROGRESS_WEIGHT = 12.00
USER_REWARD_LANE_CENTER_WEIGHT = 1.50
USER_REWARD_LANE_CENTER_WIDTH_FRACTION = 0.5
USER_REWARD_YAW_ALIGN_WEIGHT = 1.25
USER_REWARD_YAW_ALIGN_LIMIT = 0.45
USER_REWARD_CLEARANCE_ALIVE_WEIGHT = 0.20
USER_REWARD_CLEARANCE_DISTANCE_M = 12.0
USER_REWARD_NO_PROGRESS_STALL_WEIGHT = 6.00
USER_REWARD_NO_PROGRESS_POSITIVE_SCALE = 0.20
USER_REWARD_GOAL_SUCCESS = 180.0
USER_DENSE_REWARD_CLIP_LOW = -20.0
USER_DENSE_REWARD_CLIP_HIGH = 40.0
USER_COST_TRAINING_ENABLED = True
USER_TOTAL_REWARD_COST_PENALTY_WEIGHT = 0.25
USER_TOTAL_REWARD_COST_CLIP = 120.0
USER_TOTAL_REWARD_CLIP_LOW = -150.0
USER_TOTAL_REWARD_CLIP_HIGH = 220.0
USER_TOTAL_REWARD_EMA_WINDOW = 50
USER_COST_COLLISION_VALUE = 120.0
USER_COST_OUT_VALUE = 8.0
USER_COST_OUT_LANE_WIDTH_MULTIPLIER = 1.5  # 车道宽度越界倍率。
USER_COST_FAST_VALUE = 10.0
USER_COST_SPEED_GAIN = 1.0
USER_COST_LAT_VALUE = 1.0
USER_COST_LAT_GAIN = 0.10
USER_COST_LAT_ACCEL_THRESHOLD = 4.0  # 横向加速度阈值。
USER_COST_STEER_VALUE = 0.5
USER_COST_STEER_SQUARED_THRESHOLD = 0.36  # 大转向早期惩罚阈值。
USER_COST_TERMINAL_OUT_VALUE = 80.0
USER_COST_TIMEOUT_VALUE = 5.0
USER_COST_BOUNDARY_WARNING_VALUE = 3.0
USER_COST_ROUTE_TRACKING_MAX = 8.0
USER_COST_ROUTE_TRACKING_GAIN = 1.2
USER_COST_ROUTE_TRACKING_MARGIN_M = 0.35
USER_COST_LANE_MARGIN_MAX = 2.0
USER_COST_LANE_MARGIN_WIDTH_FRACTION = 0.5
USER_COST_YAW_ERROR_MAX = 3.0
USER_COST_YAW_ERROR_GAIN = 2.0
USER_COST_YAW_ERROR_THRESHOLD_RAD = 0.10
USER_COST_NEAR_COLLISION_BASE = 1.0
USER_COST_NEAR_COLLISION_GAIN = 4.0
USER_COST_NEAR_COLLISION_MAX = 8.0
USER_COST_NEAR_COLLISION_DISTANCE_M = 10.0
USER_COST_NEAR_COLLISION_TTC_S = 3.0
USER_COST_ACTION_SMOOTH_MAX = 1.5
USER_COST_ACTION_SMOOTH_DELTA_ACCEL_GAIN = 0.03
USER_COST_ACTION_SMOOTH_DELTA_STEER_GAIN = 0.20
USER_COST_ACTION_SMOOTH_STEER_GAIN = 0.20
USER_COST_STUCK_TERMINAL_VALUE = 12.0
USER_DESTINATION_SUCCESS_DISTANCE_M = 5.0  # 到达终点判定距离，单位米。
USER_SOLID_LANE_MARKING_TYPES = [
    "Solid",
    "SolidSolid",
    "SolidBroken",
    "BrokenSolid",
    "Curb",
    "Grass",
]  # 视为实线/边界的 CARLA 车道标记类型。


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
    "town": USER_TOWN,  # CARLA 地图名称。
    "dt": USER_ENV_DT,  # 仿真时间步长，单位秒。
    "continuous_accel_range": list(USER_CONTINUOUS_ACCEL_RANGE),  # 连续加速度动作范围。
    "continuous_steer_range": list(USER_CONTINUOUS_STEER_RANGE),  # 连续转向动作范围。
    "env_model_contract_schema_version": USER_ENV_MODEL_CONTRACT_SCHEMA_VERSION,
    "replay_action_source": USER_REPLAY_ACTION_SOURCE,  # replay 动作来源契约。
    "ego_vehicle_filter": USER_EGO_VEHICLE_FILTER,  # ego 车辆蓝图库过滤器。
    "port": USER_CARLA_PORT,  # CARLA RPC 端口。
    "env_mode": USER_ENV_MODE,  # 默认环境模式。
    "max_time_episode": USER_MAX_EPISODE_STEPS,  # 每回合最大高层步数。
    "max_past_step": USER_MAX_PAST_STEP,  # 历史观测步数。
    "desired_speed": USER_FORMAL_RL_EGO_TARGET_SPEED_MPS,  # ego 目标速度：下载速度契约换算为 m/s。
    "max_ego_spawn_times": USER_MAX_EGO_SPAWN_TIMES,  # ego 生成最大重试次数。
    "spectator": USER_ENABLE_SPECTATOR,  # 是否启用 spectator 视角。
    "obs_size": USER_OBS_SIZE,  # BEV/观测原始尺寸。
    "grid_size": list(USER_GRID_SIZE),  # BEV 网格尺寸。
    "obs_range": USER_OBS_RANGE_M,  # 观测范围，单位米。
    "d_behind": USER_D_BEHIND_M,  # ego 后方观测距离，单位米。
    "distances_from_start": USER_DISTANCES_FROM_START_M,  # 起点前方参考距离，单位米。
    "start": list(USER_EGO_START),  # 默认 ego 起点：固定为顶部唯一配置。
    "destination": list(USER_EGO_DESTINATION),  # 默认 ego 终点：固定为顶部唯一配置。
    "align_start_yaw_to_road": USER_ALIGN_START_YAW_TO_ROAD,
    "formal_align_start_yaw_to_road": USER_ALIGN_START_YAW_TO_ROAD,
    "download_supervision_reward_cost": USER_DOWNLOAD_SUPERVISION_REWARD_COST,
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


def _shared_runtime_training_contract():
    return {
        "seed": USER_SLAC_SEED,
        "num_sequences": USER_SLAC_NUM_SEQUENCES,
        "gamma_c": USER_SLAC_GAMMA_C,
        "buffer_size": USER_SLAC_BUFFER_SIZE,
        "feature_dim": USER_SLAC_FEATURE_DIM,
        "z1_dim": USER_SLAC_Z1_DIM,
        "z2_dim": USER_SLAC_Z2_DIM,
        "hidden_units": tuple(USER_SLAC_HIDDEN_UNITS),
        "batch_size_latent": USER_SLAC_BATCH_SIZE_LATENT,
        "batch_size_sac": USER_SLAC_BATCH_SIZE_SAC,
        "lr_sac": USER_SLAC_LR_SAC,
        "formal_actor_lr_scale": USER_SLAC_FORMAL_ACTOR_LR_SCALE,
        "lr_latent": USER_SLAC_LR_LATENT,
        "start_alpha": USER_SLAC_START_ALPHA,
        "start_lagrange": USER_SLAC_START_LAGRANGE,
        "lr_lagrange": USER_SLAC_LR_LAGRANGE,
        "budget": USER_SLAC_BUDGET,
        "grad_clip_norm": USER_SLAC_GRAD_CLIP_NORM,
        "tau": USER_SLAC_TAU,
        "train_steps_per_iter": USER_SLAC_TRAIN_STEPS_PER_ITER,
        "env_steps_per_train_step": USER_SLAC_ENV_STEPS_PER_TRAIN_STEP,
        "formal_actor_update_start_steps": USER_FORMAL_ACTOR_UPDATE_START_STEPS,
        "formal_actor_update_interval": USER_FORMAL_ACTOR_UPDATE_INTERVAL,
        "formal_critic_update_interval": USER_FORMAL_CRITIC_UPDATE_INTERVAL,
        "formal_latent_update_interval": USER_FORMAL_LATENT_UPDATE_INTERVAL,
        "formal_actor_q_loss_start_scale": USER_FORMAL_ACTOR_Q_LOSS_START_SCALE,
        "formal_actor_q_loss_ramp_steps": USER_FORMAL_ACTOR_Q_LOSS_RAMP_STEPS,
        "formal_action_warmup_steps": USER_FORMAL_ACTION_WARMUP_STEPS,
        "formal_initial_steer_limit": USER_FORMAL_INITIAL_STEER_LIMIT,
        "formal_steer_limit": USER_FORMAL_STEER_LIMIT,
        "formal_steer_throttle_threshold": USER_FORMAL_STEER_THROTTLE_THRESHOLD,
        "formal_steer_throttle_cap": USER_FORMAL_STEER_THROTTLE_CAP,
        "formal_min_start_accel": USER_FORMAL_MIN_START_ACCEL,
        "formal_min_start_accel_steps": USER_FORMAL_MIN_START_ACCEL_STEPS,
        "formal_envmodel_accel_floor_min": USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MIN,
        "formal_envmodel_accel_floor_max": USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MAX,
        "formal_envmodel_steer_limit_quantile": (
            USER_FORMAL_ENVMODEL_STEER_LIMIT_QUANTILE
        ),
        "formal_envmodel_steer_limit_min": USER_FORMAL_ENVMODEL_STEER_LIMIT_MIN,
        "formal_envmodel_steer_limit_max": USER_FORMAL_ENVMODEL_STEER_LIMIT_MAX,
        "formal_action_prior_weight": USER_FORMAL_ACTION_PRIOR_WEIGHT,
        "formal_bc_loss_weight": USER_FORMAL_BC_LOSS_WEIGHT,
        "formal_bc_accel_loss_weight": USER_FORMAL_BC_ACCEL_LOSS_WEIGHT,
        "formal_bc_steer_loss_weight": USER_FORMAL_BC_STEER_LOSS_WEIGHT,
        "formal_bc_quality_weight_enabled": USER_FORMAL_BC_QUALITY_WEIGHT_ENABLED,
        "formal_bc_quality_reward_scale": USER_FORMAL_BC_QUALITY_REWARD_SCALE,
        "formal_bc_quality_reward_bonus": USER_FORMAL_BC_QUALITY_REWARD_BONUS,
        "formal_bc_quality_cost_scale": USER_FORMAL_BC_QUALITY_COST_SCALE,
        "formal_bc_quality_min_weight": USER_FORMAL_BC_QUALITY_MIN_WEIGHT,
        "formal_bc_quality_max_weight": USER_FORMAL_BC_QUALITY_MAX_WEIGHT,
        "formal_replay_action_prior_mse_weight": (
            USER_FORMAL_REPLAY_ACTION_PRIOR_MSE_WEIGHT
        ),
        "formal_replay_action_prior_steer_weight": (
            USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_WEIGHT
        ),
        "formal_replay_action_prior_steer_center_weight": (
            USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_CENTER_WEIGHT
        ),
        "formal_action_prior_decay_start_steps": (
            USER_FORMAL_ACTION_PRIOR_DECAY_START_STEPS
        ),
        "formal_action_prior_decay_steps": USER_FORMAL_ACTION_PRIOR_DECAY_STEPS,
        "formal_action_prior_retention_floor": (
            USER_FORMAL_ACTION_PRIOR_RETENTION_FLOOR
        ),
        "formal_action_prior_early_boost": USER_FORMAL_ACTION_PRIOR_EARLY_BOOST,
        "formal_action_prior_guard_boost": USER_FORMAL_ACTION_PRIOR_GUARD_BOOST,
        "formal_action_prior_bc_scale": USER_FORMAL_ACTION_PRIOR_BC_SCALE,
        "formal_replay_action_prior_early_boost": (
            USER_FORMAL_REPLAY_ACTION_PRIOR_EARLY_BOOST
        ),
        "formal_actor_cost_ramp_start_steps": USER_FORMAL_ACTOR_COST_RAMP_START_STEPS,
        "formal_actor_cost_ramp_steps": USER_FORMAL_ACTOR_COST_RAMP_STEPS,
        "formal_actor_early_lagrange_cap": USER_FORMAL_ACTOR_EARLY_LAGRANGE_CAP,
        "formal_actor_final_lagrange_cap": USER_FORMAL_ACTOR_FINAL_LAGRANGE_CAP,
        "formal_actor_guard_lagrange_cap": USER_FORMAL_ACTOR_GUARD_LAGRANGE_CAP,
        "formal_online_replay_action_prior": USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR,
        "formal_adaptive_action_envelope": USER_FORMAL_ADAPTIVE_ACTION_ENVELOPE,
        "formal_actor_health_guard_enabled": USER_FORMAL_ACTOR_HEALTH_GUARD_ENABLED,
        "formal_actor_health_guard_window": USER_FORMAL_ACTOR_HEALTH_GUARD_WINDOW,
        "formal_actor_health_guard_min_samples": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_SAMPLES
        ),
        "formal_actor_health_guard_min_actor_updates": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_ACTOR_UPDATES
        ),
        "formal_actor_health_guard_bad_terminal_rate": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_BAD_TERMINAL_RATE
        ),
        "formal_actor_health_guard_saturated_action_rate": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_SATURATED_ACTION_RATE
        ),
        "formal_actor_health_guard_directional_bad_terminal_rate": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_BAD_TERMINAL_RATE
        ),
        "formal_actor_health_guard_directional_turn_rate": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_TURN_RATE
        ),
        "formal_actor_health_guard_high_throttle_turn_rate": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_HIGH_THROTTLE_TURN_RATE
        ),
        "formal_actor_health_guard_cooldown_sac_steps": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_COOLDOWN_SAC_STEPS
        ),
        "formal_actor_health_guard_recovery_update_bad_rate_limit": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_RECOVERY_UPDATE_BAD_RATE_LIMIT
        ),
        "formal_policy_log_std_reset": USER_FORMAL_POLICY_LOG_STD_RESET,
        "formal_policy_mean_reset": (
            None
            if USER_FORMAL_POLICY_MEAN_RESET is None
            else tuple(USER_FORMAL_POLICY_MEAN_RESET)
        ),
    }


def make_env_model_runtime_config():
    runtime = {
        "output_root": USER_ENV_MODEL_DIR,
        "runtime_log_root": USER_ENV_MODEL_RUNTIME_LOG_ROOT,
        "run_name": USER_ENV_MODEL_RUN_NAME,
        "initial_collection_steps": USER_ENV_MODEL_INITIAL_COLLECTION_STEPS,
        "initial_learning_steps": USER_ENV_MODEL_INITIAL_LEARNING_STEPS,
        "num_steps": (
            USER_ENV_MODEL_INITIAL_COLLECTION_STEPS
            + USER_ENV_MODEL_INITIAL_LEARNING_STEPS
        ),
        "eval_interval": USER_ENV_MODEL_EVAL_INTERVAL,
        "record_interval": USER_RECORD_INTERVAL,
        "num_eval_episodes": USER_ENV_MODEL_NUM_EVAL_EPISODES,
        "checkpoint_interval": USER_ENV_MODEL_CHECKPOINT_INTERVAL,
        "checkpoint_keep": USER_CHECKPOINT_KEEP,
        "export_tensorboard_images": USER_EXPORT_TENSORBOARD_IMAGES,
        "tensorboard_image_format": USER_TENSORBOARD_IMAGE_FORMAT,
        "tensorboard_image_dir_name": USER_TENSORBOARD_IMAGE_DIR_NAME,
        "console_progress_only": USER_ENV_MODEL_CONSOLE_PROGRESS_ONLY,
    }
    runtime.update(_shared_runtime_training_contract())
    return clone_config_value(runtime)


def make_formal_rl_runtime_config():
    runtime = {
        "output_root": USER_TRAINING_OUTPUT_ROOT,
        "run_name": USER_TRAINING_RUN_NAME,
        "num_steps": USER_FORMAL_RL_NUM_STEPS,
        "formal_envmodel_reset_warmup": USER_FORMAL_ENVMODEL_RESET_WARMUP,
        "formal_initial_random_exploration_steps": (
            USER_FORMAL_INITIAL_RANDOM_EXPLORATION_STEPS
        ),
        "formal_random_min_normalized_accel": USER_FORMAL_RANDOM_MIN_NORMALIZED_ACCEL,
        "formal_random_max_normalized_accel": USER_FORMAL_RANDOM_MAX_NORMALIZED_ACCEL,
        "formal_random_steer_limit": USER_FORMAL_RANDOM_STEER_LIMIT,
        "formal_offline_warmup_updates": USER_FORMAL_OFFLINE_WARMUP_UPDATES,
        "formal_bc_warmup_updates": USER_FORMAL_BC_WARMUP_UPDATES,
        "formal_critic_warmup_updates": USER_FORMAL_CRITIC_WARMUP_UPDATES,
        "formal_action_warmup_steps": USER_FORMAL_ACTION_WARMUP_STEPS,
        "formal_initial_steer_limit": USER_FORMAL_INITIAL_STEER_LIMIT,
        "formal_steer_limit": USER_FORMAL_STEER_LIMIT,
        "formal_steer_throttle_threshold": USER_FORMAL_STEER_THROTTLE_THRESHOLD,
        "formal_steer_throttle_cap": USER_FORMAL_STEER_THROTTLE_CAP,
        "formal_min_start_accel": USER_FORMAL_MIN_START_ACCEL,
        "formal_min_start_accel_steps": USER_FORMAL_MIN_START_ACCEL_STEPS,
        "formal_action_prior_weight": USER_FORMAL_ACTION_PRIOR_WEIGHT,
        "formal_bc_loss_weight": USER_FORMAL_BC_LOSS_WEIGHT,
        "formal_bc_accel_loss_weight": USER_FORMAL_BC_ACCEL_LOSS_WEIGHT,
        "formal_bc_steer_loss_weight": USER_FORMAL_BC_STEER_LOSS_WEIGHT,
        "formal_bc_quality_weight_enabled": USER_FORMAL_BC_QUALITY_WEIGHT_ENABLED,
        "formal_bc_quality_reward_scale": USER_FORMAL_BC_QUALITY_REWARD_SCALE,
        "formal_bc_quality_reward_bonus": USER_FORMAL_BC_QUALITY_REWARD_BONUS,
        "formal_bc_quality_cost_scale": USER_FORMAL_BC_QUALITY_COST_SCALE,
        "formal_bc_quality_min_weight": USER_FORMAL_BC_QUALITY_MIN_WEIGHT,
        "formal_bc_quality_max_weight": USER_FORMAL_BC_QUALITY_MAX_WEIGHT,
        "formal_replay_action_prior_mse_weight": (
            USER_FORMAL_REPLAY_ACTION_PRIOR_MSE_WEIGHT
        ),
        "formal_replay_action_prior_steer_weight": (
            USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_WEIGHT
        ),
        "formal_replay_action_prior_steer_center_weight": (
            USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_CENTER_WEIGHT
        ),
        "formal_action_prior_decay_start_steps": (
            USER_FORMAL_ACTION_PRIOR_DECAY_START_STEPS
        ),
        "formal_action_prior_decay_steps": USER_FORMAL_ACTION_PRIOR_DECAY_STEPS,
        "formal_action_prior_retention_floor": (
            USER_FORMAL_ACTION_PRIOR_RETENTION_FLOOR
        ),
        "formal_action_prior_early_boost": USER_FORMAL_ACTION_PRIOR_EARLY_BOOST,
        "formal_action_prior_guard_boost": USER_FORMAL_ACTION_PRIOR_GUARD_BOOST,
        "formal_action_prior_bc_scale": USER_FORMAL_ACTION_PRIOR_BC_SCALE,
        "formal_replay_action_prior_early_boost": (
            USER_FORMAL_REPLAY_ACTION_PRIOR_EARLY_BOOST
        ),
        "formal_actor_cost_ramp_start_steps": USER_FORMAL_ACTOR_COST_RAMP_START_STEPS,
        "formal_actor_cost_ramp_steps": USER_FORMAL_ACTOR_COST_RAMP_STEPS,
        "formal_actor_early_lagrange_cap": USER_FORMAL_ACTOR_EARLY_LAGRANGE_CAP,
        "formal_actor_final_lagrange_cap": USER_FORMAL_ACTOR_FINAL_LAGRANGE_CAP,
        "formal_actor_guard_lagrange_cap": USER_FORMAL_ACTOR_GUARD_LAGRANGE_CAP,
        "formal_online_replay_action_prior": USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR,
        "formal_adaptive_action_envelope": USER_FORMAL_ADAPTIVE_ACTION_ENVELOPE,
        "freeze_latent_during_formal_rl": USER_FREEZE_LATENT_DURING_FORMAL_RL,
        "eval_interval": USER_FORMAL_RL_EVAL_INTERVAL,
        "record_interval": USER_RECORD_INTERVAL,
        "num_eval_episodes": USER_FORMAL_RL_NUM_EVAL_EPISODES,
        "checkpoint_interval": USER_FORMAL_RL_CHECKPOINT_INTERVAL,
        "checkpoint_keep": USER_CHECKPOINT_KEEP,
        "export_tensorboard_images": USER_EXPORT_TENSORBOARD_IMAGES,
        "tensorboard_image_format": USER_TENSORBOARD_IMAGE_FORMAT,
        "tensorboard_image_dir_name": USER_TENSORBOARD_IMAGE_DIR_NAME,
        "formal_actor_health_guard_enabled": USER_FORMAL_ACTOR_HEALTH_GUARD_ENABLED,
        "formal_actor_health_guard_window": USER_FORMAL_ACTOR_HEALTH_GUARD_WINDOW,
        "formal_actor_health_guard_min_samples": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_SAMPLES
        ),
        "formal_actor_health_guard_min_actor_updates": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_ACTOR_UPDATES
        ),
        "formal_actor_health_guard_bad_terminal_rate": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_BAD_TERMINAL_RATE
        ),
        "formal_actor_health_guard_saturated_action_rate": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_SATURATED_ACTION_RATE
        ),
        "formal_actor_health_guard_directional_bad_terminal_rate": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_BAD_TERMINAL_RATE
        ),
        "formal_actor_health_guard_directional_turn_rate": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_TURN_RATE
        ),
        "formal_actor_health_guard_high_throttle_turn_rate": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_HIGH_THROTTLE_TURN_RATE
        ),
        "formal_actor_health_guard_cooldown_sac_steps": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_COOLDOWN_SAC_STEPS
        ),
        "formal_actor_health_guard_recovery_update_bad_rate_limit": (
            USER_FORMAL_ACTOR_HEALTH_GUARD_RECOVERY_UPDATE_BAD_RATE_LIMIT
        ),
        "formal_csv_flush_rows": USER_FORMAL_CSV_FLUSH_ROWS,
        "formal_resource_monitor_interval_seconds": (
            USER_FORMAL_RESOURCE_MONITOR_INTERVAL_SECONDS
        ),
        "formal_failure_warning_interval_env_steps": (
            USER_FORMAL_FAILURE_WARNING_INTERVAL_ENV_STEPS
        ),
        "formal_failure_recovery_enabled": USER_FORMAL_FAILURE_RECOVERY_ENABLED,
        "formal_failure_recovery_min_episodes": (
            USER_FORMAL_FAILURE_RECOVERY_MIN_EPISODES
        ),
        "formal_failure_recovery_bad_rate_threshold": (
            USER_FORMAL_FAILURE_RECOVERY_BAD_RATE_THRESHOLD
        ),
        "formal_failure_recovery_median_length_threshold": (
            USER_FORMAL_FAILURE_RECOVERY_MEDIAN_LENGTH_THRESHOLD
        ),
        "formal_failure_recovery_cooldown_env_steps": (
            USER_FORMAL_FAILURE_RECOVERY_COOLDOWN_ENV_STEPS
        ),
        "formal_failure_recovery_q_loss_multiplier": (
            USER_FORMAL_FAILURE_RECOVERY_Q_LOSS_MULTIPLIER
        ),
        "formal_failure_recovery_steer_limit_multiplier": (
            USER_FORMAL_FAILURE_RECOVERY_STEER_LIMIT_MULTIPLIER
        ),
        "formal_failure_recovery_accel_limit_multiplier": (
            USER_FORMAL_FAILURE_RECOVERY_ACCEL_LIMIT_MULTIPLIER
        ),
        "formal_failure_recovery_restore_actor": (
            USER_FORMAL_FAILURE_RECOVERY_RESTORE_ACTOR
        ),
        "formal_low_progress_min_accel": USER_FORMAL_LOW_PROGRESS_MIN_ACCEL,
        "formal_low_progress_speed_threshold_mps": (
            USER_FORMAL_LOW_PROGRESS_SPEED_THRESHOLD_MPS
        ),
        "formal_low_progress_progress_epsilon_m": (
            USER_FORMAL_LOW_PROGRESS_PROGRESS_EPSILON_M
        ),
        "formal_update_burst_env_steps": USER_FORMAL_UPDATE_BURST_ENV_STEPS,
        "formal_visual_pump_render": USER_FORMAL_VISUAL_PUMP_RENDER,
        "formal_visual_pump_max_fps": USER_FORMAL_VISUAL_PUMP_MAX_FPS,
        "rl_training_start_button": USER_FORMAL_RL_TRAINING_START_BUTTON,
        "rl_training_start_button_options": (
            USER_FORMAL_RL_TRAINING_START_BUTTON_OPTIONS
        ),
        "console_progress_only": USER_FORMAL_CONSOLE_PROGRESS_ONLY,
    }
    runtime.update(_shared_runtime_training_contract())
    return clone_config_value(runtime)


SHARED_TRAINING_CONTRACT_RUNTIME_KEYS = tuple(
    sorted(_shared_runtime_training_contract())
)


def runtime_training_contract(runtime_config):
    return {
        key: clone_config_value(runtime_config[key])
        for key in SHARED_TRAINING_CONTRACT_RUNTIME_KEYS
    }


def runtime_training_contract_hash(runtime_config):
    return hashlib.sha256(
        canonical_config_json(runtime_training_contract(runtime_config)).encode("utf-8")
    ).hexdigest()


def validate_runtime_config_matches_contract(phase, runtime_config):
    expected = (
        make_env_model_runtime_config()
        if phase == "env_model"
        else make_formal_rl_runtime_config()
    )
    mismatches = []
    for key, expected_value in expected.items():
        _compare_key(
            mismatches,
            f"{phase}.runtime_config.{key}",
            runtime_config.get(key),
            expected_value,
        )
    extra_keys = sorted(set(runtime_config) - set(expected))
    if extra_keys:
        mismatches.append(f"{phase}.runtime_config.extra_keys={extra_keys}")
    if mismatches:
        raise RuntimeError(
            "训练入口参数只能从 envparameter.py 唯一契约读取；" + "; ".join(mismatches)
        )


def validate_split_training_runtime_contract(env_model_runtime, formal_runtime):
    mismatches = []
    for key in SHARED_TRAINING_CONTRACT_RUNTIME_KEYS:
        _compare_key(
            mismatches,
            f"shared_training_contract.{key}",
            formal_runtime.get(key),
            env_model_runtime.get(key),
        )
    if mismatches:
        raise RuntimeError(
            "train_env_model 与 train_ego_rl 训练契约不一致：" + "; ".join(mismatches)
        )


def validate_split_slac_online_latent_contract(
    env_model_runtime,
    formal_runtime,
    env_model_algo_config,
    formal_algo_config,
):
    """保证拆分入口仍保持下载版 SLAC 的 replay/latent 在线闭环。"""
    errors = []
    env_model_plan = make_collection_curriculum_plan(
        _runtime_value(env_model_runtime, "initial_collection_steps")
    )

    if bool(env_model_algo_config.get("collect_with_policy", True)):
        errors.append("env_model.collect_with_policy=True")
    if int(env_model_algo_config.get("initial_collection_steps", 0)) <= 0:
        errors.append(
            "env_model.initial_collection_steps="
            f"{env_model_algo_config.get('initial_collection_steps')}"
        )
    if int(env_model_algo_config.get("initial_learning_steps", 0)) <= 0:
        errors.append(
            "env_model.initial_learning_steps="
            f"{env_model_algo_config.get('initial_learning_steps')}"
        )
    if int(_runtime_value(formal_runtime, "num_steps")) <= 0:
        errors.append(f"formal_rl.num_steps={_runtime_value(formal_runtime, 'num_steps')}")
    if bool(formal_algo_config.get("collect_with_policy", True)):
        errors.append("formal_rl.collect_with_policy=True")
    if int(formal_algo_config.get("initial_collection_steps", -1)) != 0:
        errors.append(
            "formal_rl.initial_collection_steps="
            f"{formal_algo_config.get('initial_collection_steps')}"
        )
    if int(formal_algo_config.get("initial_learning_steps", -1)) != 0:
        errors.append(
            "formal_rl.initial_learning_steps="
            f"{formal_algo_config.get('initial_learning_steps')}"
        )
    if bool(formal_algo_config.get("freeze_latent_during_formal_rl", True)):
        errors.append("formal_rl.freeze_latent_during_formal_rl=True")
    if int(formal_algo_config.get("formal_latent_update_interval", 0)) != 1:
        errors.append(
            "formal_rl.formal_latent_update_interval="
            f"{formal_algo_config.get('formal_latent_update_interval')}; expected=1"
        )
    if float(formal_algo_config.get("formal_action_prior_weight", 0.0)) < 0.0:
        errors.append("formal_rl.formal_action_prior_weight<0")
    if float(formal_algo_config.get("formal_bc_loss_weight", 0.0)) <= 0.0:
        errors.append("formal_rl.formal_bc_loss_weight<=0")
    if float(USER_COLLECTION_EXPLORE_FRACTION + USER_COLLECTION_MIXED_FRACTION) < 0.20:
        errors.append("collection_actor_like_fraction<0.20")
    if float(USER_COLLECTION_STRICT_ROUTE_FRACTION) > 0.80:
        errors.append("collection_strict_route_fraction>0.80")
    if float(USER_COLLECTION_PURE_RANDOM_FRACTION) <= 0.0:
        errors.append("collection_pure_random_fraction<=0")
    if float(USER_COLLECTION_ACTION_NOISE_START) <= float(USER_COLLECTION_ACTION_NOISE_END):
        errors.append("collection_action_noise_not_decaying")
    if not bool(USER_COLLECTION_STRICT_ROUTE_ENABLED):
        errors.append("collection_strict_route_enabled=False")
    if not bool(USER_COLLECTION_ROUTE_COVERAGE_REQUIRED):
        errors.append("collection_route_coverage_required=False")
    if int(env_model_plan.get("strict_route_steps", 0)) <= 0:
        errors.append("collection_plan.strict_route_steps<=0")
    if int(env_model_plan.get("explore_steps", 0)) <= 0:
        errors.append("collection_plan.explore_steps<=0")
    if int(env_model_plan.get("mixed_steps", 0)) <= 0:
        errors.append("collection_plan.mixed_steps<=0")

    if errors:
        raise RuntimeError("拆分 SLAC 在线 latent 闭环契约失败：" + "; ".join(errors))


def _clamped_fraction(value, default=0.0):
    try:
        fraction = float(value)
    except (TypeError, ValueError):
        fraction = float(default)
    if not math.isfinite(fraction):
        fraction = float(default)
    return max(0.0, min(1.0, fraction))


def make_collection_curriculum_plan(
    total_steps,
    explore_fraction=None,
    mixed_fraction=None,
    strict_route_fraction=None,
):
    """按采集总步数生成路线主导探索/中期混合/末期 strict route 三阶段计划。"""
    try:
        total_steps = int(total_steps)
    except (TypeError, ValueError):
        total_steps = 0
    total_steps = max(0, total_steps)

    explore_fraction = _clamped_fraction(
        USER_COLLECTION_EXPLORE_FRACTION
        if explore_fraction is None
        else explore_fraction,
        USER_COLLECTION_EXPLORE_FRACTION,
    )
    mixed_fraction = _clamped_fraction(
        USER_COLLECTION_MIXED_FRACTION if mixed_fraction is None else mixed_fraction,
        USER_COLLECTION_MIXED_FRACTION,
    )
    strict_fraction = _clamped_fraction(
        USER_COLLECTION_STRICT_ROUTE_FRACTION
        if strict_route_fraction is None
        else strict_route_fraction,
        USER_COLLECTION_STRICT_ROUTE_FRACTION,
    )
    fraction_sum = explore_fraction + mixed_fraction + strict_fraction
    if fraction_sum <= 0.0:
        explore_fraction = USER_COLLECTION_EXPLORE_FRACTION
        mixed_fraction = USER_COLLECTION_MIXED_FRACTION
        strict_fraction = USER_COLLECTION_STRICT_ROUTE_FRACTION
        fraction_sum = 1.0
    explore_fraction /= fraction_sum
    mixed_fraction /= fraction_sum
    strict_fraction /= fraction_sum

    strict_start_fraction = explore_fraction + mixed_fraction

    if total_steps <= 0:
        explore_steps = 0
        mixed_steps = 0
        strict_route_steps = 0
        strict_start_step = 0
        max_extra_strict_steps = 0
    elif total_steps == 1:
        explore_steps = 0
        mixed_steps = 0
        strict_route_steps = 1
        strict_start_step = 0
        max_extra_strict_steps = 0
    elif total_steps == 2:
        explore_steps = 1
        mixed_steps = 0
        strict_route_steps = 1
        strict_start_step = 1
        max_extra_strict_steps = 0
    else:
        explore_steps = int(round(total_steps * explore_fraction))
        strict_route_steps = int(round(total_steps * strict_fraction))
        explore_steps = max(1, min(total_steps - 2, explore_steps))
        strict_route_steps = max(
            1, min(total_steps - explore_steps - 1, strict_route_steps)
        )
        mixed_steps = total_steps - explore_steps - strict_route_steps
        if mixed_steps <= 0:
            if explore_steps >= strict_route_steps and explore_steps > 1:
                explore_steps -= 1
            elif strict_route_steps > 1:
                strict_route_steps -= 1
            mixed_steps = total_steps - explore_steps - strict_route_steps
        strict_start_step = explore_steps + mixed_steps
        max_extra_strict_steps = (
            max(
                int(USER_COLLECTION_ROUTE_COVERAGE_MIN_EXTRA_STEPS),
                int(
                    math.ceil(
                        total_steps
                        * _clamped_fraction(
                            USER_COLLECTION_ROUTE_COVERAGE_MAX_EXTRA_FRACTION,
                            0.10,
                        )
                    )
                ),
            )
            if USER_COLLECTION_ROUTE_COVERAGE_REQUIRED
            else 0
        )

    if total_steps <= 2:
        max_extra_strict_steps = (
            max(
                int(USER_COLLECTION_ROUTE_COVERAGE_MIN_EXTRA_STEPS),
                int(
                    math.ceil(
                        max(1, total_steps)
                        * _clamped_fraction(
                            USER_COLLECTION_ROUTE_COVERAGE_MAX_EXTRA_FRACTION,
                            0.10,
                        )
                    )
                ),
            )
            if USER_COLLECTION_ROUTE_COVERAGE_REQUIRED and total_steps > 0
            else 0
        )

    return {
        "total_steps": int(total_steps),
        "explore_fraction": float(explore_fraction),
        "mixed_fraction": float(mixed_fraction),
        "strict_route_fraction": float(strict_fraction),
        "explore_end_fraction": float(explore_fraction),
        "strict_start_fraction": float(strict_start_fraction),
        "explore_steps": int(explore_steps),
        "mixed_steps": int(mixed_steps),
        "strict_route_steps": int(strict_route_steps),
        "strict_start_step": int(strict_start_step),
        "route_coverage_required": bool(USER_COLLECTION_ROUTE_COVERAGE_REQUIRED),
        "max_extra_strict_fraction": float(
            _clamped_fraction(USER_COLLECTION_ROUTE_COVERAGE_MAX_EXTRA_FRACTION, 0.10)
        ),
        "min_extra_strict_steps": int(USER_COLLECTION_ROUTE_COVERAGE_MIN_EXTRA_STEPS),
        "max_extra_strict_steps": int(max_extra_strict_steps),
    }


def get_base_environment_params():
    return clone_config_value(params)


def get_locked_environment_params():
    return _base_environment_params(None)


CARLA_ENVIRONMENT_SIGNATURE_KEYS = (
    "download_speed_match_mode",
    "kmh_to_mps",
    "download_ego_desired_speed_kmh",
    "download_ego_cost_speed_limit_kmh",
    "download_npc_speed_policy",
    "download_npc_tm_speed_difference",
    "download_npc_tm_target_speed_mps",
    "download_npc_tm_ignore_lights_percentage",
    "download_npc_tm_distance_m",
    "port",
    "traffic_manager_port",
    "carla_client_timeout",
    "carla_destroy_timeout",
    "carla_connect_retry_sleep",
    "env_step_error_sleep",
    "carla_sound",
    "town",
    "dt",
    "physics_ticks_per_step",
    "enable_physics_substepping",
    "max_substep_delta_time",
    "sensor_wait_timeout",
    "carla_no_rendering_mode",
    "reset_max_retries",
    "ego_spawn_retry_sleep",
    "env_mode",
    "number_of_vehicles",
    "minimum_spawned_npc_vehicles",
    "number_of_walkers",
    "npc_spawn_mode",
    "npc_base1_spawn_radius_m",
    "npc_spawn_exclusion_radius",
    "tm_random_seed",
    "tm_randomize_seed_per_reset",
    "tm_distance",
    "tm_respawn_dormant_vehicles",
    "tm_hybrid_physics",
    "tm_hybrid_radius",
    "tm_speed_difference",
    "tm_target_speed_mps",
    "tm_disable_auto_lane_change",
    "tm_npc_ignore_lights_percentage",
    "tm_npc_ignore_signs_percentage",
    "npc_route_spawn_spacing_m",
    "npc_roundabout_dense_spawn_spacing_m",
    "npc_roundabout_medium_spawn_spacing_m",
    "npc_roundabout_sparse_spawn_spacing_m",
    "npc_roundabout_dense_threshold",
    "npc_roundabout_medium_threshold",
    "npc_roundabout_sparse_threshold",
    "npc_roundabout_inner_radius_m",
    "npc_roundabout_outer_radius_m",
    "npc_roundabout_supplemental_radius_m",
    "npc_roundabout_angle_bins",
    "npc_map_route_radius_m",
    "npc_route_keep_clear_enabled",
    "npc_route_keep_clear_radius_m",
    "ego_vehicle_filter",
    "max_ego_spawn_times",
    "spectator",
    "start",
    "destination",
    "align_start_yaw_to_road",
    "formal_align_start_yaw_to_road",
    "max_time_episode",
    "max_past_step",
    "distances_from_start",
    "obs_size",
    "grid_size",
    "obs_range",
    "d_behind",
    "global_route_sampling_resolution",
    "local_route_buffer_size",
    "camera_left_transform",
    "camera_mid_transform",
    "camera_right_transform",
    "lidar_transform",
    "desired_speed",
    "pid_target_speed_mps",
    "target_speed_mps",
    "max_allowed_speed_mps",
    "cost_desired_speed_mps",
    "cost_fast_speed_margin_mps",
    "continuous_accel_range",
    "continuous_steer_range",
    "replay_action_source",
    "pid_lateral_city_args",
    "pid_longitudinal_city_args",
    "control_smoothing_alpha",
    "max_accel_delta",
    "max_steer_delta",
    "max_steer_control_delta",
    "max_throttle_delta",
    "max_brake_delta",
    "brake_deadband",
    "max_brake",
    "formal_max_steer",
    "formal_max_steer_control_delta",
    "min_ego_speed",
    "anti_stall_speed",
    "min_moving_throttle",
    "anti_stall_throttle",
    "reset_start_speed",
    "formal_rl_disable_anti_stall",
    "formal_speed_limit_control_enabled",
    "formal_pid_forbidden",
    "anti_stall_pid_free",
    "steer_safety_clamp",
    "steer_safety_lateral_threshold",
    "steer_safety_yaw_threshold",
    "adaptive_control_enabled",
    "adaptive_reference_npc_vehicles",
    "formal_curriculum_enabled",
    "formal_curriculum_warmup_steps",
    "formal_curriculum_initial_grace_multiplier",
    "formal_npc_curriculum_enabled",
    "formal_npc_warmup_vehicles",
    "formal_npc_curriculum_warmup_steps",
    "formal_curriculum_initial_throttle_cap",
    "formal_steer_saturation_throttle_cap",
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
    "force_route_guided_pid_control",
    "collection_pid_noise",
    "collection_steer_noise_std",
    "collection_accel_noise_std",
    "collection_noise_decay_steps",
    "collection_use_uniform_noise",
    "collection_accel_noise_uniform",
    "collection_steer_noise_uniform",
    "collection_route_guard_distance_m",
    "collection_route_guard_yaw_rad",
    "collection_route_mix_start",
    "collection_route_mix_end",
    "collection_route_mix_warmup_steps",
    "collection_pure_random_fraction",
    "collection_action_noise_start",
    "collection_action_noise_end",
    "collection_random_burst_prob_start",
    "collection_random_burst_prob_end",
    "collection_safe_random_deviation_m",
    "collection_safe_random_yaw_rad",
    "collection_safe_random_min_speed_mps",
    "collection_safe_random_steer_limit",
    "collection_safe_action_noise_start",
    "collection_safe_random_burst_prob_start",
    "collection_strict_route_enabled",
    "collection_recovery_route_deviation_m",
    "collection_recovery_yaw_rad",
    "collection_recovery_min_speed_mps",
    "collection_recovery_progress_epsilon_m",
    "collection_recovery_grace_steps",
    "collection_recovery_latch_steps",
    "collection_recovery_throttle_floor",
    "collection_stalled_terminal_grace_steps",
    "collection_suppress_random_brake_when_slow",
    "collection_min_throttle_when_slow",
    "collection_min_normalized_accel",
    "collection_low_speed_min_normalized_accel",
    "collection_random_steer_limit",
    "collection_action_brake_cap",
    "collection_pid_noise_brake_cap",
    "terminate_on_offroad",
    "formal_terminate_on_offroad",
    "formal_terminate_on_solid_or_offroad",
    "formal_terminate_on_route_deviation",
    "solid_or_offroad_terminal_grace_steps",
    "offroad_terminal_grace_steps",
    "terminate_on_route_deviation",
    "route_deviation_terminal_distance",
    "route_deviation_grace_steps",
    "stuck_terminal_grace_steps",
    "stuck_speed_threshold",
    "stuck_progress_epsilon",
    "emergency_blocked_stuck_grace_steps",
    "download_supervision_reward_cost",
    "reward_waypoint_update",
    "reward_step",
    "reward_route_progress_weight",
    "reward_lane_center_weight",
    "reward_lane_center_width_fraction",
    "reward_yaw_align_weight",
    "reward_yaw_align_limit",
    "reward_clearance_alive_weight",
    "reward_clearance_distance_m",
    "reward_no_progress_stall_weight",
    "reward_no_progress_positive_scale",
    "reward_goal_success",
    "dense_reward_clip_low",
    "dense_reward_clip_high",
    "cost_training_enabled",
    "total_reward_cost_penalty_weight",
    "total_reward_cost_clip",
    "total_reward_clip_low",
    "total_reward_clip_high",
    "total_reward_ema_window",
    "cost_collision_value",
    "cost_out_value",
    "cost_out_lane_width_multiplier",
    "cost_fast_value",
    "cost_speed_gain",
    "cost_lat_value",
    "cost_lat_gain",
    "cost_lat_accel_threshold",
    "cost_steer_value",
    "cost_steer_squared_threshold",
    "cost_terminal_out_value",
    "cost_timeout_value",
    "cost_boundary_warning_value",
    "cost_route_tracking_max",
    "cost_route_tracking_gain",
    "cost_route_tracking_margin_m",
    "cost_lane_margin_max",
    "cost_lane_margin_width_fraction",
    "cost_yaw_error_max",
    "cost_yaw_error_gain",
    "cost_yaw_error_threshold_rad",
    "cost_near_collision_base",
    "cost_near_collision_gain",
    "cost_near_collision_max",
    "cost_near_collision_distance_m",
    "cost_near_collision_ttc_s",
    "cost_action_smooth_max",
    "cost_action_smooth_delta_accel_gain",
    "cost_action_smooth_delta_steer_gain",
    "cost_action_smooth_steer_gain",
    "cost_stuck_terminal_value",
    "destination_success_distance_m",
    "solid_lane_marking_types",
)


def canonical_config_json(payload):
    """生成稳定 JSON 字符串，用于环境签名哈希。"""
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


# ------------------------------------------------------------------------------
# 命令行覆盖拦截：CARLA 环境参数只能在本文件改，不允许入口脚本或 CLI 覆盖。
# ------------------------------------------------------------------------------
REMOVED_CARLA_ENVIRONMENT_CLI_OPTIONS = frozenset(
    {
        "--max-episode-steps",
        "--port",
        "--town",
        "--num-vehicles",
        "--npc-spawn-exclusion-radius",
        "--desired-speed",
        "--cost-desired-speed-mps",
        "--control-smoothing-alpha",
        "--max-accel-delta",
        "--max-steer-delta",
        "--max-steer-control-delta",
        "--max-throttle-delta",
        "--max-brake-delta",
        "--brake-deadband",
        "--max-brake",
        "--formal-max-steer",
        "--formal-max-steer-control-delta",
        "--min-ego-speed",
        "--anti-stall-speed",
        "--min-moving-throttle",
        "--anti-stall-throttle",
        "--reset-start-speed",
        "--physics-ticks-per-step",
        "--sensor-wait-timeout",
        "--carla-no-rendering-mode",
        "--no-carla-no-rendering-mode",
        "--carla-root",
        "--auto-start-carla",
        "--no-auto-start-carla",
        "--keep-carla-alive",
        "--carla-start-timeout",
        "--carla-quality-level",
        "--carla-sound",
        "--carla-res-x",
        "--carla-res-y",
        "--show-all-visualization-pages",
        "--no-show-all-visualization-pages",
        "--enable-display",
        "--no-enable-display",
        "--show-opencv-display",
        "--no-show-opencv-display",
        "--show-formal-reward-window",
        "--no-show-formal-reward-window",
        "--carla-render-offscreen",
        "--no-carla-render-offscreen",
    }
)

REMOVED_CARLA_ENVIRONMENT_CLI_PREFIXES = (
    "--tm-",
    "--no-tm-",
    "--route-guided-",
    "--no-route-guided-",
    "--collection-",
    "--no-collection-",
    "--formal-",
    "--no-formal-",
    "--terminate-",
    "--no-terminate-",
    "--route-deviation-",
    "--draw-global-route-",
    "--no-draw-global-route-",
    "--global-route-",
)


def reject_carla_environment_cli_overrides(argv, script_name):
    """禁止用命令行覆盖 CARLA 环境参数，避免训练入口静默改写统一配置。"""
    cli_args = sys.argv[1:] if argv is None else list(argv)
    for arg in cli_args:
        option = arg.split("=", 1)[0]
        if option in REMOVED_CARLA_ENVIRONMENT_CLI_OPTIONS or option.startswith(
            REMOVED_CARLA_ENVIRONMENT_CLI_PREFIXES
        ):
            raise RuntimeError(
                f"{script_name} 的 CARLA 环境参数只能在 envparameter.py 修改，"
                f"请删除命令行覆盖：{option}"
            )


def carla_environment_signature(env_params):
    """生成完整 CARLA 环境参数快照；窗口和训练步数不纳入。"""
    missing = [key for key in CARLA_ENVIRONMENT_SIGNATURE_KEYS if key not in env_params]
    if missing:
        raise KeyError(f"CARLA 环境签名缺少参数：{missing}")
    return {
        key: clone_config_value(env_params[key])
        for key in CARLA_ENVIRONMENT_SIGNATURE_KEYS
    }


def carla_environment_signature_hash(env_params):
    """生成完整 CARLA 环境参数快照的 sha256。"""
    signature = carla_environment_signature(env_params)
    return hashlib.sha256(canonical_config_json(signature).encode("utf-8")).hexdigest()


FORMAL_RL_SIGNATURE_RUNTIME_OVERRIDE_KEYS = frozenset()


def _runtime_value(runtime_config, key):
    if runtime_config is None or key not in runtime_config:
        raise KeyError(f"入口脚本缺少运行配置：{key}")
    return runtime_config[key]


def _runtime_optional(runtime_config, key, default=None):
    if runtime_config is None or key not in runtime_config:
        return default
    return runtime_config[key]


def _runtime_bool(runtime_config, key, default):
    if runtime_config is None or key not in runtime_config:
        return bool(default)
    return bool(runtime_config[key])


def _visualization_params():
    """非 split 入口兜底窗口配置；envmodel/formal RL 会被阶段 USER_* 覆盖。"""
    show_carla_ue4_window = bool(DEFAULT_SHOW_CARLA_UE4_WINDOW)
    show_pygame_window = bool(DEFAULT_SHOW_PYGAME_WINDOW)
    show_opencv_display = bool(DEFAULT_SHOW_OPENCV_DISPLAY)
    show_formal_reward_window = bool(DEFAULT_SHOW_FORMAL_REWARD_WINDOW)
    show_all_visualization_pages = (
        show_carla_ue4_window and show_pygame_window and show_opencv_display
    )
    return {
        "show_carla_ue4_window": show_carla_ue4_window,
        "show_pygame_window": show_pygame_window,
        "show_opencv_display": show_opencv_display,
        "show_formal_reward_window": show_formal_reward_window,
        "pygame_render_mode": "direct",
        "pygame_process_fps": 30.0,
        "pygame_queue_size": 2,
        "spawn_display_side_cameras": True,
        "show_all_visualization_pages": show_all_visualization_pages,
        "enable_display": show_pygame_window or show_all_visualization_pages,
    }


def _normalized_visualization_params(window_params):
    show_carla_ue4_window = bool(window_params["show_carla_ue4_window"])
    show_pygame_window = bool(window_params["show_pygame_window"])
    show_opencv_display = bool(window_params["show_opencv_display"])
    show_formal_reward_window = bool(window_params["show_formal_reward_window"])
    pygame_render_mode = str(window_params["pygame_render_mode"])
    pygame_process_fps = float(window_params["pygame_process_fps"])
    pygame_queue_size = int(window_params["pygame_queue_size"])
    spawn_display_side_cameras = bool(window_params["spawn_display_side_cameras"])
    show_all_visualization_pages = (
        show_carla_ue4_window and show_pygame_window and show_opencv_display
    )
    return {
        "show_carla_ue4_window": show_carla_ue4_window,
        "show_pygame_window": show_pygame_window,
        "show_opencv_display": show_opencv_display,
        "show_formal_reward_window": show_formal_reward_window,
        "pygame_render_mode": pygame_render_mode,
        "pygame_process_fps": pygame_process_fps,
        "pygame_queue_size": pygame_queue_size,
        "spawn_display_side_cameras": spawn_display_side_cameras,
        "show_all_visualization_pages": show_all_visualization_pages,
        "enable_display": show_pygame_window,
    }


def phase_visualization_params(phase):
    """窗口开关只由 envparameter.py 中对应阶段 USER_* 参数决定。"""
    if phase == "env_model":
        return _normalized_visualization_params(
            {
                "show_carla_ue4_window": USER_ENV_MODEL_SHOW_CARLA_UE4_WINDOW,
                "show_pygame_window": USER_ENV_MODEL_SHOW_PYGAME_WINDOW,
                "show_opencv_display": USER_ENV_MODEL_SHOW_OPENCV_DISPLAY,
                "show_formal_reward_window": USER_ENV_MODEL_SHOW_FORMAL_REWARD_WINDOW,
                "pygame_render_mode": USER_ENV_MODEL_PYGAME_RENDER_MODE,
                "pygame_process_fps": USER_ENV_MODEL_PYGAME_PROCESS_FPS,
                "pygame_queue_size": USER_ENV_MODEL_PYGAME_QUEUE_SIZE,
                "spawn_display_side_cameras": (
                    USER_ENV_MODEL_SPAWN_DISPLAY_SIDE_CAMERAS
                ),
            }
        )
    if phase == "formal_rl":
        return _normalized_visualization_params(
            {
                "show_carla_ue4_window": USER_FORMAL_RL_SHOW_CARLA_UE4_WINDOW,
                "show_pygame_window": USER_FORMAL_RL_SHOW_PYGAME_WINDOW,
                "show_opencv_display": USER_FORMAL_RL_SHOW_OPENCV_DISPLAY,
                "show_formal_reward_window": USER_FORMAL_RL_SHOW_REWARD_COST_WINDOW,
                "pygame_render_mode": USER_FORMAL_RL_PYGAME_RENDER_MODE,
                "pygame_process_fps": USER_FORMAL_RL_PYGAME_PROCESS_FPS,
                "pygame_queue_size": USER_FORMAL_RL_PYGAME_QUEUE_SIZE,
                "spawn_display_side_cameras": (
                    USER_FORMAL_RL_SPAWN_DISPLAY_SIDE_CAMERAS
                ),
            }
        )
    raise ValueError(f"未知训练阶段：{phase}")


def apply_phase_visualization_params(env_params, phase):
    env_params.update(phase_visualization_params(phase))
    return env_params


def validate_phase_visualization_params(env_params, phase, label):
    mismatches = []
    expected = phase_visualization_params(phase)
    for key, value in expected.items():
        _compare_key(mismatches, f"{label}.{key}", env_params.get(key), value)
    mode = str(env_params.get("pygame_render_mode", "")).lower()
    if mode not in ("direct", "process", "off"):
        mismatches.append(f"{label}.pygame_render_mode={mode!r}")
    if float(env_params.get("pygame_process_fps", 0.0)) <= 0.0:
        mismatches.append(
            f"{label}.pygame_process_fps={env_params.get('pygame_process_fps')!r}"
        )
    if int(env_params.get("pygame_queue_size", 0)) < 1:
        mismatches.append(
            f"{label}.pygame_queue_size={env_params.get('pygame_queue_size')!r}"
        )
    if mismatches:
        raise RuntimeError(
            "窗口显示配置必须只由 envparameter.py 的阶段 USER_* 参数决定；"
            + "; ".join(mismatches)
        )


def _base_environment_params(runtime_config=None):
    environment_params = get_base_environment_params()
    visualization_params = _visualization_params()
    collection_curriculum_plan = make_collection_curriculum_plan(
        _runtime_optional(
            runtime_config,
            "initial_collection_steps",
            USER_COLLECTION_ROUTE_MIX_WARMUP_STEPS,
        )
    )
    environment_params.update(
        {
            "download_speed_match_mode": USER_DOWNLOAD_SPEED_MATCH_MODE,
            "kmh_to_mps": USER_KMH_TO_MPS,
            "download_ego_desired_speed_kmh": USER_DOWNLOAD_EGO_DESIRED_SPEED_KMH,
            "download_ego_cost_speed_limit_kmh": (
                USER_DOWNLOAD_EGO_COST_SPEED_LIMIT_KMH
            ),
            "download_npc_speed_policy": USER_DOWNLOAD_NPC_SPEED_POLICY,
            "download_npc_tm_speed_difference": (USER_DOWNLOAD_NPC_TM_SPEED_DIFFERENCE),
            "download_npc_tm_target_speed_mps": (USER_DOWNLOAD_NPC_TM_TARGET_SPEED_MPS),
            "download_npc_tm_ignore_lights_percentage": (
                USER_DOWNLOAD_NPC_TM_IGNORE_LIGHTS_PERCENTAGE
            ),
            "download_npc_tm_distance_m": USER_DOWNLOAD_NPC_TM_DISTANCE_M,
            "number_of_vehicles": USER_NPC_VEHICLES,
            "minimum_spawned_npc_vehicles": USER_MINIMUM_SPAWNED_NPC_VEHICLES,
            "number_of_walkers": 0,
            "town": USER_TOWN,
            "dt": USER_ENV_DT,
            "traffic_manager_port": USER_TRAFFIC_MANAGER_PORT,
            "carla_connect_timeout": USER_CARLA_CONNECT_TIMEOUT,
            "carla_client_timeout": USER_CARLA_CLIENT_TIMEOUT,
            "carla_destroy_timeout": USER_CARLA_DESTROY_TIMEOUT,
            "carla_connect_retry_sleep": USER_CARLA_CONNECT_RETRY_SLEEP,
            "env_step_error_sleep": USER_ENV_STEP_ERROR_SLEEP,
            "carla_sound": USER_CARLA_SOUND,
            "enable_physics_substepping": USER_ENABLE_PHYSICS_SUBSTEPPING,
            "max_substep_delta_time": USER_MAX_SUBSTEP_DELTA_TIME,
            "reset_max_retries": USER_RESET_MAX_RETRIES,
            "ego_spawn_retry_sleep": USER_EGO_SPAWN_RETRY_SLEEP,
            "npc_spawn_mode": USER_NPC_SPAWN_MODE,
            "npc_base1_spawn_radius_m": USER_NPC_BASE1_SPAWN_RADIUS_M,
            "npc_spawn_exclusion_radius": USER_NPC_SPAWN_EXCLUSION_RADIUS,
            "tm_random_seed": USER_TM_RANDOM_SEED,
            "tm_randomize_seed_per_reset": USER_NPC_RANDOMIZE_EACH_EPISODE,
            "tm_distance": USER_TM_DISTANCE,
            "tm_respawn_dormant_vehicles": USER_TM_RESPAWN_DORMANT_VEHICLES,
            "tm_hybrid_physics": USER_TM_HYBRID_PHYSICS,
            "tm_hybrid_radius": USER_TM_HYBRID_RADIUS,
            "tm_speed_difference": USER_TM_SPEED_DIFFERENCE,
            "tm_target_speed_mps": USER_FORMAL_RL_NPC_TARGET_SPEED_MPS,
            "tm_disable_auto_lane_change": USER_TM_DISABLE_AUTO_LANE_CHANGE,
            "tm_npc_ignore_lights_percentage": USER_TM_NPC_IGNORE_LIGHTS_PERCENTAGE,
            "tm_npc_ignore_signs_percentage": USER_TM_NPC_IGNORE_SIGNS_PERCENTAGE,
            "npc_route_spawn_spacing_m": USER_NPC_ROUTE_SPAWN_SPACING_M,
            "npc_roundabout_dense_spawn_spacing_m": (
                USER_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M
            ),
            "npc_roundabout_medium_spawn_spacing_m": (
                USER_NPC_ROUNDABOUT_MEDIUM_SPAWN_SPACING_M
            ),
            "npc_roundabout_sparse_spawn_spacing_m": (
                USER_NPC_ROUNDABOUT_SPARSE_SPAWN_SPACING_M
            ),
            "npc_roundabout_dense_threshold": USER_NPC_ROUNDABOUT_DENSE_THRESHOLD,
            "npc_roundabout_medium_threshold": USER_NPC_ROUNDABOUT_MEDIUM_THRESHOLD,
            "npc_roundabout_sparse_threshold": USER_NPC_ROUNDABOUT_SPARSE_THRESHOLD,
            "npc_roundabout_inner_radius_m": USER_NPC_ROUNDABOUT_INNER_RADIUS_M,
            "npc_roundabout_outer_radius_m": USER_NPC_ROUNDABOUT_OUTER_RADIUS_M,
            "npc_roundabout_supplemental_radius_m": (
                USER_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M
            ),
            "npc_roundabout_angle_bins": USER_NPC_ROUNDABOUT_ANGLE_BINS,
            "npc_map_route_radius_m": USER_NPC_MAP_ROUTE_RADIUS_M,
            "npc_route_keep_clear_enabled": USER_NPC_ROUTE_KEEP_CLEAR_ENABLED,
            "npc_route_keep_clear_radius_m": USER_NPC_ROUTE_KEEP_CLEAR_RADIUS_M,
            "desired_speed": USER_FORMAL_RL_EGO_TARGET_SPEED_MPS,
            "pid_target_speed_mps": USER_FORMAL_RL_EGO_TARGET_SPEED_MPS,
            "target_speed_mps": USER_FORMAL_RL_EGO_TARGET_SPEED_MPS,
            "max_allowed_speed_mps": USER_FORMAL_RL_EGO_MAX_ALLOWED_SPEED_MPS,
            "cost_desired_speed_mps": USER_FORMAL_RL_COST_DESIRED_SPEED_MPS,
            "cost_fast_speed_margin_mps": USER_COST_FAST_SPEED_MARGIN_MPS,
            "continuous_accel_range": list(USER_CONTINUOUS_ACCEL_RANGE),
            "continuous_steer_range": list(USER_CONTINUOUS_STEER_RANGE),
            "replay_action_source": USER_REPLAY_ACTION_SOURCE,
            "pid_lateral_city_args": clone_config_value(USER_PID_LATERAL_CITY_ARGS),
            "pid_longitudinal_city_args": clone_config_value(
                USER_PID_LONGITUDINAL_CITY_ARGS
            ),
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
            "formal_speed_limit_control_enabled": (
                USER_FORMAL_SPEED_LIMIT_CONTROL_ENABLED
            ),
            "formal_pid_forbidden": True,
            "anti_stall_pid_free": True,
            "steer_safety_clamp": USER_FORMAL_STEER_SAFETY_CLAMP,
            "steer_safety_lateral_threshold": (USER_STEER_SAFETY_LATERAL_THRESHOLD),
            "steer_safety_yaw_threshold": USER_STEER_SAFETY_YAW_THRESHOLD,
            "adaptive_control_enabled": USER_ADAPTIVE_CONTROL_ENABLED,
            "adaptive_reference_npc_vehicles": USER_NPC_VEHICLES,
            "formal_terminate_on_solid_or_offroad": (
                USER_FORMAL_TERMINATE_ON_SOLID_OR_OFFROAD
            ),
            "formal_terminate_on_offroad": USER_FORMAL_TERMINATE_ON_OFFROAD,
            "formal_terminate_on_route_deviation": (
                USER_FORMAL_TERMINATE_ON_ROUTE_DEVIATION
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
            "formal_wait_for_display_side_cameras": (
                USER_FORMAL_WAIT_FOR_DISPLAY_SIDE_CAMERAS
            ),
            "carla_no_rendering_mode": USER_CARLA_NO_RENDERING_MODE,
            "max_past_step": USER_MAX_PAST_STEP,
            "max_ego_spawn_times": USER_MAX_EGO_SPAWN_TIMES,
            "spectator": USER_ENABLE_SPECTATOR,
            "ego_vehicle_filter": USER_EGO_VEHICLE_FILTER,
            "obs_size": USER_OBS_SIZE,
            "grid_size": list(USER_GRID_SIZE),
            "obs_range": USER_OBS_RANGE_M,
            "d_behind": USER_D_BEHIND_M,
            "distances_from_start": USER_DISTANCES_FROM_START_M,
            "global_route_sampling_resolution": (
                USER_GLOBAL_ROUTE_SAMPLING_RESOLUTION_M
            ),
            "local_route_buffer_size": USER_LOCAL_ROUTE_BUFFER_SIZE,
            "camera_left_transform": [
                USER_CAMERA_X_M,
                0.0,
                USER_CAMERA_Z_M,
                0.0,
                USER_CAMERA_LEFT_YAW_DEG,
                0.0,
            ],
            "camera_mid_transform": [
                USER_CAMERA_X_M,
                0.0,
                USER_CAMERA_Z_M,
                0.0,
                USER_CAMERA_MID_YAW_DEG,
                0.0,
            ],
            "camera_right_transform": [
                USER_CAMERA_X_M,
                0.0,
                USER_CAMERA_Z_M,
                0.0,
                USER_CAMERA_RIGHT_YAW_DEG,
                0.0,
            ],
            "lidar_transform": [
                USER_CAMERA_X_M,
                0.0,
                USER_CAMERA_Z_M,
                0.0,
                USER_LIDAR_YAW_DEG,
                0.0,
            ],
            "route_guided_collection": USER_ROUTE_GUIDED_COLLECTION,
            "route_guided_lookahead": USER_ROUTE_GUIDED_LOOKAHEAD,
            "route_guided_target_distance": USER_ROUTE_GUIDED_TARGET_DISTANCE,
            "route_guided_replan_interval": USER_ROUTE_GUIDED_REPLAN_INTERVAL,
            "route_guided_replan_distance": USER_ROUTE_GUIDED_REPLAN_DISTANCE,
            "route_guided_max_steer": USER_ROUTE_GUIDED_MAX_STEER,
            "route_guided_min_start_throttle": USER_ROUTE_GUIDED_MIN_START_THROTTLE,
            "route_guided_reset_warmup_ticks": USER_ROUTE_GUIDED_RESET_WARMUP_TICKS,
            "formal_envmodel_reset_warmup": _runtime_bool(
                runtime_config, "formal_envmodel_reset_warmup", False
            ),
            "formal_envmodel_reset_speed_cap_mps": (
                USER_FORMAL_ENVMODEL_RESET_SPEED_CAP_MPS
            ),
            "route_guided_strict_control": USER_ROUTE_GUIDED_STRICT_CONTROL,
            "route_reference_start_to_destination": (
                USER_ROUTE_REFERENCE_START_TO_DESTINATION
            ),
            "force_route_guided_pid_control": USER_FORCE_ROUTE_GUIDED_PID_CONTROL,
            "collection_pid_noise": USER_COLLECTION_PID_NOISE,
            "collection_steer_noise_std": USER_COLLECTION_STEER_NOISE_STD,
            "collection_accel_noise_std": USER_COLLECTION_ACCEL_NOISE_STD,
            "collection_noise_decay_steps": USER_COLLECTION_NOISE_DECAY_STEPS,
            "collection_use_uniform_noise": USER_COLLECTION_USE_UNIFORM_NOISE,
            "collection_accel_noise_uniform": USER_COLLECTION_ACCEL_NOISE_UNIFORM,
            "collection_steer_noise_uniform": USER_COLLECTION_STEER_NOISE_UNIFORM,
            "collection_route_guard_distance_m": (
                USER_COLLECTION_ROUTE_GUARD_DISTANCE_M
            ),
            "collection_route_guard_yaw_rad": USER_COLLECTION_ROUTE_GUARD_YAW_RAD,
            "collection_route_mix_start": USER_COLLECTION_ROUTE_MIX_START,
            "collection_route_mix_end": USER_COLLECTION_ROUTE_MIX_END,
            "collection_route_mix_warmup_steps": (
                USER_COLLECTION_ROUTE_MIX_WARMUP_STEPS
            ),
            "collection_pure_random_fraction": USER_COLLECTION_PURE_RANDOM_FRACTION,
            "collection_explore_fraction": (
                collection_curriculum_plan["explore_fraction"]
            ),
            "collection_mixed_fraction": (collection_curriculum_plan["mixed_fraction"]),
            "collection_strict_route_fraction": (
                collection_curriculum_plan["strict_route_fraction"]
            ),
            "collection_explore_end_fraction": (
                collection_curriculum_plan["explore_end_fraction"]
            ),
            "collection_action_noise_start": USER_COLLECTION_ACTION_NOISE_START,
            "collection_action_noise_end": USER_COLLECTION_ACTION_NOISE_END,
            "collection_random_burst_prob_start": (
                USER_COLLECTION_RANDOM_BURST_PROB_START
            ),
            "collection_random_burst_prob_end": USER_COLLECTION_RANDOM_BURST_PROB_END,
            "collection_safe_random_deviation_m": (
                USER_COLLECTION_SAFE_RANDOM_DEVIATION_M
            ),
            "collection_safe_random_yaw_rad": USER_COLLECTION_SAFE_RANDOM_YAW_RAD,
            "collection_safe_random_min_speed_mps": (
                USER_COLLECTION_SAFE_RANDOM_MIN_SPEED_MPS
            ),
            "collection_safe_random_steer_limit": (
                USER_COLLECTION_SAFE_RANDOM_STEER_LIMIT
            ),
            "collection_safe_action_noise_start": USER_COLLECTION_SAFE_ACTION_NOISE_START,
            "collection_safe_random_burst_prob_start": (
                USER_COLLECTION_SAFE_RANDOM_BURST_PROB_START
            ),
            "collection_strict_route_enabled": USER_COLLECTION_STRICT_ROUTE_ENABLED,
            "collection_strict_route_start_fraction": (
                collection_curriculum_plan["strict_start_fraction"]
            ),
            "collection_route_coverage_required": (
                USER_COLLECTION_ROUTE_COVERAGE_REQUIRED
            ),
            "collection_route_coverage_max_extra_fraction": (
                collection_curriculum_plan["max_extra_strict_fraction"]
            ),
            "collection_route_coverage_min_extra_steps": (
                USER_COLLECTION_ROUTE_COVERAGE_MIN_EXTRA_STEPS
            ),
            "collection_recovery_route_deviation_m": (
                USER_COLLECTION_RECOVERY_ROUTE_DEVIATION_M
            ),
            "collection_recovery_yaw_rad": USER_COLLECTION_RECOVERY_YAW_RAD,
            "collection_recovery_min_speed_mps": (
                USER_COLLECTION_RECOVERY_MIN_SPEED_MPS
            ),
            "collection_recovery_progress_epsilon_m": (
                USER_COLLECTION_RECOVERY_PROGRESS_EPSILON_M
            ),
            "collection_recovery_grace_steps": USER_COLLECTION_RECOVERY_GRACE_STEPS,
            "collection_recovery_latch_steps": USER_COLLECTION_RECOVERY_LATCH_STEPS,
            "collection_recovery_throttle_floor": (
                USER_COLLECTION_RECOVERY_THROTTLE_FLOOR
            ),
            "collection_stalled_terminal_grace_steps": (
                USER_COLLECTION_STALLED_TERMINAL_GRACE_STEPS
            ),
            "collection_suppress_random_brake_when_slow": (
                USER_COLLECTION_SUPPRESS_RANDOM_BRAKE_WHEN_SLOW
            ),
            "collection_min_throttle_when_slow": (
                USER_COLLECTION_MIN_THROTTLE_WHEN_SLOW
            ),
            "collection_min_normalized_accel": USER_COLLECTION_MIN_NORMALIZED_ACCEL,
            "collection_low_speed_min_normalized_accel": (
                USER_COLLECTION_LOW_SPEED_MIN_NORMALIZED_ACCEL
            ),
            "collection_random_steer_limit": USER_COLLECTION_RANDOM_STEER_LIMIT,
            "collection_action_brake_cap": USER_COLLECTION_ACTION_BRAKE_CAP,
            "collection_pid_noise_brake_cap": USER_COLLECTION_PID_NOISE_BRAKE_CAP,
            "draw_global_route_blue_line": USER_DRAW_GLOBAL_ROUTE_BLUE_LINE,
            "global_route_blue_line_life_time": (USER_GLOBAL_ROUTE_BLUE_LINE_LIFE_TIME),
            "global_route_blue_line_thickness": (USER_GLOBAL_ROUTE_BLUE_LINE_THICKNESS),
            "max_time_episode": USER_MAX_EPISODE_STEPS,
            "start": list(USER_EGO_START),
            "destination": list(USER_EGO_DESTINATION),
            "align_start_yaw_to_road": USER_ALIGN_START_YAW_TO_ROAD,
            "formal_align_start_yaw_to_road": USER_ALIGN_START_YAW_TO_ROAD,
            "download_supervision_reward_cost": USER_DOWNLOAD_SUPERVISION_REWARD_COST,
            "reward_waypoint_update": USER_REWARD_WAYPOINT_UPDATE,
            "reward_step": USER_REWARD_STEP,
            "reward_route_progress_weight": USER_REWARD_ROUTE_PROGRESS_WEIGHT,
            "reward_lane_center_weight": USER_REWARD_LANE_CENTER_WEIGHT,
            "reward_lane_center_width_fraction": (
                USER_REWARD_LANE_CENTER_WIDTH_FRACTION
            ),
            "reward_yaw_align_weight": USER_REWARD_YAW_ALIGN_WEIGHT,
            "reward_yaw_align_limit": USER_REWARD_YAW_ALIGN_LIMIT,
            "reward_clearance_alive_weight": USER_REWARD_CLEARANCE_ALIVE_WEIGHT,
            "reward_clearance_distance_m": USER_REWARD_CLEARANCE_DISTANCE_M,
            "reward_no_progress_stall_weight": USER_REWARD_NO_PROGRESS_STALL_WEIGHT,
            "reward_no_progress_positive_scale": (
                USER_REWARD_NO_PROGRESS_POSITIVE_SCALE
            ),
            "reward_goal_success": USER_REWARD_GOAL_SUCCESS,
            "dense_reward_clip_low": USER_DENSE_REWARD_CLIP_LOW,
            "dense_reward_clip_high": USER_DENSE_REWARD_CLIP_HIGH,
            "cost_training_enabled": USER_COST_TRAINING_ENABLED,
            "total_reward_cost_penalty_weight": (USER_TOTAL_REWARD_COST_PENALTY_WEIGHT),
            "total_reward_cost_clip": USER_TOTAL_REWARD_COST_CLIP,
            "total_reward_clip_low": USER_TOTAL_REWARD_CLIP_LOW,
            "total_reward_clip_high": USER_TOTAL_REWARD_CLIP_HIGH,
            "total_reward_ema_window": USER_TOTAL_REWARD_EMA_WINDOW,
            "cost_collision_value": USER_COST_COLLISION_VALUE,
            "cost_out_value": USER_COST_OUT_VALUE,
            "cost_out_lane_width_multiplier": USER_COST_OUT_LANE_WIDTH_MULTIPLIER,
            "cost_fast_value": USER_COST_FAST_VALUE,
            "cost_speed_gain": USER_COST_SPEED_GAIN,
            "cost_lat_value": USER_COST_LAT_VALUE,
            "cost_lat_gain": USER_COST_LAT_GAIN,
            "cost_lat_accel_threshold": USER_COST_LAT_ACCEL_THRESHOLD,
            "cost_steer_value": USER_COST_STEER_VALUE,
            "cost_steer_squared_threshold": USER_COST_STEER_SQUARED_THRESHOLD,
            "cost_terminal_out_value": USER_COST_TERMINAL_OUT_VALUE,
            "cost_timeout_value": USER_COST_TIMEOUT_VALUE,
            "cost_boundary_warning_value": USER_COST_BOUNDARY_WARNING_VALUE,
            "cost_route_tracking_max": USER_COST_ROUTE_TRACKING_MAX,
            "cost_route_tracking_gain": USER_COST_ROUTE_TRACKING_GAIN,
            "cost_route_tracking_margin_m": USER_COST_ROUTE_TRACKING_MARGIN_M,
            "cost_lane_margin_max": USER_COST_LANE_MARGIN_MAX,
            "cost_lane_margin_width_fraction": USER_COST_LANE_MARGIN_WIDTH_FRACTION,
            "cost_yaw_error_max": USER_COST_YAW_ERROR_MAX,
            "cost_yaw_error_gain": USER_COST_YAW_ERROR_GAIN,
            "cost_yaw_error_threshold_rad": USER_COST_YAW_ERROR_THRESHOLD_RAD,
            "cost_near_collision_base": USER_COST_NEAR_COLLISION_BASE,
            "cost_near_collision_gain": USER_COST_NEAR_COLLISION_GAIN,
            "cost_near_collision_max": USER_COST_NEAR_COLLISION_MAX,
            "cost_near_collision_distance_m": USER_COST_NEAR_COLLISION_DISTANCE_M,
            "cost_near_collision_ttc_s": USER_COST_NEAR_COLLISION_TTC_S,
            "cost_action_smooth_max": USER_COST_ACTION_SMOOTH_MAX,
            "cost_action_smooth_delta_accel_gain": (
                USER_COST_ACTION_SMOOTH_DELTA_ACCEL_GAIN
            ),
            "cost_action_smooth_delta_steer_gain": (
                USER_COST_ACTION_SMOOTH_DELTA_STEER_GAIN
            ),
            "cost_action_smooth_steer_gain": USER_COST_ACTION_SMOOTH_STEER_GAIN,
            "cost_stuck_terminal_value": USER_COST_STUCK_TERMINAL_VALUE,
            "destination_success_distance_m": USER_DESTINATION_SUCCESS_DISTANCE_M,
            "solid_lane_marking_types": list(USER_SOLID_LANE_MARKING_TYPES),
            "allow_legacy_env_model_contract": USER_ALLOW_LEGACY_ENV_MODEL_CONTRACT,
            "enable_display": visualization_params["enable_display"],
            "show_opencv_display": visualization_params["show_opencv_display"],
            "show_all_visualization_pages": visualization_params[
                "show_all_visualization_pages"
            ],
            "show_formal_reward_window": visualization_params[
                "show_formal_reward_window"
            ],
            "pygame_render_mode": visualization_params["pygame_render_mode"],
            "pygame_process_fps": visualization_params["pygame_process_fps"],
            "pygame_queue_size": visualization_params["pygame_queue_size"],
            "spawn_display_side_cameras": visualization_params[
                "spawn_display_side_cameras"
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
    apply_phase_visualization_params(environment_params, phase)
    validate_phase_visualization_params(
        environment_params, phase, f"{phase}.environment_params"
    )
    validate_shared_boundary_terminal_contract(
        environment_params, f"{phase}.environment_params"
    )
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
        "formal_actor_lr_scale": _runtime_optional(
            runtime_config,
            "formal_actor_lr_scale",
            1.0,
        ),
        "lr_latent": _runtime_value(runtime_config, "lr_latent"),
        "lr_lagrange": _runtime_optional(runtime_config, "lr_lagrange", 1e-3),
        "start_alpha": _runtime_value(runtime_config, "start_alpha"),
        "budget": _runtime_value(runtime_config, "budget"),
        "cost_training_enabled": USER_COST_TRAINING_ENABLED,
        "total_reward_ema_window": USER_TOTAL_REWARD_EMA_WINDOW,
        "num_steps": _runtime_value(runtime_config, "num_steps"),
        "max_episode_steps": USER_MAX_EPISODE_STEPS,
        "eval_interval": _runtime_value(runtime_config, "eval_interval"),
        "record_interval": _runtime_value(runtime_config, "record_interval"),
        "num_eval_episodes": _runtime_value(runtime_config, "num_eval_episodes"),
        "grad_clip_norm": _runtime_value(runtime_config, "grad_clip_norm"),
        "tau": _runtime_value(runtime_config, "tau"),
        "train_steps_per_iter": _runtime_value(runtime_config, "train_steps_per_iter"),
        "env_steps_per_train_step": _runtime_value(
            runtime_config, "env_steps_per_train_step"
        ),
        "formal_actor_update_start_steps": _runtime_optional(
            runtime_config, "formal_actor_update_start_steps", 0
        ),
        "formal_actor_update_interval": _runtime_optional(
            runtime_config, "formal_actor_update_interval", 1
        ),
        "formal_critic_update_interval": _runtime_optional(
            runtime_config, "formal_critic_update_interval", 1
        ),
        "formal_latent_update_interval": _runtime_optional(
            runtime_config, "formal_latent_update_interval", 1
        ),
        "formal_update_burst_env_steps": _runtime_optional(
            runtime_config, "formal_update_burst_env_steps", USER_ACTION_REPEAT
        ),
        "formal_action_warmup_steps": _runtime_optional(
            runtime_config, "formal_action_warmup_steps", 0
        ),
        "formal_initial_steer_limit": _runtime_optional(
            runtime_config, "formal_initial_steer_limit", 1.0
        ),
        "formal_steer_limit": _runtime_optional(
            runtime_config, "formal_steer_limit", 1.0
        ),
        "formal_steer_throttle_threshold": _runtime_optional(
            runtime_config, "formal_steer_throttle_threshold", 1.0
        ),
        "formal_steer_throttle_cap": _runtime_optional(
            runtime_config, "formal_steer_throttle_cap", 1.0
        ),
        "formal_min_start_accel": _runtime_optional(
            runtime_config, "formal_min_start_accel", 0.0
        ),
        "formal_min_start_accel_steps": _runtime_optional(
            runtime_config, "formal_min_start_accel_steps", 0
        ),
        "formal_envmodel_accel_floor_min": _runtime_optional(
            runtime_config, "formal_envmodel_accel_floor_min", 0.0
        ),
        "formal_envmodel_accel_floor_max": _runtime_optional(
            runtime_config, "formal_envmodel_accel_floor_max", 1.0
        ),
        "formal_envmodel_steer_limit_quantile": _runtime_optional(
            runtime_config, "formal_envmodel_steer_limit_quantile", 0.95
        ),
        "formal_envmodel_steer_limit_min": _runtime_optional(
            runtime_config, "formal_envmodel_steer_limit_min", 0.0
        ),
        "formal_envmodel_steer_limit_max": _runtime_optional(
            runtime_config, "formal_envmodel_steer_limit_max", 1.0
        ),
        "formal_action_prior_weight": _runtime_optional(
            runtime_config, "formal_action_prior_weight", 0.0
        ),
        "formal_bc_loss_weight": _runtime_optional(
            runtime_config, "formal_bc_loss_weight", 1.0
        ),
        "formal_bc_accel_loss_weight": _runtime_optional(
            runtime_config, "formal_bc_accel_loss_weight", 1.0
        ),
        "formal_bc_steer_loss_weight": _runtime_optional(
            runtime_config, "formal_bc_steer_loss_weight", 1.0
        ),
        "formal_bc_quality_weight_enabled": _runtime_optional(
            runtime_config, "formal_bc_quality_weight_enabled", False
        ),
        "formal_bc_quality_reward_scale": _runtime_optional(
            runtime_config, "formal_bc_quality_reward_scale", 400.0
        ),
        "formal_bc_quality_reward_bonus": _runtime_optional(
            runtime_config, "formal_bc_quality_reward_bonus", 0.0
        ),
        "formal_bc_quality_cost_scale": _runtime_optional(
            runtime_config, "formal_bc_quality_cost_scale", 80.0
        ),
        "formal_bc_quality_min_weight": _runtime_optional(
            runtime_config, "formal_bc_quality_min_weight", 0.1
        ),
        "formal_bc_quality_max_weight": _runtime_optional(
            runtime_config, "formal_bc_quality_max_weight", 5.0
        ),
        "formal_replay_action_prior_mse_weight": _runtime_optional(
            runtime_config, "formal_replay_action_prior_mse_weight", 0.25
        ),
        "formal_replay_action_prior_steer_weight": _runtime_optional(
            runtime_config, "formal_replay_action_prior_steer_weight", 1.0
        ),
        "formal_replay_action_prior_steer_center_weight": _runtime_optional(
            runtime_config,
            "formal_replay_action_prior_steer_center_weight",
            0.03,
        ),
        "formal_action_prior_decay_start_steps": _runtime_optional(
            runtime_config, "formal_action_prior_decay_start_steps", 0
        ),
        "formal_action_prior_decay_steps": _runtime_optional(
            runtime_config, "formal_action_prior_decay_steps", 1
        ),
        "formal_action_prior_retention_floor": _runtime_optional(
            runtime_config, "formal_action_prior_retention_floor", 0.25
        ),
        "formal_action_prior_early_boost": _runtime_optional(
            runtime_config, "formal_action_prior_early_boost", 1.0
        ),
        "formal_action_prior_guard_boost": _runtime_optional(
            runtime_config, "formal_action_prior_guard_boost", 1.0
        ),
        "formal_action_prior_bc_scale": _runtime_optional(
            runtime_config, "formal_action_prior_bc_scale", 0.25
        ),
        "formal_replay_action_prior_early_boost": _runtime_optional(
            runtime_config, "formal_replay_action_prior_early_boost", 0.0
        ),
        "formal_actor_cost_ramp_start_steps": _runtime_optional(
            runtime_config, "formal_actor_cost_ramp_start_steps", 0
        ),
        "formal_actor_cost_ramp_steps": _runtime_optional(
            runtime_config, "formal_actor_cost_ramp_steps", 1
        ),
        "formal_actor_early_lagrange_cap": _runtime_optional(
            runtime_config, "formal_actor_early_lagrange_cap", 0.35
        ),
        "formal_actor_final_lagrange_cap": _runtime_optional(
            runtime_config, "formal_actor_final_lagrange_cap", 1.50
        ),
        "formal_actor_guard_lagrange_cap": _runtime_optional(
            runtime_config, "formal_actor_guard_lagrange_cap", 0.25
        ),
        "formal_online_replay_action_prior": _runtime_optional(
            runtime_config, "formal_online_replay_action_prior", False
        ),
        "formal_adaptive_action_envelope": _runtime_optional(
            runtime_config, "formal_adaptive_action_envelope", False
        ),
        "formal_actor_health_guard_enabled": _runtime_optional(
            runtime_config, "formal_actor_health_guard_enabled", False
        ),
        "formal_actor_health_guard_window": _runtime_optional(
            runtime_config, "formal_actor_health_guard_window", 256
        ),
        "formal_actor_health_guard_min_samples": _runtime_optional(
            runtime_config, "formal_actor_health_guard_min_samples", 128
        ),
        "formal_actor_health_guard_min_actor_updates": _runtime_optional(
            runtime_config,
            "formal_actor_health_guard_min_actor_updates",
            16,
        ),
        "formal_actor_health_guard_bad_terminal_rate": _runtime_optional(
            runtime_config,
            "formal_actor_health_guard_bad_terminal_rate",
            0.08,
        ),
        "formal_actor_health_guard_saturated_action_rate": _runtime_optional(
            runtime_config,
            "formal_actor_health_guard_saturated_action_rate",
            0.45,
        ),
        "formal_actor_health_guard_directional_bad_terminal_rate": (
            _runtime_optional(
                runtime_config,
                "formal_actor_health_guard_directional_bad_terminal_rate",
                0.20,
            )
        ),
        "formal_actor_health_guard_directional_turn_rate": _runtime_optional(
            runtime_config,
            "formal_actor_health_guard_directional_turn_rate",
            0.55,
        ),
        "formal_actor_health_guard_high_throttle_turn_rate": (
            _runtime_optional(
                runtime_config,
                "formal_actor_health_guard_high_throttle_turn_rate",
                0.35,
            )
        ),
        "formal_actor_health_guard_cooldown_sac_steps": _runtime_optional(
            runtime_config,
            "formal_actor_health_guard_cooldown_sac_steps",
            768,
        ),
        "formal_actor_health_guard_recovery_update_bad_rate_limit": (
            _runtime_optional(
                runtime_config,
                "formal_actor_health_guard_recovery_update_bad_rate_limit",
                0.95,
            )
        ),
        "formal_actor_q_loss_start_scale": _runtime_optional(
            runtime_config, "formal_actor_q_loss_start_scale", 1.0
        ),
        "formal_actor_q_loss_ramp_steps": _runtime_optional(
            runtime_config, "formal_actor_q_loss_ramp_steps", 0
        ),
        "formal_policy_log_std_reset": _runtime_optional(
            runtime_config, "formal_policy_log_std_reset", None
        ),
        "formal_policy_mean_reset": _runtime_optional(
            runtime_config, "formal_policy_mean_reset", None
        ),
    }
    if phase == "env_model":
        initial_collection_steps = _runtime_value(
            runtime_config, "initial_collection_steps"
        )
        config.update(
            {
                "start_lagrange": _runtime_value(runtime_config, "start_lagrange"),
                "initial_collection_steps": initial_collection_steps,
                "collection_explore_fraction": USER_COLLECTION_EXPLORE_FRACTION,
                "collection_mixed_fraction": USER_COLLECTION_MIXED_FRACTION,
                "collection_strict_route_fraction": (
                    USER_COLLECTION_STRICT_ROUTE_FRACTION
                ),
                "collection_curriculum_plan": make_collection_curriculum_plan(
                    initial_collection_steps
                ),
                "initial_learning_steps": _runtime_value(
                    runtime_config, "initial_learning_steps"
                ),
                "collect_with_policy": False,
                "formal_offline_warmup_updates": 0,
                "formal_bc_warmup_updates": _runtime_optional(
                    runtime_config, "formal_bc_warmup_updates", 0
                ),
                "formal_critic_warmup_updates": _runtime_optional(
                    runtime_config, "formal_critic_warmup_updates", 0
                ),
                "freeze_latent_during_formal_rl": False,
            }
        )
    elif phase == "formal_rl":
        config.update(
            {
                "start_lagrange": _runtime_value(runtime_config, "start_lagrange"),
                "initial_collection_steps": 0,
                "collection_curriculum_plan": make_collection_curriculum_plan(0),
                "initial_learning_steps": 0,
                "collect_with_policy": False,
                "formal_initial_random_exploration_steps": _runtime_optional(
                    runtime_config, "formal_initial_random_exploration_steps", 0
                ),
                "formal_random_min_normalized_accel": _runtime_optional(
                    runtime_config, "formal_random_min_normalized_accel", 0.45
                ),
                "formal_random_max_normalized_accel": _runtime_optional(
                    runtime_config, "formal_random_max_normalized_accel", 0.85
                ),
                "formal_random_steer_limit": _runtime_optional(
                    runtime_config, "formal_random_steer_limit", 0.30
                ),
                "formal_offline_warmup_updates": _runtime_value(
                    runtime_config, "formal_offline_warmup_updates"
                ),
                "formal_bc_warmup_updates": _runtime_optional(
                    runtime_config, "formal_bc_warmup_updates", 0
                ),
                "formal_critic_warmup_updates": _runtime_optional(
                    runtime_config, "formal_critic_warmup_updates", 0
                ),
                "formal_action_warmup_steps": _runtime_optional(
                    runtime_config, "formal_action_warmup_steps", 0
                ),
                "formal_initial_steer_limit": _runtime_optional(
                    runtime_config, "formal_initial_steer_limit", 1.0
                ),
                "formal_steer_limit": _runtime_optional(
                    runtime_config, "formal_steer_limit", 1.0
                ),
                "formal_steer_throttle_threshold": _runtime_optional(
                    runtime_config, "formal_steer_throttle_threshold", 1.0
                ),
                "formal_steer_throttle_cap": _runtime_optional(
                    runtime_config, "formal_steer_throttle_cap", 1.0
                ),
                "formal_min_start_accel": _runtime_optional(
                    runtime_config, "formal_min_start_accel", 0.0
                ),
                "formal_min_start_accel_steps": _runtime_optional(
                    runtime_config, "formal_min_start_accel_steps", 0
                ),
                "formal_action_prior_weight": _runtime_optional(
                    runtime_config, "formal_action_prior_weight", 0.0
                ),
                "formal_bc_loss_weight": _runtime_optional(
                    runtime_config, "formal_bc_loss_weight", 1.0
                ),
                "formal_bc_accel_loss_weight": _runtime_optional(
                    runtime_config, "formal_bc_accel_loss_weight", 1.0
                ),
                "formal_bc_steer_loss_weight": _runtime_optional(
                    runtime_config, "formal_bc_steer_loss_weight", 1.0
                ),
                "formal_bc_quality_weight_enabled": _runtime_optional(
                    runtime_config, "formal_bc_quality_weight_enabled", False
                ),
                "formal_bc_quality_reward_scale": _runtime_optional(
                    runtime_config, "formal_bc_quality_reward_scale", 400.0
                ),
                "formal_bc_quality_reward_bonus": _runtime_optional(
                    runtime_config, "formal_bc_quality_reward_bonus", 0.0
                ),
                "formal_bc_quality_cost_scale": _runtime_optional(
                    runtime_config, "formal_bc_quality_cost_scale", 80.0
                ),
                "formal_bc_quality_min_weight": _runtime_optional(
                    runtime_config, "formal_bc_quality_min_weight", 0.1
                ),
                "formal_bc_quality_max_weight": _runtime_optional(
                    runtime_config, "formal_bc_quality_max_weight", 5.0
                ),
                "formal_replay_action_prior_mse_weight": _runtime_optional(
                    runtime_config, "formal_replay_action_prior_mse_weight", 0.25
                ),
                "formal_replay_action_prior_steer_weight": _runtime_optional(
                    runtime_config, "formal_replay_action_prior_steer_weight", 1.0
                ),
                "formal_replay_action_prior_steer_center_weight": _runtime_optional(
                    runtime_config,
                    "formal_replay_action_prior_steer_center_weight",
                    0.03,
                ),
                "formal_action_prior_decay_start_steps": _runtime_optional(
                    runtime_config, "formal_action_prior_decay_start_steps", 0
                ),
                "formal_action_prior_decay_steps": _runtime_optional(
                    runtime_config, "formal_action_prior_decay_steps", 1
                ),
                "formal_action_prior_retention_floor": _runtime_optional(
                    runtime_config, "formal_action_prior_retention_floor", 0.25
                ),
                "formal_action_prior_early_boost": _runtime_optional(
                    runtime_config, "formal_action_prior_early_boost", 1.0
                ),
                "formal_action_prior_guard_boost": _runtime_optional(
                    runtime_config, "formal_action_prior_guard_boost", 1.0
                ),
                "formal_action_prior_bc_scale": _runtime_optional(
                    runtime_config, "formal_action_prior_bc_scale", 0.25
                ),
                "formal_replay_action_prior_early_boost": _runtime_optional(
                    runtime_config, "formal_replay_action_prior_early_boost", 0.0
                ),
                "formal_actor_cost_ramp_start_steps": _runtime_optional(
                    runtime_config, "formal_actor_cost_ramp_start_steps", 0
                ),
                "formal_actor_cost_ramp_steps": _runtime_optional(
                    runtime_config, "formal_actor_cost_ramp_steps", 1
                ),
                "formal_actor_early_lagrange_cap": _runtime_optional(
                    runtime_config, "formal_actor_early_lagrange_cap", 0.35
                ),
                "formal_actor_final_lagrange_cap": _runtime_optional(
                    runtime_config, "formal_actor_final_lagrange_cap", 1.50
                ),
                "formal_actor_guard_lagrange_cap": _runtime_optional(
                    runtime_config, "formal_actor_guard_lagrange_cap", 0.25
                ),
                "formal_online_replay_action_prior": _runtime_optional(
                    runtime_config, "formal_online_replay_action_prior", False
                ),
                "formal_adaptive_action_envelope": _runtime_optional(
                    runtime_config, "formal_adaptive_action_envelope", False
                ),
                "formal_actor_health_guard_enabled": _runtime_optional(
                    runtime_config, "formal_actor_health_guard_enabled", False
                ),
                "formal_actor_health_guard_window": _runtime_optional(
                    runtime_config, "formal_actor_health_guard_window", 256
                ),
                "formal_actor_health_guard_min_samples": _runtime_optional(
                    runtime_config, "formal_actor_health_guard_min_samples", 128
                ),
                "formal_actor_health_guard_min_actor_updates": _runtime_optional(
                    runtime_config,
                    "formal_actor_health_guard_min_actor_updates",
                    16,
                ),
                "formal_actor_health_guard_bad_terminal_rate": _runtime_optional(
                    runtime_config,
                    "formal_actor_health_guard_bad_terminal_rate",
                    0.08,
                ),
                "formal_actor_health_guard_saturated_action_rate": _runtime_optional(
                    runtime_config,
                    "formal_actor_health_guard_saturated_action_rate",
                    0.45,
                ),
                "formal_actor_health_guard_directional_bad_terminal_rate": (
                    _runtime_optional(
                        runtime_config,
                        "formal_actor_health_guard_directional_bad_terminal_rate",
                        0.20,
                    )
                ),
                "formal_actor_health_guard_directional_turn_rate": _runtime_optional(
                    runtime_config,
                    "formal_actor_health_guard_directional_turn_rate",
                    0.55,
                ),
                "formal_actor_health_guard_high_throttle_turn_rate": (
                    _runtime_optional(
                        runtime_config,
                        "formal_actor_health_guard_high_throttle_turn_rate",
                        0.35,
                    )
                ),
                "formal_actor_health_guard_cooldown_sac_steps": _runtime_optional(
                    runtime_config,
                    "formal_actor_health_guard_cooldown_sac_steps",
                    768,
                ),
                "formal_actor_health_guard_recovery_update_bad_rate_limit": (
                    _runtime_optional(
                        runtime_config,
                        "formal_actor_health_guard_recovery_update_bad_rate_limit",
                        0.95,
                    )
                ),
                "formal_csv_flush_rows": _runtime_optional(
                    runtime_config,
                    "formal_csv_flush_rows",
                    32,
                ),
                "formal_resource_monitor_interval_seconds": _runtime_optional(
                    runtime_config,
                    "formal_resource_monitor_interval_seconds",
                    10.0,
                ),
                "formal_failure_warning_interval_env_steps": _runtime_optional(
                    runtime_config,
                    "formal_failure_warning_interval_env_steps",
                    1000,
                ),
                "formal_failure_recovery_enabled": _runtime_optional(
                    runtime_config,
                    "formal_failure_recovery_enabled",
                    False,
                ),
                "formal_failure_recovery_min_episodes": _runtime_optional(
                    runtime_config,
                    "formal_failure_recovery_min_episodes",
                    30,
                ),
                "formal_failure_recovery_bad_rate_threshold": _runtime_optional(
                    runtime_config,
                    "formal_failure_recovery_bad_rate_threshold",
                    1.0,
                ),
                "formal_failure_recovery_median_length_threshold": _runtime_optional(
                    runtime_config,
                    "formal_failure_recovery_median_length_threshold",
                    0.0,
                ),
                "formal_failure_recovery_cooldown_env_steps": _runtime_optional(
                    runtime_config,
                    "formal_failure_recovery_cooldown_env_steps",
                    0,
                ),
                "formal_failure_recovery_q_loss_multiplier": _runtime_optional(
                    runtime_config,
                    "formal_failure_recovery_q_loss_multiplier",
                    1.0,
                ),
                "formal_failure_recovery_steer_limit_multiplier": _runtime_optional(
                    runtime_config,
                    "formal_failure_recovery_steer_limit_multiplier",
                    1.0,
                ),
                "formal_failure_recovery_accel_limit_multiplier": _runtime_optional(
                    runtime_config,
                    "formal_failure_recovery_accel_limit_multiplier",
                    1.0,
                ),
                "formal_failure_recovery_restore_actor": _runtime_optional(
                    runtime_config,
                    "formal_failure_recovery_restore_actor",
                    False,
                ),
                "formal_low_progress_min_accel": _runtime_optional(
                    runtime_config,
                    "formal_low_progress_min_accel",
                    0.0,
                ),
                "formal_low_progress_speed_threshold_mps": _runtime_optional(
                    runtime_config,
                    "formal_low_progress_speed_threshold_mps",
                    0.8,
                ),
                "formal_low_progress_progress_epsilon_m": _runtime_optional(
                    runtime_config,
                    "formal_low_progress_progress_epsilon_m",
                    0.03,
                ),
                "formal_visual_pump_render": _runtime_optional(
                    runtime_config,
                    "formal_visual_pump_render",
                    True,
                ),
                "formal_visual_pump_max_fps": _runtime_optional(
                    runtime_config,
                    "formal_visual_pump_max_fps",
                    12.0,
                ),
                "freeze_latent_during_formal_rl": (
                    _runtime_value(runtime_config, "freeze_latent_during_formal_rl")
                ),
            }
        )
    else:
        raise ValueError(f"未知训练阶段：{phase}")
    return config


RL_ALGORITHM_CONTRACT_KEYS = (
    "domain_name",
    "task_name",
    "action_repeat",
    "image_size",
    "image_noise",
    "seed",
    "num_sequences",
    "gamma_c",
    "buffer_size",
    "feature_dim",
    "z1_dim",
    "z2_dim",
    "hidden_units",
    "batch_size_latent",
    "batch_size_sac",
    "lr_sac",
    "formal_actor_lr_scale",
    "lr_latent",
    "lr_lagrange",
    "start_alpha",
    "start_lagrange",
    "budget",
    "cost_training_enabled",
    "total_reward_ema_window",
    "max_episode_steps",
    "grad_clip_norm",
    "tau",
    "train_steps_per_iter",
    "env_steps_per_train_step",
    "formal_actor_update_start_steps",
    "formal_actor_update_interval",
    "formal_critic_update_interval",
    "formal_latent_update_interval",
    "formal_actor_q_loss_start_scale",
    "formal_actor_q_loss_ramp_steps",
    "formal_action_warmup_steps",
    "formal_initial_steer_limit",
    "formal_steer_limit",
    "formal_steer_throttle_threshold",
    "formal_steer_throttle_cap",
    "formal_min_start_accel",
    "formal_min_start_accel_steps",
    "formal_envmodel_accel_floor_min",
    "formal_envmodel_accel_floor_max",
    "formal_envmodel_steer_limit_quantile",
    "formal_envmodel_steer_limit_min",
    "formal_envmodel_steer_limit_max",
    "formal_action_prior_weight",
    "formal_bc_loss_weight",
    "formal_bc_accel_loss_weight",
    "formal_bc_steer_loss_weight",
    "formal_bc_quality_weight_enabled",
    "formal_bc_quality_reward_scale",
    "formal_bc_quality_reward_bonus",
    "formal_bc_quality_cost_scale",
    "formal_bc_quality_min_weight",
    "formal_bc_quality_max_weight",
    "formal_replay_action_prior_mse_weight",
    "formal_replay_action_prior_steer_weight",
    "formal_replay_action_prior_steer_center_weight",
    "formal_action_prior_decay_start_steps",
    "formal_action_prior_decay_steps",
    "formal_action_prior_retention_floor",
    "formal_action_prior_early_boost",
    "formal_action_prior_guard_boost",
    "formal_action_prior_bc_scale",
    "formal_replay_action_prior_early_boost",
    "formal_actor_cost_ramp_start_steps",
    "formal_actor_cost_ramp_steps",
    "formal_actor_early_lagrange_cap",
    "formal_actor_final_lagrange_cap",
    "formal_actor_guard_lagrange_cap",
    "formal_online_replay_action_prior",
    "formal_adaptive_action_envelope",
    "formal_actor_health_guard_enabled",
    "formal_actor_health_guard_window",
    "formal_actor_health_guard_min_samples",
    "formal_actor_health_guard_min_actor_updates",
    "formal_actor_health_guard_bad_terminal_rate",
    "formal_actor_health_guard_saturated_action_rate",
    "formal_actor_health_guard_directional_bad_terminal_rate",
    "formal_actor_health_guard_directional_turn_rate",
    "formal_actor_health_guard_high_throttle_turn_rate",
    "formal_actor_health_guard_cooldown_sac_steps",
    "formal_actor_health_guard_recovery_update_bad_rate_limit",
    "formal_policy_log_std_reset",
    "formal_policy_mean_reset",
)

FORMAL_ONLY_RL_ALGORITHM_CONTRACT_KEYS = frozenset(
    {
        "formal_actor_q_loss_start_scale",
        "formal_actor_q_loss_ramp_steps",
        "formal_action_prior_weight",
        "formal_bc_loss_weight",
        "formal_bc_accel_loss_weight",
        "formal_bc_steer_loss_weight",
        "formal_bc_quality_weight_enabled",
        "formal_bc_quality_reward_scale",
        "formal_bc_quality_reward_bonus",
        "formal_bc_quality_cost_scale",
        "formal_bc_quality_min_weight",
        "formal_bc_quality_max_weight",
        "formal_replay_action_prior_mse_weight",
        "formal_replay_action_prior_steer_weight",
        "formal_replay_action_prior_steer_center_weight",
        "formal_action_prior_decay_start_steps",
        "formal_action_prior_decay_steps",
        "formal_action_prior_retention_floor",
        "formal_action_prior_early_boost",
        "formal_action_prior_guard_boost",
        "formal_action_prior_bc_scale",
        "formal_replay_action_prior_early_boost",
        "formal_actor_health_guard_enabled",
        "formal_actor_health_guard_window",
        "formal_actor_health_guard_min_samples",
        "formal_actor_health_guard_min_actor_updates",
        "formal_actor_health_guard_bad_terminal_rate",
        "formal_actor_health_guard_saturated_action_rate",
        "formal_actor_health_guard_directional_bad_terminal_rate",
        "formal_actor_health_guard_directional_turn_rate",
        "formal_actor_health_guard_high_throttle_turn_rate",
        "formal_actor_health_guard_cooldown_sac_steps",
        "formal_actor_health_guard_recovery_update_bad_rate_limit",
        "formal_policy_log_std_reset",
        "formal_policy_mean_reset",
    }
)


def rl_algorithm_contract(config):
    missing = [key for key in RL_ALGORITHM_CONTRACT_KEYS if key not in config]
    if missing:
        raise KeyError(f"RL/SLAC 训练契约缺少参数：{missing}")
    return {key: clone_config_value(config[key]) for key in RL_ALGORITHM_CONTRACT_KEYS}


def envmodel_compatible_rl_algorithm_contract(config):
    return {
        key: clone_config_value(value)
        for key, value in dict(config).items()
        if key in RL_ALGORITHM_CONTRACT_KEYS
        and key not in FORMAL_ONLY_RL_ALGORITHM_CONTRACT_KEYS
    }


def rl_algorithm_contract_hash(config):
    return hashlib.sha256(
        canonical_config_json(rl_algorithm_contract(config)).encode("utf-8")
    ).hexdigest()


def _common_cli_defaults(phase, env_params, runtime_config):
    return {
        "domain_name": USER_DOMAIN_NAME,
        "task_name": USER_TASK_NAME,
        "num_steps": _runtime_value(runtime_config, "num_steps"),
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
        "show_all_visualization_pages": env_params["show_all_visualization_pages"],
        "enable_display": env_params["enable_display"],
        "show_opencv_display": env_params["show_opencv_display"],
        "show_formal_reward_window": env_params["show_formal_reward_window"],
        "carla_render_offscreen": not (
            env_params["show_carla_ue4_window"]
            or env_params["show_all_visualization_pages"]
        ),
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
            }
        )
    else:
        raise ValueError(f"未知训练阶段：{phase}")
    return defaults


def _resolved_checkpoint_interval(runtime_config):
    checkpoint_interval = int(_runtime_value(runtime_config, "checkpoint_interval"))
    if checkpoint_interval < 0:
        raise ValueError("checkpoint_interval 必须为 0 或正整数。")
    if checkpoint_interval > 0:
        return checkpoint_interval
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


def _current_envmodel_contract_hash():
    try:
        metadata = load_environment_model_metadata()
    except RuntimeError:
        return None
    contract_hash = metadata.get("training_contract_hash")
    return str(contract_hash) if contract_hash else None


def _latest_unfinished_run_name(runtime_config):
    scenario_root = os.path.join(
        _runtime_value(runtime_config, "output_root"), "roundabout"
    )
    if not os.path.isdir(scenario_root):
        return None
    current_contract_hash = _current_envmodel_contract_hash()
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
        progress_contract_hash = progress.get("training_contract_hash")
        if current_contract_hash and progress_contract_hash != current_contract_hash:
            continue
        if _progress_is_formal_rl(progress) and _progress_is_unfinished(
            progress, runtime_config
        ):
            candidates.append((os.path.getmtime(checkpoint_path), run_name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def latest_unfinished_formal_run_name(runtime_config=None):
    runtime = runtime_config or make_formal_rl_runtime_config()
    return _latest_unfinished_run_name(runtime)


def resolve_formal_run_defaults(runtime_config):
    start_mode = _selected_training_start_mode(runtime_config)
    if start_mode == "restart_formal_rl":
        return (
            _runtime_value(runtime_config, "run_name"),
            "restart_formal_rl",
            False,
        )
    if start_mode == "restart_from_collection":
        raise ValueError("formal_rl 启动模式禁止 restart_from_collection。")
    if start_mode == "resume_latest_unfinished":
        run_name = _latest_unfinished_run_name(runtime_config)
        if run_name is not None:
            return run_name, "resume_latest", True
        return (
            _runtime_value(runtime_config, "run_name"),
            "restart_formal_rl",
            False,
        )
    raise ValueError(f"未知正式 RL 训练启动模式：{start_mode}")


def environment_model_required_paths():
    return [
        os.path.join(USER_ENV_MODEL_DIR, "latent.pth"),
        os.path.join(USER_ENV_MODEL_DIR, "actor.pth"),
        os.path.join(USER_ENV_MODEL_DIR, "critic.pth"),
        os.path.join(USER_ENV_MODEL_DIR, "safety_critic.pth"),
        os.path.join(USER_ENV_MODEL_DIR, "replay_buffer.pt"),
        os.path.join(USER_ENV_MODEL_DIR, "handoff_checkpoint.pt"),
        os.path.join(USER_ENV_MODEL_DIR, "metadata.json"),
    ]


def load_environment_model_metadata():
    required_paths = environment_model_required_paths()
    missing = [path for path in required_paths if not os.path.exists(path)]
    if missing:
        raise RuntimeError(f"formal RL 缺少环境模型产物：{missing}")
    with open(required_paths[-1], encoding="utf-8") as f:
        metadata = json.load(f)
    if not isinstance(metadata, dict):
        raise RuntimeError(f"环境模型 metadata 不是 JSON object：{required_paths[-1]}")
    return metadata


def validate_environment_model_handoff_quality(metadata, label="envmodel"):
    """硬校验 envmodel 是否可交给正式 RL。"""
    errors = []
    if str(metadata.get("phase", "")) != "latent_pretraining_complete":
        errors.append(f"phase={metadata.get('phase')!r}")

    def _metadata_int(key):
        try:
            return int(metadata.get(key, 0))
        except (TypeError, ValueError):
            errors.append(f"{key}={metadata.get(key)!r}")
            return 0

    collection_step = _metadata_int("collection_step")
    latent_pretrain_step = _metadata_int("latent_pretrain_step")
    replay_samples = _metadata_int("replay_samples")
    if collection_step != int(USER_ENV_MODEL_INITIAL_COLLECTION_STEPS):
        errors.append(
            "collection_step="
            f"{collection_step}!={int(USER_ENV_MODEL_INITIAL_COLLECTION_STEPS)}"
        )
    if latent_pretrain_step != int(USER_ENV_MODEL_INITIAL_LEARNING_STEPS):
        errors.append(
            "latent_pretrain_step="
            f"{latent_pretrain_step}!={int(USER_ENV_MODEL_INITIAL_LEARNING_STEPS)}"
        )
    min_replay_samples = int(
        math.ceil(
            int(USER_ENV_MODEL_INITIAL_COLLECTION_STEPS)
            * float(USER_ENV_MODEL_MIN_REPLAY_SAMPLE_RATIO)
        )
    )
    if replay_samples < min_replay_samples:
        errors.append(f"replay_samples={replay_samples}<{min_replay_samples}")

    source_log_dir = metadata.get("source_log_dir")
    if not source_log_dir:
        errors.append("source_log_dir_missing")
    else:
        progress_path = os.path.join(
            os.path.abspath(os.path.expanduser(str(source_log_dir))),
            "results",
            "progress.json",
        )
        try:
            with open(progress_path, encoding="utf-8") as f:
                progress = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"progress_unreadable={progress_path}: {exc}")
        else:
            if not bool(progress.get("collection_route_coverage_success_seen")):
                errors.append("collection_route_coverage_success_seen=False")
            if bool(progress.get("collection_route_coverage_failed")):
                errors.append("collection_route_coverage_failed=True")
            if int(progress.get("collection_step", 0)) != collection_step:
                errors.append(
                    "progress.collection_step="
                    f"{progress.get('collection_step')}!={collection_step}"
                )
            if int(progress.get("latent_pretrain_step", 0)) != latent_pretrain_step:
                errors.append(
                    "progress.latent_pretrain_step="
                    f"{progress.get('latent_pretrain_step')}!={latent_pretrain_step}"
                )

    if errors:
        raise RuntimeError(f"{label} 不可用于正式 RL：" + "; ".join(errors))
    return {
        "collection_step": collection_step,
        "latent_pretrain_step": latent_pretrain_step,
        "replay_samples": replay_samples,
        "min_replay_samples": min_replay_samples,
    }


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
    """正式 RL 只校验 envmodel 契约，不从契约静默覆盖当前环境参数。"""
    return None


def apply_environment_model_training_context(env_params, context):
    """正式 RL 用 envmodel 的 CARLA 签名作为唯一环境契约源。"""
    expected_signature = context.get("carla_environment_signature")
    if not isinstance(expected_signature, dict) or not expected_signature:
        raise RuntimeError(
            "环境模型训练上下文缺少 carla_environment_signature，禁止进入正式 RL。"
        )
    validate_shared_boundary_terminal_contract(
        expected_signature, "envmodel.carla_environment_signature"
    )
    for key, value in expected_signature.items():
        env_params[key] = clone_config_value(value)
    apply_phase_visualization_params(env_params, "formal_rl")
    validate_phase_visualization_params(
        env_params, "formal_rl", "formal_rl.environment_params"
    )
    validate_shared_boundary_terminal_contract(
        env_params, "formal_rl.environment_params"
    )


def _same_value(left, right):
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(_same_value(l_item, r_item) for l_item, r_item in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(_same_value(left[key], right[key]) for key in left)
    if isinstance(left, bool) or isinstance(right, bool):
        return bool(left) is bool(right)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 1e-9
    return left == right


def _compare_key(mismatches, key, actual, expected):
    if not _same_value(actual, expected):
        mismatches.append(f"{key}: formal={actual!r} envmodel={expected!r}")


def shared_boundary_terminal_contract():
    """统一的 envmodel/formal RL 边界终止配置。"""
    return {
        "formal_terminate_on_solid_or_offroad": (
            USER_FORMAL_TERMINATE_ON_SOLID_OR_OFFROAD
        ),
        "formal_terminate_on_route_deviation": (
            USER_FORMAL_TERMINATE_ON_ROUTE_DEVIATION
        ),
        "terminate_on_route_deviation": USER_TERMINATE_ON_ROUTE_DEVIATION,
        "route_deviation_terminal_distance": (USER_ROUTE_DEVIATION_TERMINAL_DISTANCE_M),
        "route_deviation_grace_steps": USER_ROUTE_DEVIATION_GRACE_STEPS,
        "solid_or_offroad_terminal_grace_steps": (
            USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS
        ),
    }


def validate_shared_boundary_terminal_contract(params, label):
    """拒绝入口脚本或旧 envmodel 合同静默覆盖统一边界终止条件。"""
    mismatches = []
    for key, expected in shared_boundary_terminal_contract().items():
        _compare_key(mismatches, f"{label}.{key}", params.get(key), expected)
    if mismatches:
        raise RuntimeError(
            "边界终止配置必须统一来自 envparameter.py；请用当前配置重新运行 "
            "train_env_model.py 后再启动 train_ego_rl.py。" + "; ".join(mismatches)
        )


def validate_formal_rl_locked_to_envmodel(env_params, algo_config, contract, context):
    wrapper = contract["environment"]
    env_contract = wrapper["environment"]
    safety = contract["algorithm_safety"]
    scenario = contract["scenario"]
    conditions = context.get("external_training_conditions", {})
    mismatches = []
    expected_signature = context.get("carla_environment_signature")
    expected_signature_hash = context.get("carla_environment_signature_sha256")
    expected_rl_contract = context.get("rl_algorithm_contract")
    expected_rl_contract_hash = context.get("rl_algorithm_contract_sha256")
    contract_rl_contract = contract.get("rl_algorithm_contract")
    contract_rl_contract_hash = contract.get("rl_algorithm_contract_sha256")
    if not expected_signature or not expected_signature_hash:
        raise RuntimeError(
            "环境模型训练上下文缺少完整 CARLA 参数签名；请先用当前 envparameter.py "
            "重新运行 train_env_model.py。"
        )
    if not isinstance(expected_rl_contract, dict) or not expected_rl_contract_hash:
        raise RuntimeError(
            "环境模型训练上下文缺少 RL/SLAC 训练契约；请先用当前 envparameter.py "
            "重新运行 train_env_model.py。"
        )
    if not isinstance(contract_rl_contract, dict) or not contract_rl_contract_hash:
        raise RuntimeError(
            "环境模型 reward_cost_contract 缺少 RL/SLAC 训练契约；"
            "请先用当前 envparameter.py 重新运行 train_env_model.py。"
        )
    current_signature = carla_environment_signature(env_params)
    comparable_current_signature = {
        key: value
        for key, value in current_signature.items()
        if key not in FORMAL_RL_SIGNATURE_RUNTIME_OVERRIDE_KEYS
    }
    comparable_expected_signature = {
        key: value
        for key, value in expected_signature.items()
        if key not in FORMAL_RL_SIGNATURE_RUNTIME_OVERRIDE_KEYS
    }
    current_signature_hash = hashlib.sha256(
        canonical_config_json(comparable_current_signature).encode("utf-8")
    ).hexdigest()
    expected_signature_hash = hashlib.sha256(
        canonical_config_json(comparable_expected_signature).encode("utf-8")
    ).hexdigest()
    _compare_key(
        mismatches,
        "carla_environment_signature_sha256",
        current_signature_hash,
        expected_signature_hash,
    )
    for key in sorted(
        set(comparable_current_signature) | set(comparable_expected_signature)
    ):
        _compare_key(
            mismatches,
            f"carla_environment_signature.{key}",
            comparable_current_signature.get(key),
            comparable_expected_signature.get(key),
        )

    current_rl_contract = envmodel_compatible_rl_algorithm_contract(
        rl_algorithm_contract(algo_config)
    )
    expected_rl_contract = envmodel_compatible_rl_algorithm_contract(
        expected_rl_contract
    )
    contract_rl_contract = envmodel_compatible_rl_algorithm_contract(
        contract_rl_contract
    )
    current_rl_contract_hash = hashlib.sha256(
        canonical_config_json(current_rl_contract).encode("utf-8")
    ).hexdigest()
    expected_rl_contract_hash = hashlib.sha256(
        canonical_config_json(expected_rl_contract).encode("utf-8")
    ).hexdigest()
    contract_rl_contract_hash = hashlib.sha256(
        canonical_config_json(contract_rl_contract).encode("utf-8")
    ).hexdigest()
    _compare_key(
        mismatches,
        "envmodel_compatible_rl_algorithm_contract_sha256",
        current_rl_contract_hash,
        expected_rl_contract_hash,
    )
    _compare_key(
        mismatches,
        "reward_cost_contract.envmodel_compatible_rl_algorithm_contract_sha256",
        contract_rl_contract_hash,
        expected_rl_contract_hash,
    )
    for key in sorted(set(current_rl_contract) | set(expected_rl_contract)):
        _compare_key(
            mismatches,
            f"rl_algorithm_contract.{key}",
            current_rl_contract.get(key),
            expected_rl_contract.get(key),
        )
        _compare_key(
            mismatches,
            f"reward_cost_contract.rl_algorithm_contract.{key}",
            contract_rl_contract.get(key),
            expected_rl_contract.get(key),
        )

    _compare_key(
        mismatches,
        "action_repeat",
        algo_config["action_repeat"],
        safety["action_repeat"],
    )
    _compare_key(
        mismatches,
        "cost_training_enabled",
        algo_config["cost_training_enabled"],
        safety.get("cost_training_enabled"),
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
        "download_speed_match_mode",
        "kmh_to_mps",
        "download_ego_desired_speed_kmh",
        "download_ego_cost_speed_limit_kmh",
        "download_npc_speed_policy",
        "download_npc_tm_speed_difference",
        "download_npc_tm_target_speed_mps",
        "download_npc_tm_ignore_lights_percentage",
        "download_npc_tm_distance_m",
        "desired_speed",
        "pid_target_speed_mps",
        "target_speed_mps",
        "max_allowed_speed_mps",
        "cost_desired_speed_mps",
        "cost_fast_speed_margin_mps",
        "continuous_accel_range",
        "continuous_steer_range",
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
        "collection_use_uniform_noise",
        "collection_accel_noise_uniform",
        "collection_steer_noise_uniform",
        "collection_route_guard_distance_m",
        "collection_route_guard_yaw_rad",
        "collection_route_mix_start",
        "collection_route_mix_end",
        "collection_route_mix_warmup_steps",
        "collection_pure_random_fraction",
        "collection_action_noise_start",
        "collection_action_noise_end",
        "collection_random_burst_prob_start",
        "collection_random_burst_prob_end",
        "collection_strict_route_enabled",
        "collection_recovery_route_deviation_m",
        "collection_recovery_yaw_rad",
        "collection_recovery_min_speed_mps",
        "collection_recovery_progress_epsilon_m",
        "collection_recovery_grace_steps",
        "collection_stalled_terminal_grace_steps",
        "collection_suppress_random_brake_when_slow",
        "collection_min_throttle_when_slow",
        "collection_min_normalized_accel",
        "collection_random_steer_limit",
        "collection_action_brake_cap",
        "collection_pid_noise_brake_cap",
        "control_smoothing_alpha",
        "max_accel_delta",
        "max_steer_delta",
        "max_steer_control_delta",
        "max_throttle_delta",
        "max_brake_delta",
        "formal_max_steer",
        "formal_max_steer_control_delta",
        "formal_speed_limit_control_enabled",
        "brake_deadband",
        "max_brake",
        "min_ego_speed",
        "anti_stall_speed",
        "min_moving_throttle",
        "anti_stall_throttle",
        "reset_start_speed",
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
        "formal_rl_disable_anti_stall": USER_FORMAL_RL_DISABLE_ANTI_STALL,
        "formal_speed_limit_control_enabled": USER_FORMAL_SPEED_LIMIT_CONTROL_ENABLED,
        "adaptive_control_enabled": False,
        "formal_curriculum_enabled": False,
        "formal_npc_curriculum_enabled": False,
        "formal_terminate_on_offroad": True,
    }
    expected_actor_only.update(shared_boundary_terminal_contract())
    for key, expected in expected_actor_only.items():
        _compare_key(mismatches, key, env_params.get(key), expected)

    if mismatches:
        raise RuntimeError("正式 RL 与 envmodel 契约不一致：" + "; ".join(mismatches))
