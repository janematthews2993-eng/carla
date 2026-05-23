# ruff: noqa: E402
"""训练 envmodel：只执行环境采集和 latent 预训练。"""

import os

import envparameter as envcfg
from runtime_logging import runtime_logging_context
from train_safe_common import cli

# ==============================================================================
# envmodel 采集和训练用户配置区：只保留训练步数和非 CARLA 训练超参；CARLA 环境参数在 envparameter.py 配置。
# ==============================================================================

# ------------------------------------------------------------------------------
# 输出目录与运行身份
# ------------------------------------------------------------------------------
# 训练输出根目录：envmodel 采集数据、模型、日志和 TensorBoard 都写到这里。
USER_OUTPUT_ROOT = os.path.join(envcfg.PROJECT_ROOT, "training_runs")

# 本次 envmodel 训练运行名：最终目录位于 training_runs/roundabout/ 下。
USER_RUN_NAME = "envmodel"

# ------------------------------------------------------------------------------
# envmodel 采集与 latent 训练步数
# ------------------------------------------------------------------------------
# 初始环境采集步数：只采集真实 CARLA 交互数据，不更新策略。
USER_INITIAL_COLLECTION_STEPS = 2000

# 采集课程比例：由 USER_INITIAL_COLLECTION_STEPS 自动换算成三阶段步数。
# 默认 2000 步时为 explore=900、mixed=800、strict=300。
USER_COLLECTION_EXPLORE_FRACTION = 0.45
USER_COLLECTION_MIXED_FRACTION = 0.40
USER_COLLECTION_STRICT_ROUTE_FRACTION = 0.15

# envmodel 环境采集流畅性参数：只影响 train_env_model.py 的采集阶段。
USER_COLLECTION_ROUTE_MIX_START = 0.00
USER_COLLECTION_ROUTE_MIX_END = 1.00
USER_COLLECTION_ACTION_NOISE_START = 0.28
USER_COLLECTION_ACTION_NOISE_END = 0.03
USER_COLLECTION_RANDOM_BURST_PROB_START = 0.08
USER_COLLECTION_RANDOM_BURST_PROB_END = 0.00
USER_COLLECTION_SAFE_RANDOM_DEVIATION_M = 2.00
USER_COLLECTION_SAFE_RANDOM_YAW_RAD = 0.75
USER_COLLECTION_SAFE_RANDOM_MIN_SPEED_MPS = 1.00
USER_COLLECTION_SAFE_RANDOM_STEER_LIMIT = 0.75
USER_COLLECTION_SAFE_ACTION_NOISE_START = 0.30
USER_COLLECTION_SAFE_RANDOM_BURST_PROB_START = 0.10
USER_COLLECTION_ACCEL_NOISE_UNIFORM = 0.16
USER_COLLECTION_STEER_NOISE_UNIFORM = 0.12
USER_COLLECTION_RECOVERY_ROUTE_DEVIATION_M = 2.20
USER_COLLECTION_RECOVERY_YAW_RAD = 0.75
USER_COLLECTION_RECOVERY_MIN_SPEED_MPS = 1.20
USER_COLLECTION_RECOVERY_PROGRESS_EPSILON_M = 0.06
USER_COLLECTION_RECOVERY_GRACE_STEPS = 0
USER_COLLECTION_RECOVERY_LATCH_STEPS = 12
USER_COLLECTION_RECOVERY_THROTTLE_FLOOR = 0.55
USER_COLLECTION_STALLED_TERMINAL_GRACE_STEPS = 80
USER_COLLECTION_MIN_THROTTLE_WHEN_SLOW = 0.52
USER_COLLECTION_MIN_NORMALIZED_ACCEL = 0.12
USER_COLLECTION_LOW_SPEED_MIN_NORMALIZED_ACCEL = 0.18
USER_COLLECTION_RANDOM_STEER_LIMIT = 0.50
USER_COLLECTION_ACTION_BRAKE_CAP = 0.03
USER_COLLECTION_PID_NOISE_BRAKE_CAP = 0.03

# 初始 latent/envmodel 学习步数：使用已采集 replay 预训练环境模型。
USER_INITIAL_LEARNING_STEPS = 80000

# ------------------------------------------------------------------------------
# 评估、日志与保存
# ------------------------------------------------------------------------------
# 评估间隔步数：envmodel 阶段通常不进入正式评估，仅保留共享框架配置。
USER_EVAL_INTERVAL = 25 * 10**3

# 日志记录间隔步数：控制 TensorBoard/控制台记录频率。
USER_RECORD_INTERVAL = 10**3

# 每次评估的回合数：envmodel 阶段通常不触发正式 RL 评估。
USER_NUM_EVAL_EPISODES = 10

# 自动保存间隔；0 表示按总步数自动推导。
USER_CHECKPOINT_INTERVAL = 0

# 每阶段最多保留的 checkpoint 数。
USER_CHECKPOINT_KEEP = 5

# 训练成功后是否导出 TensorBoard 图片。
USER_EXPORT_TENSORBOARD_IMAGES = True

# TensorBoard 图片导出格式。
USER_TENSORBOARD_IMAGE_FORMAT = "png"

# TensorBoard 图片导出目录名。
USER_TENSORBOARD_IMAGE_DIR_NAME = "tensorboard_images"

# ------------------------------------------------------------------------------
# 随机种子、replay 与网络结构
# ------------------------------------------------------------------------------
# 随机种子。
USER_SEED = 0

# SLAC 序列长度：latent/envmodel 从 replay 中取连续序列的长度。
USER_NUM_SEQUENCES = 10

# cost 折扣因子：写入 envmodel 契约，正式 RL 必须保持一致。
USER_GAMMA_C = 0.995

# replay buffer 容量：控制环境采集数据最多保存多少 transition。
USER_BUFFER_SIZE = 2 * 10**5

# SLAC 特征维度：编码器输出特征大小。
USER_FEATURE_DIM = 256

# latent 第一层随机变量维度。
USER_Z1_DIM = 32

# latent 第二层随机变量维度。
USER_Z2_DIM = 256

# actor/critic/latent MLP 隐藏层宽度。
USER_HIDDEN_UNITS = (256, 256)

# latent/envmodel 训练 batch size。
USER_BATCH_SIZE_LATENT = 32

# SAC 网络 batch size：envmodel 阶段保留为共享算法构造参数。
USER_BATCH_SIZE_SAC = 128

# ------------------------------------------------------------------------------
# 优化器与安全约束
# ------------------------------------------------------------------------------
# SAC 学习率：envmodel 阶段不进行正式 RL，仅保留为共享算法构造参数。
USER_LR_SAC = 1e-4

# latent/envmodel 学习率。
USER_LR_LATENT = 1e-4

# 初始熵系数：envmodel 阶段不更新 actor，仅保留为共享算法构造参数。
USER_START_ALPHA = 4e-3

# envmodel 阶段安全拉格朗日乘子初值。
USER_START_LAGRANGE = 0.02

# episode 级 cost 预算：必须和论文/envmodel 契约一致。
USER_BUDGET = 75.0

# 梯度裁剪阈值：防止 latent/envmodel 更新时梯度过大。
USER_GRAD_CLIP_NORM = 40.0

# 目标网络软更新系数：共享算法构造参数。
USER_TAU = 5e-3

# 每轮训练的梯度更新步数：控制训练器每次循环执行多少次网络更新。
USER_TRAIN_STEPS_PER_ITER = 100

# 每轮训练对应的环境步跨度：控制环境步和训练更新的节奏关系。
USER_ENV_STEPS_PER_TRAIN_STEP = 100

# 控制台是否只输出正式 RL 简洁进度；envmodel 阶段固定 False。
USER_CONSOLE_PROGRESS_ONLY = False

# envmodel 入口不配置正式 RL 总步数；共享训练框架仍需要 num_steps
# 作为日志/checkpoint 进度基准，不会触发正式 RL。
ENV_MODEL_INTERNAL_PROGRESS_STEPS = (
    USER_INITIAL_COLLECTION_STEPS + USER_INITIAL_LEARNING_STEPS
)

# 运行配置汇总：由上方 USER_* 参数自动组装，通常不要直接修改该字典。
USER_RUNTIME_CONFIG = {
    "output_root": USER_OUTPUT_ROOT,
    "run_name": USER_RUN_NAME,
    "initial_collection_steps": USER_INITIAL_COLLECTION_STEPS,
    "collection_explore_fraction": USER_COLLECTION_EXPLORE_FRACTION,
    "collection_mixed_fraction": USER_COLLECTION_MIXED_FRACTION,
    "collection_strict_route_fraction": USER_COLLECTION_STRICT_ROUTE_FRACTION,
    "collection_route_mix_start": USER_COLLECTION_ROUTE_MIX_START,
    "collection_route_mix_end": USER_COLLECTION_ROUTE_MIX_END,
    "collection_action_noise_start": USER_COLLECTION_ACTION_NOISE_START,
    "collection_action_noise_end": USER_COLLECTION_ACTION_NOISE_END,
    "collection_random_burst_prob_start": USER_COLLECTION_RANDOM_BURST_PROB_START,
    "collection_random_burst_prob_end": USER_COLLECTION_RANDOM_BURST_PROB_END,
    "collection_safe_random_deviation_m": USER_COLLECTION_SAFE_RANDOM_DEVIATION_M,
    "collection_safe_random_yaw_rad": USER_COLLECTION_SAFE_RANDOM_YAW_RAD,
    "collection_safe_random_min_speed_mps": USER_COLLECTION_SAFE_RANDOM_MIN_SPEED_MPS,
    "collection_safe_random_steer_limit": USER_COLLECTION_SAFE_RANDOM_STEER_LIMIT,
    "collection_safe_action_noise_start": USER_COLLECTION_SAFE_ACTION_NOISE_START,
    "collection_safe_random_burst_prob_start": (
        USER_COLLECTION_SAFE_RANDOM_BURST_PROB_START
    ),
    "collection_accel_noise_uniform": USER_COLLECTION_ACCEL_NOISE_UNIFORM,
    "collection_steer_noise_uniform": USER_COLLECTION_STEER_NOISE_UNIFORM,
    "collection_recovery_route_deviation_m": USER_COLLECTION_RECOVERY_ROUTE_DEVIATION_M,
    "collection_recovery_yaw_rad": USER_COLLECTION_RECOVERY_YAW_RAD,
    "collection_recovery_min_speed_mps": USER_COLLECTION_RECOVERY_MIN_SPEED_MPS,
    "collection_recovery_progress_epsilon_m": USER_COLLECTION_RECOVERY_PROGRESS_EPSILON_M,
    "collection_recovery_grace_steps": USER_COLLECTION_RECOVERY_GRACE_STEPS,
    "collection_recovery_latch_steps": USER_COLLECTION_RECOVERY_LATCH_STEPS,
    "collection_recovery_throttle_floor": USER_COLLECTION_RECOVERY_THROTTLE_FLOOR,
    "collection_stalled_terminal_grace_steps": (
        USER_COLLECTION_STALLED_TERMINAL_GRACE_STEPS
    ),
    "collection_min_throttle_when_slow": USER_COLLECTION_MIN_THROTTLE_WHEN_SLOW,
    "collection_min_normalized_accel": USER_COLLECTION_MIN_NORMALIZED_ACCEL,
    "collection_low_speed_min_normalized_accel": (
        USER_COLLECTION_LOW_SPEED_MIN_NORMALIZED_ACCEL
    ),
    "collection_random_steer_limit": USER_COLLECTION_RANDOM_STEER_LIMIT,
    "collection_action_brake_cap": USER_COLLECTION_ACTION_BRAKE_CAP,
    "collection_pid_noise_brake_cap": USER_COLLECTION_PID_NOISE_BRAKE_CAP,
    "initial_learning_steps": USER_INITIAL_LEARNING_STEPS,
    "num_steps": ENV_MODEL_INTERNAL_PROGRESS_STEPS,
    "show_carla_ue4_window": envcfg.USER_ENV_MODEL_SHOW_CARLA_UE4_WINDOW,
    "show_pygame_window": envcfg.USER_ENV_MODEL_SHOW_PYGAME_WINDOW,
    "show_opencv_display": envcfg.USER_ENV_MODEL_SHOW_OPENCV_DISPLAY,
    "show_reward_cost_window": envcfg.USER_ENV_MODEL_SHOW_FORMAL_REWARD_WINDOW,
    "eval_interval": USER_EVAL_INTERVAL,
    "record_interval": USER_RECORD_INTERVAL,
    "num_eval_episodes": USER_NUM_EVAL_EPISODES,
    "checkpoint_interval": USER_CHECKPOINT_INTERVAL,
    "checkpoint_keep": USER_CHECKPOINT_KEEP,
    "export_tensorboard_images": USER_EXPORT_TENSORBOARD_IMAGES,
    "tensorboard_image_format": USER_TENSORBOARD_IMAGE_FORMAT,
    "tensorboard_image_dir_name": USER_TENSORBOARD_IMAGE_DIR_NAME,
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
    "grad_clip_norm": USER_GRAD_CLIP_NORM,
    "tau": USER_TAU,
    "train_steps_per_iter": USER_TRAIN_STEPS_PER_ITER,
    "env_steps_per_train_step": USER_ENV_STEPS_PER_TRAIN_STEP,
    "console_progress_only": USER_CONSOLE_PROGRESS_ONLY,
}

# envmodel 输出目录别名：真实路径在 envparameter.py 中统一配置。
USER_ENV_MODEL_DIR = envcfg.USER_ENV_MODEL_DIR

# 算法配置派生值：由 USER_RUNTIME_CONFIG 生成，传给共享训练器。
USER_ALGORITHM_CONFIG = envcfg.make_algorithm_config("env_model", USER_RUNTIME_CONFIG)

# 环境参数派生值：由 envparameter.py 环境契约和本入口运行配置生成。
USER_ENVIRONMENT_PARAMS = envcfg.make_environment_params(
    "env_model", USER_RUNTIME_CONFIG
)

# CLI 默认值派生值：保证 train_env_model.py 固定以 env_model 阶段启动。
USER_CLI_DEFAULTS = envcfg.make_cli_defaults("env_model", USER_RUNTIME_CONFIG)


def _run(argv=None):
    envcfg.reject_carla_environment_cli_overrides(argv, "train_env_model.py")
    cli(
        argv=argv,
        training_phase="env_model",
        default_overrides=USER_CLI_DEFAULTS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
        environment_params_overrides=USER_ENVIRONMENT_PARAMS,
    )


def main(argv=None):
    with runtime_logging_context(
        "train_env_model",
        argv=argv,
        user_runtime_config=USER_RUNTIME_CONFIG,
        environment_params=USER_ENVIRONMENT_PARAMS,
        algorithm_config=USER_ALGORITHM_CONFIG,
        cli_defaults=USER_CLI_DEFAULTS,
    ):
        _run(argv)


if __name__ == "__main__":
    main()
