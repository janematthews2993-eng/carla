# ruff: noqa: E402
"""完整训练入口：envmodel 采集/训练后继续正式 RL。

CARLA 仿真环境参数只允许在 envparameter.py 修改；本文件只保留训练流程、
窗口、输出目录和算法训练超参数。
"""

import os

import envparameter as envcfg
from runtime_logging import runtime_logging_context
from train_safe_common import cli

# ==============================================================================
# 用户训练配置区：窗口按钮和训练流程在本文件配置；CARLA 环境参数在 envparameter.py 配置。
# ==============================================================================

# ------------------------------------------------------------------------------
# 顶部界面显示按钮
# ------------------------------------------------------------------------------
USER_SHOW_CARLA_UE4_WINDOW = False  # True：打开 CARLA UE4 主界面；False：使用离屏渲染。
USER_SHOW_PYGAME_WINDOW = False  # True：打开 pygame 传感器界面；False：关闭该界面。
USER_SHOW_OPENCV_PLAYBACK_WINDOW = False  # True：打开 OpenCV 训练图像回放窗口；False：关闭该窗口。

# 可视化总开关：三个窗口按钮都开启时才同时开启全部窗口。
USER_SHOW_ALL_VISUALIZATION_PAGES = (
    USER_SHOW_CARLA_UE4_WINDOW
    and USER_SHOW_PYGAME_WINDOW
    and USER_SHOW_OPENCV_PLAYBACK_WINDOW
)

# ------------------------------------------------------------------------------
# envmodel 采集与 latent 训练步数
# ------------------------------------------------------------------------------
USER_INITIAL_COLLECTION_STEPS = 10000  # 初始真实 CARLA 采集步数。
USER_INITIAL_LEARNING_STEPS = 20000  # latent/envmodel 预训练步数。

# ------------------------------------------------------------------------------
# 正式 RL 训练步数
# ------------------------------------------------------------------------------
USER_NUM_STEPS = 300000  # 正式 actor/critic/safety critic 训练步数。

# ------------------------------------------------------------------------------
# 输出目录与运行身份
# ------------------------------------------------------------------------------
USER_TRAINING_OUTPUT_ROOT = "training_runs"  # 训练结果、模型和断点保存根目录。
USER_ENV_MODEL_DIR = "envmodel"  # 环境模型固定保存目录。
USER_TRAINING_RUN_NAME = "active"  # training_runs/roundabout/ 下的运行名。

# ------------------------------------------------------------------------------
# 启动与续训模式
# ------------------------------------------------------------------------------
# "resume_latest"：读取当前 run 最新 checkpoint；"restart_from_collection"：从采集重新开始。
USER_TRAINING_START_MODE = "restart_from_collection"
USER_RESUME_TRAINING = USER_TRAINING_START_MODE == "resume_latest"

# ------------------------------------------------------------------------------
# checkpoint 与 TensorBoard 导出
# ------------------------------------------------------------------------------
USER_CHECKPOINT_INTERVAL = 0  # 0 表示按总步数自动推导保存间隔。
USER_CHECKPOINT_KEEP = 5  # 每阶段保留 checkpoint 数。
USER_EXPORT_TENSORBOARD_IMAGES = True  # 训练完成后导出 TensorBoard 图像。
USER_TENSORBOARD_IMAGE_FORMAT = "png"  # TensorBoard 图片格式。
USER_TENSORBOARD_IMAGE_DIR_NAME = "tensorboard_images"  # TensorBoard 图片目录。

# ------------------------------------------------------------------------------
# 随机种子、replay 与网络结构
# ------------------------------------------------------------------------------
USER_SEED = 0  # 随机种子。
USER_NUM_SEQUENCES = 10  # SLAC 连续序列长度。
USER_GAMMA_C = 0.995  # cost 折扣因子。
USER_BUFFER_SIZE = 2 * 10**5  # replay buffer 容量。
USER_FEATURE_DIM = 256  # 编码器特征维度。
USER_Z1_DIM = 32  # latent 第一层维度。
USER_Z2_DIM = 256  # latent 第二层维度。
USER_HIDDEN_UNITS = (256, 256)  # MLP 隐藏层宽度。
USER_BATCH_SIZE_LATENT = 32  # latent batch size。
USER_BATCH_SIZE_SAC = 128  # SAC batch size。

# ------------------------------------------------------------------------------
# 优化器与安全约束
# ------------------------------------------------------------------------------
USER_LR_SAC = 1e-4  # SAC 学习率。
USER_LR_LATENT = 1e-4  # latent/envmodel 学习率。
USER_START_ALPHA = 4e-3  # 初始熵系数。
USER_START_LAGRANGE = 0.02  # 初始安全拉格朗日乘子。
USER_BUDGET = 75.0  # episode cost 预算。
USER_GRAD_CLIP_NORM = 40.0  # 梯度裁剪阈值。
USER_TAU = 5e-3  # 目标网络软更新系数。
USER_TRAIN_STEPS_PER_ITER = 100  # 每轮训练更新步数。
USER_ENV_STEPS_PER_TRAIN_STEP = 100  # 环境步与训练步节奏。
USER_CONSOLE_PROGRESS_ONLY = False  # 是否只输出简洁控制台进度。

# 运行配置汇总：由上方 USER_* 参数自动组装，通常不要直接修改该字典。
USER_RUNTIME_CONFIG = {
    "output_root": USER_TRAINING_OUTPUT_ROOT,
    "run_name": USER_TRAINING_RUN_NAME,
    "initial_collection_steps": USER_INITIAL_COLLECTION_STEPS,
    "initial_learning_steps": USER_INITIAL_LEARNING_STEPS,
    "num_steps": USER_NUM_STEPS,
    "show_carla_ue4_window": USER_SHOW_CARLA_UE4_WINDOW,
    "show_pygame_window": USER_SHOW_PYGAME_WINDOW,
    "show_opencv_display": USER_SHOW_OPENCV_PLAYBACK_WINDOW,
    "show_reward_cost_window": False,
    "eval_interval": 25 * 10**3,
    "record_interval": 10**3,
    "num_eval_episodes": 10,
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

USER_CLI_DEFAULTS = {
    "initial_collection_steps": USER_INITIAL_COLLECTION_STEPS,
    "initial_learning_steps": USER_INITIAL_LEARNING_STEPS,
    "num_steps": USER_NUM_STEPS,
    "output_root": USER_TRAINING_OUTPUT_ROOT,
    "env_model_dir": os.path.join(envcfg.PROJECT_ROOT, USER_ENV_MODEL_DIR),
    "run_name": USER_TRAINING_RUN_NAME,
    "training_start_mode": USER_TRAINING_START_MODE,
    "resume_training": USER_RESUME_TRAINING,
    "show_all_visualization_pages": USER_SHOW_ALL_VISUALIZATION_PAGES,
    "enable_display": USER_SHOW_PYGAME_WINDOW,
    "show_opencv_display": USER_SHOW_OPENCV_PLAYBACK_WINDOW,
    "carla_render_offscreen": not USER_SHOW_CARLA_UE4_WINDOW,
    "checkpoint_interval": USER_CHECKPOINT_INTERVAL,
    "checkpoint_keep": USER_CHECKPOINT_KEEP,
    "export_tensorboard_images": USER_EXPORT_TENSORBOARD_IMAGES,
    "tensorboard_image_format": USER_TENSORBOARD_IMAGE_FORMAT,
    "tensorboard_image_dir_name": USER_TENSORBOARD_IMAGE_DIR_NAME,
    "seed": USER_SEED,
    "buffer_size": USER_BUFFER_SIZE,
}

USER_ALGORITHM_CONFIG = {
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
}


def _run(argv=None):
    envcfg.reject_carla_environment_cli_overrides(argv, "train_safe.py")
    cli(
        argv=argv,
        training_phase="full",
        default_overrides=USER_CLI_DEFAULTS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
    )


def main(argv=None):
    with runtime_logging_context(
        "train_safe",
        argv=argv,
        user_runtime_config=USER_RUNTIME_CONFIG,
        environment_params=envcfg.get_locked_environment_params(),
        algorithm_config=USER_ALGORITHM_CONFIG,
        cli_defaults=USER_CLI_DEFAULTS,
    ):
        _run(argv)


if __name__ == "__main__":
    main()
