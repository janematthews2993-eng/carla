# ruff: noqa: E402
"""训练 envmodel：只执行环境采集和 latent 预训练。"""

import os
import sys

import envparameter as envcfg
from train_safe_common import cli

# ==============================================================================
# envmodel 采集和训练用户配置区：窗口按钮和训练流程在本文件配置；CARLA 环境参数在 envparameter.py 配置。
# ==============================================================================

# ------------------------------------------------------------------------------
# 顶部界面显示按钮
# ------------------------------------------------------------------------------
USER_SHOW_CARLA_UE4_WINDOW = False  # True：打开 CARLA UE4 主界面；False：使用离屏渲染。
USER_SHOW_PYGAME_WINDOW = True  # True：打开 pygame 传感器界面；False：关闭该界面。
USER_SHOW_OPENCV_PLAYBACK_WINDOW = (
    False  # True：打开 OpenCV 训练图像回放窗口；False：关闭该窗口。
)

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
USER_INITIAL_COLLECTION_STEPS = 40000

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
    "initial_learning_steps": USER_INITIAL_LEARNING_STEPS,
    "num_steps": ENV_MODEL_INTERNAL_PROGRESS_STEPS,
    "show_carla_ue4_window": USER_SHOW_CARLA_UE4_WINDOW,
    "show_pygame_window": USER_SHOW_PYGAME_WINDOW,
    "show_opencv_display": USER_SHOW_OPENCV_PLAYBACK_WINDOW,
    "show_reward_cost_window": False,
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

LOCKED_ENV_MODEL_CLI_OPTIONS = {
    "--num_steps",
    "--num-steps",
    "--training-start-mode",
    "--resume-training",
    "--no-resume-training",
    "--num-vehicles",
    "--max-episode-steps",
    "--port",
    "--town",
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
    "--min-ego-speed",
    "--anti-stall-speed",
    "--min-moving-throttle",
    "--anti-stall-throttle",
    "--reset-start-speed",
    "--physics-ticks-per-step",
    "--sensor-wait-timeout",
    "--show-all-visualization-pages",
    "--no-show-all-visualization-pages",
    "--enable-display",
    "--no-enable-display",
    "--show-opencv-display",
    "--no-show-opencv-display",
    "--carla-render-offscreen",
    "--no-carla-render-offscreen",
    "--show-formal-reward-window",
    "--no-show-formal-reward-window",
}
LOCKED_ENV_MODEL_CLI_PREFIXES = (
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
    "--carla-no-rendering-mode",
    "--no-carla-no-rendering-mode",
)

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


def _reject_env_model_locked_overrides(argv):
    cli_args = sys.argv[1:] if argv is None else list(argv)
    for arg in cli_args:
        option = arg.split("=", 1)[0]
        if option in LOCKED_ENV_MODEL_CLI_OPTIONS or option.startswith(
            LOCKED_ENV_MODEL_CLI_PREFIXES
        ):
            raise RuntimeError(
                "train_env_model.py 只允许环境采集和环境模型训练配置，请删除命令行覆盖："
                f"{option}"
            )


def main(argv=None):
    _reject_env_model_locked_overrides(argv)
    cli(
        argv=argv,
        training_phase="env_model",
        default_overrides=USER_CLI_DEFAULTS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
    )


if __name__ == "__main__":
    main()
