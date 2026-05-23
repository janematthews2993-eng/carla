# ruff: noqa: E402
"""正式 ego RL 入口：只读取现有 envmodel，不重新采集或训练环境模型。"""

import os
import sys

import envparameter as envcfg
from train_safe_common import cli

# ==============================================================================
# 正式 RL 训练用户配置区：窗口按钮和训练流程在本文件配置；CARLA 环境参数在 envparameter.py 配置。
# ==============================================================================

# ------------------------------------------------------------------------------
# 顶部界面显示按钮
# ------------------------------------------------------------------------------
USER_SHOW_CARLA_UE4_WINDOW = False  # True：打开 CARLA UE4 主界面；False：使用离屏渲染。
USER_SHOW_PYGAME_WINDOW = False  # True：打开 pygame 传感器界面；False：关闭该界面。
USER_SHOW_OPENCV_PLAYBACK_WINDOW = False  # True：打开 OpenCV 训练图像回放窗口；False：关闭该窗口。
USER_SHOW_FORMAL_REWARD_COST_IMAGE_WINDOW = True  # True：打开每回合 reward/cost 实时曲线图像窗口；False：关闭该窗口。

# ------------------------------------------------------------------------------
# 输出目录与运行身份
# ------------------------------------------------------------------------------
# 训练输出根目录：正式 RL 的模型、日志、checkpoint 和 TensorBoard 都写到这里。
USER_OUTPUT_ROOT = os.path.join(envcfg.PROJECT_ROOT, "training_runs")

# 本次正式 RL 运行名：最终目录位于 training_runs/roundabout/ 下。
USER_RUN_NAME = "active"

# ------------------------------------------------------------------------------
# 正式 RL 步数与阶段开关
# ------------------------------------------------------------------------------
# 正式 RL 总环境步数：只控制 train_ego_rl.py 的 actor/critic 正式训练长度。
USER_NUM_STEPS = 300000

# 正式 RL 从 envmodel replay 离线 warmup 的 SAC/safety critic 更新次数。
USER_FORMAL_OFFLINE_WARMUP_UPDATES = 1000

# 正式 RL 是否冻结 latent/envmodel；用户要求不重新训练 envmodel，默认 True。
USER_FREEZE_LATENT_DURING_FORMAL_RL = True

# ------------------------------------------------------------------------------
# 评估、日志与保存
# ------------------------------------------------------------------------------
# 评估间隔步数：每隔多少环境步跑一次评估。
USER_EVAL_INTERVAL = 25 * 10**3

# 日志记录间隔步数：控制 TensorBoard/控制台记录频率。
USER_RECORD_INTERVAL = 10**3

# 每次评估的回合数：控制一次评估跑多少个 episode。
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

# SLAC 序列长度：从 envmodel replay 中读取连续序列的长度。
USER_NUM_SEQUENCES = 10

# cost 折扣因子：正式 RL 启动后必须等于 envmodel 契约。
USER_GAMMA_C = 0.995

# replay buffer 容量：正式 RL 训练期间保存交互数据的最大容量。
USER_BUFFER_SIZE = 2 * 10**5

# SLAC 特征维度：必须与 envmodel 网络结构兼容。
USER_FEATURE_DIM = 256

# latent 第一层随机变量维度：必须与 envmodel 网络结构兼容。
USER_Z1_DIM = 32

# latent 第二层随机变量维度：必须与 envmodel 网络结构兼容。
USER_Z2_DIM = 256

# actor/critic/latent MLP 隐藏层宽度：必须与加载权重结构兼容。
USER_HIDDEN_UNITS = (256, 256)

# latent batch size：正式 RL 默认冻结 latent，仅保留为算法构造兼容参数。
USER_BATCH_SIZE_LATENT = 32

# SAC batch size：正式 RL 更新 actor/critic/safety critic 使用。
USER_BATCH_SIZE_SAC = 128

# ------------------------------------------------------------------------------
# 优化器与安全约束
# ------------------------------------------------------------------------------
# SAC 学习率：正式 RL actor/critic/safety critic 优化器使用。
USER_LR_SAC = 1e-4

# latent 学习率：正式 RL 默认冻结 latent，仅保留为算法构造兼容参数。
USER_LR_LATENT = 1e-4

# 初始熵系数：控制 SAC 探索熵项初值。
USER_START_ALPHA = 4e-3

# 正式 RL 阶段安全拉格朗日乘子初值。
USER_START_LAGRANGE = 0.1

# episode 级 cost 预算：正式 RL 启动后必须等于 envmodel 契约。
USER_BUDGET = 75.0

# 梯度裁剪阈值：防止正式 RL 网络更新时梯度过大。
USER_GRAD_CLIP_NORM = 40.0

# 目标网络软更新系数：控制 critic 目标网络更新速度。
USER_TAU = 5e-3

# 每轮训练的梯度更新步数：控制每个训练循环内的网络更新次数。
USER_TRAIN_STEPS_PER_ITER = 100

# 每轮训练对应的环境步跨度：控制环境交互和训练更新的节奏关系。
USER_ENV_STEPS_PER_TRAIN_STEP = 100

# ------------------------------------------------------------------------------
# 启动模式
# ------------------------------------------------------------------------------
# 正式 RL 启动按钮：1 基于已完成 envmodel 新开正式 RL；2 自动续训最近未完成正式 RL。
USER_RL_TRAINING_START_BUTTON = 1
USER_RL_TRAINING_START_BUTTON_OPTIONS = {
    # 选项 1：从已完成 envmodel 新建一个正式 RL 运行。
    1: "restart_formal_rl",
    # 选项 2：自动查找最近未完成的正式 RL checkpoint 并续训。
    2: "resume_latest_unfinished",
}

# 是否只在控制台输出简洁进度。
USER_CONSOLE_PROGRESS_ONLY = False

# ------------------------------------------------------------------------------
# 自动派生参数：来自 envparameter.py，只读使用，禁止在本文件改环境值。
# ------------------------------------------------------------------------------
# 每回合高层步数上限：从唯一环境配置入口读取，避免入口脚本覆盖环境。
USER_MAX_EPISODE_STEPS = envcfg.USER_MAX_EPISODE_STEPS

# 运行配置汇总：由上方 USER_* 参数自动组装，通常不要直接修改该字典。
USER_RUNTIME_CONFIG = {
    "output_root": USER_OUTPUT_ROOT,
    "run_name": USER_RUN_NAME,
    "num_steps": USER_NUM_STEPS,
    "max_episode_steps": USER_MAX_EPISODE_STEPS,
    "formal_offline_warmup_updates": USER_FORMAL_OFFLINE_WARMUP_UPDATES,
    "freeze_latent_during_formal_rl": USER_FREEZE_LATENT_DURING_FORMAL_RL,
    "show_carla_ue4_window": USER_SHOW_CARLA_UE4_WINDOW,
    "show_pygame_window": USER_SHOW_PYGAME_WINDOW,
    "show_opencv_display": USER_SHOW_OPENCV_PLAYBACK_WINDOW,
    "show_reward_cost_window": USER_SHOW_FORMAL_REWARD_COST_IMAGE_WINDOW,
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
    "rl_training_start_button": USER_RL_TRAINING_START_BUTTON,
    "rl_training_start_button_options": USER_RL_TRAINING_START_BUTTON_OPTIONS,
    "console_progress_only": USER_CONSOLE_PROGRESS_ONLY,
}

FORMAL_RL_ENTRYPOINT_SCRIPT = "train_ego_rl.py"
FORMAL_RL_TRAINING_PHASE = "formal_rl"

LOCKED_FORMAL_CLI_OPTIONS = {
    "--env-model-dir",
    "--initial_collection_steps",
    "--initial-collection-steps",
    "--initial_learning_steps",
    "--initial-learning-steps",
    "--num-vehicles",
    "--npc-spawn-exclusion-radius",
    "--desired-speed",
    "--cost-desired-speed-mps",
    "--formal-max-steer",
    "--formal-max-steer-control-delta",
    "--max-steer-delta",
    "--max-steer-control-delta",
    "--min-ego-speed",
    "--anti-stall-speed",
    "--min-moving-throttle",
    "--anti-stall-throttle",
    "--max-brake",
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
LOCKED_FORMAL_CLI_PREFIXES = ("--tm-", "--no-tm-")

# envmodel 读取目录只读别名：真实路径在 envparameter.py 中统一配置。
USER_ENV_MODEL_DIR = envcfg.USER_ENV_MODEL_DIR

# 算法配置派生值：由 USER_RUNTIME_CONFIG 生成，正式 RL 会再用 envmodel 契约校验。
USER_ALGORITHM_CONFIG = envcfg.make_algorithm_config(
    FORMAL_RL_TRAINING_PHASE, USER_RUNTIME_CONFIG
)

# 环境参数派生值：由 envparameter.py 环境契约和本入口运行配置生成。
USER_ENVIRONMENT_PARAMS = envcfg.make_environment_params(
    FORMAL_RL_TRAINING_PHASE, USER_RUNTIME_CONFIG
)

# CLI 默认值派生值：保证 train_ego_rl.py 固定以 formal_rl 阶段启动。
USER_CLI_DEFAULTS = envcfg.make_cli_defaults(
    FORMAL_RL_TRAINING_PHASE, USER_RUNTIME_CONFIG
)


def _is_help_requested(argv):
    # 帮助参数只展示 CLI 说明，不触发 envmodel 契约检查。
    cli_args = sys.argv[1:] if argv is None else list(argv)
    return any(arg in ("-h", "--help") for arg in cli_args)


def _reject_cli_formal_locked_overrides(argv):
    cli_args = sys.argv[1:] if argv is None else list(argv)
    for arg in cli_args:
        option = arg.split("=", 1)[0]
        if option in LOCKED_FORMAL_CLI_OPTIONS or option.startswith(
            LOCKED_FORMAL_CLI_PREFIXES
        ):
            raise RuntimeError(
                "正式 RL 的 envmodel/交通流/速度/actor-only 控制参数只能在 "
                f"envparameter.py 中统一配置，请删除命令行覆盖：{option}"
            )


def _prepare_locked_environment_model():
    metadata = envcfg.load_environment_model_metadata()
    contract = envcfg.load_environment_model_contract(metadata)
    context = envcfg.load_environment_model_context(metadata)
    envcfg.apply_environment_model_contract(USER_ENVIRONMENT_PARAMS, contract)
    envcfg.apply_environment_model_training_context(USER_ENVIRONMENT_PARAMS, context)
    safety = contract["algorithm_safety"]
    USER_ALGORITHM_CONFIG["action_repeat"] = int(safety["action_repeat"])
    USER_ALGORITHM_CONFIG["budget"] = float(safety["budget"])
    USER_ALGORITHM_CONFIG["gamma_c"] = float(safety["gamma_c"])
    USER_ALGORITHM_CONFIG["max_episode_steps"] = USER_ENVIRONMENT_PARAMS[
        "max_time_episode"
    ]
    USER_CLI_DEFAULTS["desired_speed"] = USER_ENVIRONMENT_PARAMS["desired_speed"]
    USER_CLI_DEFAULTS["cost_desired_speed_mps"] = USER_ENVIRONMENT_PARAMS[
        "cost_desired_speed_mps"
    ]
    USER_CLI_DEFAULTS["max_episode_steps"] = USER_ENVIRONMENT_PARAMS[
        "max_time_episode"
    ]
    envcfg.validate_formal_rl_locked_to_envmodel(
        USER_ENVIRONMENT_PARAMS,
        USER_ALGORITHM_CONFIG,
        contract,
        context,
    )
    return metadata


def _print_formal_rl_startup_banner(metadata):
    print("=" * 72)
    print(f"ENTRYPOINT={FORMAL_RL_ENTRYPOINT_SCRIPT}")
    print(f"TRAINING_PHASE={FORMAL_RL_TRAINING_PHASE}")
    print(f"ENV_MODEL_DIR={USER_ENV_MODEL_DIR}")
    print(f"ENV_MODEL_SOURCE={metadata.get('source_log_dir')}")
    print(f"NUM_STEPS={USER_NUM_STEPS}")
    print(f"NPC_VEHICLES={USER_ENVIRONMENT_PARAMS['number_of_vehicles']}")
    print(f"EGO_SPEED={USER_ENVIRONMENT_PARAMS['target_speed_mps']:.1f}m/s")
    print(f"BUDGET={USER_ALGORITHM_CONFIG['budget']}")
    print("FORMAL_RL_CONTROL=actor_only_no_pid_no_anti_stall_no_steer_clamp")
    print(f"FORMAL_OFFLINE_WARMUP_UPDATES={USER_FORMAL_OFFLINE_WARMUP_UPDATES}")
    print(f"FREEZE_LATENT_DURING_FORMAL_RL={USER_FREEZE_LATENT_DURING_FORMAL_RL}")
    print(f"REWARD_COST_WINDOW={USER_SHOW_FORMAL_REWARD_COST_IMAGE_WINDOW}")
    print("=" * 72)


def main(argv=None):
    _reject_cli_formal_locked_overrides(argv)
    if not _is_help_requested(argv):
        metadata = _prepare_locked_environment_model()
        _print_formal_rl_startup_banner(metadata)
    cli(
        argv=argv,
        training_phase=FORMAL_RL_TRAINING_PHASE,
        default_overrides=USER_CLI_DEFAULTS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
    )


if __name__ == "__main__":
    main()
