# ruff: noqa: E402
"""训练 envmodel：只执行环境采集和 latent 预训练。"""

import json
import os
import runpy
import sys

import envparameter as envcfg
from runtime_logging import runtime_logging_context
from train_safe_common import cli, validate_entrypoint_environment_expectation

# ==============================================================================
# envmodel 采集和训练用户配置区：只保留训练步数和非 CARLA 训练超参；CARLA 环境参数在 envparameter.py 配置。
# ==============================================================================

# ------------------------------------------------------------------------------
# 输出目录与运行身份
# ------------------------------------------------------------------------------
# 训练输出根目录：envmodel 采集数据、模型、日志和 TensorBoard 都写到这里。
USER_OUTPUT_ROOT = envcfg.USER_ENV_MODEL_DIR

# 运行日志根目录：stdout/stderr/events/training_steps/carla_ticks 全部写入 envmodel。
USER_RUNTIME_LOG_ROOT = os.path.join(USER_OUTPUT_ROOT, "runtime_logs")

# 本次 envmodel 训练运行名：最终目录位于 envmodel/roundabout/ 下。
USER_RUN_NAME = "envmodel"

# ------------------------------------------------------------------------------
# envmodel 采集与 latent 训练步数
# ------------------------------------------------------------------------------
# 初始环境采集步数：只采集真实 CARLA 交互数据，不更新策略。
USER_INITIAL_COLLECTION_STEPS = 1000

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
    "runtime_log_root": USER_RUNTIME_LOG_ROOT,
    "run_name": USER_RUN_NAME,
    "initial_collection_steps": USER_INITIAL_COLLECTION_STEPS,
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
ENV_MODEL_ENTRYPOINT_SCRIPT = "train_env_model.py"
ENV_MODEL_TRAINING_PHASE = "env_model"
FORMAL_RL_ENTRYPOINT_SCRIPT = "train_ego_rl.py"
FORMAL_RL_TRAINING_PHASE = "formal_rl"

# 算法配置派生值：由 USER_RUNTIME_CONFIG 生成，传给共享训练器。
USER_ALGORITHM_CONFIG = envcfg.make_algorithm_config("env_model", USER_RUNTIME_CONFIG)

# 环境参数派生值：由 envparameter.py 环境契约和本入口运行配置生成。
USER_ENVIRONMENT_PARAMS = envcfg.make_environment_params(
    "env_model", USER_RUNTIME_CONFIG
)

# CLI 默认值派生值：保证 train_env_model.py 固定以 env_model 阶段启动。
USER_CLI_DEFAULTS = envcfg.make_cli_defaults("env_model", USER_RUNTIME_CONFIG)

FORCE_ENVMODEL_RETRAIN_FLAG = "--force-envmodel-retrain"
ENVMODEL_HANDOFF_PREFLIGHT_ENV = "SAFE_E2E_ENVMODEL_HANDOFF_PREFLIGHT"

LOCKED_ENVMODEL_STEP_CLI_OPTIONS = frozenset(
    {
        "--initial_collection_steps",
        "--initial-collection-steps",
        "--initial_learning_steps",
        "--initial-learning-steps",
        "--num_steps",
        "--num-steps",
    }
)


def _argv_list(argv):
    return sys.argv[1:] if argv is None else list(argv)


def _extract_force_envmodel_retrain_flag(argv):
    cli_args = _argv_list(argv)
    force_retrain = False
    for arg in cli_args:
        if arg == FORCE_ENVMODEL_RETRAIN_FLAG:
            force_retrain = True
            continue
        if arg.startswith(f"{FORCE_ENVMODEL_RETRAIN_FLAG}="):
            raise RuntimeError(f"{FORCE_ENVMODEL_RETRAIN_FLAG} 不接受取值。")
    return force_retrain, cli_args


def _is_help_requested(argv):
    return any(arg in ("-h", "--help") for arg in _argv_list(argv))


def _load_existing_envmodel_metadata():
    metadata_path = os.path.join(USER_ENV_MODEL_DIR, "metadata.json")
    if not os.path.exists(metadata_path):
        return None
    try:
        with open(metadata_path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"envmodel metadata 无法读取：{metadata_path}") from exc


def _existing_envmodel_is_complete(metadata):
    if not isinstance(metadata, dict):
        return False
    if str(metadata.get("phase", "")) != "latent_pretraining_complete":
        return False
    required_paths = [
        os.path.join(USER_ENV_MODEL_DIR, "latent.pth"),
        os.path.join(USER_ENV_MODEL_DIR, "replay_buffer.pt"),
        os.path.join(USER_ENV_MODEL_DIR, "metadata.json"),
    ]
    if any(not os.path.exists(path) for path in required_paths):
        return False
    for key in ("collection_step", "latent_pretrain_step", "replay_samples"):
        try:
            if int(metadata.get(key, 0)) <= 0:
                return False
        except (TypeError, ValueError):
            return False
    return True


def _formal_rl_handoff_argv():
    target_script = os.path.join(envcfg.PROJECT_ROOT, FORMAL_RL_ENTRYPOINT_SCRIPT)
    argv = [
        target_script,
        "--env-model-dir",
        os.path.abspath(USER_ENV_MODEL_DIR),
    ]
    if os.environ.get(ENVMODEL_HANDOFF_PREFLIGHT_ENV, "").strip() == "1":
        argv.append("--formal-rl-preflight")
    return argv


def handoff_to_formal_rl_if_envmodel_complete(force_retrain):
    metadata = _load_existing_envmodel_metadata()
    if force_retrain or not _existing_envmodel_is_complete(metadata):
        return False

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["SAFE_E2E_EXPECT_ENTRYPOINT"] = FORMAL_RL_ENTRYPOINT_SCRIPT
    os.environ["SAFE_E2E_EXPECT_PHASE"] = FORMAL_RL_TRAINING_PHASE

    target_argv = _formal_rl_handoff_argv()
    print("=" * 72)
    print("ENVMODEL_COMPLETE_HANDOFF_TO_FORMAL_RL=1")
    print(f"SOURCE_ENTRYPOINT={ENV_MODEL_ENTRYPOINT_SCRIPT}")
    print(f"TARGET_ENTRYPOINT={FORMAL_RL_ENTRYPOINT_SCRIPT}")
    print(f"TARGET_PHASE={FORMAL_RL_TRAINING_PHASE}")
    print("WILL_COLLECT_ENVIRONMENT_DATA=0")
    print(f"ENV_MODEL_DIR={os.path.abspath(USER_ENV_MODEL_DIR)}")
    print(f"ENV_MODEL_PHASE={metadata.get('phase')}")
    print("=" * 72)
    sys.stdout.flush()
    sys.stderr.flush()

    previous_argv = sys.argv[:]
    try:
        sys.argv = target_argv
        runpy.run_path(target_argv[0], run_name="__main__")
    finally:
        sys.argv = previous_argv
    return True


def reject_envmodel_step_cli_overrides(argv):
    """禁止 CLI 覆盖 envmodel 采集/学习步数，步数只能改本文件 USER_* 常量。"""
    cli_args = _argv_list(argv)
    for arg in cli_args:
        option = arg.split("=", 1)[0]
        if option in LOCKED_ENVMODEL_STEP_CLI_OPTIONS:
            raise RuntimeError(
                "train_env_model.py 的 envmodel 采集/学习步数只能修改 "
                "USER_INITIAL_COLLECTION_STEPS 和 USER_INITIAL_LEARNING_STEPS；"
                f"请删除命令行覆盖：{option}"
            )


def _print_env_model_startup_banner():
    print("=" * 72)
    print(f"ENTRYPOINT={ENV_MODEL_ENTRYPOINT_SCRIPT}")
    print(f"TRAINING_PHASE={ENV_MODEL_TRAINING_PHASE}")
    print("WILL_COLLECT_ENVIRONMENT_DATA=1")
    print(f"INITIAL_COLLECTION_STEPS={USER_INITIAL_COLLECTION_STEPS}")
    print(f"INITIAL_LEARNING_STEPS={USER_INITIAL_LEARNING_STEPS}")
    print(f"ENV_MODEL_DIR={os.path.abspath(USER_ENV_MODEL_DIR)}")
    print(
        "WINDOWS="
        f"carla_ue4={USER_ENVIRONMENT_PARAMS['show_carla_ue4_window']} "
        f"pygame={USER_ENVIRONMENT_PARAMS['show_pygame_window']} "
        f"opencv={USER_ENVIRONMENT_PARAMS['show_opencv_display']} "
        f"reward_cost={USER_ENVIRONMENT_PARAMS['show_formal_reward_window']}"
    )
    print("=" * 72)


def _run(argv=None):
    force_retrain, cli_args = _extract_force_envmodel_retrain_flag(argv)
    envcfg.reject_carla_environment_cli_overrides(cli_args, "train_env_model.py")
    validate_entrypoint_environment_expectation(
        ENV_MODEL_ENTRYPOINT_SCRIPT,
        ENV_MODEL_TRAINING_PHASE,
    )
    reject_envmodel_step_cli_overrides(cli_args)
    if not _is_help_requested(cli_args):
        _print_env_model_startup_banner()
    cli(
        argv=cli_args,
        training_phase=ENV_MODEL_TRAINING_PHASE,
        default_overrides=USER_CLI_DEFAULTS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
        environment_params_overrides=USER_ENVIRONMENT_PARAMS,
    )


def main(argv=None):
    force_retrain, cli_args = _extract_force_envmodel_retrain_flag(argv)
    if not _is_help_requested(cli_args):
        if handoff_to_formal_rl_if_envmodel_complete(force_retrain):
            return
    with runtime_logging_context(
        "train_env_model",
        argv=argv,
        user_runtime_config=USER_RUNTIME_CONFIG,
        environment_params=USER_ENVIRONMENT_PARAMS,
        algorithm_config=USER_ALGORITHM_CONFIG,
        cli_defaults=USER_CLI_DEFAULTS,
        log_root=USER_RUNTIME_LOG_ROOT,
    ):
        _run(argv)


if __name__ == "__main__":
    main()
