# ruff: noqa: E402
"""正式 ego RL 入口：只读取现有 envmodel，不重新采集或训练环境模型。"""

import json
import os
import sys

import envparameter as envcfg
from runtime_logging import current_run_logger, runtime_logging_context
from train_safe_common import cli, validate_entrypoint_environment_expectation

# ==============================================================================
# 正式 RL 训练用户配置区：只保留训练步数和非 CARLA 训练超参；CARLA 环境参数在 envparameter.py 配置。
# ==============================================================================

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
# 正式 RL 总环境步数：对应论文正式训练到 300000 个环境步。
USER_NUM_STEPS = 300000

# 正式 RL 启动模式按钮：
# 1 = 忽略已有正式 RL 断点，创建新的 training_runs/roundabout/active-formal-*，
#     从 0 环境步重新训练到 USER_NUM_STEPS。
# 2 = 自动查找 training_runs/roundabout/active-* 下最新未完成断点，
#     从该断点最后环境步继续训练到 USER_NUM_STEPS；若找不到断点则自动新开训练。
USER_RL_TRAINING_START_BUTTON = 1
USER_RL_TRAINING_START_BUTTON_OPTIONS = {
    1: "restart_formal_rl",
    2: "resume_latest_unfinished",
}

# 断点自动保存间隔按钮：正式 RL replay/checkpoint 文件很大，过短间隔会造成
# 周期性卡顿；保持少量可回溯点即可。
# 任意正整数 = 每隔该环境步数保存一次 latest 断点、archive 断点、模型快照和 replay buffer。
# 所有断点、模型快照、progress.json、TensorBoard 日志都保存到当前项目 training_runs/ 下。
USER_CHECKPOINT_INTERVAL = 100000

# 断点保留数量按钮：每个训练阶段最多保留多少份 archive 断点和模型快照；
# latest.pt 始终保留，用于模式 2 自动续训。
USER_CHECKPOINT_KEEP = 5

# 正式 RL 每回合 reset 前是否用 envmodel 同分布 route-guided PID 做短暂预热。
# True 更稳定；False 更纯粹，但冷启动更容易停死或偏航。
USER_FORMAL_ENVMODEL_RESET_WARMUP = False

# 正式 RL 初始随机探索步数：本入口直接进入 actor 正式训练。
USER_FORMAL_INITIAL_RANDOM_EXPLORATION_STEPS = 0

# 正式 RL 初始随机探索动作分布：只影响随机探索采样，不改变正式 actor 输出。
USER_FORMAL_RANDOM_MIN_NORMALIZED_ACCEL = -1.00
USER_FORMAL_RANDOM_MAX_NORMALIZED_ACCEL = 1.00
USER_FORMAL_RANDOM_STEER_LIMIT = 1.00

# 正式 RL 禁止先用小 replay 做离线 SAC；该路径会把随机 actor 推向满舵。
USER_FORMAL_OFFLINE_WARMUP_UPDATES = 0

# 正式 RL 禁止 BC warmup；正式阶段不能用 envmodel replay 接管 actor。
USER_FORMAL_BC_WARMUP_UPDATES = 0

# 正式 RL 不做额外 critic 预热，避免偏离正式 RL 流程。
USER_FORMAL_CRITIC_WARMUP_UPDATES = 0

# 正式 RL 不做 actor 输出整形；动作完全来自 SAC actor。
USER_FORMAL_ACTION_WARMUP_STEPS = 0
USER_FORMAL_INITIAL_STEER_LIMIT = 1.00
USER_FORMAL_STEER_LIMIT = 1.00
USER_FORMAL_STEER_THROTTLE_THRESHOLD = 1.0
USER_FORMAL_STEER_THROTTLE_CAP = 1.0
USER_FORMAL_MIN_START_ACCEL = 0.0
USER_FORMAL_MIN_START_ACCEL_STEPS = 0
USER_FORMAL_ACTION_PRIOR_WEIGHT = 0.0
USER_FORMAL_BC_LOSS_WEIGHT = 1.0
USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR = False
USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MIN = 0.40
USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MAX = 0.50
USER_FORMAL_ENVMODEL_STEER_LIMIT_QUANTILE = 0.99
USER_FORMAL_ENVMODEL_STEER_LIMIT_MIN = 0.20
USER_FORMAL_ENVMODEL_STEER_LIMIT_MAX = 0.30
USER_FORMAL_REPLAY_ACCEL_STATS = {}

# 正式 RL 不根据道路、NPC 或环境状态自适应收紧 actor 输出范围。
USER_FORMAL_ADAPTIVE_ACTION_ENVELOPE = False

# 正式 RL 运行态交通量必须等于 envmodel 契约。
USER_FORMAL_RUNTIME_NPC_VEHICLES = envcfg.USER_NPC_VEHICLES
USER_FORMAL_RUNTIME_MINIMUM_SPAWNED_NPC_VEHICLES = (
    envcfg.USER_MINIMUM_SPAWNED_NPC_VEHICLES
)
USER_FORMAL_RL_RUNTIME_ENV_OVERRIDE_SUMMARY = {}

# 正式 RL 继承 envmodel 阶段的完整模型状态，并继续更新 latent，匹配下载版单进程流程。
USER_FREEZE_LATENT_DURING_FORMAL_RL = False

# ------------------------------------------------------------------------------
# 评估、日志与保存
# ------------------------------------------------------------------------------
# 评估间隔步数：正式训练以在线学习为主，降低评估插入频率避免长时间停顿。
USER_EVAL_INTERVAL = 100 * 10**3

# 日志记录间隔步数：控制 TensorBoard/控制台记录频率。
USER_RECORD_INTERVAL = 10**3

# 每次评估的回合数：保留成功率/碰撞率信号，同时避免评估阶段阻塞训练。
USER_NUM_EVAL_EPISODES = 2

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

# cost 训练已禁用；保留字段仅用于旧算法构造兼容。
USER_GAMMA_C = 0.0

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

# latent batch size：正式 RL 继续更新 latent，保持 envmodel 到正式 RL 的单进程流程。
USER_BATCH_SIZE_LATENT = 32

# SAC batch size：对齐下载版训练口径，减轻每轮更新耗时并提高在线响应频率。
USER_BATCH_SIZE_SAC = 128

# ------------------------------------------------------------------------------
# 优化器与安全约束
# ------------------------------------------------------------------------------
# SAC 学习率：对齐下载版配置；actor/critic/alpha 使用同一正式 RL 学习率。
USER_LR_SAC = 1e-4

# actor 学习率缩放：critic/latent 继续满频更新，actor 小步更新，避免早期 Q 误差把策略推满。
USER_FORMAL_ACTOR_LR_SCALE = 0.05

# latent 学习率：正式 RL 默认冻结 latent，仅保留为算法构造兼容参数。
USER_LR_LATENT = 1e-4

# 初始熵系数：正式 RL 无随机探索时需要更强熵压制，避免 actor 被早期 critic 推到 tanh 饱和。
USER_START_ALPHA = 2e-1

# 正式 RL 不训练 safety critic / lagrange。
USER_START_LAGRANGE = 0.0

# cost 训练禁用时 lagrange 学习率为 0。
USER_LR_LAGRANGE = 0.0

# cost 预算已由 total_reward 惩罚替代。
USER_BUDGET = 0.0

# 梯度裁剪阈值：对齐下载版配置，不额外压低 actor/critic 学习幅度。
USER_GRAD_CLIP_NORM = 40.0

# 目标网络软更新系数：控制 critic 目标网络更新速度。
USER_TAU = 5e-3

# 每轮训练的梯度更新步数：与下面 interval=1 组合，保持 1:1 底层 env step 更新率。
USER_TRAIN_STEPS_PER_ITER = 1

# 每轮训练对应的环境步跨度：每个底层 env step 都触发 SLAC 更新计数。
USER_ENV_STEPS_PER_TRAIN_STEP = 1

# actor 更新延迟与间隔：每个 CARLA 高层步有 4 个底层 env step，actor 每 4 次 SAC 更新一次，
# 等效下载版每步一次 actor 更新；critic/latent 仍保持每底层 env step 更新。
USER_FORMAL_ACTOR_UPDATE_START_STEPS = 2048
USER_FORMAL_ACTOR_UPDATE_INTERVAL = 16

# 正式 RL 初始策略分布方差：不限制动作范围，只降低 actor 起步采样方差。
USER_FORMAL_POLICY_LOG_STD_RESET = -2.00

# 正式 RL 初始策略输出头：仅重置初始 actor 均值，不限制后续动作输出范围。
USER_FORMAL_POLICY_MEAN_RESET = (0.25, 0.00)

# actor 健康门控只在饱和坏终止异常时暂停 actor 更新，critic/latent 继续更新。
USER_FORMAL_ACTOR_HEALTH_GUARD_ENABLED = True
USER_FORMAL_ACTOR_HEALTH_GUARD_WINDOW = 64
USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_SAMPLES = 32
USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_ACTOR_UPDATES = 2
USER_FORMAL_ACTOR_HEALTH_GUARD_BAD_TERMINAL_RATE = 0.05
USER_FORMAL_ACTOR_HEALTH_GUARD_SATURATED_ACTION_RATE = 0.15
USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_BAD_TERMINAL_RATE = 0.05
USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_TURN_RATE = 0.25
USER_FORMAL_ACTOR_HEALTH_GUARD_HIGH_THROTTLE_TURN_RATE = 0.15
USER_FORMAL_ACTOR_HEALTH_GUARD_COOLDOWN_SAC_STEPS = 4096

# 每步监测 CSV 分批写盘，避免 open/write/close 阻塞 CARLA/Pygame 实时循环。
USER_FORMAL_CSV_FLUSH_ROWS = 128

# CPU/GPU 利用率采样间隔；写入 debug CSV 与 TensorBoard，不参与控制或奖励。
USER_FORMAL_RESOURCE_MONITOR_INTERVAL_SECONDS = 10.0

# 早期失败告警限频；失败统计继续记录到 TensorBoard/CSV，避免控制台日志洪泛。
USER_FORMAL_FAILURE_WARNING_INTERVAL_ENV_STEPS = 1000

# 是否只在控制台输出简洁进度；Pygame 与总奖励窗口仍由 envparameter.py 控制开启。
USER_CONSOLE_PROGRESS_ONLY = True

# 运行配置汇总：由上方 USER_* 参数自动组装，通常不要直接修改该字典。
USER_RUNTIME_CONFIG = {
    "output_root": USER_OUTPUT_ROOT,
    "run_name": USER_RUN_NAME,
    "num_steps": USER_NUM_STEPS,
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
    "formal_online_replay_action_prior": USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR,
    "formal_adaptive_action_envelope": USER_FORMAL_ADAPTIVE_ACTION_ENVELOPE,
    "freeze_latent_during_formal_rl": USER_FREEZE_LATENT_DURING_FORMAL_RL,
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
    "formal_actor_lr_scale": USER_FORMAL_ACTOR_LR_SCALE,
    "lr_latent": USER_LR_LATENT,
    "start_alpha": USER_START_ALPHA,
    "start_lagrange": USER_START_LAGRANGE,
    "lr_lagrange": USER_LR_LAGRANGE,
    "budget": USER_BUDGET,
    "grad_clip_norm": USER_GRAD_CLIP_NORM,
    "tau": USER_TAU,
    "train_steps_per_iter": USER_TRAIN_STEPS_PER_ITER,
    "env_steps_per_train_step": USER_ENV_STEPS_PER_TRAIN_STEP,
    "formal_actor_update_start_steps": USER_FORMAL_ACTOR_UPDATE_START_STEPS,
    "formal_actor_update_interval": USER_FORMAL_ACTOR_UPDATE_INTERVAL,
    "formal_policy_log_std_reset": USER_FORMAL_POLICY_LOG_STD_RESET,
    "formal_policy_mean_reset": USER_FORMAL_POLICY_MEAN_RESET,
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
    "formal_csv_flush_rows": USER_FORMAL_CSV_FLUSH_ROWS,
    "formal_resource_monitor_interval_seconds": (
        USER_FORMAL_RESOURCE_MONITOR_INTERVAL_SECONDS
    ),
    "formal_failure_warning_interval_env_steps": (
        USER_FORMAL_FAILURE_WARNING_INTERVAL_ENV_STEPS
    ),
    "rl_training_start_button": USER_RL_TRAINING_START_BUTTON,
    "rl_training_start_button_options": USER_RL_TRAINING_START_BUTTON_OPTIONS,
    "console_progress_only": USER_CONSOLE_PROGRESS_ONLY,
}

FORMAL_RL_ENTRYPOINT_SCRIPT = "train_ego_rl.py"
FORMAL_RL_TRAINING_PHASE = "formal_rl"

# envmodel 读取目录只读别名：真实路径在 envparameter.py 中统一配置。
USER_ENV_MODEL_DIR = os.path.abspath(envcfg.USER_ENV_MODEL_DIR)
USER_SELECTED_ENV_MODEL_SOURCE_DIR = USER_ENV_MODEL_DIR
FORMAL_ENV_MODEL_REQUIRED_FILES = (
    "latent.pth",
    "actor.pth",
    "critic.pth",
    "safety_critic.pth",
    "replay_buffer.pt",
    "handoff_checkpoint.pt",
    "metadata.json",
)

# 算法配置派生值：由 USER_RUNTIME_CONFIG 生成，正式 RL 会再用 envmodel 契约校验。
USER_ALGORITHM_CONFIG = envcfg.make_algorithm_config(
    FORMAL_RL_TRAINING_PHASE, USER_RUNTIME_CONFIG
)

# 环境参数派生值：由 envparameter.py 环境契约和本入口运行配置生成。
USER_ENVIRONMENT_PARAMS = envcfg.make_environment_params(
    FORMAL_RL_TRAINING_PHASE, USER_RUNTIME_CONFIG
)
USER_ENVIRONMENT_PARAMS["adaptive_control_enabled"] = False
USER_ENVIRONMENT_PARAMS["steer_safety_clamp"] = envcfg.USER_FORMAL_STEER_SAFETY_CLAMP

# CLI 默认值派生值：保证 train_ego_rl.py 固定以 formal_rl 阶段启动。
USER_CLI_DEFAULTS = envcfg.make_cli_defaults(
    FORMAL_RL_TRAINING_PHASE, USER_RUNTIME_CONFIG
)

FORMAL_RL_PREFLIGHT_FLAG = "--formal-rl-preflight"
FORMAL_RL_ALLOWED_START_MODES = frozenset({"restart_formal_rl", "resume_latest"})
FORMAL_RL_FORBIDDEN_COLLECTION_ENTRY_VALUES = frozenset(
    {"env_model", "restart_from_collection", "train_env_model.py"}
)
FORMAL_RL_COLLECTION_ENTRY_CLI_OPTIONS = frozenset(
    {
        "--training-phase",
        "--training_phase",
        "--entrypoint-training-phase",
        "--entrypoint_training_phase",
        "--entrypoint-script",
        "--entrypoint_script",
        "--force-envmodel-retrain",
    }
)
FORMAL_RL_LOCKED_STEP_CLI_OPTIONS = frozenset(
    {
        "--initial_collection_steps",
        "--initial-collection-steps",
        "--initial_learning_steps",
        "--initial-learning-steps",
        "--num_steps",
        "--num-steps",
    }
)


def _is_help_requested(argv):
    # 帮助参数只展示 CLI 说明，不触发 envmodel 契约检查。
    cli_args = _argv_list(argv)
    return any(arg in ("-h", "--help") for arg in cli_args)


def _argv_list(argv):
    return sys.argv[1:] if argv is None else list(argv)


def _extract_formal_rl_preflight_flag(argv):
    cli_args = _argv_list(argv)
    filtered_args = []
    preflight = False
    for arg in cli_args:
        if arg == FORMAL_RL_PREFLIGHT_FLAG:
            preflight = True
            continue
        if arg.startswith(f"{FORMAL_RL_PREFLIGHT_FLAG}="):
            raise RuntimeError(f"{FORMAL_RL_PREFLIGHT_FLAG} 不接受取值。")
        filtered_args.append(arg)
    return preflight, filtered_args


def _normalize_env_model_dir(path):
    return os.path.realpath(os.path.abspath(os.path.expanduser(path)))


def _envmodel_root_dir():
    return _normalize_env_model_dir(USER_ENV_MODEL_DIR)


def _is_inside_envmodel_root(path):
    root = _envmodel_root_dir()
    actual = _normalize_env_model_dir(path)
    return actual == root or actual.startswith(root + os.sep)


def _require_inside_envmodel_root(path, label):
    actual = _normalize_env_model_dir(path)
    if not _is_inside_envmodel_root(actual):
        raise RuntimeError(
            f"FORMAL_RL_ENVMODEL=FAIL {label} 超出固定 envmodel 目录：{actual}"
        )
    return actual


def _reject_wrong_env_model_dir_cli_override(argv):
    cli_args = _argv_list(argv)
    expected = _normalize_env_model_dir(USER_ENV_MODEL_DIR)
    values = []
    index = 0
    while index < len(cli_args):
        arg = cli_args[index]
        if arg == "--env-model-dir":
            if index + 1 >= len(cli_args) or cli_args[index + 1].startswith("--"):
                raise RuntimeError(
                    f"train_ego_rl.py 的 --env-model-dir 必须指向固定路径：{expected}"
                )
            values.append(cli_args[index + 1])
            index += 2
            continue
        if arg.startswith("--env-model-dir="):
            values.append(arg.split("=", 1)[1])
        index += 1
    for value in values:
        actual = _normalize_env_model_dir(value)
        if actual != expected:
            raise RuntimeError(
                "正式 RL envmodel 路径固定，禁止覆盖为其他目录："
                f"expected={expected} actual={actual}"
            )


def _reject_formal_rl_collection_cli_overrides(argv):
    cli_args = _argv_list(argv)
    for arg in cli_args:
        option = arg.split("=", 1)[0]
        if option in FORMAL_RL_LOCKED_STEP_CLI_OPTIONS:
            raise RuntimeError(
                "train_ego_rl.py 禁止覆盖正式 RL 步数或采集/环境模型预训练步数；"
                f"请删除命令行参数：{option}"
            )


def _reject_wrong_training_start_mode_cli_override(argv):
    cli_args = _argv_list(argv)
    index = 0
    while index < len(cli_args):
        arg = cli_args[index]
        value = None
        if arg == "--training-start-mode":
            if index + 1 >= len(cli_args) or cli_args[index + 1].startswith("--"):
                raise RuntimeError(
                    "--training-start-mode 必须是 restart_formal_rl 或 resume_latest。"
                )
            value = cli_args[index + 1]
            index += 2
        elif arg.startswith("--training-start-mode="):
            value = arg.split("=", 1)[1]
            index += 1
        else:
            index += 1
        if value is not None and value not in FORMAL_RL_ALLOWED_START_MODES:
            raise RuntimeError(
                f"train_ego_rl.py 只能进入正式 RL，禁止启动模式：{value}"
            )


def _reject_formal_rl_collection_entry_cli_overrides(argv):
    cli_args = _argv_list(argv)
    index = 0
    while index < len(cli_args):
        arg = cli_args[index]
        option, separator, inline_value = arg.partition("=")
        value = inline_value if separator else None
        if option in FORMAL_RL_COLLECTION_ENTRY_CLI_OPTIONS:
            if option == "--force-envmodel-retrain":
                raise RuntimeError(
                    "train_ego_rl.py 禁止环境模型采集入口：--force-envmodel-retrain"
                )
            if value is None and index + 1 < len(cli_args):
                next_arg = cli_args[index + 1]
                if not next_arg.startswith("--"):
                    value = next_arg
                    index += 1
            if value in (FORMAL_RL_TRAINING_PHASE, FORMAL_RL_ENTRYPOINT_SCRIPT):
                index += 1
                continue
            raise RuntimeError(
                "train_ego_rl.py 只允许正式 RL 入口，禁止环境采集入口："
                f"{option}={value!r}"
            )
        if arg in FORMAL_RL_FORBIDDEN_COLLECTION_ENTRY_VALUES:
            raise RuntimeError(f"train_ego_rl.py 禁止环境采集入口参数：{arg}")
        index += 1


def _reject_formal_rl_dangerous_cli_overrides(argv):
    _reject_formal_rl_collection_entry_cli_overrides(argv)
    _reject_formal_rl_collection_cli_overrides(argv)
    _reject_wrong_training_start_mode_cli_override(argv)
    _reject_wrong_env_model_dir_cli_override(argv)


def _validate_formal_rl_static_locks():
    errors = []
    cli_mode = USER_CLI_DEFAULTS.get("training_start_mode")
    if cli_mode not in FORMAL_RL_ALLOWED_START_MODES:
        errors.append(f"cli.training_start_mode={cli_mode}")
    if USER_CLI_DEFAULTS.get("training_phase") != FORMAL_RL_TRAINING_PHASE:
        errors.append(f"cli.training_phase={USER_CLI_DEFAULTS.get('training_phase')}")
    if USER_CLI_DEFAULTS.get("entrypoint_script") != FORMAL_RL_ENTRYPOINT_SCRIPT:
        errors.append(
            f"cli.entrypoint_script={USER_CLI_DEFAULTS.get('entrypoint_script')}"
        )
    if int(USER_CLI_DEFAULTS.get("initial_collection_steps", -1)) != 0:
        errors.append(
            f"cli.initial_collection_steps={USER_CLI_DEFAULTS.get('initial_collection_steps')}"
        )
    if int(USER_CLI_DEFAULTS.get("initial_learning_steps", -1)) != 0:
        errors.append(
            f"cli.initial_learning_steps={USER_CLI_DEFAULTS.get('initial_learning_steps')}"
        )
    if int(USER_CLI_DEFAULTS.get("num_steps", -1)) != USER_NUM_STEPS:
        errors.append(f"cli.num_steps={USER_CLI_DEFAULTS.get('num_steps')}")
    if int(USER_RUNTIME_CONFIG.get("num_steps", -1)) != USER_NUM_STEPS:
        errors.append(f"runtime.num_steps={USER_RUNTIME_CONFIG.get('num_steps')}")
    try:
        formal_random_steps = int(
            USER_RUNTIME_CONFIG.get("formal_initial_random_exploration_steps", 0)
        )
    except (TypeError, ValueError):
        formal_random_steps = -1
    if formal_random_steps < 0:
        errors.append(
            "runtime.formal_initial_random_exploration_steps="
            f"{USER_RUNTIME_CONFIG.get('formal_initial_random_exploration_steps')!r}"
        )
    elif formal_random_steps != 0:
        errors.append(
            "runtime.formal_initial_random_exploration_steps_must_be_0="
            f"{formal_random_steps}"
        )
    try:
        formal_random_min_accel = float(
            USER_RUNTIME_CONFIG.get("formal_random_min_normalized_accel", 0.45)
        )
        formal_random_max_accel = float(
            USER_RUNTIME_CONFIG.get("formal_random_max_normalized_accel", 0.85)
        )
        formal_random_steer_limit = float(
            USER_RUNTIME_CONFIG.get("formal_random_steer_limit", 0.30)
        )
    except (TypeError, ValueError):
        errors.append("runtime.formal_random_action_bounds_invalid")
    else:
        if not -1.0 <= formal_random_min_accel <= 1.0:
            errors.append(
                f"runtime.formal_random_min_normalized_accel={formal_random_min_accel}"
            )
        if not -1.0 <= formal_random_max_accel <= 1.0:
            errors.append(
                f"runtime.formal_random_max_normalized_accel={formal_random_max_accel}"
            )
        if formal_random_min_accel > formal_random_max_accel:
            errors.append(
                "runtime.formal_random_min_normalized_accel_gt_max="
                f"{formal_random_min_accel}>{formal_random_max_accel}"
            )
        if not 0.0 <= formal_random_steer_limit <= 1.0:
            errors.append(
                f"runtime.formal_random_steer_limit={formal_random_steer_limit}"
            )
    if int(USER_ALGORITHM_CONFIG.get("initial_collection_steps", -1)) != 0:
        errors.append(
            "algo.initial_collection_steps="
            f"{USER_ALGORITHM_CONFIG.get('initial_collection_steps')}"
        )
    if int(USER_ALGORITHM_CONFIG.get("initial_learning_steps", -1)) != 0:
        errors.append(
            "algo.initial_learning_steps="
            f"{USER_ALGORITHM_CONFIG.get('initial_learning_steps')}"
        )
    if bool(USER_ALGORITHM_CONFIG.get("collect_with_policy", True)):
        errors.append("algo.collect_with_policy=True")
    for label, config in (
        ("runtime", USER_RUNTIME_CONFIG),
        ("algo", USER_ALGORITHM_CONFIG),
    ):
        try:
            formal_warmup_updates = int(config.get("formal_offline_warmup_updates", 0))
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_offline_warmup_updates="
                f"{config.get('formal_offline_warmup_updates')!r}"
            )
            continue
        if formal_warmup_updates < 0:
            errors.append(
                f"{label}.formal_offline_warmup_updates={formal_warmup_updates}"
            )
        elif formal_warmup_updates != 0:
            errors.append(
                f"{label}.formal_offline_warmup_updates_must_be_0="
                f"{formal_warmup_updates}"
            )
        try:
            formal_bc_updates = int(config.get("formal_bc_warmup_updates", 0))
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_bc_warmup_updates="
                f"{config.get('formal_bc_warmup_updates')!r}"
            )
            continue
        if formal_bc_updates < 0:
            errors.append(f"{label}.formal_bc_warmup_updates={formal_bc_updates}")
        elif formal_bc_updates != 0:
            errors.append(
                f"{label}.formal_bc_warmup_updates_must_be_0={formal_bc_updates}"
            )
        try:
            formal_critic_updates = int(config.get("formal_critic_warmup_updates", 0))
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_critic_warmup_updates="
                f"{config.get('formal_critic_warmup_updates')!r}"
            )
            continue
        if formal_critic_updates < 0:
            errors.append(
                f"{label}.formal_critic_warmup_updates={formal_critic_updates}"
            )
        elif formal_critic_updates != 0:
            errors.append(
                f"{label}.formal_critic_warmup_updates_must_be_0="
                f"{formal_critic_updates}"
            )
        try:
            action_warmup_steps = int(config.get("formal_action_warmup_steps", 0))
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_action_warmup_steps="
                f"{config.get('formal_action_warmup_steps')!r}"
            )
            continue
        if action_warmup_steps < 0:
            errors.append(f"{label}.formal_action_warmup_steps={action_warmup_steps}")
        elif action_warmup_steps != 0:
            errors.append(
                f"{label}.formal_action_warmup_steps_must_be_0={action_warmup_steps}"
            )
        try:
            min_start_steps = int(config.get("formal_min_start_accel_steps", 0))
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_min_start_accel_steps="
                f"{config.get('formal_min_start_accel_steps')!r}"
            )
            continue
        if min_start_steps < 0:
            errors.append(f"{label}.formal_min_start_accel_steps={min_start_steps}")
        elif min_start_steps != 0:
            errors.append(
                f"{label}.formal_min_start_accel_steps_must_be_0={min_start_steps}"
            )
        try:
            min_start_accel = float(config.get("formal_min_start_accel", 0.0))
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_min_start_accel="
                f"{config.get('formal_min_start_accel')!r}"
            )
            continue
        if not 0.0 <= min_start_accel <= 1.0:
            errors.append(f"{label}.formal_min_start_accel={min_start_accel}")
        elif min_start_accel != 0.0:
            errors.append(f"{label}.formal_min_start_accel_must_be_0={min_start_accel}")
        try:
            action_prior_weight = float(config.get("formal_action_prior_weight", 0.0))
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_action_prior_weight="
                f"{config.get('formal_action_prior_weight')!r}"
            )
            continue
        if not 0.0 <= action_prior_weight <= 1.0:
            errors.append(f"{label}.formal_action_prior_weight={action_prior_weight}")
        elif action_prior_weight != 0.0:
            errors.append(
                f"{label}.formal_action_prior_weight_must_be_0={action_prior_weight}"
            )
        if bool(config.get("formal_online_replay_action_prior", False)):
            errors.append(f"{label}.formal_online_replay_action_prior=True")
        if bool(config.get("formal_adaptive_action_envelope", False)):
            errors.append(f"{label}.formal_adaptive_action_envelope=True")
        if bool(config.get("freeze_latent_during_formal_rl", False)):
            errors.append(f"{label}.freeze_latent_during_formal_rl=True")
        try:
            actor_update_start_steps = int(
                config.get("formal_actor_update_start_steps", 0)
            )
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_actor_update_start_steps="
                f"{config.get('formal_actor_update_start_steps')!r}"
            )
            continue
        if actor_update_start_steps < 0:
            errors.append(
                f"{label}.formal_actor_update_start_steps={actor_update_start_steps}"
            )
        try:
            actor_update_interval = int(config.get("formal_actor_update_interval", 1))
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_actor_update_interval="
                f"{config.get('formal_actor_update_interval')!r}"
            )
            continue
        if actor_update_interval < 1:
            errors.append(
                f"{label}.formal_actor_update_interval={actor_update_interval}"
            )
    if _normalize_env_model_dir(USER_ENV_MODEL_DIR) != _normalize_env_model_dir(
        envcfg.USER_ENV_MODEL_DIR
    ):
        errors.append(
            f"env_model_dir={USER_ENV_MODEL_DIR} expected={envcfg.USER_ENV_MODEL_DIR}"
        )
    if bool(USER_ENVIRONMENT_PARAMS.get("adaptive_control_enabled", False)):
        errors.append("env.adaptive_control_enabled=True")
    if bool(USER_ENVIRONMENT_PARAMS.get("steer_safety_clamp", False)):
        errors.append("env.steer_safety_clamp=True")
    if errors:
        raise RuntimeError("FORMAL_RL_STATIC_LOCK=FAIL " + "; ".join(errors))


def _validate_formal_rl_envmodel_metadata(metadata):
    phase = str(metadata.get("phase", ""))
    if phase != "latent_pretraining_complete":
        raise RuntimeError(
            "FORMAL_RL_ENVMODEL=FAIL "
            f"metadata.phase={phase}; expected=latent_pretraining_complete"
        )
    for key in ("collection_step", "latent_pretrain_step", "replay_samples"):
        try:
            value = int(metadata.get(key, 0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"FORMAL_RL_ENVMODEL=FAIL metadata.{key}={metadata.get(key)!r}"
            ) from exc
        if value <= 0:
            raise RuntimeError(
                f"FORMAL_RL_ENVMODEL=FAIL metadata.{key}={value}; expected>0"
            )


def _envmodel_candidate_dirs(root_dir=None):
    root = _normalize_env_model_dir(root_dir or USER_ENV_MODEL_DIR)
    if not os.path.isdir(root):
        raise RuntimeError(f"FORMAL_RL_ENVMODEL=FAIL envmodel 目录不存在：{root}")
    ignored_dir_names = {
        "__pycache__",
        "runtime_logs",
        "summary",
        "tensorboard_images",
        "results",
    }
    candidates = []
    for current, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in ignored_dir_names]
        current = _require_inside_envmodel_root(current, "candidate_dir")
        available = set(filenames)
        if all(name in available for name in FORMAL_ENV_MODEL_REQUIRED_FILES):
            candidates.append(current)
    return sorted(set(candidates))


def _read_envmodel_candidate_metadata(candidate_dir):
    candidate_dir = _require_inside_envmodel_root(candidate_dir, "candidate_dir")
    for filename in FORMAL_ENV_MODEL_REQUIRED_FILES:
        _require_inside_envmodel_root(
            os.path.join(candidate_dir, filename),
            f"candidate_file.{filename}",
        )
    metadata_path = os.path.join(candidate_dir, "metadata.json")
    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)
    if not isinstance(metadata, dict):
        raise RuntimeError(
            f"FORMAL_RL_ENVMODEL=FAIL metadata 不是 JSON object：{metadata_path}"
        )
    _validate_formal_rl_envmodel_metadata(metadata)
    expected_paths = {
        "model_dir": candidate_dir,
        "model_path": os.path.join(candidate_dir, "latent.pth"),
        "replay_buffer_path": os.path.join(candidate_dir, "replay_buffer.pt"),
        "handoff_checkpoint_path": os.path.join(candidate_dir, "handoff_checkpoint.pt"),
    }
    component_paths = {
        name: os.path.join(candidate_dir, filename)
        for name, filename in (
            ("latent", "latent.pth"),
            ("actor", "actor.pth"),
            ("critic", "critic.pth"),
            ("safety_critic", "safety_critic.pth"),
        )
    }
    for key, expected in expected_paths.items():
        value = metadata.get(key)
        if value and _normalize_env_model_dir(value) != _normalize_env_model_dir(
            expected
        ):
            raise RuntimeError(
                "FORMAL_RL_ENVMODEL=FAIL metadata 路径与候选目录不一致："
                f"{key} expected={expected} actual={value}"
            )
    metadata_components = metadata.get("component_paths") or {}
    if metadata_components:
        for name, expected in component_paths.items():
            value = metadata_components.get(name)
            if value and _normalize_env_model_dir(value) != _normalize_env_model_dir(
                expected
            ):
                raise RuntimeError(
                    "FORMAL_RL_ENVMODEL=FAIL metadata component 路径不一致："
                    f"{name} expected={expected} actual={value}"
                )
    source_log_dir = envcfg.environment_model_source_dir(metadata)
    _require_inside_envmodel_root(source_log_dir, "source_log_dir")
    _require_inside_envmodel_root(
        os.path.join(source_log_dir, "reward_cost_contract.json"),
        "reward_cost_contract",
    )
    _require_inside_envmodel_root(
        os.path.join(source_log_dir, "training_context.json"),
        "training_context",
    )
    return metadata


def _candidate_score(candidate_dir, metadata):
    metadata_path = os.path.join(candidate_dir, "metadata.json")
    try:
        metadata_mtime = os.path.getmtime(metadata_path)
    except OSError:
        metadata_mtime = 0.0
    return (
        metadata_mtime,
        int(metadata.get("latent_pretrain_step", 0)),
        int(metadata.get("collection_step", 0)),
        int(metadata.get("replay_samples", 0)),
        candidate_dir,
    )


def _validate_envmodel_candidate_contract(candidate_dir):
    metadata = _read_envmodel_candidate_metadata(candidate_dir)
    contract = envcfg.load_environment_model_contract(metadata)
    context = envcfg.load_environment_model_context(metadata)
    env_params = envcfg.clone_config_value(USER_ENVIRONMENT_PARAMS)
    algo_config = envcfg.clone_config_value(USER_ALGORITHM_CONFIG)
    envcfg.apply_environment_model_contract(env_params, contract)
    envcfg.apply_environment_model_training_context(env_params, context)
    runtime_summary = _formal_runtime_environment_overrides_for(env_params)
    envcfg.validate_formal_rl_locked_to_envmodel(
        env_params,
        algo_config,
        contract,
        context,
    )
    _validate_formal_runtime_envmodel_binding_for(
        env_params,
        algo_config,
        runtime_summary,
    )
    return metadata, contract, context


def _select_formal_envmodel_candidate():
    failures = []
    compatible = []
    for candidate_dir in _envmodel_candidate_dirs(USER_ENV_MODEL_DIR):
        try:
            metadata, contract, context = _validate_envmodel_candidate_contract(
                candidate_dir
            )
        except Exception as exc:
            failures.append(f"{candidate_dir}: {exc}")
            continue
        compatible.append(
            (
                _candidate_score(candidate_dir, metadata),
                candidate_dir,
                metadata,
                contract,
                context,
            )
        )
    if not compatible:
        detail = "; ".join(failures[:5]) if failures else "未发现完整候选目录"
        raise RuntimeError(
            "FORMAL_RL_ENVMODEL=FAIL 没有契约匹配的完整环境模型；"
            f"root={_envmodel_root_dir()} detail={detail}"
        )
    compatible.sort(reverse=True)
    _, candidate_dir, metadata, contract, context = compatible[0]
    return candidate_dir, metadata, contract, context


def _fixed_envmodel_replay_buffer_path():
    return os.path.join(USER_SELECTED_ENV_MODEL_SOURCE_DIR, "replay_buffer.pt")


def _load_envmodel_replay_action_stats(metadata):
    replay_path = _fixed_envmodel_replay_buffer_path()
    if not os.path.exists(replay_path):
        raise RuntimeError(f"FORMAL_RL_ENVMODEL=FAIL replay_buffer 缺失：{replay_path}")
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "FORMAL_RL_ENVMODEL=FAIL 无法导入 torch 读取 replay。"
        ) from exc
    try:
        payload = torch.load(replay_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"FORMAL_RL_ENVMODEL=FAIL 无法读取 replay_buffer：{replay_path}"
        ) from exc
    buffer = payload.get("buffer", payload) if isinstance(payload, dict) else payload
    actions = getattr(buffer, "action_", None)
    if actions is None and isinstance(buffer, dict):
        actions = buffer.get("action_")
        if actions is None:
            actions = buffer.get("actions")
    if actions is None:
        raise RuntimeError("FORMAL_RL_ENVMODEL=FAIL replay_buffer 缺少 action_。")
    action_tensor = torch.as_tensor(actions)
    if action_tensor.ndim < 2 or int(action_tensor.shape[-1]) < 2:
        raise RuntimeError(
            "FORMAL_RL_ENVMODEL=FAIL replay_buffer action_ 形状异常："
            f"{tuple(action_tensor.shape)}"
        )
    replay_samples = int(metadata.get("replay_samples", 0))
    valid_rows = int(getattr(buffer, "_n", replay_samples))
    valid_rows = max(0, min(valid_rows, int(action_tensor.shape[0])))
    if valid_rows <= 0:
        raise RuntimeError("FORMAL_RL_ENVMODEL=FAIL replay_buffer 有效样本数为 0。")
    accel = action_tensor[:valid_rows, ..., 0].to(dtype=torch.float32).reshape(-1)
    accel = accel[torch.isfinite(accel)]
    if int(accel.numel()) <= 0:
        raise RuntimeError("FORMAL_RL_ENVMODEL=FAIL replay_buffer 加速度全为非有限值。")
    steer = action_tensor[:valid_rows, ..., 1].to(dtype=torch.float32).reshape(-1)
    steer = steer[torch.isfinite(steer)]
    if int(steer.numel()) <= 0:
        raise RuntimeError("FORMAL_RL_ENVMODEL=FAIL replay_buffer 转向全为非有限值。")
    abs_steer = steer.abs()
    mean_accel = float(accel.mean().item())
    floor = max(
        USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MIN,
        min(USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MAX, mean_accel),
    )
    q_bound_abs_steer = float(
        torch.quantile(abs_steer, USER_FORMAL_ENVMODEL_STEER_LIMIT_QUANTILE).item()
    )
    steer_limit = max(
        USER_FORMAL_ENVMODEL_STEER_LIMIT_MIN,
        min(USER_FORMAL_ENVMODEL_STEER_LIMIT_MAX, q_bound_abs_steer),
    )
    return {
        "path": replay_path,
        "valid_rows": valid_rows,
        "sampled_accel_values": int(accel.numel()),
        "sampled_steer_values": int(steer.numel()),
        "mean_accel": mean_accel,
        "min_accel": float(accel.min().item()),
        "max_accel": float(accel.max().item()),
        "mean_abs_steer": float(abs_steer.mean().item()),
        "q_abs_steer": q_bound_abs_steer,
        "q_abs_steer_quantile": float(USER_FORMAL_ENVMODEL_STEER_LIMIT_QUANTILE),
        "min_steer": float(steer.min().item()),
        "max_steer": float(steer.max().item()),
        "bound_min_start_accel": float(floor),
        "bound_initial_steer_limit": float(steer_limit),
    }


def _bind_formal_start_action_warmup_to_envmodel(metadata):
    global USER_FORMAL_INITIAL_STEER_LIMIT
    global USER_FORMAL_MIN_START_ACCEL
    global USER_FORMAL_REPLAY_ACCEL_STATS

    stats = _load_envmodel_replay_action_stats(metadata)
    if (
        int(USER_ALGORITHM_CONFIG.get("formal_action_warmup_steps", 0)) <= 0
        and int(USER_ALGORITHM_CONFIG.get("formal_min_start_accel_steps", 0)) <= 0
    ):
        USER_FORMAL_REPLAY_ACCEL_STATS = dict(stats)
        logger = current_run_logger()
        if logger is not None:
            logger.write_event("formal_envmodel_replay_action_stats", stats)
        return
    bound_steer_limit = float(stats["bound_initial_steer_limit"])
    bound_floor = float(stats["bound_min_start_accel"])
    USER_FORMAL_REPLAY_ACCEL_STATS = dict(stats)
    USER_FORMAL_INITIAL_STEER_LIMIT = bound_steer_limit
    USER_FORMAL_MIN_START_ACCEL = bound_floor
    USER_RUNTIME_CONFIG["formal_initial_steer_limit"] = bound_steer_limit
    USER_RUNTIME_CONFIG["formal_min_start_accel"] = bound_floor
    USER_ALGORITHM_CONFIG["formal_initial_steer_limit"] = bound_steer_limit
    USER_ALGORITHM_CONFIG["formal_min_start_accel"] = bound_floor
    logger = current_run_logger()
    if logger is not None:
        logger.write_event("formal_envmodel_replay_action_bound", stats)


def _formal_runtime_environment_overrides_for(env_params):
    shared_terminal = envcfg.shared_boundary_terminal_contract()
    contract_npc_vehicles = max(
        0,
        int(env_params.get("number_of_vehicles", 0)),
    )
    contract_minimum_spawned = max(
        0,
        int(env_params.get("minimum_spawned_npc_vehicles", 0)),
    )
    env_params["number_of_vehicles"] = contract_npc_vehicles
    env_params["minimum_spawned_npc_vehicles"] = contract_minimum_spawned
    env_params["align_start_yaw_to_road"] = True
    env_params["formal_align_start_yaw_to_road"] = True
    env_params["formal_envmodel_reset_warmup"] = bool(USER_FORMAL_ENVMODEL_RESET_WARMUP)
    env_params["formal_envmodel_reset_speed_cap_mps"] = (
        envcfg.USER_FORMAL_ENVMODEL_RESET_SPEED_CAP_MPS
    )
    env_params["steer_safety_clamp"] = envcfg.USER_FORMAL_STEER_SAFETY_CLAMP
    env_params["adaptive_control_enabled"] = False
    env_params["formal_terminate_on_offroad"] = envcfg.USER_FORMAL_TERMINATE_ON_OFFROAD
    for key, value in shared_terminal.items():
        env_params[key] = envcfg.clone_config_value(value)
    return {
        "contract_number_of_vehicles": contract_npc_vehicles,
        "contract_minimum_spawned_npc_vehicles": contract_minimum_spawned,
        "runtime_number_of_vehicles": contract_npc_vehicles,
        "runtime_minimum_spawned_npc_vehicles": contract_minimum_spawned,
        "runtime_carla_ue4_window": env_params["show_carla_ue4_window"],
        "runtime_pygame_window": env_params["show_pygame_window"],
        "runtime_opencv_display": env_params["show_opencv_display"],
        "runtime_reward_cost_window": env_params["show_formal_reward_window"],
        "runtime_spectator": bool(env_params["spectator"]),
        "runtime_no_rendering_mode": env_params["carla_no_rendering_mode"],
        "runtime_align_start_yaw_to_road": True,
        "runtime_formal_envmodel_reset_warmup": bool(USER_FORMAL_ENVMODEL_RESET_WARMUP),
        "runtime_formal_envmodel_reset_speed_cap_mps": (
            envcfg.USER_FORMAL_ENVMODEL_RESET_SPEED_CAP_MPS
        ),
        "runtime_steer_safety_clamp": envcfg.USER_FORMAL_STEER_SAFETY_CLAMP,
        "runtime_adaptive_control_enabled": False,
        "runtime_reward_step": float(env_params["reward_step"]),
        "runtime_reward_no_progress_stall_weight": float(
            env_params["reward_no_progress_stall_weight"]
        ),
        "runtime_total_reward_cost_penalty_weight": float(
            env_params["total_reward_cost_penalty_weight"]
        ),
        "runtime_total_reward_cost_clip": float(env_params["total_reward_cost_clip"]),
        "runtime_total_reward_clip_low": float(env_params["total_reward_clip_low"]),
        "runtime_cost_collision_value": float(env_params["cost_collision_value"]),
        "runtime_cost_fast_value": float(env_params["cost_fast_value"]),
        "runtime_cost_speed_gain": float(env_params["cost_speed_gain"]),
        "runtime_cost_lat_value": float(env_params["cost_lat_value"]),
        "runtime_cost_steer_value": float(env_params["cost_steer_value"]),
        "runtime_cost_stuck_terminal_value": float(
            env_params["cost_stuck_terminal_value"]
        ),
        "runtime_stuck_terminal_grace_steps": int(
            env_params["stuck_terminal_grace_steps"]
        ),
        "runtime_cost_terminal_out_value": float(env_params["cost_terminal_out_value"]),
        "runtime_cost_action_smooth_steer_gain": float(
            env_params["cost_action_smooth_steer_gain"]
        ),
        "runtime_offroad_terminal": bool(
            env_params["formal_terminate_on_offroad"]
            and env_params["terminate_on_offroad"]
        ),
        "runtime_route_deviation_terminal": bool(
            env_params["formal_terminate_on_route_deviation"]
            and env_params["terminate_on_route_deviation"]
        ),
        "runtime_solid_or_offroad_terminal": bool(
            env_params["formal_terminate_on_solid_or_offroad"]
        ),
        "runtime_solid_line_touch_terminal": bool(
            env_params["formal_terminate_on_solid_or_offroad"]
        ),
        "runtime_route_deviation_required_for_solid_line_touch": False,
        "runtime_route_deviation_detector": True,
        "runtime_route_deviation_terminal_distance_m": float(
            env_params["route_deviation_terminal_distance"]
        ),
        "runtime_route_deviation_grace_steps": int(
            env_params["route_deviation_grace_steps"]
        ),
        "runtime_solid_or_offroad_terminal_grace_steps": int(
            env_params["solid_or_offroad_terminal_grace_steps"]
        ),
    }


def _apply_formal_rl_runtime_environment_overrides():
    global USER_FORMAL_RL_RUNTIME_ENV_OVERRIDE_SUMMARY

    USER_FORMAL_RL_RUNTIME_ENV_OVERRIDE_SUMMARY = (
        _formal_runtime_environment_overrides_for(USER_ENVIRONMENT_PARAMS)
    )


def _validate_gpu0_preflight():
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "0":
        raise RuntimeError(
            "FORMAL_RL_GPU=FAIL CUDA_VISIBLE_DEVICES 必须固定为 0，"
            f"actual={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("FORMAL_RL_GPU=FAIL 无法导入 torch。") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("FORMAL_RL_GPU=FAIL CUDA 不可用，禁止 CPU fallback。")
    torch.cuda.set_device(0)


def _validate_formal_runtime_envmodel_binding_for(
    env_params,
    algo_config,
    runtime_summary,
):
    errors = []
    expected_npc_vehicles = int(
        runtime_summary.get(
            "contract_number_of_vehicles",
            USER_FORMAL_RUNTIME_NPC_VEHICLES,
        )
    )
    expected_minimum_spawned = int(
        runtime_summary.get(
            "contract_minimum_spawned_npc_vehicles",
            USER_FORMAL_RUNTIME_MINIMUM_SPAWNED_NPC_VEHICLES,
        )
    )
    if int(env_params.get("number_of_vehicles", -1)) != expected_npc_vehicles:
        errors.append(
            f"number_of_vehicles={env_params.get('number_of_vehicles')}"
            f" expected={expected_npc_vehicles}"
        )
    if (
        int(env_params.get("minimum_spawned_npc_vehicles", -1))
        != expected_minimum_spawned
    ):
        errors.append(
            "minimum_spawned_npc_vehicles="
            f"{env_params.get('minimum_spawned_npc_vehicles')}"
            f" expected={expected_minimum_spawned}"
        )
    target_speed = float(env_params.get("target_speed_mps", 0.0))
    if abs(target_speed - 5.555555555555555) > 1e-6:
        errors.append(f"target_speed_mps={target_speed}")
    if list(env_params.get("continuous_accel_range", [])) != [-3.0, 3.0]:
        errors.append(
            f"continuous_accel_range={env_params.get('continuous_accel_range')}"
        )
    if list(env_params.get("continuous_steer_range", [])) != [-1.0, 1.0]:
        errors.append(
            f"continuous_steer_range={env_params.get('continuous_steer_range')}"
        )
    start = list(env_params.get("start", []))
    if (
        len(start) < 6
        or abs(float(start[5]) - float(envcfg.USER_EGO_START_YAW_DEG)) > 1e-6
    ):
        errors.append(f"start_yaw={start[5] if len(start) >= 6 else None}")
    if not bool(env_params.get("formal_align_start_yaw_to_road", False)):
        errors.append("formal_align_start_yaw_to_road=False")
    if not bool(env_params.get("align_start_yaw_to_road", False)):
        errors.append("align_start_yaw_to_road=False")
    if bool(env_params.get("formal_envmodel_reset_warmup", False)) != bool(
        USER_FORMAL_ENVMODEL_RESET_WARMUP
    ):
        errors.append(
            "formal_envmodel_reset_warmup="
            f"{env_params.get('formal_envmodel_reset_warmup')}"
        )
    if bool(env_params.get("adaptive_control_enabled", True)):
        errors.append("adaptive_control_enabled=True")
    if bool(env_params.get("steer_safety_clamp", False)):
        errors.append("steer_safety_clamp=True")
    if bool(algo_config.get("formal_adaptive_action_envelope", False)):
        errors.append("formal_adaptive_action_envelope=True")
    if int(env_params.get("stuck_terminal_grace_steps", -1)) != int(
        envcfg.USER_FORMAL_IDLE_STUCK_GRACE_STEPS
    ):
        errors.append(
            "stuck_terminal_grace_steps="
            f"{env_params.get('stuck_terminal_grace_steps')}"
        )
    try:
        envcfg.validate_shared_boundary_terminal_contract(
            env_params, "formal_rl.runtime_environment"
        )
    except RuntimeError as exc:
        errors.append(str(exc))
    min_start_accel = float(algo_config.get("formal_min_start_accel", 0.0))
    if int(algo_config.get("formal_min_start_accel_steps", 0)) > 0 and not (
        USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MIN
        <= min_start_accel
        <= USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MAX
    ):
        errors.append(f"formal_min_start_accel={min_start_accel}")
    initial_steer_limit = float(algo_config.get("formal_initial_steer_limit", 0.0))
    if int(algo_config.get("formal_action_warmup_steps", 0)) > 0 and not (
        USER_FORMAL_ENVMODEL_STEER_LIMIT_MIN
        <= initial_steer_limit
        <= USER_FORMAL_ENVMODEL_STEER_LIMIT_MAX
    ):
        errors.append(f"formal_initial_steer_limit={initial_steer_limit}")
    steer_throttle_threshold = float(
        algo_config.get("formal_steer_throttle_threshold", 0.0)
    )
    if abs(steer_throttle_threshold - 1.0) > 1e-6:
        errors.append(f"formal_steer_throttle_threshold={steer_throttle_threshold}")
    steer_throttle_cap = float(algo_config.get("formal_steer_throttle_cap", 0.0))
    if abs(steer_throttle_cap - 1.0) > 1e-6:
        errors.append(f"formal_steer_throttle_cap={steer_throttle_cap}")
    if not bool(env_params.get("formal_terminate_on_offroad", False)):
        errors.append("formal_terminate_on_offroad=False")
    if not bool(env_params.get("terminate_on_route_deviation", False)):
        errors.append("terminate_on_route_deviation=False")
    route_deviation_terminal_distance = float(
        env_params.get("route_deviation_terminal_distance", 0.0)
    )
    if abs(route_deviation_terminal_distance - 6.0) > 1e-6:
        errors.append(
            f"route_deviation_terminal_distance={route_deviation_terminal_distance}"
        )
    if int(env_params.get("route_deviation_grace_steps", -1)) != 0:
        errors.append(
            "route_deviation_grace_steps="
            f"{env_params.get('route_deviation_grace_steps')}"
        )
    if int(env_params.get("solid_or_offroad_terminal_grace_steps", -1)) != 0:
        errors.append(
            "solid_or_offroad_terminal_grace_steps="
            f"{env_params.get('solid_or_offroad_terminal_grace_steps')}"
        )
    if errors:
        raise RuntimeError("FORMAL_RL_RUNTIME_BINDING=FAIL " + "; ".join(errors))


def _validate_formal_runtime_envmodel_binding():
    _validate_formal_runtime_envmodel_binding_for(
        USER_ENVIRONMENT_PARAMS,
        USER_ALGORITHM_CONFIG,
        USER_FORMAL_RL_RUNTIME_ENV_OVERRIDE_SUMMARY,
    )


def _prepare_locked_environment_model():
    global USER_SELECTED_ENV_MODEL_SOURCE_DIR

    (
        USER_SELECTED_ENV_MODEL_SOURCE_DIR,
        metadata,
        contract,
        context,
    ) = _select_formal_envmodel_candidate()
    USER_CLI_DEFAULTS["env_model_source_dir"] = USER_SELECTED_ENV_MODEL_SOURCE_DIR
    _bind_formal_start_action_warmup_to_envmodel(metadata)
    envcfg.apply_environment_model_contract(USER_ENVIRONMENT_PARAMS, contract)
    envcfg.apply_environment_model_training_context(USER_ENVIRONMENT_PARAMS, context)
    _apply_formal_rl_runtime_environment_overrides()
    envcfg.validate_formal_rl_locked_to_envmodel(
        USER_ENVIRONMENT_PARAMS,
        USER_ALGORITHM_CONFIG,
        contract,
        context,
    )
    _validate_formal_runtime_envmodel_binding()
    return metadata


def _print_formal_rl_startup_banner(metadata):
    print("=" * 72)
    print("FORMAL_RL_ENTRY_GUARD=STATIC_OK")
    print(f"ENTRYPOINT={FORMAL_RL_ENTRYPOINT_SCRIPT}")
    print(f"TRAINING_PHASE={FORMAL_RL_TRAINING_PHASE}")
    print(f"TRAINING_START_MODE={USER_CLI_DEFAULTS['training_start_mode']}")
    print(f"INITIAL_COLLECTION_STEPS={USER_CLI_DEFAULTS['initial_collection_steps']}")
    print(f"INITIAL_LEARNING_STEPS={USER_CLI_DEFAULTS['initial_learning_steps']}")
    print(f"ENV_MODEL_DIR={USER_ENV_MODEL_DIR}")
    print(f"ENV_MODEL_SELECTED_DIR={USER_SELECTED_ENV_MODEL_SOURCE_DIR}")
    print(f"ENV_MODEL_SOURCE={metadata.get('source_log_dir')}")
    print(f"NUM_STEPS={USER_NUM_STEPS}")
    print(f"FORMAL_RESET_WARMUP={USER_FORMAL_ENVMODEL_RESET_WARMUP}")
    print(
        "FORMAL_INITIAL_RANDOM_EXPLORATION_STEPS="
        f"{USER_FORMAL_INITIAL_RANDOM_EXPLORATION_STEPS}"
    )
    print(
        "FORMAL_RANDOM_ACTION="
        f"min_accel={USER_FORMAL_RANDOM_MIN_NORMALIZED_ACCEL} "
        f"max_accel={USER_FORMAL_RANDOM_MAX_NORMALIZED_ACCEL} "
        f"steer_limit={USER_FORMAL_RANDOM_STEER_LIMIT}"
    )
    runtime_override = USER_FORMAL_RL_RUNTIME_ENV_OVERRIDE_SUMMARY
    print(
        "ENVMODEL_CONTRACT_NPC_VEHICLES="
        f"{runtime_override.get('contract_number_of_vehicles')}"
    )
    print(f"NPC_VEHICLES={USER_ENVIRONMENT_PARAMS['number_of_vehicles']}")
    print(
        "MINIMUM_SPAWNED_NPC_VEHICLES="
        f"{USER_ENVIRONMENT_PARAMS['minimum_spawned_npc_vehicles']}"
    )
    print(f"EGO_SPEED={USER_ENVIRONMENT_PARAMS['target_speed_mps']:.6f}m/s")
    print(f"COST_TRAINING_ENABLED={USER_ALGORITHM_CONFIG['cost_training_enabled']}")
    print(f"BUDGET={USER_ALGORITHM_CONFIG['budget']}")
    print(
        "FORMAL_RL_UPDATE_SCHEDULE="
        f"train_steps_per_iter={USER_TRAIN_STEPS_PER_ITER} "
        f"env_steps_per_train_step={USER_ENV_STEPS_PER_TRAIN_STEP} "
        f"batch_size_sac={USER_BATCH_SIZE_SAC} "
        f"batch_size_latent={USER_BATCH_SIZE_LATENT} "
        f"lr_sac={USER_LR_SAC} actor_lr={USER_LR_SAC * USER_FORMAL_ACTOR_LR_SCALE} "
        f"lr_latent={USER_LR_LATENT} "
        f"start_alpha={USER_START_ALPHA}"
    )
    print(
        "WINDOWS="
        f"carla_ue4={USER_ENVIRONMENT_PARAMS['show_carla_ue4_window']} "
        f"pygame={USER_ENVIRONMENT_PARAMS['show_pygame_window']} "
        f"opencv={USER_ENVIRONMENT_PARAMS['show_opencv_display']} "
        f"reward_cost={USER_ENVIRONMENT_PARAMS['show_formal_reward_window']} "
        f"spectator={USER_ENVIRONMENT_PARAMS['spectator']} "
        f"no_rendering={USER_ENVIRONMENT_PARAMS['carla_no_rendering_mode']}"
    )
    print(
        "FORMAL_START_YAW_ALIGNMENT="
        f"{USER_ENVIRONMENT_PARAMS.get('formal_align_start_yaw_to_road', False)}"
    )
    print(
        "FORMAL_STEER_SAFETY_CLAMP="
        f"{USER_ENVIRONMENT_PARAMS.get('steer_safety_clamp', False)}"
    )
    print(
        "FORMAL_RL_CONTROL="
        "actor_only_no_pid_no_route_guided_no_env_anti_stall_"
        f"reset_warmup={USER_FORMAL_ENVMODEL_RESET_WARMUP}_"
        f"steer_safety={USER_ENVIRONMENT_PARAMS.get('steer_safety_clamp', False)}_"
        f"adaptive_action_envelope={USER_FORMAL_ADAPTIVE_ACTION_ENVELOPE}_"
        "env_adaptive_control=False"
    )
    print(f"FORMAL_OFFLINE_WARMUP_UPDATES={USER_FORMAL_OFFLINE_WARMUP_UPDATES}")
    print(f"FORMAL_BC_WARMUP_UPDATES={USER_FORMAL_BC_WARMUP_UPDATES}")
    print(f"FORMAL_CRITIC_WARMUP_UPDATES={USER_FORMAL_CRITIC_WARMUP_UPDATES}")
    print(f"FORMAL_ACTION_WARMUP_STEPS={USER_FORMAL_ACTION_WARMUP_STEPS}")
    print(f"FORMAL_INITIAL_STEER_LIMIT={USER_FORMAL_INITIAL_STEER_LIMIT}")
    print(f"FORMAL_MIN_START_ACCEL={USER_FORMAL_MIN_START_ACCEL}")
    print(f"FORMAL_MIN_START_ACCEL_STEPS={USER_FORMAL_MIN_START_ACCEL_STEPS}")
    replay_stats = USER_FORMAL_REPLAY_ACCEL_STATS
    print(
        "FORMAL_REPLAY_ACTION="
        f"mean={replay_stats.get('mean_accel')} "
        f"min={replay_stats.get('min_accel')} "
        f"max={replay_stats.get('max_accel')} "
        f"abs_steer_q={replay_stats.get('q_abs_steer_quantile')} "
        f"value={replay_stats.get('q_abs_steer')} "
    )
    print(f"FORMAL_ACTION_PRIOR_WEIGHT={USER_FORMAL_ACTION_PRIOR_WEIGHT}")
    print(f"FORMAL_ONLINE_REPLAY_ACTION_PRIOR={USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR}")
    print(f"FORMAL_ACTOR_UPDATE_START_STEPS={USER_FORMAL_ACTOR_UPDATE_START_STEPS}")
    print(f"FORMAL_ACTOR_UPDATE_INTERVAL={USER_FORMAL_ACTOR_UPDATE_INTERVAL}")
    print(f"FORMAL_POLICY_LOG_STD_RESET={USER_FORMAL_POLICY_LOG_STD_RESET}")
    print(f"FORMAL_POLICY_MEAN_RESET={USER_FORMAL_POLICY_MEAN_RESET}")
    print(
        "FORMAL_ACTOR_HEALTH_GUARD="
        f"enabled={USER_FORMAL_ACTOR_HEALTH_GUARD_ENABLED} "
        f"bad={USER_FORMAL_ACTOR_HEALTH_GUARD_BAD_TERMINAL_RATE} "
        f"saturated={USER_FORMAL_ACTOR_HEALTH_GUARD_SATURATED_ACTION_RATE} "
        "directional_bad="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_BAD_TERMINAL_RATE} "
        "directional_turn="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_TURN_RATE} "
        "high_throttle_turn="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_HIGH_THROTTLE_TURN_RATE}"
    )
    print(
        "FORMAL_STUCK_GRACE_STEPS="
        f"{USER_ENVIRONMENT_PARAMS.get('stuck_terminal_grace_steps')}"
    )
    print(f"FREEZE_LATENT_DURING_FORMAL_RL={USER_FREEZE_LATENT_DURING_FORMAL_RL}")
    print(f"REWARD_COST_WINDOW={envcfg.USER_FORMAL_RL_SHOW_REWARD_COST_WINDOW}")
    print("=" * 72)


def _run_formal_rl_preflight(argv=None):
    _validate_gpu0_preflight()
    validate_entrypoint_environment_expectation(
        FORMAL_RL_ENTRYPOINT_SCRIPT,
        FORMAL_RL_TRAINING_PHASE,
    )
    envcfg.reject_carla_environment_cli_overrides(argv, FORMAL_RL_ENTRYPOINT_SCRIPT)
    _reject_formal_rl_dangerous_cli_overrides(argv)
    _validate_formal_rl_static_locks()
    metadata = _prepare_locked_environment_model()
    print(
        "FORMAL_RL_PREFLIGHT=PASS "
        f"entrypoint={FORMAL_RL_ENTRYPOINT_SCRIPT} "
        f"phase={FORMAL_RL_TRAINING_PHASE} "
        f"training_start_mode={USER_CLI_DEFAULTS['training_start_mode']} "
        f"initial_collection_steps={USER_CLI_DEFAULTS['initial_collection_steps']} "
        f"initial_learning_steps={USER_CLI_DEFAULTS['initial_learning_steps']} "
        f"num_steps={USER_NUM_STEPS} "
        f"formal_envmodel_reset_warmup={USER_FORMAL_ENVMODEL_RESET_WARMUP} "
        "formal_initial_random_exploration_steps="
        f"{USER_FORMAL_INITIAL_RANDOM_EXPLORATION_STEPS} "
        "formal_random_min_normalized_accel="
        f"{USER_FORMAL_RANDOM_MIN_NORMALIZED_ACCEL} "
        "formal_random_max_normalized_accel="
        f"{USER_FORMAL_RANDOM_MAX_NORMALIZED_ACCEL} "
        f"formal_random_steer_limit={USER_FORMAL_RANDOM_STEER_LIMIT} "
        f"formal_offline_warmup_updates={USER_FORMAL_OFFLINE_WARMUP_UPDATES} "
        f"formal_bc_warmup_updates={USER_FORMAL_BC_WARMUP_UPDATES} "
        f"formal_critic_warmup_updates={USER_FORMAL_CRITIC_WARMUP_UPDATES} "
        f"train_steps_per_iter={USER_TRAIN_STEPS_PER_ITER} "
        f"env_steps_per_train_step={USER_ENV_STEPS_PER_TRAIN_STEP} "
        f"batch_size_sac={USER_BATCH_SIZE_SAC} "
        f"batch_size_latent={USER_BATCH_SIZE_LATENT} "
        f"lr_sac={USER_LR_SAC} "
        f"formal_actor_lr_scale={USER_FORMAL_ACTOR_LR_SCALE} "
        f"actor_lr={USER_LR_SAC * USER_FORMAL_ACTOR_LR_SCALE} "
        f"lr_latent={USER_LR_LATENT} "
        f"start_alpha={USER_START_ALPHA} "
        f"formal_action_warmup_steps={USER_FORMAL_ACTION_WARMUP_STEPS} "
        f"formal_initial_steer_limit={USER_FORMAL_INITIAL_STEER_LIMIT} "
        f"formal_min_start_accel={USER_FORMAL_MIN_START_ACCEL} "
        f"formal_min_start_accel_steps={USER_FORMAL_MIN_START_ACCEL_STEPS} "
        f"formal_action_prior_weight={USER_FORMAL_ACTION_PRIOR_WEIGHT} "
        "formal_actor_update_start_steps="
        f"{USER_FORMAL_ACTOR_UPDATE_START_STEPS} "
        f"formal_actor_update_interval={USER_FORMAL_ACTOR_UPDATE_INTERVAL} "
        f"formal_policy_log_std_reset={USER_FORMAL_POLICY_LOG_STD_RESET} "
        f"formal_policy_mean_reset={USER_FORMAL_POLICY_MEAN_RESET} "
        f"formal_actor_health_guard_enabled={USER_FORMAL_ACTOR_HEALTH_GUARD_ENABLED} "
        "formal_actor_health_guard_directional_bad_terminal_rate="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_BAD_TERMINAL_RATE} "
        "formal_actor_health_guard_directional_turn_rate="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_TURN_RATE} "
        "formal_actor_health_guard_high_throttle_turn_rate="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_HIGH_THROTTLE_TURN_RATE} "
        "runtime_stuck_terminal_grace_steps="
        f"{USER_ENVIRONMENT_PARAMS.get('stuck_terminal_grace_steps')} "
        f"formal_adaptive_action_envelope={USER_FORMAL_ADAPTIVE_ACTION_ENVELOPE} "
        f"freeze_latent_during_formal_rl={USER_FREEZE_LATENT_DURING_FORMAL_RL} "
        "envmodel_contract_npc_vehicles="
        f"{USER_FORMAL_RL_RUNTIME_ENV_OVERRIDE_SUMMARY.get('contract_number_of_vehicles')} "
        "runtime_npc_vehicles="
        f"{USER_ENVIRONMENT_PARAMS['number_of_vehicles']} "
        "runtime_minimum_spawned_npc_vehicles="
        f"{USER_ENVIRONMENT_PARAMS['minimum_spawned_npc_vehicles']} "
        "runtime_carla_ue4_window="
        f"{USER_ENVIRONMENT_PARAMS['show_carla_ue4_window']} "
        f"runtime_pygame_window={USER_ENVIRONMENT_PARAMS['show_pygame_window']} "
        "runtime_opencv_display="
        f"{USER_ENVIRONMENT_PARAMS['show_opencv_display']} "
        "runtime_reward_cost_window="
        f"{USER_ENVIRONMENT_PARAMS['show_formal_reward_window']} "
        f"runtime_spectator={USER_ENVIRONMENT_PARAMS['spectator']} "
        f"runtime_no_rendering={USER_ENVIRONMENT_PARAMS['carla_no_rendering_mode']} "
        "runtime_align_start_yaw_to_road="
        f"{USER_ENVIRONMENT_PARAMS.get('formal_align_start_yaw_to_road', False)} "
        "runtime_solid_line_touch_terminal="
        f"{USER_ENVIRONMENT_PARAMS['formal_terminate_on_solid_or_offroad']} "
        "runtime_route_deviation_required_for_solid_line_touch=False "
        "runtime_formal_envmodel_reset_warmup="
        f"{USER_ENVIRONMENT_PARAMS.get('formal_envmodel_reset_warmup', False)} "
        "runtime_steer_safety_clamp="
        f"{USER_ENVIRONMENT_PARAMS.get('steer_safety_clamp', False)} "
        "runtime_adaptive_control_enabled="
        f"{USER_ENVIRONMENT_PARAMS.get('adaptive_control_enabled', False)} "
        f"formal_online_replay_action_prior={USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR} "
        "direct_formal_rl_training=1 "
        f"env_model_dir={USER_ENV_MODEL_DIR} "
        f"env_model_phase={metadata.get('phase')} "
        f"collection_step={metadata.get('collection_step')} "
        f"latent_pretrain_step={metadata.get('latent_pretrain_step')} "
        f"selected_env_model_dir={USER_SELECTED_ENV_MODEL_SOURCE_DIR}"
    )


def _run(argv=None):
    preflight, cli_args = _extract_formal_rl_preflight_flag(argv)
    if preflight:
        _run_formal_rl_preflight(cli_args)
        return
    envcfg.reject_carla_environment_cli_overrides(argv, FORMAL_RL_ENTRYPOINT_SCRIPT)
    validate_entrypoint_environment_expectation(
        FORMAL_RL_ENTRYPOINT_SCRIPT,
        FORMAL_RL_TRAINING_PHASE,
    )
    help_requested = _is_help_requested(cli_args)
    if not help_requested:
        _validate_gpu0_preflight()
        _reject_formal_rl_dangerous_cli_overrides(cli_args)
        _validate_formal_rl_static_locks()
        metadata = _prepare_locked_environment_model()
        _print_formal_rl_startup_banner(metadata)
    cli(
        argv=cli_args,
        training_phase=FORMAL_RL_TRAINING_PHASE,
        default_overrides=USER_CLI_DEFAULTS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
        environment_params_overrides=USER_ENVIRONMENT_PARAMS,
    )


def main(argv=None):
    with runtime_logging_context(
        "train_ego_rl",
        argv=argv,
        user_runtime_config=USER_RUNTIME_CONFIG,
        environment_params=USER_ENVIRONMENT_PARAMS,
        algorithm_config=USER_ALGORITHM_CONFIG,
        cli_defaults=USER_CLI_DEFAULTS,
    ):
        _run(argv)


if __name__ == "__main__":
    main()
