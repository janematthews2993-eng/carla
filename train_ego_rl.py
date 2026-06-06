# ruff: noqa: E402
"""正式 ego RL 入口：只读取现有 envmodel，不重新采集或训练环境模型。"""

import json
import os
import sys

import envparameter as envcfg
from runtime_logging import current_run_logger, runtime_logging_context
from train_safe_common import cli, validate_entrypoint_environment_expectation

# 本入口只读取 envparameter.py 的唯一训练契约；禁止在这里配置 RL/环境/奖励参数。
USER_RUNTIME_CONFIG = envcfg.make_formal_rl_runtime_config()
USER_OUTPUT_ROOT = USER_RUNTIME_CONFIG["output_root"]
USER_RUN_NAME = USER_RUNTIME_CONFIG["run_name"]
USER_NUM_STEPS = USER_RUNTIME_CONFIG["num_steps"]
USER_RL_TRAINING_START_BUTTON = USER_RUNTIME_CONFIG["rl_training_start_button"]
USER_RL_TRAINING_START_BUTTON_OPTIONS = USER_RUNTIME_CONFIG[
    "rl_training_start_button_options"
]
USER_CHECKPOINT_INTERVAL = USER_RUNTIME_CONFIG["checkpoint_interval"]
USER_CHECKPOINT_KEEP = USER_RUNTIME_CONFIG["checkpoint_keep"]
USER_FORMAL_ENVMODEL_RESET_WARMUP = USER_RUNTIME_CONFIG[
    "formal_envmodel_reset_warmup"
]
USER_FORMAL_INITIAL_RANDOM_EXPLORATION_STEPS = USER_RUNTIME_CONFIG[
    "formal_initial_random_exploration_steps"
]
USER_FORMAL_RANDOM_MIN_NORMALIZED_ACCEL = USER_RUNTIME_CONFIG[
    "formal_random_min_normalized_accel"
]
USER_FORMAL_RANDOM_MAX_NORMALIZED_ACCEL = USER_RUNTIME_CONFIG[
    "formal_random_max_normalized_accel"
]
USER_FORMAL_RANDOM_STEER_LIMIT = USER_RUNTIME_CONFIG["formal_random_steer_limit"]
USER_FORMAL_OFFLINE_WARMUP_UPDATES = USER_RUNTIME_CONFIG[
    "formal_offline_warmup_updates"
]
USER_FORMAL_BC_WARMUP_UPDATES = USER_RUNTIME_CONFIG["formal_bc_warmup_updates"]
USER_FORMAL_CRITIC_WARMUP_UPDATES = USER_RUNTIME_CONFIG[
    "formal_critic_warmup_updates"
]
USER_FORMAL_ACTION_WARMUP_STEPS = USER_RUNTIME_CONFIG["formal_action_warmup_steps"]
USER_FORMAL_INITIAL_STEER_LIMIT = USER_RUNTIME_CONFIG["formal_initial_steer_limit"]
USER_FORMAL_STEER_LIMIT = USER_RUNTIME_CONFIG["formal_steer_limit"]
USER_FORMAL_STEER_THROTTLE_THRESHOLD = USER_RUNTIME_CONFIG[
    "formal_steer_throttle_threshold"
]
USER_FORMAL_STEER_THROTTLE_CAP = USER_RUNTIME_CONFIG["formal_steer_throttle_cap"]
USER_FORMAL_MIN_START_ACCEL = USER_RUNTIME_CONFIG["formal_min_start_accel"]
USER_FORMAL_MIN_START_ACCEL_STEPS = USER_RUNTIME_CONFIG[
    "formal_min_start_accel_steps"
]
USER_FORMAL_ACTION_PRIOR_WEIGHT = USER_RUNTIME_CONFIG["formal_action_prior_weight"]
USER_FORMAL_BC_LOSS_WEIGHT = USER_RUNTIME_CONFIG["formal_bc_loss_weight"]
USER_FORMAL_BC_ACCEL_LOSS_WEIGHT = USER_RUNTIME_CONFIG[
    "formal_bc_accel_loss_weight"
]
USER_FORMAL_BC_STEER_LOSS_WEIGHT = USER_RUNTIME_CONFIG[
    "formal_bc_steer_loss_weight"
]
USER_FORMAL_BC_QUALITY_WEIGHT_ENABLED = USER_RUNTIME_CONFIG[
    "formal_bc_quality_weight_enabled"
]
USER_FORMAL_BC_QUALITY_REWARD_SCALE = USER_RUNTIME_CONFIG[
    "formal_bc_quality_reward_scale"
]
USER_FORMAL_BC_QUALITY_REWARD_BONUS = USER_RUNTIME_CONFIG[
    "formal_bc_quality_reward_bonus"
]
USER_FORMAL_BC_QUALITY_COST_SCALE = USER_RUNTIME_CONFIG[
    "formal_bc_quality_cost_scale"
]
USER_FORMAL_BC_QUALITY_MIN_WEIGHT = USER_RUNTIME_CONFIG[
    "formal_bc_quality_min_weight"
]
USER_FORMAL_BC_QUALITY_MAX_WEIGHT = USER_RUNTIME_CONFIG[
    "formal_bc_quality_max_weight"
]
USER_FORMAL_REPLAY_ACTION_PRIOR_MSE_WEIGHT = USER_RUNTIME_CONFIG[
    "formal_replay_action_prior_mse_weight"
]
USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_WEIGHT = USER_RUNTIME_CONFIG[
    "formal_replay_action_prior_steer_weight"
]
USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_CENTER_WEIGHT = USER_RUNTIME_CONFIG[
    "formal_replay_action_prior_steer_center_weight"
]
USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR = USER_RUNTIME_CONFIG[
    "formal_online_replay_action_prior"
]
USER_FORMAL_ADAPTIVE_ACTION_ENVELOPE = USER_RUNTIME_CONFIG[
    "formal_adaptive_action_envelope"
]
USER_FORMAL_REPLAY_ACCEL_STATS = {}
USER_FORMAL_RUNTIME_NPC_VEHICLES = envcfg.USER_NPC_VEHICLES
USER_FORMAL_RUNTIME_MINIMUM_SPAWNED_NPC_VEHICLES = (
    envcfg.USER_MINIMUM_SPAWNED_NPC_VEHICLES
)
USER_FORMAL_RL_RUNTIME_ENV_OVERRIDE_SUMMARY = {}
USER_FREEZE_LATENT_DURING_FORMAL_RL = USER_RUNTIME_CONFIG[
    "freeze_latent_during_formal_rl"
]
USER_EVAL_INTERVAL = USER_RUNTIME_CONFIG["eval_interval"]
USER_RECORD_INTERVAL = USER_RUNTIME_CONFIG["record_interval"]
USER_NUM_EVAL_EPISODES = USER_RUNTIME_CONFIG["num_eval_episodes"]
USER_EXPORT_TENSORBOARD_IMAGES = USER_RUNTIME_CONFIG["export_tensorboard_images"]
USER_TENSORBOARD_IMAGE_FORMAT = USER_RUNTIME_CONFIG["tensorboard_image_format"]
USER_TENSORBOARD_IMAGE_DIR_NAME = USER_RUNTIME_CONFIG["tensorboard_image_dir_name"]
USER_SEED = USER_RUNTIME_CONFIG["seed"]
USER_NUM_SEQUENCES = USER_RUNTIME_CONFIG["num_sequences"]
USER_GAMMA_C = USER_RUNTIME_CONFIG["gamma_c"]
USER_BUFFER_SIZE = USER_RUNTIME_CONFIG["buffer_size"]
USER_FEATURE_DIM = USER_RUNTIME_CONFIG["feature_dim"]
USER_Z1_DIM = USER_RUNTIME_CONFIG["z1_dim"]
USER_Z2_DIM = USER_RUNTIME_CONFIG["z2_dim"]
USER_HIDDEN_UNITS = USER_RUNTIME_CONFIG["hidden_units"]
USER_BATCH_SIZE_LATENT = USER_RUNTIME_CONFIG["batch_size_latent"]
USER_BATCH_SIZE_SAC = USER_RUNTIME_CONFIG["batch_size_sac"]
USER_LR_SAC = USER_RUNTIME_CONFIG["lr_sac"]
USER_FORMAL_ACTOR_LR_SCALE = USER_RUNTIME_CONFIG["formal_actor_lr_scale"]
USER_LR_LATENT = USER_RUNTIME_CONFIG["lr_latent"]
USER_START_ALPHA = USER_RUNTIME_CONFIG["start_alpha"]
USER_START_LAGRANGE = USER_RUNTIME_CONFIG["start_lagrange"]
USER_LR_LAGRANGE = USER_RUNTIME_CONFIG["lr_lagrange"]
USER_BUDGET = USER_RUNTIME_CONFIG["budget"]
USER_GRAD_CLIP_NORM = USER_RUNTIME_CONFIG["grad_clip_norm"]
USER_TAU = USER_RUNTIME_CONFIG["tau"]
USER_TRAIN_STEPS_PER_ITER = USER_RUNTIME_CONFIG["train_steps_per_iter"]
USER_ENV_STEPS_PER_TRAIN_STEP = USER_RUNTIME_CONFIG["env_steps_per_train_step"]
USER_FORMAL_ACTOR_UPDATE_START_STEPS = USER_RUNTIME_CONFIG[
    "formal_actor_update_start_steps"
]
USER_FORMAL_ACTOR_UPDATE_INTERVAL = USER_RUNTIME_CONFIG[
    "formal_actor_update_interval"
]
USER_FORMAL_CRITIC_UPDATE_INTERVAL = USER_RUNTIME_CONFIG[
    "formal_critic_update_interval"
]
USER_FORMAL_LATENT_UPDATE_INTERVAL = USER_RUNTIME_CONFIG[
    "formal_latent_update_interval"
]
USER_FORMAL_ACTOR_Q_LOSS_START_SCALE = USER_RUNTIME_CONFIG[
    "formal_actor_q_loss_start_scale"
]
USER_FORMAL_ACTOR_Q_LOSS_RAMP_STEPS = USER_RUNTIME_CONFIG[
    "formal_actor_q_loss_ramp_steps"
]
USER_FORMAL_POLICY_LOG_STD_RESET = USER_RUNTIME_CONFIG["formal_policy_log_std_reset"]
USER_FORMAL_POLICY_MEAN_RESET = USER_RUNTIME_CONFIG["formal_policy_mean_reset"]
USER_FORMAL_ACTOR_HEALTH_GUARD_ENABLED = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_enabled"
]
USER_FORMAL_ACTOR_HEALTH_GUARD_WINDOW = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_window"
]
USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_SAMPLES = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_min_samples"
]
USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_ACTOR_UPDATES = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_min_actor_updates"
]
USER_FORMAL_ACTOR_HEALTH_GUARD_BAD_TERMINAL_RATE = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_bad_terminal_rate"
]
USER_FORMAL_ACTOR_HEALTH_GUARD_SATURATED_ACTION_RATE = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_saturated_action_rate"
]
USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_BAD_TERMINAL_RATE = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_directional_bad_terminal_rate"
]
USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_TURN_RATE = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_directional_turn_rate"
]
USER_FORMAL_ACTOR_HEALTH_GUARD_HIGH_THROTTLE_TURN_RATE = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_high_throttle_turn_rate"
]
USER_FORMAL_ACTOR_HEALTH_GUARD_COOLDOWN_SAC_STEPS = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_cooldown_sac_steps"
]
USER_FORMAL_ACTOR_HEALTH_GUARD_RECOVERY_UPDATE_BAD_RATE_LIMIT = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_recovery_update_bad_rate_limit"
]
USER_FORMAL_CSV_FLUSH_ROWS = USER_RUNTIME_CONFIG["formal_csv_flush_rows"]
USER_FORMAL_RESOURCE_MONITOR_INTERVAL_SECONDS = USER_RUNTIME_CONFIG[
    "formal_resource_monitor_interval_seconds"
]
USER_FORMAL_VISUAL_PUMP_RENDER = USER_RUNTIME_CONFIG["formal_visual_pump_render"]
USER_FORMAL_VISUAL_PUMP_MAX_FPS = USER_RUNTIME_CONFIG["formal_visual_pump_max_fps"]
USER_FORMAL_FAILURE_WARNING_INTERVAL_ENV_STEPS = USER_RUNTIME_CONFIG[
    "formal_failure_warning_interval_env_steps"
]
USER_FORMAL_FAILURE_RECOVERY_ENABLED = USER_RUNTIME_CONFIG[
    "formal_failure_recovery_enabled"
]
USER_FORMAL_FAILURE_RECOVERY_MIN_EPISODES = USER_RUNTIME_CONFIG[
    "formal_failure_recovery_min_episodes"
]
USER_FORMAL_FAILURE_RECOVERY_BAD_RATE_THRESHOLD = USER_RUNTIME_CONFIG[
    "formal_failure_recovery_bad_rate_threshold"
]
USER_FORMAL_FAILURE_RECOVERY_MEDIAN_LENGTH_THRESHOLD = USER_RUNTIME_CONFIG[
    "formal_failure_recovery_median_length_threshold"
]
USER_FORMAL_FAILURE_RECOVERY_COOLDOWN_ENV_STEPS = USER_RUNTIME_CONFIG[
    "formal_failure_recovery_cooldown_env_steps"
]
USER_FORMAL_FAILURE_RECOVERY_Q_LOSS_MULTIPLIER = USER_RUNTIME_CONFIG[
    "formal_failure_recovery_q_loss_multiplier"
]
USER_FORMAL_FAILURE_RECOVERY_STEER_LIMIT_MULTIPLIER = USER_RUNTIME_CONFIG[
    "formal_failure_recovery_steer_limit_multiplier"
]
USER_FORMAL_FAILURE_RECOVERY_ACCEL_LIMIT_MULTIPLIER = USER_RUNTIME_CONFIG[
    "formal_failure_recovery_accel_limit_multiplier"
]
USER_FORMAL_FAILURE_RECOVERY_RESTORE_ACTOR = USER_RUNTIME_CONFIG[
    "formal_failure_recovery_restore_actor"
]
USER_FORMAL_LOW_PROGRESS_MIN_ACCEL = USER_RUNTIME_CONFIG[
    "formal_low_progress_min_accel"
]
USER_FORMAL_LOW_PROGRESS_SPEED_THRESHOLD_MPS = USER_RUNTIME_CONFIG[
    "formal_low_progress_speed_threshold_mps"
]
USER_FORMAL_LOW_PROGRESS_PROGRESS_EPSILON_M = USER_RUNTIME_CONFIG[
    "formal_low_progress_progress_epsilon_m"
]
USER_CONSOLE_PROGRESS_ONLY = USER_RUNTIME_CONFIG["console_progress_only"]
USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MIN = envcfg.USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MIN
USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MAX = envcfg.USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MAX
USER_FORMAL_ENVMODEL_STEER_LIMIT_QUANTILE = (
    envcfg.USER_FORMAL_ENVMODEL_STEER_LIMIT_QUANTILE
)
USER_FORMAL_INITIAL_STEER_LIMIT_MIN = envcfg.USER_FORMAL_INITIAL_STEER_LIMIT_MIN
USER_FORMAL_ENVMODEL_STEER_LIMIT_MIN = envcfg.USER_FORMAL_ENVMODEL_STEER_LIMIT_MIN
USER_FORMAL_ENVMODEL_STEER_LIMIT_MAX = envcfg.USER_FORMAL_ENVMODEL_STEER_LIMIT_MAX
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
        elif formal_bc_updates > USER_NUM_STEPS:
            errors.append(
                f"{label}.formal_bc_warmup_updates_gt_num_steps="
                f"{formal_bc_updates}>{USER_NUM_STEPS}"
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
        elif formal_critic_updates > USER_NUM_STEPS:
            errors.append(
                f"{label}.formal_critic_warmup_updates_gt_num_steps="
                f"{formal_critic_updates}>{USER_NUM_STEPS}"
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
        elif action_warmup_steps > USER_NUM_STEPS:
            errors.append(
                f"{label}.formal_action_warmup_steps_gt_num_steps="
                f"{action_warmup_steps}>{USER_NUM_STEPS}"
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
        elif min_start_steps > USER_NUM_STEPS:
            errors.append(
                f"{label}.formal_min_start_accel_steps_gt_num_steps="
                f"{min_start_steps}>{USER_NUM_STEPS}"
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
        try:
            replay_prior_mse_weight = float(
                config.get("formal_replay_action_prior_mse_weight", 0.25)
            )
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_replay_action_prior_mse_weight="
                f"{config.get('formal_replay_action_prior_mse_weight')!r}"
            )
            continue
        if replay_prior_mse_weight < 0.0:
            errors.append(
                f"{label}.formal_replay_action_prior_mse_weight="
                f"{replay_prior_mse_weight}"
            )
        for field in (
            "formal_bc_accel_loss_weight",
            "formal_bc_steer_loss_weight",
            "formal_replay_action_prior_steer_weight",
            "formal_replay_action_prior_steer_center_weight",
            "formal_action_prior_retention_floor",
            "formal_action_prior_early_boost",
            "formal_action_prior_guard_boost",
            "formal_action_prior_bc_scale",
            "formal_replay_action_prior_early_boost",
            "formal_actor_early_lagrange_cap",
            "formal_actor_final_lagrange_cap",
            "formal_actor_guard_lagrange_cap",
        ):
            try:
                value = float(config.get(field, 0.0))
            except (TypeError, ValueError):
                errors.append(f"{label}.{field}={config.get(field)!r}")
                continue
            if value < 0.0:
                errors.append(f"{label}.{field}={value}")
            if field == "formal_action_prior_retention_floor" and value > 1.0:
                errors.append(f"{label}.{field}={value}")
        for field in (
            "formal_action_prior_decay_start_steps",
            "formal_action_prior_decay_steps",
            "formal_actor_cost_ramp_start_steps",
            "formal_actor_cost_ramp_steps",
        ):
            try:
                value = int(config.get(field, 0))
            except (TypeError, ValueError):
                errors.append(f"{label}.{field}={config.get(field)!r}")
                continue
            if value < 0:
                errors.append(f"{label}.{field}={value}")
        if not isinstance(config.get("formal_bc_quality_weight_enabled", False), bool):
            errors.append(
                f"{label}.formal_bc_quality_weight_enabled="
                f"{config.get('formal_bc_quality_weight_enabled')!r}"
            )
        for field in (
            "formal_bc_quality_reward_scale",
            "formal_bc_quality_cost_scale",
            "formal_bc_quality_min_weight",
            "formal_bc_quality_max_weight",
        ):
            try:
                value = float(config.get(field, 0.0))
            except (TypeError, ValueError):
                errors.append(f"{label}.{field}={config.get(field)!r}")
                continue
            if value <= 0.0:
                errors.append(f"{label}.{field}={value}")
        try:
            bc_reward_bonus = float(config.get("formal_bc_quality_reward_bonus", 0.0))
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_bc_quality_reward_bonus="
                f"{config.get('formal_bc_quality_reward_bonus')!r}"
            )
        else:
            if bc_reward_bonus < 0.0:
                errors.append(
                    f"{label}.formal_bc_quality_reward_bonus={bc_reward_bonus}"
                )
        try:
            bc_min_weight = float(config.get("formal_bc_quality_min_weight", 0.1))
            bc_max_weight = float(config.get("formal_bc_quality_max_weight", 5.0))
        except (TypeError, ValueError):
            pass
        else:
            if bc_max_weight < bc_min_weight:
                errors.append(
                    f"{label}.formal_bc_quality_max_weight={bc_max_weight} "
                    f"< formal_bc_quality_min_weight={bc_min_weight}"
                )
        if not isinstance(config.get("formal_online_replay_action_prior", False), bool):
            errors.append(
                f"{label}.formal_online_replay_action_prior="
                f"{config.get('formal_online_replay_action_prior')!r}"
            )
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
        try:
            critic_update_interval = int(
                config.get("formal_critic_update_interval", 1)
            )
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_critic_update_interval="
                f"{config.get('formal_critic_update_interval')!r}"
            )
            continue
        if critic_update_interval < 1:
            errors.append(
                f"{label}.formal_critic_update_interval={critic_update_interval}"
            )
        elif actor_update_interval < critic_update_interval:
            errors.append(
                f"{label}.formal_actor_update_interval={actor_update_interval} "
                f"must_be_>=_formal_critic_update_interval={critic_update_interval}"
            )
        try:
            latent_update_interval = int(
                config.get("formal_latent_update_interval", 1)
            )
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_latent_update_interval="
                f"{config.get('formal_latent_update_interval')!r}"
            )
            continue
        if latent_update_interval < 1:
            errors.append(
                f"{label}.formal_latent_update_interval={latent_update_interval}"
            )
        try:
            actor_q_loss_start_scale = float(
                config.get("formal_actor_q_loss_start_scale", 1.0)
            )
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_actor_q_loss_start_scale="
                f"{config.get('formal_actor_q_loss_start_scale')!r}"
            )
            continue
        if not 0.0 < actor_q_loss_start_scale <= 1.0:
            errors.append(
                f"{label}.formal_actor_q_loss_start_scale="
                f"{actor_q_loss_start_scale}"
            )
        try:
            actor_q_loss_ramp_steps = int(
                config.get("formal_actor_q_loss_ramp_steps", 0)
            )
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_actor_q_loss_ramp_steps="
                f"{config.get('formal_actor_q_loss_ramp_steps')!r}"
            )
            continue
        if actor_q_loss_ramp_steps < 0:
            errors.append(
                f"{label}.formal_actor_q_loss_ramp_steps="
                f"{actor_q_loss_ramp_steps}"
            )
        try:
            visual_pump_max_fps = float(
                config.get("formal_visual_pump_max_fps", 12.0)
            )
        except (TypeError, ValueError):
            errors.append(
                f"{label}.formal_visual_pump_max_fps="
                f"{config.get('formal_visual_pump_max_fps')!r}"
            )
            continue
        if visual_pump_max_fps <= 0.0:
            errors.append(f"{label}.formal_visual_pump_max_fps={visual_pump_max_fps}")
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
    envcfg.validate_phase_visualization_params(
        USER_ENVIRONMENT_PARAMS,
        FORMAL_RL_TRAINING_PHASE,
        "formal_rl.environment_params",
    )
    if errors:
        raise RuntimeError("FORMAL_RL_STATIC_LOCK=FAIL " + "; ".join(errors))
    envcfg.validate_runtime_config_matches_contract(
        FORMAL_RL_TRAINING_PHASE, USER_RUNTIME_CONFIG
    )
    envcfg.validate_split_training_runtime_contract(
        envcfg.make_env_model_runtime_config(), USER_RUNTIME_CONFIG
    )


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
    envcfg.validate_environment_model_handoff_quality(
        metadata,
        label=f"formal_rl.envmodel_candidate:{candidate_dir}",
    )
    contract = envcfg.load_environment_model_contract(metadata)
    context = envcfg.load_environment_model_context(metadata)
    env_params = envcfg.clone_config_value(USER_ENVIRONMENT_PARAMS)
    algo_config = envcfg.clone_config_value(USER_ALGORITHM_CONFIG)
    stats = _load_envmodel_replay_action_stats(metadata, candidate_dir=candidate_dir)
    _bind_formal_start_action_warmup_config(algo_config, stats)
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


def _load_envmodel_replay_action_stats(metadata, candidate_dir=None):
    replay_path = (
        os.path.join(
            _require_inside_envmodel_root(candidate_dir, "candidate_dir"),
            "replay_buffer.pt",
        )
        if candidate_dir is not None
        else _fixed_envmodel_replay_buffer_path()
    )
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


def _bind_formal_start_action_warmup_config(algo_config, stats):
    if (
        int(algo_config.get("formal_action_warmup_steps", 0)) <= 0
        and int(algo_config.get("formal_min_start_accel_steps", 0)) <= 0
    ):
        return stats
    bound_steer_limit = float(stats["bound_initial_steer_limit"])
    configured_steer_limit = float(algo_config.get("formal_initial_steer_limit", 0.0))
    stats["configured_initial_steer_limit"] = configured_steer_limit
    stats["replay_bound_initial_steer_limit"] = bound_steer_limit
    stats["effective_initial_steer_limit"] = configured_steer_limit
    if int(algo_config.get("formal_min_start_accel_steps", 0)) > 0:
        configured_floor = float(algo_config.get("formal_min_start_accel", 0.0))
        stats_floor = float(stats["bound_min_start_accel"])
        bound_floor = (
            min(configured_floor, stats_floor)
            if configured_floor > 0.0
            else stats_floor
        )
        stats["configured_min_start_accel"] = configured_floor
        stats["effective_min_start_accel"] = bound_floor
        algo_config["formal_min_start_accel"] = bound_floor
    return stats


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
    _bind_formal_start_action_warmup_config(USER_ALGORITHM_CONFIG, stats)
    bound_steer_limit = float(USER_ALGORITHM_CONFIG["formal_initial_steer_limit"])
    USER_FORMAL_REPLAY_ACCEL_STATS = dict(stats)
    USER_FORMAL_INITIAL_STEER_LIMIT = bound_steer_limit
    USER_RUNTIME_CONFIG["formal_initial_steer_limit"] = bound_steer_limit
    if int(USER_ALGORITHM_CONFIG.get("formal_min_start_accel_steps", 0)) > 0:
        bound_floor = float(USER_ALGORITHM_CONFIG["formal_min_start_accel"])
        USER_FORMAL_MIN_START_ACCEL = bound_floor
        USER_RUNTIME_CONFIG["formal_min_start_accel"] = bound_floor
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
        "runtime_cost_timeout_value": float(env_params["cost_timeout_value"]),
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
    expected_target_speed = float(envcfg.USER_FORMAL_RL_EGO_TARGET_SPEED_MPS)
    if abs(target_speed - expected_target_speed) > 1e-6:
        errors.append(
            f"target_speed_mps={target_speed} expected={expected_target_speed}"
        )
    speed_limit_enabled = bool(
        env_params.get("formal_speed_limit_control_enabled", False)
    )
    max_allowed_speed = float(env_params.get("max_allowed_speed_mps", 0.0))
    if speed_limit_enabled:
        if not target_speed <= max_allowed_speed <= target_speed + 1.5:
            errors.append(f"max_allowed_speed_mps={max_allowed_speed}")
    elif max_allowed_speed != 0.0:
        errors.append(
            "formal_speed_limit_control_enabled=False "
            f"max_allowed_speed_mps={max_allowed_speed}"
        )
    if list(env_params.get("continuous_accel_range", [])) != list(
        envcfg.USER_CONTINUOUS_ACCEL_RANGE
    ):
        errors.append(
            f"continuous_accel_range={env_params.get('continuous_accel_range')}"
        )
    if list(env_params.get("continuous_steer_range", [])) != list(
        envcfg.USER_CONTINUOUS_STEER_RANGE
    ):
        errors.append(
            f"continuous_steer_range={env_params.get('continuous_steer_range')}"
        )
    try:
        steer_range = list(env_params.get("continuous_steer_range", []))
        raw_steer_limit = max(abs(float(steer_range[0])), abs(float(steer_range[1])))
        policy_raw_steer_limit = raw_steer_limit * float(
            algo_config.get("formal_steer_limit", 1.0)
        )
        expected_raw_steer_limit = float(envcfg.USER_FORMAL_MAX_STEER)
    except (TypeError, ValueError, IndexError):
        errors.append("formal_steer_policy_execution_envelope=invalid")
    else:
        if abs(policy_raw_steer_limit - expected_raw_steer_limit) > 1e-6:
            errors.append(
                "formal_steer_policy_execution_envelope="
                f"{policy_raw_steer_limit} expected={expected_raw_steer_limit}"
            )
    try:
        initial_steer_limit = float(algo_config.get("formal_initial_steer_limit", 1.0))
        final_steer_limit = float(algo_config.get("formal_steer_limit", 1.0))
    except (TypeError, ValueError):
        errors.append("formal_steer_warmup_limits=invalid")
    else:
        if initial_steer_limit > final_steer_limit:
            errors.append(
                "formal_initial_steer_limit_gt_final="
                f"{initial_steer_limit}>{final_steer_limit}"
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
        0.0
        < min_start_accel
        <= USER_FORMAL_ENVMODEL_ACCEL_FLOOR_MAX
    ):
        errors.append(f"formal_min_start_accel={min_start_accel}")
    initial_steer_limit = float(algo_config.get("formal_initial_steer_limit", 0.0))
    if int(algo_config.get("formal_action_warmup_steps", 0)) > 0 and not (
        USER_FORMAL_INITIAL_STEER_LIMIT_MIN
        <= initial_steer_limit
        <= USER_FORMAL_ENVMODEL_STEER_LIMIT_MAX
    ):
        errors.append(f"formal_initial_steer_limit={initial_steer_limit}")
    steer_throttle_threshold = float(
        algo_config.get("formal_steer_throttle_threshold", 0.0)
    )
    if not 0.0 <= steer_throttle_threshold <= 1.0:
        errors.append(f"formal_steer_throttle_threshold={steer_throttle_threshold}")
    steer_throttle_cap = float(algo_config.get("formal_steer_throttle_cap", 0.0))
    if not -1.0 <= steer_throttle_cap <= 1.0:
        errors.append(f"formal_steer_throttle_cap={steer_throttle_cap}")
    if not bool(env_params.get("formal_terminate_on_offroad", False)):
        errors.append("formal_terminate_on_offroad=False")
    if not bool(env_params.get("terminate_on_route_deviation", False)):
        errors.append("terminate_on_route_deviation=False")
    route_deviation_terminal_distance = float(
        env_params.get("route_deviation_terminal_distance", 0.0)
    )
    expected_route_deviation_terminal_distance = float(
        envcfg.USER_ROUTE_DEVIATION_TERMINAL_DISTANCE_M
    )
    if (
        abs(
            route_deviation_terminal_distance
            - expected_route_deviation_terminal_distance
        )
        > 1e-6
    ):
        errors.append(
            f"route_deviation_terminal_distance={route_deviation_terminal_distance}"
        )
    if int(env_params.get("route_deviation_grace_steps", -1)) != int(
        envcfg.USER_ROUTE_DEVIATION_GRACE_STEPS
    ):
        errors.append(
            "route_deviation_grace_steps="
            f"{env_params.get('route_deviation_grace_steps')}"
        )
    if int(env_params.get("solid_or_offroad_terminal_grace_steps", -1)) != int(
        envcfg.USER_FORMAL_SOLID_OR_OFFROAD_GRACE_STEPS
    ):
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


def _validate_split_slac_online_latent_contract():
    env_model_runtime = envcfg.make_env_model_runtime_config()
    env_model_algorithm = envcfg.make_algorithm_config(
        "env_model", env_model_runtime
    )
    envcfg.validate_split_slac_online_latent_contract(
        env_model_runtime,
        USER_RUNTIME_CONFIG,
        env_model_algorithm,
        USER_ALGORITHM_CONFIG,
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
    print(
        "EGO_SPEED_LIMIT="
        f"enabled={USER_ENVIRONMENT_PARAMS['formal_speed_limit_control_enabled']} "
        f"max_allowed={USER_ENVIRONMENT_PARAMS['max_allowed_speed_mps']:.6f}m/s"
    )
    print(f"COST_TRAINING_ENABLED={USER_ALGORITHM_CONFIG['cost_training_enabled']}")
    print(f"BUDGET={USER_ALGORITHM_CONFIG['budget']}")
    print(
        "FORMAL_RL_UPDATE_SCHEDULE="
        f"train_steps_per_iter={USER_TRAIN_STEPS_PER_ITER} "
        f"env_steps_per_train_step={USER_ENV_STEPS_PER_TRAIN_STEP} "
        "update_burst_env_steps="
        f"{USER_RUNTIME_CONFIG.get('formal_update_burst_env_steps', USER_ALGORITHM_CONFIG['action_repeat'])} "
        f"critic_interval={USER_FORMAL_CRITIC_UPDATE_INTERVAL} "
        f"actor_interval={USER_FORMAL_ACTOR_UPDATE_INTERVAL} "
        f"latent_interval={USER_FORMAL_LATENT_UPDATE_INTERVAL} "
        f"batch_size_sac={USER_BATCH_SIZE_SAC} "
        f"batch_size_latent={USER_BATCH_SIZE_LATENT} "
        f"lr_sac={USER_LR_SAC} actor_lr={USER_LR_SAC * USER_FORMAL_ACTOR_LR_SCALE} "
        f"lr_latent={USER_LR_LATENT} "
        f"start_alpha={USER_START_ALPHA} "
        f"actor_q_loss_start_scale={USER_FORMAL_ACTOR_Q_LOSS_START_SCALE} "
        f"actor_q_loss_ramp_steps={USER_FORMAL_ACTOR_Q_LOSS_RAMP_STEPS}"
    )
    print(
        "SPLIT_SLAC_ONLINE_LATENT="
        f"freeze_latent={USER_FREEZE_LATENT_DURING_FORMAL_RL} "
        f"latent_interval={USER_FORMAL_LATENT_UPDATE_INTERVAL} "
        f"online_replay_action_prior={USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR}"
    )
    print(
        "FORMAL_VISUAL_PUMP="
        f"render={USER_FORMAL_VISUAL_PUMP_RENDER} "
        f"max_fps={USER_FORMAL_VISUAL_PUMP_MAX_FPS}"
    )
    print(
        "WINDOWS="
        f"carla_ue4={USER_ENVIRONMENT_PARAMS['show_carla_ue4_window']} "
        f"pygame={USER_ENVIRONMENT_PARAMS['show_pygame_window']} "
        f"opencv={USER_ENVIRONMENT_PARAMS['show_opencv_display']} "
        f"reward_cost={USER_ENVIRONMENT_PARAMS['show_formal_reward_window']} "
        f"pygame_render={USER_ENVIRONMENT_PARAMS['pygame_render_mode']} "
        f"pygame_fps={USER_ENVIRONMENT_PARAMS['pygame_process_fps']} "
        f"pygame_queue={USER_ENVIRONMENT_PARAMS['pygame_queue_size']} "
        f"side_cameras={USER_ENVIRONMENT_PARAMS.get('spawn_display_side_cameras')} "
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
    print(
        "FORMAL_BC_QUALITY_WEIGHT="
        f"enabled={USER_FORMAL_BC_QUALITY_WEIGHT_ENABLED} "
        f"bc_accel_weight={USER_FORMAL_BC_ACCEL_LOSS_WEIGHT} "
        f"bc_steer_weight={USER_FORMAL_BC_STEER_LOSS_WEIGHT} "
        f"reward_scale={USER_FORMAL_BC_QUALITY_REWARD_SCALE} "
        f"reward_bonus={USER_FORMAL_BC_QUALITY_REWARD_BONUS} "
        f"cost_scale={USER_FORMAL_BC_QUALITY_COST_SCALE} "
        f"min={USER_FORMAL_BC_QUALITY_MIN_WEIGHT} "
        f"max={USER_FORMAL_BC_QUALITY_MAX_WEIGHT}"
    )
    print(
        "FORMAL_REPLAY_ACTION_PRIOR_MSE_WEIGHT="
        f"{USER_FORMAL_REPLAY_ACTION_PRIOR_MSE_WEIGHT} "
        "steer_weight="
        f"{USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_WEIGHT} "
        "steer_center_weight="
        f"{USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_CENTER_WEIGHT}"
    )
    print(f"FORMAL_ONLINE_REPLAY_ACTION_PRIOR={USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR}")
    print(f"FORMAL_ACTOR_UPDATE_START_STEPS={USER_FORMAL_ACTOR_UPDATE_START_STEPS}")
    print(f"FORMAL_ACTOR_UPDATE_INTERVAL={USER_FORMAL_ACTOR_UPDATE_INTERVAL}")
    print(f"FORMAL_CRITIC_UPDATE_INTERVAL={USER_FORMAL_CRITIC_UPDATE_INTERVAL}")
    print(f"FORMAL_LATENT_UPDATE_INTERVAL={USER_FORMAL_LATENT_UPDATE_INTERVAL}")
    print(f"FORMAL_ACTOR_Q_LOSS_START_SCALE={USER_FORMAL_ACTOR_Q_LOSS_START_SCALE}")
    print(f"FORMAL_ACTOR_Q_LOSS_RAMP_STEPS={USER_FORMAL_ACTOR_Q_LOSS_RAMP_STEPS}")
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
    _validate_split_slac_online_latent_contract()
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
        "update_burst_env_steps="
        f"{USER_RUNTIME_CONFIG.get('formal_update_burst_env_steps', USER_ALGORITHM_CONFIG['action_repeat'])} "
        f"formal_critic_update_interval={USER_FORMAL_CRITIC_UPDATE_INTERVAL} "
        f"formal_actor_update_interval={USER_FORMAL_ACTOR_UPDATE_INTERVAL} "
        f"formal_latent_update_interval={USER_FORMAL_LATENT_UPDATE_INTERVAL} "
        f"batch_size_sac={USER_BATCH_SIZE_SAC} "
        f"batch_size_latent={USER_BATCH_SIZE_LATENT} "
        f"lr_sac={USER_LR_SAC} "
        f"formal_actor_lr_scale={USER_FORMAL_ACTOR_LR_SCALE} "
        f"actor_lr={USER_LR_SAC * USER_FORMAL_ACTOR_LR_SCALE} "
        f"lr_latent={USER_LR_LATENT} "
        f"start_alpha={USER_START_ALPHA} "
        f"formal_visual_pump_render={USER_FORMAL_VISUAL_PUMP_RENDER} "
        f"formal_visual_pump_max_fps={USER_FORMAL_VISUAL_PUMP_MAX_FPS} "
        f"formal_action_warmup_steps={USER_FORMAL_ACTION_WARMUP_STEPS} "
        f"formal_initial_steer_limit={USER_FORMAL_INITIAL_STEER_LIMIT} "
        f"formal_steer_limit={USER_FORMAL_STEER_LIMIT} "
        f"formal_steer_throttle_threshold={USER_FORMAL_STEER_THROTTLE_THRESHOLD} "
        f"formal_steer_throttle_cap={USER_FORMAL_STEER_THROTTLE_CAP} "
        f"formal_min_start_accel={USER_FORMAL_MIN_START_ACCEL} "
        f"formal_min_start_accel_steps={USER_FORMAL_MIN_START_ACCEL_STEPS} "
        f"formal_action_prior_weight={USER_FORMAL_ACTION_PRIOR_WEIGHT} "
        f"formal_bc_accel_loss_weight={USER_FORMAL_BC_ACCEL_LOSS_WEIGHT} "
        f"formal_bc_steer_loss_weight={USER_FORMAL_BC_STEER_LOSS_WEIGHT} "
        "formal_bc_quality_weight_enabled="
        f"{USER_FORMAL_BC_QUALITY_WEIGHT_ENABLED} "
        "formal_bc_quality_reward_bonus="
        f"{USER_FORMAL_BC_QUALITY_REWARD_BONUS} "
        "formal_bc_quality_cost_scale="
        f"{USER_FORMAL_BC_QUALITY_COST_SCALE} "
        "formal_replay_action_prior_mse_weight="
        f"{USER_FORMAL_REPLAY_ACTION_PRIOR_MSE_WEIGHT} "
        "formal_replay_action_prior_steer_weight="
        f"{USER_FORMAL_REPLAY_ACTION_PRIOR_STEER_WEIGHT} "
        "formal_actor_update_start_steps="
        f"{USER_FORMAL_ACTOR_UPDATE_START_STEPS} "
        "formal_actor_q_loss_start_scale="
        f"{USER_FORMAL_ACTOR_Q_LOSS_START_SCALE} "
        "formal_actor_q_loss_ramp_steps="
        f"{USER_FORMAL_ACTOR_Q_LOSS_RAMP_STEPS} "
        f"formal_policy_log_std_reset={USER_FORMAL_POLICY_LOG_STD_RESET} "
        f"formal_policy_mean_reset={USER_FORMAL_POLICY_MEAN_RESET} "
        f"formal_actor_health_guard_enabled={USER_FORMAL_ACTOR_HEALTH_GUARD_ENABLED} "
        "formal_actor_health_guard_directional_bad_terminal_rate="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_BAD_TERMINAL_RATE} "
        "formal_actor_health_guard_directional_turn_rate="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_TURN_RATE} "
        "formal_actor_health_guard_high_throttle_turn_rate="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_HIGH_THROTTLE_TURN_RATE} "
        "formal_actor_health_guard_recovery_update_bad_rate_limit="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_RECOVERY_UPDATE_BAD_RATE_LIMIT} "
        f"formal_failure_recovery_enabled={USER_FORMAL_FAILURE_RECOVERY_ENABLED} "
        "formal_failure_recovery_min_episodes="
        f"{USER_FORMAL_FAILURE_RECOVERY_MIN_EPISODES} "
        "formal_failure_recovery_bad_rate_threshold="
        f"{USER_FORMAL_FAILURE_RECOVERY_BAD_RATE_THRESHOLD} "
        "formal_failure_recovery_median_length_threshold="
        f"{USER_FORMAL_FAILURE_RECOVERY_MEDIAN_LENGTH_THRESHOLD} "
        "formal_failure_recovery_cooldown_env_steps="
        f"{USER_FORMAL_FAILURE_RECOVERY_COOLDOWN_ENV_STEPS} "
        "formal_failure_recovery_q_loss_multiplier="
        f"{USER_FORMAL_FAILURE_RECOVERY_Q_LOSS_MULTIPLIER} "
        "formal_failure_recovery_steer_limit_multiplier="
        f"{USER_FORMAL_FAILURE_RECOVERY_STEER_LIMIT_MULTIPLIER} "
        "formal_failure_recovery_accel_limit_multiplier="
        f"{USER_FORMAL_FAILURE_RECOVERY_ACCEL_LIMIT_MULTIPLIER} "
        "formal_failure_recovery_restore_actor="
        f"{USER_FORMAL_FAILURE_RECOVERY_RESTORE_ACTOR} "
        f"formal_low_progress_min_accel={USER_FORMAL_LOW_PROGRESS_MIN_ACCEL} "
        "formal_low_progress_speed_threshold_mps="
        f"{USER_FORMAL_LOW_PROGRESS_SPEED_THRESHOLD_MPS} "
        "formal_low_progress_progress_epsilon_m="
        f"{USER_FORMAL_LOW_PROGRESS_PROGRESS_EPSILON_M} "
        f"reward_step={USER_ENVIRONMENT_PARAMS['reward_step']} "
        f"goal_success={USER_ENVIRONMENT_PARAMS['reward_goal_success']} "
        f"cost_collision={USER_ENVIRONMENT_PARAMS['cost_collision_value']} "
        "cost_near_collision_max="
        f"{USER_ENVIRONMENT_PARAMS['cost_near_collision_max']} "
        f"cost_timeout={USER_ENVIRONMENT_PARAMS['cost_timeout_value']} "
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
        "runtime_spawn_display_side_cameras="
        f"{USER_ENVIRONMENT_PARAMS.get('spawn_display_side_cameras')} "
        f"runtime_pygame_render_mode={USER_ENVIRONMENT_PARAMS['pygame_render_mode']} "
        f"runtime_pygame_process_fps={USER_ENVIRONMENT_PARAMS['pygame_process_fps']} "
        f"runtime_pygame_queue_size={USER_ENVIRONMENT_PARAMS['pygame_queue_size']} "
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
        _validate_split_slac_online_latent_contract()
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
