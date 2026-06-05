# ruff: noqa: E402
"""训练 envmodel：只执行环境采集和 latent 预训练。"""

import os
import sys

import envparameter as envcfg
from runtime_logging import runtime_logging_context
from train_safe_common import cli, validate_entrypoint_environment_expectation

# 本入口只读取 envparameter.py 的唯一训练契约；禁止在这里配置 RL/环境/奖励参数。
USER_RUNTIME_CONFIG = envcfg.make_env_model_runtime_config()
USER_OUTPUT_ROOT = USER_RUNTIME_CONFIG["output_root"]
USER_RUNTIME_LOG_ROOT = USER_RUNTIME_CONFIG["runtime_log_root"]
USER_RUN_NAME = USER_RUNTIME_CONFIG["run_name"]
USER_INITIAL_COLLECTION_STEPS = USER_RUNTIME_CONFIG["initial_collection_steps"]
USER_INITIAL_LEARNING_STEPS = USER_RUNTIME_CONFIG["initial_learning_steps"]
ENV_MODEL_INTERNAL_PROGRESS_STEPS = USER_RUNTIME_CONFIG["num_steps"]
USER_EVAL_INTERVAL = USER_RUNTIME_CONFIG["eval_interval"]
USER_RECORD_INTERVAL = USER_RUNTIME_CONFIG["record_interval"]
USER_NUM_EVAL_EPISODES = USER_RUNTIME_CONFIG["num_eval_episodes"]
USER_CHECKPOINT_INTERVAL = USER_RUNTIME_CONFIG["checkpoint_interval"]
USER_CHECKPOINT_KEEP = USER_RUNTIME_CONFIG["checkpoint_keep"]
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
USER_LR_LATENT = USER_RUNTIME_CONFIG["lr_latent"]
USER_START_ALPHA = USER_RUNTIME_CONFIG["start_alpha"]
USER_START_LAGRANGE = USER_RUNTIME_CONFIG["start_lagrange"]
USER_BUDGET = USER_RUNTIME_CONFIG["budget"]
USER_GRAD_CLIP_NORM = USER_RUNTIME_CONFIG["grad_clip_norm"]
USER_TAU = USER_RUNTIME_CONFIG["tau"]
USER_TRAIN_STEPS_PER_ITER = USER_RUNTIME_CONFIG["train_steps_per_iter"]
USER_ENV_STEPS_PER_TRAIN_STEP = USER_RUNTIME_CONFIG["env_steps_per_train_step"]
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
USER_FORMAL_ACTOR_HEALTH_GUARD_RECOVERY_UPDATE_BAD_RATE_LIMIT = USER_RUNTIME_CONFIG[
    "formal_actor_health_guard_recovery_update_bad_rate_limit"
]
USER_FORMAL_BC_QUALITY_WEIGHT_ENABLED = USER_RUNTIME_CONFIG[
    "formal_bc_quality_weight_enabled"
]
USER_FORMAL_BC_ACCEL_LOSS_WEIGHT = USER_RUNTIME_CONFIG[
    "formal_bc_accel_loss_weight"
]
USER_FORMAL_BC_STEER_LOSS_WEIGHT = USER_RUNTIME_CONFIG[
    "formal_bc_steer_loss_weight"
]
USER_FORMAL_BC_QUALITY_REWARD_BONUS = USER_RUNTIME_CONFIG[
    "formal_bc_quality_reward_bonus"
]
USER_FORMAL_BC_QUALITY_COST_SCALE = USER_RUNTIME_CONFIG[
    "formal_bc_quality_cost_scale"
]
USER_CONSOLE_PROGRESS_ONLY = USER_RUNTIME_CONFIG["console_progress_only"]
USER_ENV_MODEL_DIR = envcfg.USER_ENV_MODEL_DIR
ENV_MODEL_ENTRYPOINT_SCRIPT = "train_env_model.py"
ENV_MODEL_TRAINING_PHASE = "env_model"

# 算法配置派生值：由 USER_RUNTIME_CONFIG 生成，传给共享训练器。
USER_ALGORITHM_CONFIG = envcfg.make_algorithm_config("env_model", USER_RUNTIME_CONFIG)

# 环境参数派生值：由 envparameter.py 环境契约和本入口运行配置生成。
USER_ENVIRONMENT_PARAMS = envcfg.make_environment_params(
    "env_model", USER_RUNTIME_CONFIG
)

# CLI 默认值派生值：保证 train_env_model.py 固定以 env_model 阶段启动。
USER_CLI_DEFAULTS = envcfg.make_cli_defaults("env_model", USER_RUNTIME_CONFIG)

FORCE_ENVMODEL_RETRAIN_FLAG = "--force-envmodel-retrain"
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


def reject_envmodel_step_cli_overrides(argv):
    """禁止 CLI 覆盖 envmodel 采集/学习步数，步数只能改 envparameter.py 契约。"""
    cli_args = _argv_list(argv)
    for arg in cli_args:
        option = arg.split("=", 1)[0]
        if option in LOCKED_ENVMODEL_STEP_CLI_OPTIONS:
            raise RuntimeError(
                "train_env_model.py 的 envmodel 采集/学习步数只能修改 "
                "envparameter.py 唯一训练契约；"
                f"请删除命令行覆盖：{option}"
            )


def _print_env_model_startup_banner():
    print("=" * 72)
    print(f"ENTRYPOINT={ENV_MODEL_ENTRYPOINT_SCRIPT}")
    print(f"TRAINING_PHASE={ENV_MODEL_TRAINING_PHASE}")
    print("WILL_COLLECT_ENVIRONMENT_DATA=1")
    print("WILL_TRAIN_ENVMODEL=1")
    print("WILL_RUN_FORMAL_RL=0")
    print("ENVMODEL_COMPLETE_HANDOFF_TO_FORMAL_RL=0")
    print(f"INITIAL_COLLECTION_STEPS={USER_INITIAL_COLLECTION_STEPS}")
    print(f"INITIAL_LEARNING_STEPS={USER_INITIAL_LEARNING_STEPS}")
    print(f"ENV_MODEL_DIR={os.path.abspath(USER_ENV_MODEL_DIR)}")
    print(
        "WINDOWS="
        f"carla_ue4={USER_ENVIRONMENT_PARAMS['show_carla_ue4_window']} "
        f"pygame={USER_ENVIRONMENT_PARAMS['show_pygame_window']} "
        f"opencv={USER_ENVIRONMENT_PARAMS['show_opencv_display']} "
        f"reward_cost={USER_ENVIRONMENT_PARAMS['show_formal_reward_window']} "
        f"pygame_render={USER_ENVIRONMENT_PARAMS['pygame_render_mode']} "
        f"pygame_fps={USER_ENVIRONMENT_PARAMS['pygame_process_fps']} "
        f"pygame_queue={USER_ENVIRONMENT_PARAMS['pygame_queue_size']}"
    )
    print(
        "SPLIT_SLAC_UPDATE_CONTRACT="
        f"train_steps_per_iter={USER_TRAIN_STEPS_PER_ITER} "
        f"env_steps_per_train_step={USER_ENV_STEPS_PER_TRAIN_STEP} "
        f"formal_critic_interval={USER_FORMAL_CRITIC_UPDATE_INTERVAL} "
        f"formal_actor_interval={USER_FORMAL_ACTOR_UPDATE_INTERVAL} "
        f"formal_latent_interval={USER_FORMAL_LATENT_UPDATE_INTERVAL} "
        f"formal_actor_q_loss_start_scale={USER_FORMAL_ACTOR_Q_LOSS_START_SCALE} "
        f"formal_actor_q_loss_ramp_steps={USER_FORMAL_ACTOR_Q_LOSS_RAMP_STEPS} "
        "formal_actor_health_guard_recovery_update_bad_rate_limit="
        f"{USER_FORMAL_ACTOR_HEALTH_GUARD_RECOVERY_UPDATE_BAD_RATE_LIMIT} "
        f"formal_bc_quality_weight_enabled={USER_FORMAL_BC_QUALITY_WEIGHT_ENABLED} "
        f"formal_bc_accel_loss_weight={USER_FORMAL_BC_ACCEL_LOSS_WEIGHT} "
        f"formal_bc_steer_loss_weight={USER_FORMAL_BC_STEER_LOSS_WEIGHT} "
        f"formal_bc_quality_reward_bonus={USER_FORMAL_BC_QUALITY_REWARD_BONUS} "
        f"formal_bc_quality_cost_scale={USER_FORMAL_BC_QUALITY_COST_SCALE}"
    )
    print(
        "BOUNDARY_TERMINAL="
        f"solid_or_offroad={USER_ENVIRONMENT_PARAMS['formal_terminate_on_solid_or_offroad']} "
        f"route_deviation={USER_ENVIRONMENT_PARAMS['terminate_on_route_deviation']} "
        "formal_route_deviation="
        f"{USER_ENVIRONMENT_PARAMS['formal_terminate_on_route_deviation']} "
        "route_deviation_distance_m="
        f"{USER_ENVIRONMENT_PARAMS['route_deviation_terminal_distance']}"
    )
    print(
        "FORMAL_EGO_SPEED_CONTRACT="
        f"target={USER_ENVIRONMENT_PARAMS['target_speed_mps']:.6f}m/s "
        f"limit_enabled={USER_ENVIRONMENT_PARAMS['formal_speed_limit_control_enabled']} "
        f"max_allowed={USER_ENVIRONMENT_PARAMS['max_allowed_speed_mps']:.6f}m/s"
    )
    print(
        "REWARD_COST_CONTRACT="
        f"reward_step={USER_ENVIRONMENT_PARAMS['reward_step']} "
        f"reward_speed_tracking={USER_ENVIRONMENT_PARAMS['reward_speed_tracking_weight']} "
        f"goal_success={USER_ENVIRONMENT_PARAMS['reward_goal_success']} "
        f"cost_collision={USER_ENVIRONMENT_PARAMS['cost_collision_value']} "
        f"cost_near_collision_max={USER_ENVIRONMENT_PARAMS['cost_near_collision_max']} "
        f"cost_timeout={USER_ENVIRONMENT_PARAMS['cost_timeout_value']}"
    )
    print("=" * 72)


def _run(argv=None):
    force_retrain, cli_args = _extract_force_envmodel_retrain_flag(argv)
    del force_retrain
    envcfg.reject_carla_environment_cli_overrides(cli_args, "train_env_model.py")
    validate_entrypoint_environment_expectation(
        ENV_MODEL_ENTRYPOINT_SCRIPT,
        ENV_MODEL_TRAINING_PHASE,
    )
    envcfg.validate_runtime_config_matches_contract(
        ENV_MODEL_TRAINING_PHASE, USER_RUNTIME_CONFIG
    )
    envcfg.validate_split_training_runtime_contract(
        USER_RUNTIME_CONFIG, envcfg.make_formal_rl_runtime_config()
    )
    envcfg.validate_split_slac_online_latent_contract(
        USER_RUNTIME_CONFIG,
        envcfg.make_formal_rl_runtime_config(),
        USER_ALGORITHM_CONFIG,
        envcfg.make_algorithm_config(
            "formal_rl", envcfg.make_formal_rl_runtime_config()
        ),
    )
    reject_envmodel_step_cli_overrides(cli_args)
    envcfg.validate_shared_boundary_terminal_contract(
        USER_ENVIRONMENT_PARAMS, "train_env_model.runtime_environment"
    )
    envcfg.validate_phase_visualization_params(
        USER_ENVIRONMENT_PARAMS,
        ENV_MODEL_TRAINING_PHASE,
        "env_model.environment_params",
    )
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
