# ruff: noqa: E402
"""正式 ego RL 入口：只读取现有 envmodel，不重新采集或训练环境模型。"""

import sys

import envparameter as envcfg
from train_safe_common import cli

FORMAL_RL_ENTRYPOINT_SCRIPT = "train_ego_rl.py"
FORMAL_RL_TRAINING_PHASE = "formal_rl"

LOCKED_FORMAL_CLI_OPTIONS = {
    "--env-model-dir",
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
}
LOCKED_FORMAL_CLI_PREFIXES = ("--tm-", "--no-tm-")

USER_SHOW_REWARD_COST_WINDOW = envcfg.USER_SHOW_REWARD_COST_WINDOW
USER_ENV_MODEL_DIR = envcfg.USER_ENV_MODEL_DIR
USER_NPC_VEHICLES = envcfg.USER_NPC_VEHICLES
USER_NUM_STEPS = envcfg.USER_NUM_STEPS
USER_BUDGET = envcfg.USER_BUDGET
USER_FORMAL_OFFLINE_WARMUP_UPDATES = envcfg.USER_FORMAL_OFFLINE_WARMUP_UPDATES
USER_FREEZE_LATENT_DURING_FORMAL_RL = envcfg.USER_FREEZE_LATENT_DURING_FORMAL_RL

USER_ALGORITHM_CONFIG = envcfg.make_algorithm_config(FORMAL_RL_TRAINING_PHASE)
USER_ENVIRONMENT_PARAMS = envcfg.make_environment_params(FORMAL_RL_TRAINING_PHASE)
USER_CLI_DEFAULTS = envcfg.make_cli_defaults(FORMAL_RL_TRAINING_PHASE)
USER_SCENARIO_OVERRIDES = envcfg.USER_SCENARIO_OVERRIDES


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
    print(
        "EGO_SPEED="
        f"{USER_ENVIRONMENT_PARAMS['target_speed_mps']:.1f}m/s "
        f"({USER_ENVIRONMENT_PARAMS['desired_speed']:.1f}km/h)"
    )
    print(f"BUDGET={USER_ALGORITHM_CONFIG['budget']}")
    print("FORMAL_RL_CONTROL=actor_only_no_pid_no_anti_stall_no_steer_clamp")
    print(f"FORMAL_OFFLINE_WARMUP_UPDATES={USER_FORMAL_OFFLINE_WARMUP_UPDATES}")
    print(f"FREEZE_LATENT_DURING_FORMAL_RL={USER_FREEZE_LATENT_DURING_FORMAL_RL}")
    print(f"REWARD_COST_WINDOW={USER_SHOW_REWARD_COST_WINDOW}")
    print("=" * 72)


def main(argv=None):
    _reject_cli_formal_locked_overrides(argv)
    metadata = _prepare_locked_environment_model()
    _print_formal_rl_startup_banner(metadata)
    cli(
        argv=argv,
        training_phase=FORMAL_RL_TRAINING_PHASE,
        default_overrides=USER_CLI_DEFAULTS,
        scenario_overrides=USER_SCENARIO_OVERRIDES,
        env_param_overrides=USER_ENVIRONMENT_PARAMS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
    )


if __name__ == "__main__":
    main()
