# ruff: noqa: E402
"""训练 envmodel：只执行环境采集和 latent 预训练。"""

import sys

import envparameter as envcfg
from train_safe_common import cli

LOCKED_ENV_MODEL_CLI_OPTIONS = {
    "--num-vehicles",
    "--npc-spawn-exclusion-radius",
    "--desired-speed",
    "--cost-desired-speed-mps",
}
LOCKED_ENV_MODEL_CLI_PREFIXES = ("--tm-", "--no-tm-")

USER_NPC_VEHICLES = envcfg.USER_NPC_VEHICLES
USER_ENV_MODEL_DIR = envcfg.USER_ENV_MODEL_DIR
USER_ALGORITHM_CONFIG = envcfg.make_algorithm_config("env_model")
USER_ENVIRONMENT_PARAMS = envcfg.make_environment_params("env_model")
USER_CLI_DEFAULTS = envcfg.make_cli_defaults("env_model")
USER_SCENARIO_OVERRIDES = envcfg.USER_SCENARIO_OVERRIDES


def _reject_env_model_locked_overrides(argv):
    cli_args = sys.argv[1:] if argv is None else list(argv)
    for arg in cli_args:
        option = arg.split("=", 1)[0]
        if option in LOCKED_ENV_MODEL_CLI_OPTIONS or option.startswith(
            LOCKED_ENV_MODEL_CLI_PREFIXES
        ):
            raise RuntimeError(
                "环境参数只能在 envparameter.py 中统一配置，请删除命令行覆盖："
                f"{option}"
            )


def main(argv=None):
    _reject_env_model_locked_overrides(argv)
    cli(
        argv=argv,
        training_phase="env_model",
        default_overrides=USER_CLI_DEFAULTS,
        scenario_overrides=USER_SCENARIO_OVERRIDES,
        env_param_overrides=USER_ENVIRONMENT_PARAMS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
    )


if __name__ == "__main__":
    main()
