# ruff: noqa: E402

import json
import os
from copy import deepcopy

from gym_carla.envs.carla_env import CarlaEnv
from train_env_model import (
    USER_ALGORITHM_CONFIG as ENV_MODEL_ALGORITHM_CONFIG,
    USER_CARLA_ROOT as ENV_MODEL_CARLA_ROOT,
    USER_CLI_DEFAULTS as ENV_MODEL_CLI_DEFAULTS,
    USER_ENVIRONMENT_PARAMS as ENV_MODEL_ENVIRONMENT_PARAMS,
    USER_ENV_MODEL_DIR as ENV_MODEL_DIR,
    USER_INITIAL_COLLECTION_STEPS as ENV_MODEL_INITIAL_COLLECTION_STEPS,
    USER_INITIAL_LEARNING_STEPS as ENV_MODEL_INITIAL_LEARNING_STEPS,
    USER_NPC_MAP_ROUTE_RADIUS_M as ENV_MODEL_NPC_MAP_ROUTE_RADIUS_M,
    USER_NPC_RANDOMIZE_EACH_EPISODE as ENV_MODEL_NPC_RANDOMIZE_EACH_EPISODE,
    USER_NPC_ROUNDABOUT_ANGLE_BINS as ENV_MODEL_NPC_ROUNDABOUT_ANGLE_BINS,
    USER_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M as ENV_MODEL_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M,
    USER_NPC_ROUNDABOUT_INNER_RADIUS_M as ENV_MODEL_NPC_ROUNDABOUT_INNER_RADIUS_M,
    USER_NPC_ROUNDABOUT_OUTER_RADIUS_M as ENV_MODEL_NPC_ROUNDABOUT_OUTER_RADIUS_M,
    USER_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M as ENV_MODEL_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M,
    USER_NPC_SPAWN_EXCLUSION_RADIUS as ENV_MODEL_NPC_SPAWN_EXCLUSION_RADIUS,
    USER_NPC_VEHICLES as ENV_MODEL_NPC_VEHICLES,
    USER_NUM_STEPS as ENV_MODEL_NUM_STEPS,
    USER_ROUNDABOUT_ROUTE as ENV_MODEL_ROUNDABOUT_ROUTE,
    USER_SCENARIO_OVERRIDES as ENV_MODEL_SCENARIO_OVERRIDES,
    USER_SHOW_CARLA_WINDOW as ENV_MODEL_SHOW_CARLA_WINDOW,
    USER_SHOW_PYGAME_WINDOW as ENV_MODEL_SHOW_PYGAME_WINDOW,
)
from train_safe_common import cli


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 文件用途：正式训练ego强化学习策略，只执行formal RL阶段。
# 本文件的环境、算法、CLI默认值全部继承train_env_model.py，避免formal RL与环境模型契约漂移。
# 固定约束：CARLA=/home/li/桌面/CARLA_0.9.16，训练环境=/home/li/桌面/safe_e2e_env，GPU固定为0。
# 输入产物：USER_ENV_MODEL_DIR 必须已有 latent.pth、replay_buffer.pt、metadata.json。

# ========================= ego正式强化学习配置：继承环境模型训练配置 =========================
USER_ENV_MODEL_DIR = ENV_MODEL_DIR
USER_CARLA_ROOT = ENV_MODEL_CARLA_ROOT
USER_ROUNDABOUT_ROUTE = deepcopy(ENV_MODEL_ROUNDABOUT_ROUTE)

USER_NUM_STEPS = ENV_MODEL_NUM_STEPS
USER_INITIAL_COLLECTION_STEPS = ENV_MODEL_INITIAL_COLLECTION_STEPS
USER_INITIAL_LEARNING_STEPS = ENV_MODEL_INITIAL_LEARNING_STEPS

USER_SHOW_CARLA_WINDOW = ENV_MODEL_SHOW_CARLA_WINDOW
USER_SHOW_PYGAME_WINDOW = ENV_MODEL_SHOW_PYGAME_WINDOW

USER_NPC_VEHICLES = ENV_MODEL_NPC_VEHICLES
USER_NPC_SPAWN_EXCLUSION_RADIUS = ENV_MODEL_NPC_SPAWN_EXCLUSION_RADIUS
USER_NPC_RANDOMIZE_EACH_EPISODE = ENV_MODEL_NPC_RANDOMIZE_EACH_EPISODE
USER_NPC_ROUNDABOUT_ANGLE_BINS = ENV_MODEL_NPC_ROUNDABOUT_ANGLE_BINS
USER_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M = (
    ENV_MODEL_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M
)
USER_NPC_ROUNDABOUT_INNER_RADIUS_M = ENV_MODEL_NPC_ROUNDABOUT_INNER_RADIUS_M
USER_NPC_ROUNDABOUT_OUTER_RADIUS_M = ENV_MODEL_NPC_ROUNDABOUT_OUTER_RADIUS_M
USER_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M = (
    ENV_MODEL_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M
)
USER_NPC_MAP_ROUTE_RADIUS_M = ENV_MODEL_NPC_MAP_ROUTE_RADIUS_M


def _make_user_environment_params():
    return deepcopy(ENV_MODEL_ENVIRONMENT_PARAMS)


def _configure_roundabout_npc_distribution():
    CarlaEnv.NPC_ROUNDABOUT_ANGLE_BINS = USER_NPC_ROUNDABOUT_ANGLE_BINS
    CarlaEnv.NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M = (
        USER_NPC_ROUNDABOUT_DENSE_SPAWN_SPACING_M
    )
    CarlaEnv.NPC_ROUNDABOUT_INNER_RADIUS_M = USER_NPC_ROUNDABOUT_INNER_RADIUS_M
    CarlaEnv.NPC_ROUNDABOUT_OUTER_RADIUS_M = USER_NPC_ROUNDABOUT_OUTER_RADIUS_M
    CarlaEnv.NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M = (
        USER_NPC_ROUNDABOUT_SUPPLEMENTAL_RADIUS_M
    )
    CarlaEnv.NPC_MAP_ROUTE_RADIUS_M = USER_NPC_MAP_ROUTE_RADIUS_M


# formal RL从环境模型阶段继承全部SLAC、SAC、安全critic和调度参数。
USER_ALGORITHM_CONFIG = deepcopy(ENV_MODEL_ALGORITHM_CONFIG)

# CARLA环境参数：直接继承train_env_model.py生成环境模型时使用的参数。
USER_ENVIRONMENT_PARAMS = _make_user_environment_params()

# CLI默认值：继承train_env_model.py，确保--num-vehicles、initial_*、CARLA、显示和路径一致。
USER_CLI_DEFAULTS = deepcopy(ENV_MODEL_CLI_DEFAULTS)

# 场景覆盖：继承环境模型训练阶段的环岛路线。
USER_SCENARIO_OVERRIDES = deepcopy(ENV_MODEL_SCENARIO_OVERRIDES)


def _environment_model_required_paths():
    return [
        os.path.join(USER_ENV_MODEL_DIR, "latent.pth"),
        os.path.join(USER_ENV_MODEL_DIR, "replay_buffer.pt"),
        os.path.join(USER_ENV_MODEL_DIR, "metadata.json"),
    ]


def _load_environment_model_metadata():
    required_paths = _environment_model_required_paths()
    missing = [path for path in required_paths if not os.path.exists(path)]
    if missing:
        raise RuntimeError(
            "formal RL缺少环境模型产物，先运行train_env_model.py。missing="
            f"{missing}"
        )
    with open(required_paths[-1], encoding="utf-8") as f:
        return json.load(f)


def _environment_model_contract_path(metadata):
    source_log_dir = metadata.get("source_log_dir")
    if not source_log_dir:
        raise RuntimeError("环境模型metadata缺少source_log_dir，无法校验训练契约。")
    if not os.path.isabs(source_log_dir):
        source_log_dir = os.path.join(PROJECT_ROOT, source_log_dir)
    return os.path.join(source_log_dir, "reward_cost_contract.json")


def _load_environment_model_contract(metadata):
    contract_path = _environment_model_contract_path(metadata)
    if not os.path.exists(contract_path):
        raise RuntimeError(f"环境模型训练契约不存在：{contract_path}")
    with open(contract_path, encoding="utf-8") as f:
        contract = json.load(f)
    metadata_hash = metadata.get("training_contract_hash")
    contract_hash = contract.get("sha256")
    if metadata_hash and contract_hash != metadata_hash:
        raise RuntimeError(
            "环境模型metadata与reward_cost_contract hash不一致："
            f"{metadata_hash} != {contract_hash}"
        )
    return contract


def _environment_model_replay_action_source(contract):
    return contract["environment"]["agent_action_space"]["replay_action_source"]


def _validate_environment_model_ready():
    metadata = _load_environment_model_metadata()
    collection_step = int(metadata.get("collection_step", 0))
    latent_pretrain_step = int(metadata.get("latent_pretrain_step", 0))
    replay_samples = int(metadata.get("replay_samples", 0))
    if collection_step < USER_INITIAL_COLLECTION_STEPS:
        raise RuntimeError(
            "环境模型采集步数不足："
            f"{collection_step} < {USER_INITIAL_COLLECTION_STEPS}"
        )
    if latent_pretrain_step < USER_INITIAL_LEARNING_STEPS:
        raise RuntimeError(
            "环境模型预训练步数不足："
            f"{latent_pretrain_step} < {USER_INITIAL_LEARNING_STEPS}"
        )
    if replay_samples <= 0:
        raise RuntimeError("环境模型replay_buffer无有效样本。")
    return metadata


def _apply_environment_model_runtime_contract(metadata):
    contract = _load_environment_model_contract(metadata)
    USER_ENVIRONMENT_PARAMS["replay_action_source"] = (
        _environment_model_replay_action_source(contract)
    )


def main(argv=None):
    metadata = _validate_environment_model_ready()
    _apply_environment_model_runtime_contract(metadata)
    _configure_roundabout_npc_distribution()
    cli(
        argv=argv,
        training_phase="formal_rl",
        default_overrides=USER_CLI_DEFAULTS,
        scenario_overrides=USER_SCENARIO_OVERRIDES,
        env_param_overrides=USER_ENVIRONMENT_PARAMS,
        algo_config_overrides=USER_ALGORITHM_CONFIG,
    )


if __name__ == "__main__":
    main()
