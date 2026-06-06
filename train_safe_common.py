# ruff: noqa: E402
import argparse
import hashlib
import os
import sys
from datetime import datetime

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
_CPU_THREADS = str(os.cpu_count() or 1)
for _THREAD_ENV in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_THREAD_ENV, _CPU_THREADS)

import json

import torch

from carla_server import managed_carla_server
from configuration import get_default_config
import envparameter as envcfg
from runtime_logging import current_run_logger
from slac.algo import LatentPolicySafetyCriticSlac
from slac.env import make_carla
from slac.trainer import Trainer, TrainerSettings

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SAFE_E2E_EXPECT_ENTRYPOINT_ENV = "SAFE_E2E_EXPECT_ENTRYPOINT"
SAFE_E2E_EXPECT_PHASE_ENV = "SAFE_E2E_EXPECT_PHASE"
PROJECT_ENTRYPOINT_SCRIPTS = {"train_ego_rl.py", "train_env_model.py"}

# ========================= 共享训练默认值：CARLA 环境参数只从 envparameter.py 读取 =========================

# 环境信息采集阶段总步数：
# 训练正式开始前，使用路线引导策略采集经验并写入 replay buffer；论文复现默认 5000。
USER_INITIAL_COLLECTION_STEPS = 500

# 潜变量模型预训练阶段更新步数：不继续运行 CARLA，只用已采集数据训练 SLAC latent model。
USER_INITIAL_LEARNING_STEPS = 500

# 正式强化学习训练阶段总环境步数：
# actor、critic、safety critic、lagrange、latent model 一起更新。
USER_NUM_STEPS = 300000

USER_TRAINING_OUTPUT_ROOT = "training_runs"  # 训练结果、模型和断点的保存根目录。
USER_ENV_MODEL_DIR = "envmodel"  # 环境 latent model 训练完成后的固定保存目录。
DEFAULT_ENV_MODEL_DIR = os.path.join(PROJECT_ROOT, USER_ENV_MODEL_DIR)

# 训练运行名称：默认 active 会固定写入 training_runs/<场景>/active，便于下次自动续训。
USER_TRAINING_RUN_NAME = "active"

# 训练启动模式：
# "resume_latest"：默认，读取当前 run 最新 checkpoint，并只继续剩余训练步数。
# "restart_from_collection"：新建一个 restart run，从 initial collection 重新跑完整流程。
# restart_from_collection 会先训练 envmodel/latent.pth，再从 formal_rl_step=1 开始 ego RL。
USER_TRAINING_START_MODE = "restart_from_collection"

# 旧开关保留给 CLI/兼容代码；实际默认值由 USER_TRAINING_START_MODE 决定。
USER_RESUME_TRAINING = USER_TRAINING_START_MODE == "resume_latest"

# 断点保存间隔：0 表示按当前阶段总步数自动切分；需要更密集保存可改成具体步数。
USER_CHECKPOINT_INTERVAL = 0

# 每个阶段保留多少个模型快照；latest checkpoint 始终保留用于续训。
USER_CHECKPOINT_KEEP = 5

# 是否在训练正常结束后，把 TensorBoard 事件文件中的图像、曲线和直方图导出为 PNG/JPG。
# 该后处理不参与环境交互、ego 控制、replay buffer 或网络参数更新。
USER_EXPORT_TENSORBOARD_IMAGES = True
USER_TENSORBOARD_IMAGE_FORMAT = "png"
USER_TENSORBOARD_IMAGE_DIR_NAME = "tensorboard_images"

# 共享入口内部默认值：真实窗口按钮由 train_ego_rl.py / train_env_model.py 顶部传入。
DEFAULT_SHOW_ALL_VISUALIZATION_PAGES = False

ROUNDABOUT_START = envcfg.USER_ROUNDABOUT_START
ROUNDABOUT_DESTINATION = envcfg.USER_ROUNDABOUT_DESTINATION
params = envcfg.get_locked_environment_params()


SCENARIOS = {
    "roundabout": {
        "start": ROUNDABOUT_START.copy(),
        "destination": ROUNDABOUT_DESTINATION.copy(),
        "model_dir": "./models/model_roundabout",
    },
    "merge": {
        "start": envcfg.USER_MERGE_START.copy(),
        "destination": envcfg.USER_MERGE_DESTINATION.copy(),
        "model_dir": "./models/model_merge",
    },
    "intersection": {
        "start": envcfg.USER_INTERSECTION_START.copy(),
        "destination": envcfg.USER_INTERSECTION_DESTINATION.copy(),
        "model_dir": "./models/model_intersection",
    },
}


def _require_gpu_device(args):
    if not args.cuda:
        raise RuntimeError(
            "--no-cuda is disabled: this project is permanently configured to run on GPU."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required but unavailable. Fix the NVIDIA driver first; CPU fallback is disabled."
        )
    torch.cuda.set_device(0)
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(f"Using CUDA GPU 0: {name}, capability={capability[0]}.{capability[1]}")
    return torch.device("cuda:0")


def _configure_training_performance(args):
    if bool(getattr(envcfg, "USER_RESOURCE_CPU_AFFINITY_ENABLED", False)):
        affinity = [
            int(cpu)
            for cpu in getattr(envcfg, "USER_TRAINING_CPU_AFFINITY", [])
            if 0 <= int(cpu) < (os.cpu_count() or 1)
        ]
        if affinity and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, set(affinity))
            print(f"Training CPU affinity: {affinity}")
    affinity_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    default_threads = (
        int(getattr(envcfg, "USER_TRAINING_CPU_THREADS", 0))
        or affinity_count
        or os.cpu_count()
        or 1
    )
    threads = args.cpu_threads or default_threads
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(max(1, min(4, threads)))
    except RuntimeError:
        pass
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(
        f"Training performance: cpu_threads={torch.get_num_threads()}, cudnn_benchmark=True, matmul_precision=high"
    )


def _apply_visualization_defaults(args):
    phase = getattr(args, "training_phase", "")
    if phase in ("env_model", "formal_rl"):
        locked_params = envcfg.phase_visualization_params(phase)
    else:
        locked_params = getattr(args, "environment_params_overrides", None) or params
    show_carla_ue4_window = bool(locked_params.get("show_carla_ue4_window", False))
    show_pygame_window = bool(locked_params.get("show_pygame_window", False))
    show_opencv_display = bool(locked_params.get("show_opencv_display", False))
    show_formal_reward_window = bool(
        locked_params.get("show_formal_reward_window", False)
    )
    show_all_visualization_pages = bool(
        locked_params.get(
            "show_all_visualization_pages",
            show_carla_ue4_window and show_pygame_window and show_opencv_display,
        )
    )
    args.show_all_visualization_pages = show_all_visualization_pages
    args.carla_no_rendering_mode = envcfg.USER_CARLA_NO_RENDERING_MODE
    args.enable_display = show_pygame_window
    args.show_opencv_display = show_opencv_display
    args.show_formal_reward_window = show_formal_reward_window
    args.carla_render_offscreen = not show_carla_ue4_window


def _scenario_names(args):
    if args.scenario == "all":
        if not args.play:
            raise ValueError("--scenario all is only supported with --play")
        if args.model_dir is not None:
            raise ValueError("--model_dir cannot be combined with --scenario all")
        return ["roundabout", "merge", "intersection"]
    return [args.scenario]


def _entrypoint_name(value):
    return os.path.basename(os.path.normpath(str(value or "")))


def _current_process_entrypoint_name():
    if not sys.argv:
        return ""
    return _entrypoint_name(sys.argv[0])


def validate_entrypoint_environment_expectation(entrypoint_script, training_phase):
    expected_entrypoint = os.environ.get(SAFE_E2E_EXPECT_ENTRYPOINT_ENV, "").strip()
    expected_phase = os.environ.get(SAFE_E2E_EXPECT_PHASE_ENV, "").strip()
    actual_entrypoint = _entrypoint_name(entrypoint_script)
    actual_phase = str(training_phase)
    process_entrypoint = _current_process_entrypoint_name()
    errors = []
    if expected_entrypoint and actual_entrypoint != expected_entrypoint:
        errors.append(
            f"{SAFE_E2E_EXPECT_ENTRYPOINT_ENV}={expected_entrypoint} "
            f"actual={actual_entrypoint}"
        )
    if expected_phase and actual_phase != expected_phase:
        errors.append(
            f"{SAFE_E2E_EXPECT_PHASE_ENV}={expected_phase} actual={actual_phase}"
        )
    if (
        expected_entrypoint
        and process_entrypoint in PROJECT_ENTRYPOINT_SCRIPTS
        and process_entrypoint != expected_entrypoint
    ):
        errors.append(
            f"process_entrypoint={process_entrypoint} expected={expected_entrypoint}"
        )
    if errors:
        raise RuntimeError(
            "SAFE_E2E entrypoint guard failed before CARLA: " + "; ".join(errors)
        )


def _same_real_path(actual, expected):
    actual_path = os.path.realpath(os.path.abspath(os.path.expanduser(actual)))
    expected_path = os.path.realpath(os.path.abspath(os.path.expanduser(expected)))
    return actual_path == expected_path


def _validate_runtime_entrypoint_guard(args):
    entrypoint_script = _entrypoint_name(getattr(args, "entrypoint_script", ""))
    phase = str(getattr(args, "training_phase", "full"))
    validate_entrypoint_environment_expectation(entrypoint_script, phase)
    if phase != "formal_rl":
        return

    errors = []
    if entrypoint_script != "train_ego_rl.py":
        errors.append(f"entrypoint_script={entrypoint_script}")
    if args.play:
        errors.append("play=True")
    if args.scenario != "roundabout":
        errors.append(f"scenario={args.scenario}")
    if args.training_start_mode not in {"restart_formal_rl", "resume_latest"}:
        errors.append(f"training_start_mode={args.training_start_mode}")
    if int(args.initial_collection_steps) != 0:
        errors.append(f"initial_collection_steps={args.initial_collection_steps}")
    if int(args.initial_learning_steps) != 0:
        errors.append(f"initial_learning_steps={args.initial_learning_steps}")
    if bool(getattr(args, "collect_with_policy", False)):
        errors.append("collect_with_policy=True")
    if not _same_real_path(args.env_model_dir, DEFAULT_ENV_MODEL_DIR):
        errors.append(
            f"env_model_dir={os.path.abspath(args.env_model_dir)} "
            f"expected={DEFAULT_ENV_MODEL_DIR}"
        )
    if errors:
        raise RuntimeError("FORMAL_RL_ENTRY_GUARD=FAIL " + "; ".join(errors))
    print(
        "FORMAL_RL_ENTRY_GUARD=PASS "
        f"entrypoint={entrypoint_script} "
        f"phase={phase} "
        f"training_start_mode={args.training_start_mode} "
        f"initial_collection_steps={int(args.initial_collection_steps)} "
        f"initial_learning_steps={int(args.initial_learning_steps)} "
        f"env_model_dir={os.path.realpath(os.path.abspath(args.env_model_dir))}"
    )


def _make_env_params(args, scenario):
    locked_params = getattr(args, "environment_params_overrides", None)
    env_params = envcfg.clone_config_value(locked_params if locked_params else params)
    locked_visualization = locked_params if locked_params else {}
    collection_plan = envcfg.make_collection_curriculum_plan(
        getattr(args, "initial_collection_steps", 0)
    )
    scenario_config = dict(SCENARIOS[scenario])
    env_params.update(
        {
            "start": list(scenario_config["start"]),
            "destination": list(scenario_config["destination"]),
            "enable_display": bool(
                locked_visualization.get("enable_display", args.enable_display)
            ),
            "show_opencv_display": bool(
                locked_visualization.get(
                    "show_opencv_display", args.show_opencv_display
                )
            ),
            "show_all_visualization_pages": bool(
                locked_visualization.get(
                    "show_all_visualization_pages",
                    args.show_all_visualization_pages,
                )
            ),
            "show_carla_ue4_window": bool(
                locked_visualization.get(
                    "show_carla_ue4_window", not bool(args.carla_render_offscreen)
                )
            ),
            "show_pygame_window": bool(
                locked_visualization.get("show_pygame_window", args.enable_display)
            ),
            "show_formal_reward_window": bool(
                locked_visualization.get(
                    "show_formal_reward_window",
                    getattr(args, "show_formal_reward_window", False),
                )
            ),
            "pygame_render_mode": str(
                locked_visualization.get("pygame_render_mode", "direct")
            ),
            "pygame_process_fps": float(
                locked_visualization.get("pygame_process_fps", 30.0)
            ),
            "pygame_queue_size": int(
                locked_visualization.get("pygame_queue_size", 2)
            ),
            "collection_explore_fraction": collection_plan["explore_fraction"],
            "collection_mixed_fraction": collection_plan["mixed_fraction"],
            "collection_strict_route_fraction": collection_plan[
                "strict_route_fraction"
            ],
            "collection_explore_end_fraction": collection_plan[
                "explore_end_fraction"
            ],
            "collection_strict_route_start_fraction": collection_plan[
                "strict_start_fraction"
            ],
        }
    )
    if getattr(args, "training_phase", "") in ("env_model", "formal_rl"):
        envcfg.apply_phase_visualization_params(env_params, args.training_phase)
        envcfg.validate_phase_visualization_params(
            env_params,
            args.training_phase,
            f"{args.training_phase}.runtime_environment",
        )
    env_params["env_mode"] = "evaluate" if args.play else "train"
    return env_params


def _make_config(args):
    config = get_default_config()
    config.update(getattr(args, "algo_config_overrides", {}) or {})
    for key in tuple(config):
        if key.startswith("collection_"):
            config.pop(key, None)
    config["domain_name"] = args.domain_name
    config["task_name"] = args.task_name
    config["initial_collection_steps"] = args.initial_collection_steps
    config["initial_learning_steps"] = args.initial_learning_steps
    config["num_steps"] = args.num_steps
    config["eval_interval"] = args.eval_interval
    config["record_interval"] = args.record_interval
    config["num_eval_episodes"] = args.num_eval_episodes
    config["seed"] = args.seed
    config["buffer_size"] = args.buffer_size
    config["max_episode_steps"] = envcfg.USER_MAX_EPISODE_STEPS
    config["collection_curriculum_plan"] = envcfg.make_collection_curriculum_plan(
        config["initial_collection_steps"]
    )
    return config


def _json_ready(payload):
    return json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _canonical_json(payload):
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_payload(payload):
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _with_contract_hash(payload):
    contract = _json_ready(payload)
    contract["sha256"] = _sha256_payload(contract)
    return contract


def _float_list(values):
    return [float(value) for value in values]


def _make_training_contract(env, env_params, config, scenario):
    contract_provider = getattr(env, "reward_cost_contract", None)
    if contract_provider is None:
        raise RuntimeError("Environment does not expose a reward/cost contract.")
    contract = {
        "schema_version": 1,
        "scenario": {
            "name": scenario,
            "town": env_params["town"],
            "start": _float_list(env_params["start"]),
            "destination": _float_list(env_params["destination"]),
        },
        "environment": contract_provider(),
        "algorithm_safety": {
            "action_repeat": int(config["action_repeat"]),
            "budget": float(config["budget"]),
            "gamma_c": float(config["gamma_c"]),
            "cost_training_enabled": bool(config["cost_training_enabled"]),
            "reward_objective": "single_total_reward",
        },
        "rl_algorithm_contract_schema_version": (
            envcfg.USER_TRAINING_CONTRACT_SCHEMA_VERSION
        ),
        "rl_algorithm_contract_sha256": envcfg.rl_algorithm_contract_hash(config),
        "rl_algorithm_contract": envcfg.rl_algorithm_contract(config),
    }
    return _with_contract_hash(contract)


def _formal_env_model_snapshot(args):
    if getattr(args, "training_phase", "full") != "formal_rl":
        return None
    model_dir = os.path.realpath(
        os.path.abspath(
            os.path.expanduser(
                getattr(args, "env_model_source_dir", None)
                or getattr(args, "env_model_dir", DEFAULT_ENV_MODEL_DIR)
            )
        )
    )
    metadata_path = os.path.join(model_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        raise RuntimeError(f"正式 RL envmodel metadata 不存在：{metadata_path}")
    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    def _path_from_metadata(key, fallback):
        value = metadata.get(key) or fallback
        return os.path.realpath(os.path.abspath(os.path.expanduser(str(value))))

    source_log_dir = metadata.get("source_log_dir")
    if source_log_dir:
        source_log_dir = os.path.realpath(
            os.path.abspath(os.path.expanduser(str(source_log_dir)))
        )
    snapshot = {
        "model_dir": model_dir,
        "metadata_path": metadata_path,
        "model_path": _path_from_metadata(
            "model_path",
            os.path.join(model_dir, "latent.pth"),
        ),
        "replay_buffer_path": _path_from_metadata(
            "replay_buffer_path",
            os.path.join(model_dir, "replay_buffer.pt"),
        ),
        "source_log_dir": source_log_dir,
        "phase": str(metadata.get("phase", "")),
        "training_contract_hash": metadata.get("training_contract_hash"),
        "carla_environment_signature_sha256": metadata.get(
            "carla_environment_signature_sha256"
        ),
        "collection_step": int(metadata.get("collection_step", 0)),
        "latent_pretrain_step": int(metadata.get("latent_pretrain_step", 0)),
        "replay_samples": int(metadata.get("replay_samples", 0)),
    }
    return _json_ready(snapshot)


def _make_training_context(args, env_params, config, scenario, log_dir, resume_training):
    context = {
            "schema_version": 1,
            "scenario": scenario,
            "log_dir": log_dir,
            "runtime": {
                "entrypoint_script": str(
                    getattr(args, "entrypoint_script", "unknown")
                ),
                "entrypoint_training_phase": str(
                    getattr(args, "entrypoint_training_phase", "unknown")
                ),
                "training_phase": str(getattr(args, "training_phase", "full")),
                "training_start_mode": str(args.training_start_mode),
                "resume_training": bool(resume_training),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "required_device": "cuda:0",
                "venv": "/home/li/桌面/safe_e2e_env",
                "carla_root": envcfg.USER_CARLA_ROOT,
                "carla_version": "0.9.16",
                "port": int(env_params["port"]),
                "town": env_params["town"],
            },
            "carla_environment_signature_sha256": (
                envcfg.carla_environment_signature_hash(env_params)
            ),
            "carla_environment_signature": envcfg.carla_environment_signature(
                env_params
            ),
            "training_schedule": {
                "initial_collection_steps": int(config["initial_collection_steps"]),
                "collection_curriculum_plan": config.get(
                    "collection_curriculum_plan", {}
                ),
                "initial_learning_steps": int(config["initial_learning_steps"]),
                "num_steps": int(config["num_steps"]),
                "eval_interval": int(config["eval_interval"]),
                "record_interval": int(config["record_interval"]),
                "num_eval_episodes": int(config["num_eval_episodes"]),
                "buffer_size": int(config["buffer_size"]),
                "max_episode_steps": int(config["max_episode_steps"]),
                "formal_offline_warmup_updates": int(
                    config.get("formal_offline_warmup_updates", 0)
                ),
                "formal_bc_warmup_updates": int(
                    config.get("formal_bc_warmup_updates", 0)
                ),
                "formal_critic_warmup_updates": int(
                    config.get("formal_critic_warmup_updates", 0)
                ),
                "formal_action_warmup_steps": int(
                    config.get("formal_action_warmup_steps", 0)
                ),
                "formal_min_start_accel": float(
                    config.get("formal_min_start_accel", 0.0)
                ),
                "formal_min_start_accel_steps": int(
                    config.get("formal_min_start_accel_steps", 0)
                ),
                "formal_online_replay_action_prior": bool(
                    config.get("formal_online_replay_action_prior", False)
                ),
                "formal_replay_action_prior_mse_weight": float(
                    config.get("formal_replay_action_prior_mse_weight", 0.25)
                ),
                "formal_replay_action_prior_steer_weight": float(
                    config.get("formal_replay_action_prior_steer_weight", 1.0)
                ),
                "formal_replay_action_prior_steer_center_weight": float(
                    config.get("formal_replay_action_prior_steer_center_weight", 0.03)
                ),
                "formal_action_prior_decay_start_steps": int(
                    config.get("formal_action_prior_decay_start_steps", 0)
                ),
                "formal_action_prior_decay_steps": int(
                    config.get("formal_action_prior_decay_steps", 1)
                ),
                "formal_action_prior_retention_floor": float(
                    config.get("formal_action_prior_retention_floor", 0.25)
                ),
                "formal_action_prior_early_boost": float(
                    config.get("formal_action_prior_early_boost", 1.0)
                ),
                "formal_action_prior_guard_boost": float(
                    config.get("formal_action_prior_guard_boost", 1.0)
                ),
                "formal_action_prior_bc_scale": float(
                    config.get("formal_action_prior_bc_scale", 0.25)
                ),
                "formal_replay_action_prior_early_boost": float(
                    config.get("formal_replay_action_prior_early_boost", 0.0)
                ),
                "formal_actor_cost_ramp_start_steps": int(
                    config.get("formal_actor_cost_ramp_start_steps", 0)
                ),
                "formal_actor_cost_ramp_steps": int(
                    config.get("formal_actor_cost_ramp_steps", 1)
                ),
                "formal_actor_early_lagrange_cap": float(
                    config.get("formal_actor_early_lagrange_cap", 0.35)
                ),
                "formal_actor_final_lagrange_cap": float(
                    config.get("formal_actor_final_lagrange_cap", 1.50)
                ),
                "formal_actor_guard_lagrange_cap": float(
                    config.get("formal_actor_guard_lagrange_cap", 0.25)
                ),
                "formal_bc_accel_loss_weight": float(
                    config.get("formal_bc_accel_loss_weight", 1.0)
                ),
                "formal_bc_steer_loss_weight": float(
                    config.get("formal_bc_steer_loss_weight", 1.0)
                ),
                "formal_bc_quality_weight_enabled": bool(
                    config.get("formal_bc_quality_weight_enabled", False)
                ),
                "formal_bc_quality_reward_scale": float(
                    config.get("formal_bc_quality_reward_scale", 400.0)
                ),
                "formal_bc_quality_reward_bonus": float(
                    config.get("formal_bc_quality_reward_bonus", 0.0)
                ),
                "formal_bc_quality_cost_scale": float(
                    config.get("formal_bc_quality_cost_scale", 80.0)
                ),
                "formal_bc_quality_min_weight": float(
                    config.get("formal_bc_quality_min_weight", 0.1)
                ),
                "formal_bc_quality_max_weight": float(
                    config.get("formal_bc_quality_max_weight", 5.0)
                ),
                "freeze_latent_during_formal_rl": bool(
                    config.get("freeze_latent_during_formal_rl", False)
                ),
                "formal_critic_update_interval": int(
                    config.get("formal_critic_update_interval", 1)
                ),
                "formal_actor_update_interval": int(
                    config.get("formal_actor_update_interval", 1)
                ),
                "formal_latent_update_interval": int(
                    config.get("formal_latent_update_interval", 1)
                ),
                "formal_actor_q_loss_start_scale": float(
                    config.get("formal_actor_q_loss_start_scale", 1.0)
                ),
                "formal_actor_q_loss_ramp_steps": int(
                    config.get("formal_actor_q_loss_ramp_steps", 0)
                ),
                "train_steps_per_iter": int(config["train_steps_per_iter"]),
                "env_steps_per_train_step": int(config["env_steps_per_train_step"]),
                "raw_max_time_episode": int(env_params["max_time_episode"]),
                "seed": int(config["seed"]),
            },
            "rl_algorithm_contract_sha256": envcfg.rl_algorithm_contract_hash(config),
            "rl_algorithm_contract": envcfg.rl_algorithm_contract(config),
            "algorithm_learning": {
                "batch_size_sac": int(config["batch_size_sac"]),
                "batch_size_latent": int(config["batch_size_latent"]),
                "lr_sac": float(config["lr_sac"]),
                "formal_actor_lr_scale": float(
                    config.get("formal_actor_lr_scale", 1.0)
                ),
                "lr_latent": float(config["lr_latent"]),
                "start_alpha": float(config["start_alpha"]),
                "start_lagrange": float(config["start_lagrange"]),
                "lr_lagrange": float(config.get("lr_lagrange", 1e-3)),
                "cost_training_enabled": bool(config["cost_training_enabled"]),
                "total_reward_ema_window": int(config["total_reward_ema_window"]),
                "formal_actor_update_start_steps": int(
                    config.get("formal_actor_update_start_steps", 0)
                ),
                "formal_actor_update_interval": int(
                    config.get("formal_actor_update_interval", 1)
                ),
                "formal_critic_update_interval": int(
                    config.get("formal_critic_update_interval", 1)
                ),
                "formal_latent_update_interval": int(
                    config.get("formal_latent_update_interval", 1)
                ),
                "formal_action_prior_decay_steps": int(
                    config.get("formal_action_prior_decay_steps", 1)
                ),
                "formal_action_prior_early_boost": float(
                    config.get("formal_action_prior_early_boost", 1.0)
                ),
                "formal_replay_action_prior_early_boost": float(
                    config.get("formal_replay_action_prior_early_boost", 0.0)
                ),
                "formal_actor_cost_ramp_steps": int(
                    config.get("formal_actor_cost_ramp_steps", 1)
                ),
                "formal_actor_early_lagrange_cap": float(
                    config.get("formal_actor_early_lagrange_cap", 0.35)
                ),
                "formal_actor_final_lagrange_cap": float(
                    config.get("formal_actor_final_lagrange_cap", 1.50)
                ),
                "train_steps_per_iter": int(config["train_steps_per_iter"]),
                "env_steps_per_train_step": int(config["env_steps_per_train_step"]),
            },
            "external_training_conditions": {
                "download_speed_match_mode": str(
                    env_params["download_speed_match_mode"]
                ),
                "kmh_to_mps": float(env_params["kmh_to_mps"]),
                "download_ego_desired_speed_kmh": float(
                    env_params["download_ego_desired_speed_kmh"]
                ),
                "download_ego_cost_speed_limit_kmh": float(
                    env_params["download_ego_cost_speed_limit_kmh"]
                ),
                "download_npc_speed_policy": str(
                    env_params["download_npc_speed_policy"]
                ),
                "download_npc_tm_speed_difference": float(
                    env_params["download_npc_tm_speed_difference"]
                ),
                "download_npc_tm_target_speed_mps": (
                    None
                    if env_params["download_npc_tm_target_speed_mps"] is None
                    else float(env_params["download_npc_tm_target_speed_mps"])
                ),
                "download_npc_tm_ignore_lights_percentage": float(
                    env_params["download_npc_tm_ignore_lights_percentage"]
                ),
                "download_npc_tm_distance_m": float(
                    env_params["download_npc_tm_distance_m"]
                ),
                "desired_speed": float(env_params["desired_speed"]),
                "pid_target_speed_mps": float(env_params["pid_target_speed_mps"]),
                "target_speed_mps": float(env_params["target_speed_mps"]),
                "max_allowed_speed_mps": float(env_params["max_allowed_speed_mps"]),
                "cost_desired_speed_mps": float(env_params["cost_desired_speed_mps"]),
                "cost_fast_speed_margin_mps": float(
                    env_params["cost_fast_speed_margin_mps"]
                ),
                "continuous_accel_range": list(env_params["continuous_accel_range"]),
                "continuous_steer_range": list(env_params["continuous_steer_range"]),
                "number_of_vehicles": int(env_params["number_of_vehicles"]),
                "number_of_walkers": int(env_params["number_of_walkers"]),
                "tm_distance": float(env_params["tm_distance"]),
                "tm_hybrid_physics": bool(env_params["tm_hybrid_physics"]),
                "tm_hybrid_radius": float(env_params["tm_hybrid_radius"]),
                "tm_speed_difference": float(env_params["tm_speed_difference"]),
                "tm_target_speed_mps": (
                    None
                    if env_params.get("tm_target_speed_mps") is None
                    else float(env_params["tm_target_speed_mps"])
                ),
                "tm_disable_auto_lane_change": bool(
                    env_params["tm_disable_auto_lane_change"]
                ),
                "tm_random_seed": int(env_params.get("tm_random_seed", 0)),
                "tm_randomize_seed_per_reset": bool(
                    env_params.get("tm_randomize_seed_per_reset", False)
                ),
                "npc_spawn_exclusion_radius": float(
                    env_params["npc_spawn_exclusion_radius"]
                ),
                "minimum_spawned_npc_vehicles": int(
                    env_params.get("minimum_spawned_npc_vehicles", 0)
                ),
                "npc_spawn_mode": str(env_params.get("npc_spawn_mode", "base1")),
                "npc_base1_spawn_radius_m": float(
                    env_params.get("npc_base1_spawn_radius_m", 100.0)
                ),
                "route_guided_collection": bool(env_params["route_guided_collection"]),
                "route_guided_lookahead": int(env_params["route_guided_lookahead"]),
                "route_guided_target_distance": float(
                    env_params["route_guided_target_distance"]
                ),
                "route_guided_replan_interval": int(
                    env_params["route_guided_replan_interval"]
                ),
                "route_guided_replan_distance": float(
                    env_params["route_guided_replan_distance"]
                ),
                "route_guided_max_steer": float(env_params["route_guided_max_steer"]),
                "route_guided_min_start_throttle": float(
                    env_params["route_guided_min_start_throttle"]
                ),
                "route_guided_reset_warmup_ticks": int(
                    env_params["route_guided_reset_warmup_ticks"]
                ),
                "route_guided_strict_control": bool(
                    env_params["route_guided_strict_control"]
                ),
                "route_reference_start_to_destination": bool(
                    env_params.get("route_reference_start_to_destination", True)
                ),
                "collection_pid_noise": bool(env_params["collection_pid_noise"]),
                "collection_steer_noise_std": float(
                    env_params["collection_steer_noise_std"]
                ),
                "collection_accel_noise_std": float(
                    env_params["collection_accel_noise_std"]
                ),
                "collection_noise_decay_steps": int(
                    env_params["collection_noise_decay_steps"]
                ),
                "collection_use_uniform_noise": bool(
                    env_params["collection_use_uniform_noise"]
                ),
                "collection_accel_noise_uniform": float(
                    env_params["collection_accel_noise_uniform"]
                ),
                "collection_steer_noise_uniform": float(
                    env_params["collection_steer_noise_uniform"]
                ),
                "collection_route_guard_distance_m": float(
                    env_params["collection_route_guard_distance_m"]
                ),
                "collection_route_guard_yaw_rad": float(
                    env_params["collection_route_guard_yaw_rad"]
                ),
                "collection_route_mix_start": float(
                    env_params["collection_route_mix_start"]
                ),
                "collection_route_mix_end": float(
                    env_params["collection_route_mix_end"]
                ),
                "collection_route_mix_warmup_steps": int(
                    env_params["collection_route_mix_warmup_steps"]
                ),
                "collection_pure_random_fraction": float(
                    env_params["collection_pure_random_fraction"]
                ),
                "collection_explore_fraction": float(
                    env_params["collection_explore_fraction"]
                ),
                "collection_strict_route_fraction": float(
                    env_params["collection_strict_route_fraction"]
                ),
                "collection_mixed_fraction": float(
                    env_params["collection_mixed_fraction"]
                ),
                "collection_explore_end_fraction": float(
                    env_params["collection_explore_end_fraction"]
                ),
                "collection_action_noise_start": float(
                    env_params["collection_action_noise_start"]
                ),
                "collection_action_noise_end": float(
                    env_params["collection_action_noise_end"]
                ),
                "collection_random_burst_prob_start": float(
                    env_params["collection_random_burst_prob_start"]
                ),
                "collection_random_burst_prob_end": float(
                    env_params["collection_random_burst_prob_end"]
                ),
                "collection_strict_route_enabled": bool(
                    env_params["collection_strict_route_enabled"]
                ),
                "collection_strict_route_start_fraction": float(
                    env_params["collection_strict_route_start_fraction"]
                ),
                "collection_route_coverage_required": bool(
                    env_params["collection_route_coverage_required"]
                ),
                "collection_route_coverage_max_extra_fraction": float(
                    env_params["collection_route_coverage_max_extra_fraction"]
                ),
                "collection_route_coverage_min_extra_steps": int(
                    env_params["collection_route_coverage_min_extra_steps"]
                ),
                "collection_recovery_route_deviation_m": float(
                    env_params["collection_recovery_route_deviation_m"]
                ),
                "collection_recovery_yaw_rad": float(
                    env_params["collection_recovery_yaw_rad"]
                ),
                "collection_recovery_min_speed_mps": float(
                    env_params["collection_recovery_min_speed_mps"]
                ),
                "collection_recovery_progress_epsilon_m": float(
                    env_params["collection_recovery_progress_epsilon_m"]
                ),
                "collection_recovery_grace_steps": int(
                    env_params["collection_recovery_grace_steps"]
                ),
                "collection_stalled_terminal_grace_steps": int(
                    env_params["collection_stalled_terminal_grace_steps"]
                ),
                "collection_suppress_random_brake_when_slow": bool(
                    env_params["collection_suppress_random_brake_when_slow"]
                ),
                "collection_min_throttle_when_slow": float(
                    env_params["collection_min_throttle_when_slow"]
                ),
                "collection_min_normalized_accel": float(
                    env_params["collection_min_normalized_accel"]
                ),
                "collection_random_steer_limit": float(
                    env_params["collection_random_steer_limit"]
                ),
                "collection_action_brake_cap": float(
                    env_params["collection_action_brake_cap"]
                ),
                "collection_pid_noise_brake_cap": float(
                    env_params["collection_pid_noise_brake_cap"]
                ),
                "control_smoothing_alpha": float(env_params["control_smoothing_alpha"]),
                "max_accel_delta": float(env_params["max_accel_delta"]),
                "max_steer_delta": float(env_params["max_steer_delta"]),
                "max_steer_control_delta": float(
                    env_params["max_steer_control_delta"]
                ),
                "max_throttle_delta": float(env_params["max_throttle_delta"]),
                "max_brake_delta": float(env_params["max_brake_delta"]),
                "formal_max_steer": float(env_params["formal_max_steer"]),
                "formal_max_steer_control_delta": float(
                    env_params["formal_max_steer_control_delta"]
                ),
                "brake_deadband": float(env_params["brake_deadband"]),
                "max_brake": float(env_params["max_brake"]),
                "min_ego_speed": float(env_params["min_ego_speed"]),
                "anti_stall_speed": float(env_params["anti_stall_speed"]),
                "min_moving_throttle": float(env_params["min_moving_throttle"]),
                "anti_stall_throttle": float(env_params["anti_stall_throttle"]),
                "reset_start_speed": float(env_params["reset_start_speed"]),
                "formal_rl_actor_only": True,
                "formal_rl_policy_with_action_safety": False,
                "formal_pid_forbidden": bool(
                    env_params.get("formal_pid_forbidden", False)
                ),
                "formal_rl_disable_anti_stall": bool(
                    env_params.get("formal_rl_disable_anti_stall", False)
                ),
                "formal_speed_limit_control_enabled": bool(
                    env_params.get("formal_speed_limit_control_enabled", False)
                ),
                "anti_stall_pid_free": bool(
                    env_params.get("anti_stall_pid_free", False)
                ),
                "emergency_blocked_stuck_grace_steps": int(
                    env_params.get("emergency_blocked_stuck_grace_steps", 0)
                ),
                "stuck_speed_threshold": float(
                    env_params.get("stuck_speed_threshold", 0.35)
                ),
                "stuck_progress_epsilon": float(
                    env_params.get("stuck_progress_epsilon", 0.03)
                ),
                "steer_safety_clamp": bool(
                    env_params.get("steer_safety_clamp", False)
                ),
                "steer_safety_lateral_threshold": float(
                    env_params.get("steer_safety_lateral_threshold", 0.0)
                ),
                "steer_safety_yaw_threshold": float(
                    env_params.get("steer_safety_yaw_threshold", 0.0)
                ),
                "terminate_on_route_deviation": bool(
                    env_params.get("terminate_on_route_deviation", False)
                ),
                "route_deviation_terminal_distance": float(
                    env_params.get("route_deviation_terminal_distance", 0.0)
                ),
                "formal_curriculum_enabled": bool(
                    env_params.get("formal_curriculum_enabled", False)
                ),
                "formal_curriculum_warmup_steps": int(
                    env_params.get("formal_curriculum_warmup_steps", 0)
                ),
                "formal_curriculum_initial_grace_multiplier": float(
                    env_params.get("formal_curriculum_initial_grace_multiplier", 1.0)
                ),
                "formal_npc_curriculum_enabled": bool(
                    env_params.get("formal_npc_curriculum_enabled", False)
                ),
                "formal_npc_warmup_vehicles": int(
                    env_params.get("formal_npc_warmup_vehicles", 0)
                ),
                "formal_npc_curriculum_warmup_steps": int(
                    env_params.get("formal_npc_curriculum_warmup_steps", 0)
                ),
                "formal_curriculum_initial_throttle_cap": float(
                    env_params.get("formal_curriculum_initial_throttle_cap", 1.0)
                ),
                "formal_steer_saturation_throttle_cap": float(
                    env_params.get("formal_steer_saturation_throttle_cap", 1.0)
                ),
                "adaptive_reference_npc_vehicles": int(
                    env_params.get("adaptive_reference_npc_vehicles", 95)
                ),
                "offroad_terminal_grace_steps": int(
                    env_params.get("offroad_terminal_grace_steps", 0)
                ),
                "route_deviation_grace_steps": int(
                    env_params.get("route_deviation_grace_steps", 0)
                ),
                "physics_ticks_per_step": int(env_params["physics_ticks_per_step"]),
                "sensor_wait_timeout": float(env_params["sensor_wait_timeout"]),
                "carla_no_rendering_mode": bool(env_params["carla_no_rendering_mode"]),
                "enable_display": bool(env_params["enable_display"]),
                "show_opencv_display": bool(env_params["show_opencv_display"]),
                "show_formal_reward_window": bool(
                    env_params["show_formal_reward_window"]
                ),
                "pygame_render_mode": str(env_params["pygame_render_mode"]),
                "pygame_process_fps": float(env_params["pygame_process_fps"]),
                "pygame_queue_size": int(env_params["pygame_queue_size"]),
                "allow_legacy_env_model_contract": bool(
                    env_params.get("allow_legacy_env_model_contract", False)
                ),
            },
        }
    formal_snapshot = _formal_env_model_snapshot(args)
    if formal_snapshot is not None:
        context["formal_env_model"] = formal_snapshot
    return _json_ready(context)


def _apply_training_start_mode(args):
    if args.play:
        return
    if getattr(args, "training_phase", "full") == "env_model":
        args.training_start_mode = "restart_from_collection"
        args.resume_training = False
        return
    if getattr(args, "training_phase", "full") == "formal_rl":
        if args.training_start_mode == "restart_from_collection":
            raise ValueError(
                "formal_rl 入口禁止 restart_from_collection；"
                "正式训练必须使用 restart_formal_rl 或 resume_latest。"
            )
        if args.training_start_mode == "resume_latest":
            resume_run_name = envcfg.latest_unfinished_formal_run_name(vars(args))
            if resume_run_name is None:
                raise RuntimeError(
                    "resume_latest requested, but no unfinished formal RL "
                    "checkpoint was found for the current envmodel contract."
                )
            if resume_run_name != args.run_name:
                print(
                    "Resolved formal RL resume run: "
                    f"{args.run_name} -> {resume_run_name}"
                )
                args.run_name = resume_run_name
            args.resume_training = True
            return
        if args.resume_training is not None:
            args.training_start_mode = (
                "resume_latest" if args.resume_training else "restart_formal_rl"
            )
            return
        if args.training_start_mode in ("restart_formal_rl", "restart_from_collection"):
            args.training_start_mode = "restart_formal_rl"
            args.resume_training = False
        else:
            raise ValueError(f"Unknown formal RL start mode: {args.training_start_mode}")
        return
    if args.resume_training is not None:
        args.training_start_mode = (
            "resume_latest" if args.resume_training else "restart_from_collection"
        )
        return
    if args.training_start_mode == "resume_latest":
        args.resume_training = True
    elif args.training_start_mode == "restart_from_collection":
        args.resume_training = False
    else:
        raise ValueError(f"Unknown training start mode: {args.training_start_mode}")


def _validate_split_training_entrypoint_args(args):
    phase = getattr(args, "training_phase", "full")
    if phase not in ("env_model", "formal_rl"):
        return
    if args.play:
        raise ValueError("Split training entrypoints do not support --play.")
    if args.scenario != "roundabout":
        raise ValueError("Split training entrypoints are fixed to --scenario roundabout.")
    if phase == "env_model":
        if args.training_start_mode != "restart_from_collection" or args.resume_training:
            raise ValueError("train_env_model.py must always start envmodel training fresh.")
        return
    if int(args.initial_collection_steps) != 0 or int(args.initial_learning_steps) != 0:
        raise ValueError(
            "train_ego_rl.py forbids environment collection and envmodel pretraining."
        )


def _validate_split_training_entrypoint_config(args, config):
    phase = getattr(args, "training_phase", "full")
    if phase == "env_model":
        if int(config.get("formal_offline_warmup_updates", 0)) != 0:
            raise ValueError("train_env_model.py forbids formal RL warmup config.")
        if int(config.get("formal_bc_warmup_updates", 0)) < 0:
            raise ValueError("train_env_model.py formal_bc_warmup_updates must be >= 0.")
        if int(config.get("formal_critic_warmup_updates", 0)) < 0:
            raise ValueError(
                "train_env_model.py formal_critic_warmup_updates must be >= 0."
            )
        if bool(config.get("freeze_latent_during_formal_rl", False)):
            raise ValueError("train_env_model.py must not carry formal RL freeze config.")
        actor_q_loss_start_scale = float(
            config.get("formal_actor_q_loss_start_scale", 1.0)
        )
        if actor_q_loss_start_scale <= 0.0 or actor_q_loss_start_scale > 1.0:
            raise ValueError(
                "train_env_model.py formal_actor_q_loss_start_scale must be in (0, 1]."
            )
        if int(config.get("formal_actor_q_loss_ramp_steps", 0)) < 0:
            raise ValueError(
                "train_env_model.py formal_actor_q_loss_ramp_steps must be >= 0."
            )
        if float(config.get("formal_bc_accel_loss_weight", 1.0)) < 0.0:
            raise ValueError(
                "train_env_model.py formal_bc_accel_loss_weight must be >= 0."
            )
        if float(config.get("formal_bc_steer_loss_weight", 1.0)) < 0.0:
            raise ValueError(
                "train_env_model.py formal_bc_steer_loss_weight must be >= 0."
            )
        if float(config.get("formal_replay_action_prior_steer_weight", 1.0)) < 0.0:
            raise ValueError(
                "train_env_model.py formal_replay_action_prior_steer_weight must be >= 0."
            )
        if (
            float(config.get("formal_replay_action_prior_steer_center_weight", 0.03))
            < 0.0
        ):
            raise ValueError(
                "train_env_model.py formal_replay_action_prior_steer_center_weight must be >= 0."
            )
        for field in (
            "formal_action_prior_decay_start_steps",
            "formal_action_prior_decay_steps",
            "formal_actor_cost_ramp_start_steps",
            "formal_actor_cost_ramp_steps",
        ):
            if int(config.get(field, 0)) < 0:
                raise ValueError(f"train_env_model.py {field} must be >= 0.")
        for field in (
            "formal_action_prior_retention_floor",
            "formal_action_prior_early_boost",
            "formal_action_prior_guard_boost",
            "formal_action_prior_bc_scale",
            "formal_replay_action_prior_early_boost",
            "formal_actor_early_lagrange_cap",
            "formal_actor_final_lagrange_cap",
            "formal_actor_guard_lagrange_cap",
        ):
            if float(config.get(field, 0.0)) < 0.0:
                raise ValueError(f"train_env_model.py {field} must be >= 0.")
        if float(config.get("formal_action_prior_retention_floor", 0.25)) > 1.0:
            raise ValueError(
                "train_env_model.py formal_action_prior_retention_floor must be <= 1."
            )
        if not isinstance(config.get("formal_bc_quality_weight_enabled", False), bool):
            raise ValueError(
                "train_env_model.py formal_bc_quality_weight_enabled must be bool."
            )
        if float(config.get("formal_bc_quality_reward_scale", 400.0)) <= 0.0:
            raise ValueError(
                "train_env_model.py formal_bc_quality_reward_scale must be > 0."
            )
        if float(config.get("formal_bc_quality_reward_bonus", 0.0)) < 0.0:
            raise ValueError(
                "train_env_model.py formal_bc_quality_reward_bonus must be >= 0."
            )
        if float(config.get("formal_bc_quality_cost_scale", 80.0)) <= 0.0:
            raise ValueError(
                "train_env_model.py formal_bc_quality_cost_scale must be > 0."
            )
        bc_min_weight = float(config.get("formal_bc_quality_min_weight", 0.1))
        bc_max_weight = float(config.get("formal_bc_quality_max_weight", 5.0))
        if bc_min_weight <= 0.0:
            raise ValueError(
                "train_env_model.py formal_bc_quality_min_weight must be > 0."
            )
        if bc_max_weight < bc_min_weight:
            raise ValueError(
                "train_env_model.py formal_bc_quality_max_weight must be >= min_weight."
            )
        return
    if phase == "formal_rl":
        if int(config["initial_collection_steps"]) != 0:
            raise ValueError("train_ego_rl.py forbids environment collection.")
        if int(config["initial_learning_steps"]) != 0:
            raise ValueError("train_ego_rl.py forbids envmodel pretraining.")
        if bool(config.get("collect_with_policy", False)):
            raise ValueError("train_ego_rl.py forbids envmodel data collection policy.")
        formal_random_steps = int(
            config.get("formal_initial_random_exploration_steps", 0)
        )
        if formal_random_steps != 0:
            raise ValueError(
                "train_ego_rl.py forbids initial random exploration."
            )
        formal_random_min_accel = float(
            config.get("formal_random_min_normalized_accel", 0.45)
        )
        formal_random_max_accel = float(
            config.get("formal_random_max_normalized_accel", 0.85)
        )
        formal_random_steer_limit = float(
            config.get("formal_random_steer_limit", 0.30)
        )
        if not -1.0 <= formal_random_min_accel <= 1.0:
            raise ValueError(
                "train_ego_rl.py formal_random_min_normalized_accel must be in [-1, 1]."
            )
        if not -1.0 <= formal_random_max_accel <= 1.0:
            raise ValueError(
                "train_ego_rl.py formal_random_max_normalized_accel must be in [-1, 1]."
            )
        if formal_random_min_accel > formal_random_max_accel:
            raise ValueError(
                "train_ego_rl.py formal_random_min_normalized_accel must be <= formal_random_max_normalized_accel."
            )
        if formal_random_steer_limit < 0.0 or formal_random_steer_limit > 1.0:
            raise ValueError(
                "train_ego_rl.py formal_random_steer_limit must be in [0, 1]."
            )
        if int(config.get("formal_offline_warmup_updates", 0)) < 0:
            raise ValueError(
                "train_ego_rl.py formal_offline_warmup_updates must be >= 0."
            )
        if int(config.get("formal_offline_warmup_updates", 0)) != 0:
            raise ValueError(
                "train_ego_rl.py formal_offline_warmup_updates must be 0."
            )
        if int(config.get("formal_bc_warmup_updates", 0)) < 0:
            raise ValueError("train_ego_rl.py formal_bc_warmup_updates must be >= 0.")
        if int(config.get("formal_bc_warmup_updates", 0)) > int(
            config.get("num_steps", 0)
        ):
            raise ValueError(
                "train_ego_rl.py formal_bc_warmup_updates must be <= num_steps."
            )
        if int(config.get("formal_critic_warmup_updates", 0)) < 0:
            raise ValueError(
                "train_ego_rl.py formal_critic_warmup_updates must be >= 0."
            )
        if int(config.get("formal_critic_warmup_updates", 0)) > int(
            config.get("num_steps", 0)
        ):
            raise ValueError(
                "train_ego_rl.py formal_critic_warmup_updates must be <= num_steps."
            )
        if int(config.get("formal_action_warmup_steps", 0)) < 0:
            raise ValueError("train_ego_rl.py formal_action_warmup_steps must be >= 0.")
        if int(config.get("formal_action_warmup_steps", 0)) > int(
            config.get("num_steps", 0)
        ):
            raise ValueError(
                "train_ego_rl.py formal_action_warmup_steps must be <= num_steps."
            )
        if int(config.get("formal_min_start_accel_steps", 0)) < 0:
            raise ValueError(
                "train_ego_rl.py formal_min_start_accel_steps must be >= 0."
            )
        if int(config.get("formal_min_start_accel_steps", 0)) > int(
            config.get("num_steps", 0)
        ):
            raise ValueError(
                "train_ego_rl.py formal_min_start_accel_steps must be <= num_steps."
            )
        formal_min_start_accel = float(config.get("formal_min_start_accel", 0.0))
        if formal_min_start_accel < 0.0 or formal_min_start_accel > 1.0:
            raise ValueError(
                "train_ego_rl.py formal_min_start_accel must be in [0, 1]."
            )
        formal_action_prior_weight = float(
            config.get("formal_action_prior_weight", 0.0)
        )
        if formal_action_prior_weight < 0.0 or formal_action_prior_weight > 1.0:
            raise ValueError(
                "train_ego_rl.py formal_action_prior_weight must be in [0, 1]."
            )
        if not isinstance(config.get("formal_online_replay_action_prior", False), bool):
            raise ValueError(
                "train_ego_rl.py formal_online_replay_action_prior must be bool."
            )
        replay_prior_mse_weight = float(
            config.get("formal_replay_action_prior_mse_weight", 0.25)
        )
        if replay_prior_mse_weight < 0.0:
            raise ValueError(
                "train_ego_rl.py formal_replay_action_prior_mse_weight must be >= 0."
            )
        if float(config.get("formal_bc_accel_loss_weight", 1.0)) < 0.0:
            raise ValueError(
                "train_ego_rl.py formal_bc_accel_loss_weight must be >= 0."
            )
        if float(config.get("formal_bc_steer_loss_weight", 1.0)) < 0.0:
            raise ValueError(
                "train_ego_rl.py formal_bc_steer_loss_weight must be >= 0."
            )
        if float(config.get("formal_replay_action_prior_steer_weight", 1.0)) < 0.0:
            raise ValueError(
                "train_ego_rl.py formal_replay_action_prior_steer_weight must be >= 0."
            )
        if (
            float(config.get("formal_replay_action_prior_steer_center_weight", 0.03))
            < 0.0
        ):
            raise ValueError(
                "train_ego_rl.py formal_replay_action_prior_steer_center_weight must be >= 0."
            )
        for field in (
            "formal_action_prior_decay_start_steps",
            "formal_action_prior_decay_steps",
            "formal_actor_cost_ramp_start_steps",
            "formal_actor_cost_ramp_steps",
        ):
            if int(config.get(field, 0)) < 0:
                raise ValueError(f"train_ego_rl.py {field} must be >= 0.")
        for field in (
            "formal_action_prior_retention_floor",
            "formal_action_prior_early_boost",
            "formal_action_prior_guard_boost",
            "formal_action_prior_bc_scale",
            "formal_replay_action_prior_early_boost",
            "formal_actor_early_lagrange_cap",
            "formal_actor_final_lagrange_cap",
            "formal_actor_guard_lagrange_cap",
        ):
            if float(config.get(field, 0.0)) < 0.0:
                raise ValueError(f"train_ego_rl.py {field} must be >= 0.")
        if float(config.get("formal_action_prior_retention_floor", 0.25)) > 1.0:
            raise ValueError(
                "train_ego_rl.py formal_action_prior_retention_floor must be <= 1."
            )
        if not isinstance(config.get("formal_bc_quality_weight_enabled", False), bool):
            raise ValueError(
                "train_ego_rl.py formal_bc_quality_weight_enabled must be bool."
            )
        if float(config.get("formal_bc_quality_reward_scale", 400.0)) <= 0.0:
            raise ValueError(
                "train_ego_rl.py formal_bc_quality_reward_scale must be > 0."
            )
        if float(config.get("formal_bc_quality_reward_bonus", 0.0)) < 0.0:
            raise ValueError(
                "train_ego_rl.py formal_bc_quality_reward_bonus must be >= 0."
            )
        if float(config.get("formal_bc_quality_cost_scale", 80.0)) <= 0.0:
            raise ValueError(
                "train_ego_rl.py formal_bc_quality_cost_scale must be > 0."
            )
        bc_min_weight = float(config.get("formal_bc_quality_min_weight", 0.1))
        bc_max_weight = float(config.get("formal_bc_quality_max_weight", 5.0))
        if bc_min_weight <= 0.0:
            raise ValueError(
                "train_ego_rl.py formal_bc_quality_min_weight must be > 0."
            )
        if bc_max_weight < bc_min_weight:
            raise ValueError(
                "train_ego_rl.py formal_bc_quality_max_weight must be >= min_weight."
            )
        if not isinstance(
            config.get("formal_adaptive_action_envelope", False), bool
        ):
            raise ValueError(
                "train_ego_rl.py formal_adaptive_action_envelope must be bool."
            )
        if int(config.get("formal_actor_update_start_steps", 0)) < 0:
            raise ValueError(
                "train_ego_rl.py formal_actor_update_start_steps must be >= 0."
            )
        if int(config.get("formal_actor_update_interval", 1)) < 1:
            raise ValueError(
                "train_ego_rl.py formal_actor_update_interval must be >= 1."
            )
        if int(config.get("formal_critic_update_interval", 1)) < 1:
            raise ValueError(
                "train_ego_rl.py formal_critic_update_interval must be >= 1."
            )
        if int(config.get("formal_latent_update_interval", 1)) < 1:
            raise ValueError(
                "train_ego_rl.py formal_latent_update_interval must be >= 1."
            )
        actor_q_loss_start_scale = float(
            config.get("formal_actor_q_loss_start_scale", 1.0)
        )
        if actor_q_loss_start_scale <= 0.0 or actor_q_loss_start_scale > 1.0:
            raise ValueError(
                "train_ego_rl.py formal_actor_q_loss_start_scale must be in (0, 1]."
            )
        if int(config.get("formal_actor_q_loss_ramp_steps", 0)) < 0:
            raise ValueError(
                "train_ego_rl.py formal_actor_q_loss_ramp_steps must be >= 0."
            )
        if int(config.get("formal_actor_update_interval", 1)) < int(
            config.get("formal_critic_update_interval", 1)
        ):
            raise ValueError(
                "train_ego_rl.py formal_actor_update_interval must be >= "
                "formal_critic_update_interval."
            )
        if int(config.get("formal_actor_health_guard_window", 1)) < 1:
            raise ValueError(
                "train_ego_rl.py formal_actor_health_guard_window must be >= 1."
            )
        if int(config.get("formal_actor_health_guard_min_samples", 1)) < 1:
            raise ValueError(
                "train_ego_rl.py formal_actor_health_guard_min_samples must be >= 1."
            )
        if int(config.get("formal_actor_health_guard_min_actor_updates", 0)) < 0:
            raise ValueError(
                "train_ego_rl.py formal_actor_health_guard_min_actor_updates must be >= 0."
            )
        for name in (
            "formal_actor_health_guard_bad_terminal_rate",
            "formal_actor_health_guard_saturated_action_rate",
            "formal_actor_health_guard_directional_bad_terminal_rate",
            "formal_actor_health_guard_directional_turn_rate",
            "formal_actor_health_guard_high_throttle_turn_rate",
            "formal_actor_health_guard_recovery_update_bad_rate_limit",
        ):
            value = float(config.get(name, 0.0))
            if value < 0.0 or value > 1.0:
                raise ValueError(f"train_ego_rl.py {name} must be in [0, 1].")
        if int(config.get("formal_actor_health_guard_cooldown_sac_steps", 0)) < 0:
            raise ValueError(
                "train_ego_rl.py formal_actor_health_guard_cooldown_sac_steps must be >= 0."
            )
        if int(config.get("formal_csv_flush_rows", 1)) < 1:
            raise ValueError("train_ego_rl.py formal_csv_flush_rows must be >= 1.")
        if float(config.get("formal_resource_monitor_interval_seconds", 0.0)) <= 0.0:
            raise ValueError(
                "train_ego_rl.py formal_resource_monitor_interval_seconds must be > 0."
            )
        if float(config.get("formal_visual_pump_max_fps", 0.0)) <= 0.0:
            raise ValueError("train_ego_rl.py formal_visual_pump_max_fps must be > 0.")
        actor_lr_scale = float(config.get("formal_actor_lr_scale", 1.0))
        if actor_lr_scale <= 0.0 or actor_lr_scale > 1.0:
            raise ValueError(
                "train_ego_rl.py formal_actor_lr_scale must be in (0, 1]."
            )
        policy_log_std_reset = config.get("formal_policy_log_std_reset")
        if policy_log_std_reset is not None:
            policy_log_std_reset = float(policy_log_std_reset)
            if not -5.0 <= policy_log_std_reset <= 0.5:
                raise ValueError(
                    "train_ego_rl.py formal_policy_log_std_reset must be in [-5, 0.5]."
                )
        policy_mean_reset = config.get("formal_policy_mean_reset")
        if policy_mean_reset is not None:
            if len(policy_mean_reset) != 2:
                raise ValueError(
                    "train_ego_rl.py formal_policy_mean_reset must contain accel and steer."
                )
            for value in policy_mean_reset:
                if not -0.95 <= float(value) <= 0.95:
                    raise ValueError(
                        "train_ego_rl.py formal_policy_mean_reset values must be in [-0.95, 0.95]."
                    )
        if int(config.get("formal_failure_warning_interval_env_steps", 1)) < 1:
            raise ValueError(
                "train_ego_rl.py formal_failure_warning_interval_env_steps must be >= 1."
            )
        if int(config.get("formal_failure_recovery_min_episodes", 1)) < 1:
            raise ValueError(
                "train_ego_rl.py formal_failure_recovery_min_episodes must be >= 1."
            )
        for name in (
            "formal_failure_recovery_bad_rate_threshold",
            "formal_failure_recovery_q_loss_multiplier",
            "formal_failure_recovery_steer_limit_multiplier",
            "formal_failure_recovery_accel_limit_multiplier",
        ):
            value = float(config.get(name, 1.0))
            if value < 0.0 or value > 1.0:
                raise ValueError(f"train_ego_rl.py {name} must be in [0, 1].")
        if (
            float(config.get("formal_failure_recovery_median_length_threshold", 0.0))
            < 0.0
        ):
            raise ValueError(
                "train_ego_rl.py formal_failure_recovery_median_length_threshold must be >= 0."
            )
        if int(config.get("formal_failure_recovery_cooldown_env_steps", 0)) < 0:
            raise ValueError(
                "train_ego_rl.py formal_failure_recovery_cooldown_env_steps must be >= 0."
            )
        for name in (
            "formal_low_progress_min_accel",
            "formal_low_progress_speed_threshold_mps",
            "formal_low_progress_progress_epsilon_m",
        ):
            if float(config.get(name, 0.0)) < 0.0:
                raise ValueError(f"train_ego_rl.py {name} must be >= 0.")
        if bool(config.get("freeze_latent_during_formal_rl", False)):
            raise ValueError(
                "train_ego_rl.py formal SAC must continue updating latent/envmodel."
            )


def _training_run_name(args):
    run_name = args.run_name.strip() or USER_TRAINING_RUN_NAME
    return run_name


def _timestamped_restart_log_dir(args, scenario, run_name):
    restart_label = (
        "formal" if getattr(args, "training_phase", "full") == "formal_rl" else "restart"
    )
    return os.path.join(
        args.output_root,
        scenario,
        f"{run_name}-{restart_label}-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
    )


def _load_training_progress(log_dir):
    progress_path = os.path.join(log_dir, "results", "progress.json")
    if not os.path.exists(progress_path):
        return None
    try:
        with open(progress_path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Training progress ignored: path={progress_path} error={exc}")
        return None


def _progress_train_env_step(progress):
    if "train_env_step" in progress:
        return int(progress["train_env_step"])
    return int(progress.get("train_step", 0)) * int(progress.get("action_repeat", 1))


def _progress_is_completed_for_target(progress, num_steps):
    phase = str(progress.get("phase", ""))
    if phase != "formal_rl_training_complete":
        return False
    return _progress_train_env_step(progress) >= int(num_steps)


def _resolve_training_log_dir(args, scenario):
    run_name = _training_run_name(args)
    if args.play:
        return os.path.join(args.output_root, scenario, run_name), False

    if args.training_start_mode in ("restart_from_collection", "restart_formal_rl") and not args.play:
        return _timestamped_restart_log_dir(args, scenario, run_name), False

    log_dir = os.path.join(args.output_root, scenario, run_name)
    resume_training = bool(args.resume_training)
    if resume_training:
        progress = _load_training_progress(log_dir)
        if progress and _progress_is_completed_for_target(progress, args.num_steps):
            restart_log_dir = _timestamped_restart_log_dir(args, scenario, run_name)
            print(
                "Completed run detected: "
                f"log_dir={log_dir} "
                f"phase={progress.get('phase')} "
                f"env_step={_progress_train_env_step(progress)}/{args.num_steps}. "
                f"Start fresh run: log_dir={restart_log_dir}"
            )
            return restart_log_dir, False

    if not resume_training and run_name == USER_TRAINING_RUN_NAME and not args.play:
        run_name = f"{run_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        log_dir = os.path.join(args.output_root, scenario, run_name)
    return log_dir, resume_training


def _export_tensorboard_images_after_training(args, log_dir):
    if not args.export_tensorboard_images:
        return
    summary_dir = os.path.join(log_dir, "summary")
    output_dir = os.path.join(log_dir, args.tensorboard_image_dir_name)
    try:
        from scripts.export_tensorboard_images import export_tensorboard_images

        counts = export_tensorboard_images(
            summary_dir,
            output_dir,
            image_format=args.tensorboard_image_format,
        )
    except Exception as exc:
        print(f"TensorBoard image export skipped: {exc}")
        return
    print(
        "TensorBoard images exported: "
        f"images={counts['images']} "
        f"scalar_plots={counts['scalar_plots']} "
        f"histogram_plots={counts['histogram_plots']} "
        f"dir={output_dir}"
    )


def _run_scenario(args, scenario, device):
    env_params = _make_env_params(args, scenario)
    config = _make_config(args)
    _validate_split_training_entrypoint_config(args, config)
    if int(env_params["max_time_episode"]) != int(config["max_episode_steps"]):
        raise RuntimeError(
            "环境回合步数只能在 envparameter.py 配置，禁止入口参数覆盖："
            f"env={env_params['max_time_episode']} config={config['max_episode_steps']}"
        )
    log_dir, resume_training = _resolve_training_log_dir(args, scenario)
    runtime_logger = current_run_logger()
    if runtime_logger is not None:
        runtime_logger.write_event(
            "scenario_resolved",
            {
                "scenario": scenario,
                "training_phase": getattr(args, "training_phase", "full"),
                "training_log_dir": log_dir,
                "resume_training": resume_training,
            },
        )
        runtime_logger.update_parameters_snapshot(
            "resolved_training_runtime",
            {
                "scenario": scenario,
                "env_params": env_params,
                "algo_config": config,
                "training_log_dir": log_dir,
                "resume_training": resume_training,
            },
        )

    env = make_carla(
        env_name=f"{config['domain_name']}-{config['task_name']}",
        params=env_params,
        action_repeat=config["action_repeat"],
        image_size=config["image_size"],
    )

    env_test = env
    training_contract = _make_training_contract(env, env_params, config, scenario)
    training_context = _make_training_context(
        args, env_params, config, scenario, log_dir, resume_training
    )
    if runtime_logger is not None:
        runtime_logger.update_parameters_snapshot(
            "active_training_contract",
            {
                "training_contract": training_contract,
                "training_context": training_context,
            },
        )

    if not args.play:
        print(
            "Training start mode: "
            f"{args.training_start_mode} "
            f"resume_training={resume_training} "
            f"log_dir={log_dir}"
        )

    algo = LatentPolicySafetyCriticSlac(
        state_shape=env.observation_space.shape,
        action_shape=env.action_space.shape,
        action_repeat=config["action_repeat"],
        episode_horizon=env._max_episode_steps,
        device=device,
        seed=config["seed"],
        gamma_c=config["gamma_c"],
        batch_size_sac=config["batch_size_sac"],
        batch_size_latent=config["batch_size_latent"],
        num_sequences=config["num_sequences"],
        buffer_size=config["buffer_size"],
        lr_sac=config["lr_sac"],
        formal_actor_lr_scale=float(config.get("formal_actor_lr_scale", 1.0)),
        lr_latent=config["lr_latent"],
        lr_lagrange=config.get("lr_lagrange", 1e-3),
        feature_dim=config["feature_dim"],
        z1_dim=config["z1_dim"],
        z2_dim=config["z2_dim"],
        hidden_units=config["hidden_units"],
        tau=config["tau"],
        start_alpha=config["start_alpha"],
        start_lagrange=config["start_lagrange"],
        grad_clip_norm=config["grad_clip_norm"],
        image_noise=config["image_noise"],
        budget=config["budget"],
        cost_training_enabled=bool(config["cost_training_enabled"]),
        record_interval=config["record_interval"],
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        formal_action_warmup_steps=int(config.get("formal_action_warmup_steps", 0)),
        formal_initial_steer_limit=float(
            config.get("formal_initial_steer_limit", 1.0)
        ),
        formal_steer_limit=float(config.get("formal_steer_limit", 1.0)),
        formal_steer_throttle_threshold=float(
            config.get("formal_steer_throttle_threshold", 1.0)
        ),
        formal_steer_throttle_cap=float(config.get("formal_steer_throttle_cap", 1.0)),
        formal_min_start_accel=float(config.get("formal_min_start_accel", 0.0)),
        formal_min_start_accel_steps=int(
            config.get("formal_min_start_accel_steps", 0)
        ),
        formal_failure_recovery_accel_limit_multiplier=float(
            config.get("formal_failure_recovery_accel_limit_multiplier", 1.0)
        ),
        formal_low_progress_min_accel=float(
            config.get("formal_low_progress_min_accel", 0.0)
        ),
        formal_low_progress_speed_threshold_mps=float(
            config.get("formal_low_progress_speed_threshold_mps", 0.8)
        ),
        formal_low_progress_progress_epsilon_m=float(
            config.get("formal_low_progress_progress_epsilon_m", 0.03)
        ),
        formal_action_prior_weight=float(
            config.get("formal_action_prior_weight", 0.0)
        ),
        formal_bc_loss_weight=float(config.get("formal_bc_loss_weight", 1.0)),
        formal_bc_accel_loss_weight=float(
            config.get("formal_bc_accel_loss_weight", 1.0)
        ),
        formal_bc_steer_loss_weight=float(
            config.get("formal_bc_steer_loss_weight", 1.0)
        ),
        formal_bc_quality_weight_enabled=bool(
            config.get("formal_bc_quality_weight_enabled", False)
        ),
        formal_bc_quality_reward_scale=float(
            config.get("formal_bc_quality_reward_scale", 400.0)
        ),
        formal_bc_quality_reward_bonus=float(
            config.get("formal_bc_quality_reward_bonus", 0.0)
        ),
        formal_bc_quality_cost_scale=float(
            config.get("formal_bc_quality_cost_scale", 80.0)
        ),
        formal_bc_quality_min_weight=float(
            config.get("formal_bc_quality_min_weight", 0.1)
        ),
        formal_bc_quality_max_weight=float(
            config.get("formal_bc_quality_max_weight", 5.0)
        ),
        formal_replay_action_prior_mse_weight=float(
            config.get("formal_replay_action_prior_mse_weight", 0.25)
        ),
        formal_replay_action_prior_steer_weight=float(
            config.get("formal_replay_action_prior_steer_weight", 1.0)
        ),
        formal_replay_action_prior_steer_center_weight=float(
            config.get("formal_replay_action_prior_steer_center_weight", 0.03)
        ),
        formal_action_prior_decay_start_steps=int(
            config.get("formal_action_prior_decay_start_steps", 0)
        ),
        formal_action_prior_decay_steps=int(
            config.get("formal_action_prior_decay_steps", 1)
        ),
        formal_action_prior_retention_floor=float(
            config.get("formal_action_prior_retention_floor", 0.25)
        ),
        formal_action_prior_early_boost=float(
            config.get("formal_action_prior_early_boost", 1.0)
        ),
        formal_action_prior_guard_boost=float(
            config.get("formal_action_prior_guard_boost", 1.0)
        ),
        formal_action_prior_bc_scale=float(
            config.get("formal_action_prior_bc_scale", 0.25)
        ),
        formal_replay_action_prior_early_boost=float(
            config.get("formal_replay_action_prior_early_boost", 0.0)
        ),
        formal_actor_cost_ramp_start_steps=int(
            config.get("formal_actor_cost_ramp_start_steps", 0)
        ),
        formal_actor_cost_ramp_steps=int(
            config.get("formal_actor_cost_ramp_steps", 1)
        ),
        formal_actor_early_lagrange_cap=float(
            config.get("formal_actor_early_lagrange_cap", 0.35)
        ),
        formal_actor_final_lagrange_cap=float(
            config.get("formal_actor_final_lagrange_cap", 1.50)
        ),
        formal_actor_guard_lagrange_cap=float(
            config.get("formal_actor_guard_lagrange_cap", 0.25)
        ),
        formal_online_replay_action_prior=bool(
            config.get("formal_online_replay_action_prior", False)
        ),
        formal_adaptive_action_envelope=bool(
            config.get("formal_adaptive_action_envelope", False)
        ),
        formal_actor_update_start_steps=int(
            config.get("formal_actor_update_start_steps", 0)
        ),
        formal_actor_update_interval=int(
            config.get("formal_actor_update_interval", 1)
        ),
        formal_critic_update_interval=int(
            config.get("formal_critic_update_interval", 1)
        ),
        formal_latent_update_interval=int(
            config.get("formal_latent_update_interval", 1)
        ),
        formal_actor_q_loss_start_scale=float(
            config.get("formal_actor_q_loss_start_scale", 1.0)
        ),
        formal_actor_q_loss_ramp_steps=int(
            config.get("formal_actor_q_loss_ramp_steps", 0)
        ),
        formal_random_min_normalized_accel=float(
            config.get("formal_random_min_normalized_accel", 0.45)
        ),
        formal_random_max_normalized_accel=float(
            config.get("formal_random_max_normalized_accel", 0.85)
        ),
        formal_random_steer_limit=float(
            config.get("formal_random_steer_limit", 0.30)
        ),
    )

    trainer = Trainer(
        env=env,
        env_test=env_test,
        algo=algo,
        log_dir=log_dir,
        settings=TrainerSettings(
            seed=config["seed"],
            num_steps=config["num_steps"],
            initial_learning_steps=config["initial_learning_steps"],
            initial_collection_steps=config["initial_collection_steps"],
            collection_curriculum_plan=config.get("collection_curriculum_plan", {}),
            collect_with_policy=config["collect_with_policy"],
            num_sequences=config["num_sequences"],
            eval_interval=config["eval_interval"],
            num_eval_episodes=config["num_eval_episodes"],
            action_repeat=config["action_repeat"],
            train_steps_per_iter=config["train_steps_per_iter"],
            env_steps_per_train_step=config["env_steps_per_train_step"],
            total_reward_ema_window=int(config["total_reward_ema_window"]),
            show_opencv_display=bool(env_params["show_opencv_display"]),
            show_formal_reward_window=bool(env_params["show_formal_reward_window"]),
            resume_training=resume_training and not args.play,
            checkpoint_interval=args.checkpoint_interval,
            checkpoint_keep=args.checkpoint_keep,
            env_model_dir=args.env_model_dir,
            env_model_source_dir=getattr(args, "env_model_source_dir", None)
            or args.env_model_dir,
            training_phase=getattr(args, "training_phase", "full"),
            training_contract=training_contract,
            training_context=training_context,
            console_progress_only=bool(getattr(args, "console_progress_only", False)),
            formal_initial_random_exploration_steps=int(
                config.get("formal_initial_random_exploration_steps", 0)
            ),
            formal_offline_warmup_updates=int(
                config.get("formal_offline_warmup_updates", 0)
            ),
            formal_bc_warmup_updates=int(config.get("formal_bc_warmup_updates", 0)),
            formal_critic_warmup_updates=int(
                config.get("formal_critic_warmup_updates", 0)
            ),
            freeze_latent_during_formal_rl=bool(
                config.get("freeze_latent_during_formal_rl", False)
            ),
            formal_actor_health_guard_enabled=bool(
                config.get("formal_actor_health_guard_enabled", False)
            ),
            formal_actor_health_guard_window=int(
                config.get("formal_actor_health_guard_window", 1)
            ),
            formal_actor_health_guard_min_samples=int(
                config.get("formal_actor_health_guard_min_samples", 1)
            ),
            formal_actor_health_guard_min_actor_updates=int(
                config.get("formal_actor_health_guard_min_actor_updates", 0)
            ),
            formal_actor_health_guard_bad_terminal_rate=float(
                config.get("formal_actor_health_guard_bad_terminal_rate", 1.0)
            ),
            formal_actor_health_guard_saturated_action_rate=float(
                config.get("formal_actor_health_guard_saturated_action_rate", 1.0)
            ),
            formal_actor_health_guard_directional_bad_terminal_rate=float(
                config.get(
                    "formal_actor_health_guard_directional_bad_terminal_rate",
                    1.0,
                )
            ),
            formal_actor_health_guard_directional_turn_rate=float(
                config.get("formal_actor_health_guard_directional_turn_rate", 1.0)
            ),
            formal_actor_health_guard_high_throttle_turn_rate=float(
                config.get(
                    "formal_actor_health_guard_high_throttle_turn_rate",
                    1.0,
                )
            ),
            formal_actor_health_guard_cooldown_sac_steps=int(
                config.get("formal_actor_health_guard_cooldown_sac_steps", 0)
            ),
            formal_actor_health_guard_recovery_update_bad_rate_limit=float(
                config.get(
                    "formal_actor_health_guard_recovery_update_bad_rate_limit",
                    0.95,
                )
            ),
            formal_policy_log_std_reset=config.get("formal_policy_log_std_reset"),
            formal_policy_mean_reset=config.get("formal_policy_mean_reset"),
            formal_csv_flush_rows=int(config.get("formal_csv_flush_rows", 32)),
            formal_resource_monitor_interval_seconds=float(
                config.get("formal_resource_monitor_interval_seconds", 10.0)
            ),
            formal_failure_warning_interval_env_steps=int(
                config.get("formal_failure_warning_interval_env_steps", 1000)
            ),
            formal_failure_recovery_enabled=bool(
                config.get("formal_failure_recovery_enabled", False)
            ),
            formal_failure_recovery_min_episodes=int(
                config.get("formal_failure_recovery_min_episodes", 30)
            ),
            formal_failure_recovery_bad_rate_threshold=float(
                config.get("formal_failure_recovery_bad_rate_threshold", 1.0)
            ),
            formal_failure_recovery_median_length_threshold=float(
                config.get("formal_failure_recovery_median_length_threshold", 0.0)
            ),
            formal_failure_recovery_cooldown_env_steps=int(
                config.get("formal_failure_recovery_cooldown_env_steps", 0)
            ),
            formal_failure_recovery_q_loss_multiplier=float(
                config.get("formal_failure_recovery_q_loss_multiplier", 1.0)
            ),
            formal_failure_recovery_steer_limit_multiplier=float(
                config.get("formal_failure_recovery_steer_limit_multiplier", 1.0)
            ),
            formal_failure_recovery_accel_limit_multiplier=float(
                config.get("formal_failure_recovery_accel_limit_multiplier", 1.0)
            ),
            formal_failure_recovery_restore_actor=bool(
                config.get("formal_failure_recovery_restore_actor", False)
            ),
            formal_update_burst_env_steps=int(
                config.get("formal_update_burst_env_steps", config["action_repeat"])
            ),
            formal_visual_pump_render=bool(
                config.get("formal_visual_pump_render", True)
            ),
            formal_visual_pump_max_fps=float(
                config.get("formal_visual_pump_max_fps", 12.0)
            ),
        ),
    )

    trainer.writer.add_text("scenario", scenario, 0)
    trainer.writer.add_text("output_dir", log_dir, 0)
    trainer.writer.add_text("algo_config", json.dumps(config), 0)
    trainer.writer.add_text("env_parms", json.dumps(env_params), 0)

    completed_training = False
    try:
        if args.play:
            model_dir = args.model_dir or os.path.join(log_dir, "models", "latest")
            if not os.path.exists(model_dir):
                model_dir = SCENARIOS[scenario]["model_dir"]
            print(f"Playing scenario={scenario} model_dir={model_dir}")
            algo.load_model(model_dir)
            env_test.action_repeat = config["action_repeat"]
            trainer.play(args.play_episodes)
        else:
            trainer.train()
            completed_training = True
    finally:
        for name, resource in (
            ("train_env", trainer.env),
            ("test_env", trainer.env_test if trainer.env_test is not trainer.env else None),
            ("writer", trainer.writer),
        ):
            if resource is None:
                continue
            try:
                resource.close()
            except Exception as exc:
                print(f"{name} close failed: {exc}", file=sys.stderr)
                if runtime_logger is not None:
                    try:
                        runtime_logger.write_event(
                            "training_resource_close_failed",
                            {"resource": name, "error": str(exc)},
                        )
                    except Exception as log_exc:
                        print(
                            f"{name} close failure logging failed: {log_exc}",
                            file=sys.stderr,
                        )
    if completed_training:
        _export_tensorboard_images_after_training(args, log_dir)
        if runtime_logger is not None:
            runtime_logger.write_event(
                "scenario_training_complete",
                {"scenario": scenario, "training_log_dir": log_dir},
            )


def main(args):
    _apply_visualization_defaults(args)
    _apply_training_start_mode(args)
    _validate_runtime_entrypoint_guard(args)
    _validate_split_training_entrypoint_args(args)
    scenarios = _scenario_names(args)
    _configure_training_performance(args)
    device = _require_gpu_device(args)
    render_offscreen = bool(args.carla_render_offscreen)
    carla_quality_level = envcfg.USER_CARLA_QUALITY_LEVEL
    locked_params = getattr(args, "environment_params_overrides", None) or params

    with managed_carla_server(
        carla_root=envcfg.USER_CARLA_ROOT,
        port=locked_params["port"],
        auto_start=envcfg.USER_AUTO_START_CARLA,
        keep_alive=False,
        timeout=envcfg.USER_CARLA_START_TIMEOUT,
        quality_level=carla_quality_level,
        town=locked_params["town"],
        render_offscreen=render_offscreen,
        no_sound=not bool(envcfg.USER_CARLA_SOUND),
        res_x=envcfg.USER_CARLA_RES_X,
        res_y=envcfg.USER_CARLA_RES_Y,
    ):
        for scenario in scenarios:
            _run_scenario(args, scenario, device)


def build_parser(default_overrides=None):
    default_config = get_default_config()
    entrypoint_phase = (default_overrides or {}).get("training_phase")
    training_start_mode_choices = [
        "resume_latest",
        "restart_from_collection",
        "restart_formal_rl",
    ]
    training_start_mode_help = (
        "resume_latest resumes the latest checkpoint; "
        "restart_from_collection starts envmodel collection; "
        "restart_formal_rl starts formal RL from envmodel"
    )
    if entrypoint_phase == "formal_rl":
        training_start_mode_choices = ["restart_formal_rl", "resume_latest"]
        training_start_mode_help = (
            "restart_formal_rl starts formal RL from envmodel; "
            "resume_latest resumes an unfinished formal RL checkpoint"
        )
    elif entrypoint_phase == "env_model":
        training_start_mode_choices = ["restart_from_collection"]
        training_start_mode_help = "restart_from_collection starts envmodel collection"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--domain_name",
        type=str,
        default=default_config["domain_name"],
        help="Name of the domain",
    )
    parser.add_argument(
        "--task_name",
        type=str,
        default=default_config["task_name"],
        help="Name of the task",
    )
    parser.add_argument(
        "--initial_collection_steps",
        type=int,
        default=USER_INITIAL_COLLECTION_STEPS,
        help="Number of initial collection steps",
    )
    parser.add_argument(
        "--initial_learning_steps",
        type=int,
        default=USER_INITIAL_LEARNING_STEPS,
        help="Number of initial learning steps",
    )
    parser.add_argument(
        "--num_steps", type=int, default=USER_NUM_STEPS, help="Number of training steps"
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=default_config["eval_interval"],
        help="Evaluate interval steps",
    )
    parser.add_argument(
        "--record_interval",
        type=int,
        default=default_config["record_interval"],
        help="Record interval steps",
    )
    parser.add_argument(
        "--num_eval_episodes",
        type=int,
        default=default_config["num_eval_episodes"],
        help="Number of evaluate episodes",
    )
    parser.add_argument(
        "--seed", type=int, default=default_config["seed"], help="Random seed"
    )
    parser.add_argument(
        "--buffer_size",
        type=int,
        default=default_config["buffer_size"],
        help="Replay buffer size",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="CPU worker threads for PyTorch; default uses os.cpu_count()",
    )
    parser.add_argument(
        "--cuda",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require CUDA GPU; CPU fallback is disabled",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Load a model and evaluate instead of training",
    )
    parser.add_argument(
        "--play_episodes",
        type=int,
        default=50,
        help="Number of evaluation episodes for --play",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="roundabout",
        choices=["roundabout", "merge", "intersection", "all"],
        help="CARLA scenario route/model to use",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Override model directory for --play",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=USER_TRAINING_OUTPUT_ROOT,
        help="Root folder for results, models, TensorBoard logs, and checkpoints",
    )
    parser.add_argument(
        "--env-model-dir",
        type=str,
        default=DEFAULT_ENV_MODEL_DIR,
        help="Project-level directory for the trained environment latent model",
    )
    parser.add_argument(
        "--training-phase",
        type=str,
        default="full",
        choices=["full", "env_model", "formal_rl"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=USER_TRAINING_RUN_NAME,
        help="Training run folder name under output-root/scenario",
    )
    parser.add_argument(
        "--training-start-mode",
        type=str,
        default=USER_TRAINING_START_MODE,
        choices=training_start_mode_choices,
        help=training_start_mode_help,
    )
    parser.add_argument(
        "--resume-training",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Legacy compatibility flag; when set, overrides training-start-mode",
    )
    if entrypoint_phase == "env_model":
        parser.add_argument(
            "--force-envmodel-retrain",
            action="store_true",
            default=False,
            help="Allow envmodel collection even when a complete envmodel already exists",
        )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=USER_CHECKPOINT_INTERVAL,
        help="Checkpoint interval; 0 uses an automatic per-stage interval",
    )
    parser.add_argument(
        "--checkpoint-keep",
        type=int,
        default=USER_CHECKPOINT_KEEP,
        help="Model snapshots kept per training phase",
    )
    parser.add_argument(
        "--export-tensorboard-images",
        action=argparse.BooleanOptionalAction,
        default=USER_EXPORT_TENSORBOARD_IMAGES,
        help="Export TensorBoard event images, scalar plots, and histogram plots to PNG/JPG after successful training",
    )
    parser.add_argument(
        "--tensorboard-image-format",
        type=str,
        default=USER_TENSORBOARD_IMAGE_FORMAT,
        choices=["png", "jpg"],
        help="Image format for exported TensorBoard plots",
    )
    parser.add_argument(
        "--tensorboard-image-dir-name",
        type=str,
        default=USER_TENSORBOARD_IMAGE_DIR_NAME,
        help="Folder name under each training run for exported TensorBoard images",
    )
    parser.add_argument(
        "--show-all-visualization-pages",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SHOW_ALL_VISUALIZATION_PAGES,
        help="Show CARLA UE4, pygame sensor, and OpenCV playback windows",
    )
    parser.add_argument(
        "--enable-display",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable the extra pygame sensor display window",
    )
    parser.add_argument(
        "--show-opencv-display",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable the extra OpenCV Playback window",
    )
    parser.add_argument(
        "--show-formal-reward-window",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show the formal RL per-episode reward/cost curve window",
    )
    parser.add_argument(
        "--carla-render-offscreen",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force CARLA offscreen rendering; defaults to the inverse of --show-all-visualization-pages",
    )
    parser.add_argument(
        "--console-progress-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print compact console progress only during formal RL training",
    )
    if default_overrides:
        parser.set_defaults(**default_overrides)
    return parser


def cli(
    argv=None,
    training_phase="full",
    default_overrides=None,
    algo_config_overrides=None,
    environment_params_overrides=None,
):
    parser = build_parser(default_overrides=default_overrides)
    args = parser.parse_args(argv)
    args.training_phase = training_phase
    args.env_model_source_dir = (
        getattr(args, "env_model_source_dir", None) or args.env_model_dir
    )
    args.algo_config_overrides = algo_config_overrides or {}
    args.environment_params_overrides = (
        envcfg.clone_config_value(environment_params_overrides)
        if environment_params_overrides is not None
        else None
    )
    main(args)


if __name__ == "__main__":
    cli()
