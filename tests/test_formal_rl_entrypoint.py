# ruff: noqa: E402
import json
import os
import sys

import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import envparameter as envcfg
import train_ego_rl
import train_env_model
import train_safe_common
from slac.trainer import Trainer


def _formal_args(argv=None):
    parser = train_safe_common.build_parser(
        default_overrides=train_ego_rl.USER_CLI_DEFAULTS
    )
    args = parser.parse_args(argv or [])
    args.training_phase = train_ego_rl.FORMAL_RL_TRAINING_PHASE
    args.env_model_source_dir = args.env_model_dir
    args.algo_config_overrides = train_ego_rl.USER_ALGORITHM_CONFIG
    args.environment_params_overrides = envcfg.clone_config_value(
        train_ego_rl.USER_ENVIRONMENT_PARAMS
    )
    return args


def test_train_ego_rl_preflight_is_formal_only(monkeypatch):
    monkeypatch.delenv(train_safe_common.SAFE_E2E_EXPECT_ENTRYPOINT_ENV, raising=False)
    monkeypatch.delenv(train_safe_common.SAFE_E2E_EXPECT_PHASE_ENV, raising=False)
    args = _formal_args()

    train_safe_common._apply_visualization_defaults(args)
    train_safe_common._apply_training_start_mode(args)
    train_safe_common._validate_runtime_entrypoint_guard(args)
    train_safe_common._validate_split_training_entrypoint_args(args)
    config = train_safe_common._make_config(args)
    train_safe_common._validate_split_training_entrypoint_config(args, config)

    assert args.training_phase == "formal_rl"
    assert args.training_start_mode == "restart_formal_rl"
    assert args.resume_training is False
    assert args.initial_collection_steps == 0
    assert args.initial_learning_steps == 0
    assert config["num_steps"] == 300000
    assert config["initial_collection_steps"] == 0
    assert config["initial_learning_steps"] == 0
    assert config["collect_with_policy"] is False
    assert config["formal_initial_random_exploration_steps"] == 5000
    assert (
        config["formal_offline_warmup_updates"]
        == train_ego_rl.USER_FORMAL_OFFLINE_WARMUP_UPDATES
    )
    assert config["formal_offline_warmup_updates"] == 0
    assert (
        config["formal_critic_warmup_updates"]
        == train_ego_rl.USER_FORMAL_CRITIC_WARMUP_UPDATES
    )
    assert config["formal_critic_warmup_updates"] == 0
    assert (
        config["formal_bc_warmup_updates"]
        == train_ego_rl.USER_FORMAL_BC_WARMUP_UPDATES
    )
    assert config["formal_bc_warmup_updates"] == 0
    assert config["formal_action_warmup_steps"] == 0
    assert config["formal_initial_steer_limit"] == pytest.approx(1.00)
    assert config["formal_steer_throttle_threshold"] == pytest.approx(1.00)
    assert config["formal_steer_throttle_cap"] == pytest.approx(1.00)
    assert config["formal_min_start_accel"] == pytest.approx(0.0)
    assert config["formal_min_start_accel_steps"] == 0
    assert config["formal_action_prior_weight"] == pytest.approx(0.0)
    assert config["formal_online_replay_action_prior"] is False
    assert config["freeze_latent_during_formal_rl"] is False
    assert args.console_progress_only is False
    assert os.path.realpath(args.env_model_dir) == os.path.realpath(
        os.path.join(ROOT_DIR, "envmodel")
    )


def test_formal_rl_static_lock_accepts_neutral_actor_controls():
    train_ego_rl._validate_formal_rl_static_locks()


def test_formal_rl_visualization_cli_cannot_override_phase_lock():
    args = _formal_args(
        [
            "--no-enable-display",
            "--show-opencv-display",
            "--no-show-formal-reward-window",
            "--no-carla-render-offscreen",
        ]
    )

    train_safe_common._apply_visualization_defaults(args)
    env_params = train_safe_common._make_env_params(args, "roundabout")
    expected = envcfg.phase_visualization_params("formal_rl")

    assert args.enable_display is expected["enable_display"]
    assert args.show_opencv_display is expected["show_opencv_display"]
    assert args.show_all_visualization_pages is expected["show_all_visualization_pages"]
    assert args.show_formal_reward_window is expected["show_formal_reward_window"]
    assert args.carla_render_offscreen is (not expected["show_carla_ue4_window"])
    for key, value in expected.items():
        assert env_params[key] is value


def test_formal_rl_static_lock_rejects_action_warmup(monkeypatch):
    runtime_config = dict(
        train_ego_rl.USER_RUNTIME_CONFIG,
        formal_action_warmup_steps=100,
    )
    algo_config = dict(
        train_ego_rl.USER_ALGORITHM_CONFIG,
        formal_action_warmup_steps=100,
    )
    monkeypatch.setattr(train_ego_rl, "USER_RUNTIME_CONFIG", runtime_config)
    monkeypatch.setattr(train_ego_rl, "USER_ALGORITHM_CONFIG", algo_config)

    with pytest.raises(RuntimeError, match="formal_action_warmup_steps_must_be_0"):
        train_ego_rl._validate_formal_rl_static_locks()


def test_formal_rl_static_lock_rejects_negative_action_warmup(monkeypatch):
    runtime_config = dict(
        train_ego_rl.USER_RUNTIME_CONFIG,
        formal_action_warmup_steps=-1,
    )
    algo_config = dict(
        train_ego_rl.USER_ALGORITHM_CONFIG,
        formal_action_warmup_steps=-1,
    )
    monkeypatch.setattr(train_ego_rl, "USER_RUNTIME_CONFIG", runtime_config)
    monkeypatch.setattr(train_ego_rl, "USER_ALGORITHM_CONFIG", algo_config)

    with pytest.raises(RuntimeError, match="formal_action_warmup_steps=-1"):
        train_ego_rl._validate_formal_rl_static_locks()


def test_formal_rl_static_lock_rejects_negative_initial_random_steps(monkeypatch):
    runtime_config = dict(
        train_ego_rl.USER_RUNTIME_CONFIG,
        formal_initial_random_exploration_steps=-1,
    )
    monkeypatch.setattr(train_ego_rl, "USER_RUNTIME_CONFIG", runtime_config)

    with pytest.raises(
        RuntimeError,
        match="formal_initial_random_exploration_steps",
    ):
        train_ego_rl._validate_formal_rl_static_locks()


def test_formal_rl_static_lock_rejects_envmodel_bc_init(monkeypatch):
    runtime_config = dict(
        train_ego_rl.USER_RUNTIME_CONFIG,
        formal_bc_warmup_updates=128,
    )
    algo_config = dict(
        train_ego_rl.USER_ALGORITHM_CONFIG,
        formal_bc_warmup_updates=128,
    )
    monkeypatch.setattr(train_ego_rl, "USER_RUNTIME_CONFIG", runtime_config)
    monkeypatch.setattr(train_ego_rl, "USER_ALGORITHM_CONFIG", algo_config)

    with pytest.raises(RuntimeError, match="formal_bc_warmup_updates_must_be_0"):
        train_ego_rl._validate_formal_rl_static_locks()


def test_formal_rl_accepts_console_progress_only_cli():
    args = _formal_args(["--console-progress-only"])

    assert args.console_progress_only is True


def test_formal_rl_rejects_replay_warmup_without_collection(monkeypatch):
    monkeypatch.delenv(train_safe_common.SAFE_E2E_EXPECT_ENTRYPOINT_ENV, raising=False)
    monkeypatch.delenv(train_safe_common.SAFE_E2E_EXPECT_PHASE_ENV, raising=False)
    args = _formal_args()
    args.algo_config_overrides = dict(
        train_ego_rl.USER_ALGORITHM_CONFIG,
        formal_offline_warmup_updates=123,
    )

    train_safe_common._apply_visualization_defaults(args)
    train_safe_common._apply_training_start_mode(args)
    train_safe_common._validate_runtime_entrypoint_guard(args)
    train_safe_common._validate_split_training_entrypoint_args(args)
    config = train_safe_common._make_config(args)

    with pytest.raises(ValueError, match="formal_offline_warmup_updates must be 0"):
        train_safe_common._validate_split_training_entrypoint_config(args, config)


def test_formal_rl_rejects_negative_replay_warmup(monkeypatch):
    monkeypatch.delenv(train_safe_common.SAFE_E2E_EXPECT_ENTRYPOINT_ENV, raising=False)
    monkeypatch.delenv(train_safe_common.SAFE_E2E_EXPECT_PHASE_ENV, raising=False)
    args = _formal_args()
    args.algo_config_overrides = dict(
        train_ego_rl.USER_ALGORITHM_CONFIG,
        formal_offline_warmup_updates=-1,
    )

    train_safe_common._apply_visualization_defaults(args)
    train_safe_common._apply_training_start_mode(args)
    train_safe_common._validate_runtime_entrypoint_guard(args)
    train_safe_common._validate_split_training_entrypoint_args(args)
    config = train_safe_common._make_config(args)

    with pytest.raises(ValueError, match="formal_offline_warmup_updates"):
        train_safe_common._validate_split_training_entrypoint_config(args, config)


def test_formal_rl_rejects_negative_critic_warmup(monkeypatch):
    monkeypatch.delenv(train_safe_common.SAFE_E2E_EXPECT_ENTRYPOINT_ENV, raising=False)
    monkeypatch.delenv(train_safe_common.SAFE_E2E_EXPECT_PHASE_ENV, raising=False)
    args = _formal_args()
    args.algo_config_overrides = dict(
        train_ego_rl.USER_ALGORITHM_CONFIG,
        formal_critic_warmup_updates=-1,
    )

    train_safe_common._apply_visualization_defaults(args)
    train_safe_common._apply_training_start_mode(args)
    train_safe_common._validate_runtime_entrypoint_guard(args)
    train_safe_common._validate_split_training_entrypoint_args(args)
    config = train_safe_common._make_config(args)

    with pytest.raises(ValueError, match="formal_critic_warmup_updates"):
        train_safe_common._validate_split_training_entrypoint_config(args, config)


def test_train_ego_rl_rejects_collection_start_mode():
    with pytest.raises(SystemExit):
        _formal_args(["--training-start-mode", "restart_from_collection"])


def test_train_ego_rl_rejects_env_model_phase_override():
    with pytest.raises(RuntimeError, match="禁止环境采集入口"):
        train_ego_rl._reject_formal_rl_dangerous_cli_overrides(
            ["--training-phase", "env_model"]
        )


def test_train_ego_rl_rejects_env_model_entrypoint_override():
    with pytest.raises(RuntimeError, match="禁止环境采集入口"):
        train_ego_rl._reject_formal_rl_dangerous_cli_overrides(
            ["--entrypoint-script=train_env_model.py"]
        )


def test_train_ego_rl_rejects_force_envmodel_retrain_flag():
    with pytest.raises(RuntimeError, match="force-envmodel-retrain"):
        train_ego_rl._reject_formal_rl_dangerous_cli_overrides(
            ["--force-envmodel-retrain"]
        )


def test_expected_formal_env_rejects_train_env_model(monkeypatch):
    parser = train_safe_common.build_parser(
        default_overrides=train_env_model.USER_CLI_DEFAULTS
    )
    args = parser.parse_args([])
    args.training_phase = train_env_model.ENV_MODEL_TRAINING_PHASE
    monkeypatch.setenv(
        train_safe_common.SAFE_E2E_EXPECT_ENTRYPOINT_ENV,
        train_ego_rl.FORMAL_RL_ENTRYPOINT_SCRIPT,
    )
    monkeypatch.setenv(
        train_safe_common.SAFE_E2E_EXPECT_PHASE_ENV,
        train_ego_rl.FORMAL_RL_TRAINING_PHASE,
    )

    with pytest.raises(RuntimeError, match="SAFE_E2E entrypoint guard failed"):
        train_safe_common._validate_runtime_entrypoint_guard(args)


def test_formal_rl_trainer_cannot_enter_collection_phase():
    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"

    with pytest.raises(RuntimeError, match="禁止进入环境采集阶段"):
        Trainer._run_collection_phase(trainer, 0, 0, 0, 0)


def test_formal_rl_trainer_rejects_replay_warmup_boundary():
    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.initial_collection_steps = 0
    trainer.initial_learning_steps = 0
    trainer.collect_with_policy = False
    trainer.formal_offline_warmup_updates = 5000
    trainer.formal_bc_warmup_updates = 0
    trainer.formal_critic_warmup_updates = 5000
    trainer.freeze_latent_during_formal_rl = False

    with pytest.raises(RuntimeError, match="offline warmup"):
        Trainer._validate_training_phase_boundaries(trainer)


def test_formal_rl_trainer_rejects_envmodel_bc_init_boundary():
    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.initial_collection_steps = 0
    trainer.initial_learning_steps = 0
    trainer.collect_with_policy = False
    trainer.formal_offline_warmup_updates = 0
    trainer.formal_bc_warmup_updates = 5000
    trainer.formal_critic_warmup_updates = 0
    trainer.freeze_latent_during_formal_rl = False

    with pytest.raises(RuntimeError, match="BC warmup"):
        Trainer._validate_training_phase_boundaries(trainer)


def test_vscode_default_launch_is_formal_only():
    with open(os.path.join(ROOT_DIR, ".vscode", "launch.json"), encoding="utf-8") as f:
        launch = json.load(f)

    formal = launch["configurations"][0]
    assert formal["name"] == "Train Ego RL FORMAL ONLY"
    assert formal["program"] == "${workspaceFolder}/train_ego_rl.py"
    assert formal["env"]["SAFE_E2E_EXPECT_ENTRYPOINT"] == "train_ego_rl.py"
    assert formal["env"]["SAFE_E2E_EXPECT_PHASE"] == "formal_rl"
    assert formal["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert formal["args"] == [
        "--env-model-dir",
        os.path.join(ROOT_DIR, "envmodel"),
    ]
