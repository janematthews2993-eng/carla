# ruff: noqa: E402
import json
import os
import sys
from collections import deque

import numpy as np
import pytest
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import envparameter as envcfg
import train_ego_rl
import train_env_model
import train_safe_common
from slac.algo import LatentPolicySafetyCriticSlac, _formal_actor_lr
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


def test_split_entrypoints_share_total_reward_contract_config():
    keys = (
        "download_supervision_reward_cost",
        "cost_training_enabled",
        "total_reward_cost_penalty_weight",
        "total_reward_cost_clip",
        "total_reward_clip_low",
        "total_reward_clip_high",
        "total_reward_ema_window",
        "cost_timeout_value",
    )
    for key in keys:
        assert train_env_model.USER_ENVIRONMENT_PARAMS[key] == train_ego_rl.USER_ENVIRONMENT_PARAMS[key]
    assert train_env_model.USER_ALGORITHM_CONFIG["cost_training_enabled"] is True
    assert train_ego_rl.USER_ALGORITHM_CONFIG["cost_training_enabled"] is True


def test_train_ego_rl_preflight_is_formal_only(monkeypatch):
    monkeypatch.delenv(train_safe_common.SAFE_E2E_EXPECT_ENTRYPOINT_ENV, raising=False)
    monkeypatch.delenv(train_safe_common.SAFE_E2E_EXPECT_PHASE_ENV, raising=False)
    args = _formal_args(
        ["--training-start-mode", "restart_formal_rl", "--no-resume-training"]
    )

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
    assert (
        config["formal_initial_random_exploration_steps"]
        == train_ego_rl.USER_FORMAL_INITIAL_RANDOM_EXPLORATION_STEPS
    )
    assert config["formal_initial_random_exploration_steps"] == 0
    assert train_ego_rl.USER_ENVIRONMENT_PARAMS["continuous_accel_range"] == [
        -3.0,
        3.0,
    ]
    assert (
        train_ego_rl.USER_ENVIRONMENT_PARAMS["continuous_steer_range"]
        == envcfg.USER_CONTINUOUS_STEER_RANGE
    )
    assert config["formal_random_min_normalized_accel"] == pytest.approx(-1.00)
    assert config["formal_random_max_normalized_accel"] == pytest.approx(1.00)
    assert config["formal_random_steer_limit"] == pytest.approx(1.00)
    assert (
        config["formal_offline_warmup_updates"]
        == train_ego_rl.USER_FORMAL_OFFLINE_WARMUP_UPDATES
    )
    assert config["formal_offline_warmup_updates"] == 0
    assert (
        config["formal_critic_warmup_updates"]
        == train_ego_rl.USER_FORMAL_CRITIC_WARMUP_UPDATES
    )
    assert (
        config["formal_bc_warmup_updates"]
        == train_ego_rl.USER_FORMAL_BC_WARMUP_UPDATES
    )
    assert (
        config["formal_action_warmup_steps"]
        == train_ego_rl.USER_FORMAL_ACTION_WARMUP_STEPS
    )
    assert config["formal_initial_steer_limit"] == pytest.approx(
        train_ego_rl.USER_FORMAL_INITIAL_STEER_LIMIT
    )
    assert config["formal_steer_limit"] == pytest.approx(
        train_ego_rl.USER_FORMAL_STEER_LIMIT
    )
    assert config["formal_steer_throttle_threshold"] == pytest.approx(
        train_ego_rl.USER_FORMAL_STEER_THROTTLE_THRESHOLD
    )
    assert config["formal_steer_throttle_cap"] == pytest.approx(
        train_ego_rl.USER_FORMAL_STEER_THROTTLE_CAP
    )
    assert config["formal_min_start_accel"] == pytest.approx(
        train_ego_rl.USER_FORMAL_MIN_START_ACCEL
    )
    assert (
        config["formal_min_start_accel_steps"]
        == train_ego_rl.USER_FORMAL_MIN_START_ACCEL_STEPS
    )
    assert config["formal_action_prior_weight"] == pytest.approx(
        train_ego_rl.USER_FORMAL_ACTION_PRIOR_WEIGHT
    )
    assert config["formal_online_replay_action_prior"] is (
        train_ego_rl.USER_FORMAL_ONLINE_REPLAY_ACTION_PRIOR
    )
    assert config["formal_replay_action_prior_mse_weight"] == pytest.approx(
        train_ego_rl.USER_FORMAL_REPLAY_ACTION_PRIOR_MSE_WEIGHT
    )
    assert config["formal_adaptive_action_envelope"] is False
    assert (
        config["formal_actor_update_interval"]
        == train_ego_rl.USER_FORMAL_ACTOR_UPDATE_INTERVAL
    )
    assert (
        config["formal_critic_update_interval"]
        == train_ego_rl.USER_FORMAL_CRITIC_UPDATE_INTERVAL
    )
    assert (
        config["formal_latent_update_interval"]
        == train_ego_rl.USER_FORMAL_LATENT_UPDATE_INTERVAL
    )
    assert (
        config["formal_actor_update_start_steps"]
        == train_ego_rl.USER_FORMAL_ACTOR_UPDATE_START_STEPS
    )
    assert config["formal_actor_health_guard_enabled"] is (
        train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_ENABLED
    )
    assert (
        config["formal_actor_health_guard_window"]
        == train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_WINDOW
    )
    assert (
        config["formal_actor_health_guard_min_samples"]
        == train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_SAMPLES
    )
    assert (
        config["formal_actor_health_guard_min_actor_updates"]
        == train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_MIN_ACTOR_UPDATES
    )
    assert config["formal_actor_health_guard_bad_terminal_rate"] == pytest.approx(
        train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_BAD_TERMINAL_RATE
    )
    assert config["formal_actor_health_guard_saturated_action_rate"] == pytest.approx(
        train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_SATURATED_ACTION_RATE
    )
    assert config[
        "formal_actor_health_guard_directional_bad_terminal_rate"
    ] == pytest.approx(
        train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_BAD_TERMINAL_RATE
    )
    assert config[
        "formal_actor_health_guard_directional_turn_rate"
    ] == pytest.approx(train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_DIRECTIONAL_TURN_RATE)
    assert config[
        "formal_actor_health_guard_high_throttle_turn_rate"
    ] == pytest.approx(
        train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_HIGH_THROTTLE_TURN_RATE
    )
    assert (
        config["formal_actor_health_guard_cooldown_sac_steps"]
        == train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_COOLDOWN_SAC_STEPS
    )
    assert config[
        "formal_actor_health_guard_recovery_update_bad_rate_limit"
    ] == pytest.approx(
        train_ego_rl.USER_FORMAL_ACTOR_HEALTH_GUARD_RECOVERY_UPDATE_BAD_RATE_LIMIT
    )
    assert config["formal_policy_log_std_reset"] == pytest.approx(
        train_ego_rl.USER_FORMAL_POLICY_LOG_STD_RESET
    )
    assert config["formal_policy_mean_reset"] == train_ego_rl.USER_FORMAL_POLICY_MEAN_RESET
    assert config["freeze_latent_during_formal_rl"] is False
    assert config["batch_size_sac"] == train_ego_rl.USER_BATCH_SIZE_SAC
    assert config["lr_sac"] == pytest.approx(train_ego_rl.USER_LR_SAC)
    assert config["start_alpha"] == pytest.approx(train_ego_rl.USER_START_ALPHA)
    assert config["start_lagrange"] == pytest.approx(train_ego_rl.USER_START_LAGRANGE)
    assert config["lr_lagrange"] == pytest.approx(train_ego_rl.USER_LR_LAGRANGE)
    assert config["budget"] == pytest.approx(train_ego_rl.USER_BUDGET)
    assert config["cost_training_enabled"] is True
    assert config["total_reward_ema_window"] == 50
    assert config["train_steps_per_iter"] == train_ego_rl.USER_TRAIN_STEPS_PER_ITER
    assert (
        config["env_steps_per_train_step"]
        == train_ego_rl.USER_ENV_STEPS_PER_TRAIN_STEP
    )
    assert config["formal_csv_flush_rows"] == train_ego_rl.USER_FORMAL_CSV_FLUSH_ROWS
    assert (
        config["formal_failure_warning_interval_env_steps"]
        == train_ego_rl.USER_FORMAL_FAILURE_WARNING_INTERVAL_ENV_STEPS
    )
    assert train_ego_rl.USER_CHECKPOINT_INTERVAL == envcfg.USER_FORMAL_RL_CHECKPOINT_INTERVAL
    assert args.checkpoint_interval == envcfg._resolved_checkpoint_interval(
        train_ego_rl.USER_RUNTIME_CONFIG
    )
    assert args.checkpoint_interval == envcfg.USER_FORMAL_RL_CHECKPOINT_INTERVAL
    assert args.console_progress_only is True
    assert os.path.realpath(args.env_model_dir) == os.path.realpath(
        os.path.join(ROOT_DIR, "envmodel")
    )
    assert args.environment_params_overrides["adaptive_control_enabled"] is False
    assert args.environment_params_overrides["steer_safety_clamp"] is False


def test_formal_rl_static_lock_accepts_neutral_actor_controls():
    train_ego_rl._validate_formal_rl_static_locks()


def test_train_ego_rl_default_button_restarts_formal_rl():
    assert train_ego_rl.USER_RL_TRAINING_START_BUTTON == 1
    assert train_ego_rl.USER_RL_TRAINING_START_BUTTON_OPTIONS == {
        1: "restart_formal_rl",
        2: "resume_latest_unfinished",
    }


def test_train_ego_rl_button_two_resumes_latest_matching_checkpoint(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(envcfg, "_current_envmodel_contract_hash", lambda: "current")
    runtime_config = dict(
        train_ego_rl.USER_RUNTIME_CONFIG,
        output_root=str(tmp_path),
        run_name="active",
        num_steps=100,
        rl_training_start_button=2,
        rl_training_start_button_options=train_ego_rl.USER_RL_TRAINING_START_BUTTON_OPTIONS,
    )

    for run_name, step, mtime, contract_hash in (
        ("active-formal-old", 40, 1000, "current"),
        ("active-formal-new", 60, 2000, "current"),
        ("active-formal-incompatible", 60, 3000, "old"),
        ("other-formal-new", 60, 4000, "current"),
    ):
        run_dir = tmp_path / "roundabout" / run_name
        checkpoint_path = run_dir / "checkpoints" / "latest.pt"
        progress_path = run_dir / "results" / "progress.json"
        checkpoint_path.parent.mkdir(parents=True)
        progress_path.parent.mkdir(parents=True)
        checkpoint_path.write_bytes(b"checkpoint")
        progress_path.write_text(
            json.dumps(
                {
                    "phase": "formal_rl_training",
                    "formal_rl_env_step": step,
                    "training_contract_hash": contract_hash,
                }
            ),
            encoding="utf-8",
        )
        os.utime(checkpoint_path, (mtime, mtime))

    run_name, start_mode, resume_training = envcfg.resolve_formal_run_defaults(
        runtime_config
    )

    assert run_name == "active-formal-new"
    assert start_mode == "resume_latest"
    assert resume_training is True


def test_train_ego_rl_auto_checkpoint_interval_follows_num_steps():
    runtime_config = dict(
        train_ego_rl.USER_RUNTIME_CONFIG,
        checkpoint_interval=0,
        num_steps=2000,
    )

    assert envcfg._resolved_checkpoint_interval(runtime_config) == 100


def test_train_ego_rl_custom_checkpoint_interval_is_used_directly():
    runtime_config = dict(
        train_ego_rl.USER_RUNTIME_CONFIG,
        checkpoint_interval=1234,
        num_steps=2000,
    )

    assert envcfg._resolved_checkpoint_interval(runtime_config) == 1234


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
        if isinstance(value, bool):
            assert env_params[key] is value
        elif isinstance(value, float):
            assert env_params[key] == pytest.approx(value)
        else:
            assert env_params[key] == value


def test_formal_rl_static_lock_rejects_action_warmup_override(monkeypatch):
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

    with pytest.raises(RuntimeError, match="formal_rl.runtime_config.formal_action_warmup_steps"):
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


def test_formal_rl_static_lock_rejects_too_large_envmodel_bc_init(monkeypatch):
    runtime_config = dict(
        train_ego_rl.USER_RUNTIME_CONFIG,
        formal_bc_warmup_updates=train_ego_rl.USER_NUM_STEPS + 1,
    )
    algo_config = dict(
        train_ego_rl.USER_ALGORITHM_CONFIG,
        formal_bc_warmup_updates=train_ego_rl.USER_NUM_STEPS + 1,
    )
    monkeypatch.setattr(train_ego_rl, "USER_RUNTIME_CONFIG", runtime_config)
    monkeypatch.setattr(train_ego_rl, "USER_ALGORITHM_CONFIG", algo_config)

    with pytest.raises(RuntimeError, match="formal_bc_warmup_updates_gt_num_steps"):
        train_ego_rl._validate_formal_rl_static_locks()


def test_formal_rl_static_lock_rejects_negative_envmodel_bc_init(monkeypatch):
    runtime_config = dict(
        train_ego_rl.USER_RUNTIME_CONFIG,
        formal_bc_warmup_updates=-1,
    )
    algo_config = dict(
        train_ego_rl.USER_ALGORITHM_CONFIG,
        formal_bc_warmup_updates=-1,
    )
    monkeypatch.setattr(train_ego_rl, "USER_RUNTIME_CONFIG", runtime_config)
    monkeypatch.setattr(train_ego_rl, "USER_ALGORITHM_CONFIG", algo_config)

    with pytest.raises(RuntimeError, match="formal_bc_warmup_updates=-1"):
        train_ego_rl._validate_formal_rl_static_locks()


def test_formal_rl_static_lock_rejects_adaptive_action_envelope(monkeypatch):
    runtime_config = dict(
        train_ego_rl.USER_RUNTIME_CONFIG,
        formal_adaptive_action_envelope=True,
    )
    algo_config = dict(
        train_ego_rl.USER_ALGORITHM_CONFIG,
        formal_adaptive_action_envelope=True,
    )
    monkeypatch.setattr(train_ego_rl, "USER_RUNTIME_CONFIG", runtime_config)
    monkeypatch.setattr(train_ego_rl, "USER_ALGORITHM_CONFIG", algo_config)

    with pytest.raises(RuntimeError, match="formal_adaptive_action_envelope=True"):
        train_ego_rl._validate_formal_rl_static_locks()


def test_formal_rl_static_lock_rejects_steer_safety_clamp(monkeypatch):
    env_params = dict(train_ego_rl.USER_ENVIRONMENT_PARAMS, steer_safety_clamp=True)
    monkeypatch.setattr(train_ego_rl, "USER_ENVIRONMENT_PARAMS", env_params)

    with pytest.raises(RuntimeError, match="steer_safety_clamp=True"):
        train_ego_rl._validate_formal_rl_static_locks()


def test_formal_rl_accepts_console_progress_only_cli():
    args = _formal_args(["--console-progress-only"])

    assert args.console_progress_only is True


def test_scheduler_ready_to_step_skips_unused_optimizer():
    param = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.Adam([param], lr=1e-3)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1])

    assert Trainer._scheduler_ready_to_step(scheduler) is False

    loss = param.sum()
    loss.backward()
    optimizer.step()

    assert Trainer._scheduler_ready_to_step(scheduler) is True


def test_formal_envmodel_scan_only_accepts_complete_candidate(tmp_path, monkeypatch):
    root = tmp_path / "envmodel"
    incomplete = root / "incomplete"
    complete = root / "complete"
    incomplete.mkdir(parents=True)
    complete.mkdir(parents=True)
    for filename in train_ego_rl.FORMAL_ENV_MODEL_REQUIRED_FILES:
        (complete / filename).write_text("", encoding="utf-8")
    (incomplete / "metadata.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(train_ego_rl, "USER_ENV_MODEL_DIR", str(root))

    assert train_ego_rl._envmodel_candidate_dirs() == [str(complete.resolve())]


def test_formal_envmodel_selected_source_survives_cli_defaults(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "envmodel"
    selected = root / "selected"
    selected.mkdir(parents=True)
    captured = {}
    defaults = dict(
        train_ego_rl.USER_CLI_DEFAULTS,
        env_model_dir=str(root),
        env_model_source_dir=str(selected),
    )

    def capture_main(args):
        captured["args"] = args

    monkeypatch.setattr(train_safe_common, "main", capture_main)

    train_safe_common.cli(
        argv=[],
        training_phase=train_ego_rl.FORMAL_RL_TRAINING_PHASE,
        default_overrides=defaults,
        algo_config_overrides={},
        environment_params_overrides={},
    )

    assert captured["args"].env_model_source_dir == str(selected)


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


def test_train_ego_rl_accepts_resume_latest_start_mode(monkeypatch):
    monkeypatch.setattr(
        train_safe_common.envcfg,
        "latest_unfinished_formal_run_name",
        lambda _runtime: "active-formal-test",
    )
    args = _formal_args(["--training-start-mode", "resume_latest"])

    train_safe_common._apply_training_start_mode(args)
    train_ego_rl._reject_formal_rl_dangerous_cli_overrides(
        ["--training-start-mode", "resume_latest"]
    )

    assert args.training_start_mode == "resume_latest"
    assert args.resume_training is True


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


def test_formal_rl_trainer_accepts_bc_and_critic_warmup_boundary():
    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.initial_collection_steps = 0
    trainer.initial_learning_steps = 0
    trainer.collect_with_policy = False
    trainer.formal_offline_warmup_updates = 0
    trainer.formal_bc_warmup_updates = 2000
    trainer.formal_critic_warmup_updates = 1000
    trainer.formal_initial_random_exploration_steps = 0
    trainer.num_steps = 300000
    trainer.freeze_latent_during_formal_rl = False

    Trainer._validate_training_phase_boundaries(trainer)


def test_formal_bc_warmup_updates_actor_recovery_snapshot():
    class DummyWriter:
        def add_scalar(self, *args, **kwargs):
            return None

        def flush(self):
            return None

    class DummyAlgo:
        batch_size_sac = 1
        record_interval = 100

        def __init__(self):
            self.actor = torch.nn.Linear(1, 1, bias=False)
            self.optim_actor = torch.optim.Adam(self.actor.parameters(), lr=1e-3)

        def update_actor_bc(self, writer):
            del writer
            with torch.no_grad():
                self.actor.weight.add_(1.0)
            return 0.1

    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.formal_bc_warmup_updates = 2
    trainer.console_progress_only = True
    trainer.writer = DummyWriter()
    trainer.algo = DummyAlgo()
    trainer._formal_actor_recovery_state = None
    trainer._current_replay_samples = lambda: 8
    trainer._runtime_event = lambda *args, **kwargs: None
    trainer._runtime_training_step = lambda *args, **kwargs: None

    Trainer._run_formal_bc_warmup(trainer)

    state = trainer._formal_actor_recovery_state
    assert state["source"] == "formal_bc_warmup_complete"
    assert torch.allclose(
        state["actor"]["weight"],
        trainer.algo.actor.state_dict()["weight"],
    )


def test_formal_rl_trainer_rejects_bc_warmup_gt_num_steps():
    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.initial_collection_steps = 0
    trainer.initial_learning_steps = 0
    trainer.collect_with_policy = False
    trainer.formal_offline_warmup_updates = 0
    trainer.formal_bc_warmup_updates = 5001
    trainer.formal_critic_warmup_updates = 0
    trainer.formal_initial_random_exploration_steps = 0
    trainer.num_steps = 5000
    trainer.freeze_latent_during_formal_rl = False

    with pytest.raises(RuntimeError, match="BC warmup"):
        Trainer._validate_training_phase_boundaries(trainer)


def test_formal_rl_random_exploration_collects_before_learning():
    class DummyAlgo:
        def __init__(self):
            self.formal_random_exploration_active = False
            self.record_interval = 10**9
            self.scheds = []
            self.learning_steps_sac = 0
            self.learning_steps_latent = 0
            self.random_flags = []
            self.lag_updates = 0
            self.latent_updates = 0
            self.sac_updates = 0
            self.critic_only_updates = 0
            self.last_info = {}
            self.last_episode_summary = None
            self.buffer = type("DummyBuffer", (), {"_n": 256})()

        def set_formal_env_step(self, step):
            self.formal_env_step = step

        def set_formal_random_exploration_active(self, enabled):
            self.formal_random_exploration_active = bool(enabled)

        def step(self, env, ob, t, is_test, writer):
            self.random_flags.append(self.formal_random_exploration_active)
            return t + 1

        def update_lag(self, t, writer):
            self.lag_updates += 1

        def update_latent(self, writer):
            self.latent_updates += 1
            self.learning_steps_latent += 1

        def update_sac(self, writer):
            self.sac_updates += 1
            self.learning_steps_sac += 1

        def update_critics_only(self, writer):
            self.critic_only_updates += 1
            self.learning_steps_sac += 1

    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.console_progress_only = True
    trainer.freeze_latent_during_formal_rl = False
    trainer.action_repeat = 4
    trainer.env_steps_per_train_step = 4
    trainer.train_steps_per_iter = 1
    trainer.formal_initial_random_exploration_steps = 8
    trainer.algo = DummyAlgo()
    trainer.env = object()
    trainer.ob = object()
    trainer.writer = object()
    trainer.eval_interval = 10**9
    trainer._set_collection_mode = lambda enabled: None
    trainer._remember_progress = lambda *args: None
    trainer._set_formal_curriculum_step = lambda total_steps: None
    trainer._record_train_step_info = lambda step_env: None
    trainer._runtime_event = lambda *args, **kwargs: None
    trainer._runtime_training_step = lambda phase, payload=None: None
    trainer._print_formal_console_progress = lambda *args, **kwargs: None
    trainer.evaluate = lambda step_env: None
    trainer._record_train_scalars = lambda step_env: None
    trainer._checkpoint_due = lambda step_env, train_total: False
    trainer._save_checkpoint = lambda *args: None

    train_step, episode_t = Trainer._run_formal_rl_phase(
        trainer,
        collection_step=0,
        latent_pretrain_step=0,
        train_step=0,
        final_train_step=3,
        t=0,
    )

    assert train_step == 3
    assert episode_t == 3
    assert trainer.algo.random_flags == [True, True, False]
    assert trainer.algo.lag_updates == 1
    assert trainer.algo.latent_updates == 1
    assert trainer.algo.critic_only_updates == 0
    assert trainer.algo.sac_updates == 1
    assert trainer.algo.learning_steps_sac == 1


def test_formal_vehicle_monitor_writes_compact_summary_and_anomaly(tmp_path):
    class DummyEnv:
        def _vehicle_snapshots(self):
            return [
                {
                    "id": 1,
                    "role": "ego",
                    "type_id": "vehicle.ego",
                    "is_alive": True,
                    "transform": {
                        "location": {"x": 0.0, "y": 0.0},
                        "rotation": {"yaw": 0.0},
                    },
                    "velocity": {"x": 4.0, "y": 0.0},
                    "speed_mps": 4.0,
                    "control": {"throttle": 0.3, "brake": 0.0, "steer": 0.0},
                    "motion": {
                        "turn_state": "straight",
                        "speed_state": "accelerating",
                    },
                },
                {
                    "id": 2,
                    "role": "npc",
                    "type_id": "vehicle.npc",
                    "is_alive": True,
                    "transform": {
                        "location": {"x": 8.0, "y": 0.0},
                        "rotation": {"yaw": 0.0},
                    },
                    "velocity": {"x": 0.0, "y": 0.0},
                    "speed_mps": 0.0,
                    "control": {"throttle": 0.0, "brake": 1.0, "steer": 0.0},
                    "motion": {"turn_state": "straight", "speed_state": "braking"},
                },
            ]

    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.env = DummyEnv()
    trainer.formal_vehicle_monitor_path = str(tmp_path / "formal_vehicle_monitor.csv")
    trainer.formal_vehicle_anomaly_path = str(
        tmp_path / "formal_vehicle_anomalies.csv"
    )
    trainer.formal_vehicle_snapshot_path = str(
        tmp_path / "formal_vehicle_snapshots.ndjson"
    )
    trainer._vehicle_monitor_state = {}
    trainer._vehicle_static_anomaly_steps = 2
    trainer._vehicle_repeat_anomaly_steps = 1
    trainer._vehicle_snapshot_interval_env_steps = 4
    trainer._formal_vehicle_monitor_fields = (
        "formal_env_step",
        "episode_index",
        "episode_step",
        "vehicle_count",
        "ego_count",
        "npc_count",
        "alive_count",
        "left_count",
        "right_count",
        "straight_count",
        "accelerating_count",
        "decelerating_count",
        "braking_count",
        "stopped_count",
        "static_vehicle_count",
        "repeated_control_vehicle_count",
        "min_front_ttc",
        "anomaly_count",
        "anomaly_vehicle_ids",
    )
    trainer._formal_vehicle_anomaly_fields = (
        "formal_env_step",
        "episode_index",
        "episode_step",
        "vehicle_id",
        "role",
        "type_id",
        "reason",
        "speed_mps",
        "turn_state",
        "speed_state",
        "static_steps",
        "repeated_control_steps",
        "ttc",
    )
    trainer._runtime_event = lambda *args, **kwargs: None

    Trainer._record_formal_vehicle_monitor(
        trainer,
        4,
        {"episode_index": 1, "episode_step": 1},
    )
    summary = Trainer._record_formal_vehicle_monitor(
        trainer,
        8,
        {"episode_index": 1, "episode_step": 2},
    )

    monitor_text = (tmp_path / "formal_vehicle_monitor.csv").read_text(
        encoding="utf-8"
    )
    anomaly_text = (tmp_path / "formal_vehicle_anomalies.csv").read_text(
        encoding="utf-8"
    )
    snapshots = (tmp_path / "formal_vehicle_snapshots.ndjson").read_text(
        encoding="utf-8"
    )

    assert summary["vehicle_count"] == 2
    assert summary["anomaly_count"] >= 1
    assert "straight_count" in monitor_text
    assert "static_too_long" in anomaly_text
    assert "repeated_control_too_long" in anomaly_text
    assert '"formal_env_step": 8' in snapshots


def test_formal_rl_update_schedule_uses_configured_frequency():
    trainer = object.__new__(Trainer)
    trainer.env_steps_per_train_step = 8
    trainer.train_steps_per_iter = 3
    trainer.formal_initial_random_exploration_steps = 0

    assert trainer._formal_train_update_count(0, 4, False) == 0
    assert trainer._formal_train_update_count(4, 8, False) == 3
    assert trainer._formal_train_update_count(8, 12, False) == 0
    assert trainer._formal_train_update_count(12, 16, False) == 3
    assert trainer._formal_train_update_count(16, 24, True) == 0


def test_formal_latent_update_interval_reduces_blocking_updates():
    class DummyAlgo:
        def __init__(self):
            self.batch_size_sac = 1
            self.buffer = type("DummyBuffer", (), {"_n": 256})()
            self.formal_latent_update_interval = 2
            self.learning_steps_sac = 0
            self.learning_steps_latent = 0
            self.latent_updates = 0
            self.sac_updates = 0
            self.last_actor_update_applied = False
            self.last_critic_update_applied = False

        def update_lag(self, t, writer):
            del t, writer

        def update_latent(self, writer):
            del writer
            self.latent_updates += 1
            self.learning_steps_latent += 1

        def update_sac(self, writer):
            del writer
            self.sac_updates += 1
            self.learning_steps_sac += 1
            self.last_critic_update_applied = True
            self.last_actor_update_applied = False

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.writer = object()
    trainer.freeze_latent_during_formal_rl = False
    trainer._current_replay_samples = lambda: 256
    trainer._pump_visualization_events = lambda render_if_due=False: None

    completed = Trainer._run_formal_training_updates(trainer, 0, 4)

    assert completed == 4
    assert trainer.algo.sac_updates == 4
    assert trainer.algo.latent_updates == 2
    assert trainer._last_formal_latent_updates_this_step == 2
    assert trainer._last_formal_critic_updates_this_step == 4


def test_formal_actor_health_guard_pauses_saturated_bad_actor_updates():
    class DummyAlgo:
        learning_steps_sac = 100

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.formal_actor_health_guard_enabled = True
    trainer.formal_actor_health_guard_window = 4
    trainer.formal_actor_health_guard_min_samples = 4
    trainer.formal_actor_health_guard_min_actor_updates = 2
    trainer.formal_actor_health_guard_bad_terminal_rate = 0.50
    trainer.formal_actor_health_guard_saturated_action_rate = 0.50
    trainer.formal_actor_health_guard_cooldown_sac_steps = 12
    trainer._formal_actor_health_window = deque(maxlen=4)
    trainer._formal_actor_guard_cooldown_until_sac = 0
    trainer._formal_actor_guard_last_reason = ""
    trainer._formal_actor_guard_last_metrics = {
        "bad_terminal_rate": 0.0,
        "saturated_action_rate": 0.0,
    }
    trainer._formal_actor_updates_applied = 2
    trainer._runtime_event = lambda *args, **kwargs: None

    for _ in range(4):
        trainer._update_formal_actor_health(
            {
                "terminal_reason": "off_drivable_road",
                "control_throttle": 0.95,
                "control_steer": -0.90,
                "route_progress_delta": 0.0,
                "speed_mps": 3.0,
            }
        )

    allowed, active, reason = trainer._formal_actor_health_guard_state()
    info = trainer._formal_actor_health_guard_info()

    assert allowed is False
    assert active is True
    assert "bad_terminal_and_saturated_action_rates" in reason
    assert info["formal_actor_health_guard_active"] is True
    assert info["formal_actor_health_cooldown_remaining_sac"] == 12
    assert info["formal_actor_health_bad_terminal_rate"] == pytest.approx(1.0)
    assert info["formal_actor_health_saturated_action_rate"] == pytest.approx(1.0)
    assert info["formal_actor_health_directional_turn_rate"] == pytest.approx(1.0)
    assert info["formal_actor_health_high_throttle_turn_rate"] == pytest.approx(1.0)


def test_formal_actor_health_guard_pauses_directional_bad_actor_updates():
    class DummyAlgo:
        learning_steps_sac = 100

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.formal_actor_health_guard_enabled = True
    trainer.formal_actor_health_guard_window = 4
    trainer.formal_actor_health_guard_min_samples = 4
    trainer.formal_actor_health_guard_min_actor_updates = 2
    trainer.formal_actor_health_guard_bad_terminal_rate = 0.95
    trainer.formal_actor_health_guard_saturated_action_rate = 0.95
    trainer.formal_actor_health_guard_directional_bad_terminal_rate = 0.50
    trainer.formal_actor_health_guard_directional_turn_rate = 0.75
    trainer.formal_actor_health_guard_high_throttle_turn_rate = 0.75
    trainer.formal_actor_health_guard_cooldown_sac_steps = 12
    trainer._formal_actor_health_window = deque(maxlen=4)
    trainer._formal_actor_guard_cooldown_until_sac = 0
    trainer._formal_actor_guard_last_reason = ""
    trainer._formal_actor_guard_last_metrics = {
        "bad_terminal_rate": 0.0,
        "saturated_action_rate": 0.0,
        "directional_turn_rate": 0.0,
        "high_throttle_turn_rate": 0.0,
    }
    trainer._formal_actor_updates_applied = 2
    trainer._runtime_event = lambda *args, **kwargs: None

    for _ in range(4):
        trainer._update_formal_actor_health(
            {
                "terminal_reason": "off_drivable_road",
                "control_throttle": 0.80,
                "control_steer": -0.50,
                "route_progress_delta": 0.20,
                "speed_mps": 5.0,
            }
        )

    allowed, active, reason = trainer._formal_actor_health_guard_state()
    info = trainer._formal_actor_health_guard_info()

    assert allowed is False
    assert active is True
    assert "bad_terminal_and_directional_turn_rates" in reason
    assert info["formal_actor_health_bad_terminal_rate"] == pytest.approx(1.0)
    assert info["formal_actor_health_saturated_action_rate"] == pytest.approx(1.0)
    assert info["formal_actor_health_directional_turn_rate"] == pytest.approx(1.0)
    assert info["formal_actor_health_high_throttle_turn_rate"] == pytest.approx(1.0)


def test_formal_actor_health_guard_pauses_high_throttle_overspeed_bad_updates():
    class DummyAlgo:
        learning_steps_sac = 100

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.formal_actor_health_guard_enabled = True
    trainer.formal_actor_health_guard_window = 8
    trainer.formal_actor_health_guard_min_samples = 8
    trainer.formal_actor_health_guard_min_actor_updates = 2
    trainer.formal_actor_health_guard_bad_terminal_rate = 0.10
    trainer.formal_actor_health_guard_saturated_action_rate = 0.95
    trainer.formal_actor_health_guard_directional_bad_terminal_rate = 0.95
    trainer.formal_actor_health_guard_directional_turn_rate = 0.95
    trainer.formal_actor_health_guard_high_throttle_turn_rate = 0.40
    trainer.formal_actor_health_guard_cooldown_sac_steps = 12
    trainer._formal_actor_health_window = deque(maxlen=8)
    trainer._formal_actor_guard_cooldown_until_sac = 0
    trainer._formal_actor_guard_last_reason = ""
    trainer._formal_actor_guard_last_metrics = {}
    trainer._formal_actor_updates_applied = 2
    trainer._runtime_event = lambda *args, **kwargs: None

    for _ in range(8):
        trainer._update_formal_actor_health(
            {
                "terminal_reason": "off_drivable_road",
                "control_throttle": 0.98,
                "control_steer": 0.05,
                "route_progress_delta": 0.10,
                "speed_mps": 8.0,
                "target_speed_mps": 5.55,
                "formal_cost_breakdown": {"cost_fast": 1.0},
            }
        )

    allowed, active, reason = trainer._formal_actor_health_guard_state()
    info = trainer._formal_actor_health_guard_info()

    assert allowed is False
    assert active is True
    assert "bad_terminal_and_high_throttle_overspeed_rates" in reason
    assert info["formal_actor_health_bad_terminal_rate"] == pytest.approx(1.0)
    assert info["formal_actor_health_saturated_action_rate"] == pytest.approx(0.0)
    assert info["formal_actor_health_high_throttle_rate"] == pytest.approx(1.0)
    assert info["formal_actor_health_overspeed_rate"] == pytest.approx(1.0)
    assert info["formal_actor_health_high_throttle_overspeed_rate"] == pytest.approx(1.0)


def test_formal_actor_health_guard_does_not_treat_mid_accel_as_high_throttle():
    class DummyAlgo:
        learning_steps_sac = 100
        formal_steer_limit = 1.0
        action_high_np = np.array([3.0, 0.5], dtype=np.float32)

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.formal_actor_health_guard_enabled = True
    trainer.formal_actor_health_guard_window = 4
    trainer.formal_actor_health_guard_min_samples = 4
    trainer.formal_actor_health_guard_min_actor_updates = 2
    trainer.formal_actor_health_guard_bad_terminal_rate = 0.10
    trainer.formal_actor_health_guard_saturated_action_rate = 0.95
    trainer.formal_actor_health_guard_directional_bad_terminal_rate = 0.95
    trainer.formal_actor_health_guard_directional_turn_rate = 0.95
    trainer.formal_actor_health_guard_high_throttle_turn_rate = 0.25
    trainer.formal_actor_health_guard_cooldown_sac_steps = 12
    trainer._formal_actor_health_window = deque(maxlen=4)
    trainer._formal_actor_guard_cooldown_until_sac = 0
    trainer._formal_actor_guard_last_reason = ""
    trainer._formal_actor_guard_last_metrics = {}
    trainer._formal_actor_updates_applied = 2
    trainer._runtime_event = lambda *args, **kwargs: None

    for _ in range(4):
        trainer._update_formal_actor_health(
            {
                "terminal_reason": "off_drivable_road",
                "control_throttle": 0.50,
                "raw_executed_action_accel": 1.50,
                "control_steer": 0.02,
                "route_progress_delta": 0.20,
                "speed_mps": 4.0,
            }
        )

    allowed, active, reason = trainer._formal_actor_health_guard_state()

    assert allowed is True
    assert active is False
    assert reason == ""
    assert trainer._formal_actor_guard_last_metrics["bad_terminal_rate"] == pytest.approx(1.0)
    assert trainer._formal_actor_guard_last_metrics["high_throttle_rate"] == pytest.approx(0.0)


def test_formal_actor_health_guard_pauses_low_progress_stuck_actor_updates():
    class DummyAlgo:
        learning_steps_sac = 100
        formal_steer_limit = 1.0

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.formal_actor_health_guard_enabled = True
    trainer.formal_actor_health_guard_window = 4
    trainer.formal_actor_health_guard_min_samples = 4
    trainer.formal_actor_health_guard_min_actor_updates = 2
    trainer.formal_actor_health_guard_bad_terminal_rate = 0.95
    trainer.formal_actor_health_guard_saturated_action_rate = 0.95
    trainer.formal_actor_health_guard_directional_bad_terminal_rate = 0.95
    trainer.formal_actor_health_guard_directional_turn_rate = 0.95
    trainer.formal_actor_health_guard_high_throttle_turn_rate = 0.95
    trainer.formal_actor_health_guard_cooldown_sac_steps = 64
    trainer._formal_actor_health_window = deque(maxlen=4)
    trainer._formal_actor_guard_cooldown_until_sac = 0
    trainer._formal_actor_guard_last_reason = ""
    trainer._formal_actor_guard_last_metrics = {}
    trainer._formal_actor_updates_applied = 2
    trainer._runtime_event = lambda *args, **kwargs: None

    for _ in range(4):
        trainer._update_formal_actor_health(
            {
                "terminal_reason": "low_progress_stuck",
                "control_throttle": 0.0,
                "control_steer": 0.0,
                "route_progress_delta": 0.06,
                "speed_mps": 1.0,
            }
        )

    allowed, active, reason = trainer._formal_actor_health_guard_state()
    info = trainer._formal_actor_health_guard_info()

    assert allowed is False
    assert active is True
    assert "low_progress_action_collapse" in reason
    assert info["formal_actor_health_cooldown_remaining_sac"] == 64
    assert trainer._formal_actor_guard_last_metrics["bad_terminal_rate"] == pytest.approx(1.0)
    assert trainer._formal_actor_guard_last_metrics["low_progress_rate"] == pytest.approx(1.0)


def test_formal_actor_health_guard_allows_short_bad_episodes_without_action_collapse():
    class DummyAlgo:
        learning_steps_sac = 100

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.formal_actor_health_guard_enabled = True
    trainer.formal_actor_health_guard_window = 8
    trainer.formal_actor_health_guard_min_samples = 8
    trainer.formal_actor_health_guard_min_actor_updates = 2
    trainer.formal_actor_health_guard_bad_terminal_rate = 0.25
    trainer.formal_actor_health_guard_saturated_action_rate = 0.40
    trainer.formal_actor_health_guard_directional_bad_terminal_rate = 0.25
    trainer.formal_actor_health_guard_directional_turn_rate = 0.65
    trainer.formal_actor_health_guard_high_throttle_turn_rate = 0.40
    trainer.formal_actor_health_guard_cooldown_sac_steps = 12
    trainer._formal_actor_health_window = deque(maxlen=8)
    trainer._formal_episode_window = deque(
        (
            {"length": 20, "offroad": 1.0, "collision": 0.0, "solid": 0.0, "route_deviation": 0.0}
            for _ in range(30)
        ),
        maxlen=50,
    )
    trainer._formal_actor_guard_cooldown_until_sac = 0
    trainer._formal_actor_guard_last_reason = ""
    trainer._formal_actor_guard_last_metrics = {}
    trainer._formal_actor_updates_applied = 2
    trainer._runtime_event = lambda *args, **kwargs: None

    for _ in range(8):
        trainer._update_formal_actor_health(
            {
                "terminal_reason": "off_drivable_road",
                "control_throttle": 0.45,
                "control_steer": -0.10,
                "route_progress_delta": 0.20,
                "speed_mps": 3.0,
            }
        )

    allowed, active, reason = trainer._formal_actor_health_guard_state()

    assert allowed is False
    assert active is True
    assert "recent_short_failure_recovery_prior" in reason
    assert trainer._formal_actor_guard_last_metrics["episode_bad_rate"] == pytest.approx(1.0)
    assert trainer._formal_actor_guard_last_metrics["saturated_action_rate"] == pytest.approx(0.0)
    assert trainer._formal_actor_guard_last_metrics["high_throttle_turn_rate"] == pytest.approx(0.0)
    assert trainer._formal_actor_guard_allow_actor_updates is False


def test_formal_actor_health_guard_pauses_short_directional_bad_actor_updates_without_high_throttle():
    class DummyAlgo:
        learning_steps_sac = 100

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.formal_actor_health_guard_enabled = True
    trainer.formal_actor_health_guard_window = 8
    trainer.formal_actor_health_guard_min_samples = 8
    trainer.formal_actor_health_guard_min_actor_updates = 2
    trainer.formal_actor_health_guard_bad_terminal_rate = 0.95
    trainer.formal_actor_health_guard_saturated_action_rate = 0.95
    trainer.formal_actor_health_guard_directional_bad_terminal_rate = 0.95
    trainer.formal_actor_health_guard_directional_turn_rate = 0.65
    trainer.formal_actor_health_guard_high_throttle_turn_rate = 0.95
    trainer.formal_actor_health_guard_cooldown_sac_steps = 64
    trainer._formal_actor_health_window = deque(maxlen=8)
    trainer._formal_episode_window = deque(
        (
            {
                "length": 20,
                "offroad": 1.0,
                "collision": 0.0,
                "solid": 0.0,
                "route_deviation": 0.0,
            }
            for _ in range(8)
        ),
        maxlen=50,
    )
    trainer._formal_actor_guard_cooldown_until_sac = 0
    trainer._formal_actor_guard_last_reason = ""
    trainer._formal_actor_guard_last_metrics = {}
    trainer._formal_actor_updates_applied = 2
    trainer._runtime_event = lambda *args, **kwargs: None

    for _ in range(8):
        trainer._update_formal_actor_health(
            {
                "terminal_reason": "off_drivable_road",
                "control_throttle": 0.0,
                "control_steer": -0.99,
                "route_progress_delta": 0.20,
                "speed_mps": 3.0,
            }
        )

    allowed, active, reason = trainer._formal_actor_health_guard_state()
    info = trainer._formal_actor_health_guard_info()

    assert allowed is False
    assert active is True
    assert "recent_short_failure_directional_turn" in reason
    assert info["formal_actor_health_cooldown_remaining_sac"] == 64
    assert info["formal_actor_health_directional_turn_rate"] == pytest.approx(1.0)
    assert info["formal_actor_health_high_throttle_turn_rate"] == pytest.approx(0.0)


def test_formal_actor_health_guard_pauses_short_alternating_large_turn_bad_actor_updates():
    class DummyAlgo:
        learning_steps_sac = 100

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.formal_actor_health_guard_enabled = True
    trainer.formal_actor_health_guard_window = 8
    trainer.formal_actor_health_guard_min_samples = 8
    trainer.formal_actor_health_guard_min_actor_updates = 2
    trainer.formal_actor_health_guard_bad_terminal_rate = 0.95
    trainer.formal_actor_health_guard_saturated_action_rate = 0.95
    trainer.formal_actor_health_guard_directional_bad_terminal_rate = 0.95
    trainer.formal_actor_health_guard_directional_turn_rate = 0.65
    trainer.formal_actor_health_guard_high_throttle_turn_rate = 0.95
    trainer.formal_actor_health_guard_cooldown_sac_steps = 12
    trainer._formal_actor_health_window = deque(maxlen=8)
    trainer._formal_episode_window = deque(
        (
            {
                "length": 18,
                "offroad": 1.0,
                "collision": 0.0,
                "solid": 0.0,
                "route_deviation": 0.0,
            }
            for _ in range(8)
        ),
        maxlen=50,
    )
    trainer._formal_actor_guard_cooldown_until_sac = 0
    trainer._formal_actor_guard_last_reason = ""
    trainer._formal_actor_guard_last_metrics = {}
    trainer._formal_actor_updates_applied = 2
    trainer._runtime_event = lambda *args, **kwargs: None

    for steer in (-0.99, 0.99) * 4:
        trainer._update_formal_actor_health(
            {
                "terminal_reason": "off_drivable_road",
                "control_throttle": 0.0,
                "control_steer": steer,
                "route_progress_delta": 0.20,
                "speed_mps": 3.0,
            }
        )

    allowed, active, reason = trainer._formal_actor_health_guard_state()

    assert allowed is False
    assert active is True
    assert "recent_short_failure_large_turn" in reason
    assert trainer._formal_actor_guard_last_metrics["large_turn_rate"] == pytest.approx(1.0)
    assert trainer._formal_actor_guard_last_metrics["directional_turn_rate"] == pytest.approx(0.5)


def test_formal_actor_health_guard_triggers_before_full_window_on_short_bad_collapse():
    class DummyAlgo:
        learning_steps_sac = 100
        formal_steer_limit = 1.0

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.formal_actor_health_guard_enabled = True
    trainer.formal_actor_health_guard_window = 512
    trainer.formal_actor_health_guard_min_samples = 256
    trainer.formal_actor_health_guard_min_actor_updates = 64
    trainer.formal_actor_health_guard_bad_terminal_rate = 0.80
    trainer.formal_actor_health_guard_saturated_action_rate = 0.35
    trainer.formal_actor_health_guard_directional_bad_terminal_rate = 0.70
    trainer.formal_actor_health_guard_directional_turn_rate = 0.55
    trainer.formal_actor_health_guard_high_throttle_turn_rate = 0.45
    trainer.formal_actor_health_guard_cooldown_sac_steps = 128
    trainer._formal_actor_health_window = deque(maxlen=512)
    trainer._formal_episode_window = deque(
        (
            {
                "length": 8,
                "offroad": 0.0,
                "collision": 1.0,
                "solid": 0.0,
                "route_deviation": 0.0,
                "terminal_reason": "collision",
            }
            for _ in range(6)
        ),
        maxlen=50,
    )
    trainer._formal_actor_guard_cooldown_until_sac = 0
    trainer._formal_actor_guard_last_reason = ""
    trainer._formal_actor_guard_last_metrics = {}
    trainer._formal_actor_updates_applied = 16
    trainer._runtime_event = lambda *args, **kwargs: None

    for _ in range(64):
        trainer._update_formal_actor_health(
            {
                "terminal_reason": "",
                "control_throttle": 0.99,
                "control_steer": 0.10,
                "raw_requested_action_accel": 2.98,
                "raw_requested_action_steer": 0.49,
                "policy_unshaped_action_accel": 0.99,
                "policy_unshaped_action_steer": 0.99,
                "route_progress_delta": 0.20,
                "speed_mps": 5.0,
            }
        )

    allowed, active, reason = trainer._formal_actor_health_guard_state()
    info = trainer._formal_actor_health_guard_info()

    assert allowed is False
    assert active is True
    assert (
        "early_short_failure_action_collapse" in reason
        or "recent_short_failure_directional_turn" in reason
        or "recent_short_failure_large_turn" in reason
    )
    assert info["formal_actor_health_cooldown_remaining_sac"] == 128
    assert trainer._formal_actor_guard_last_metrics["recent_short_bad_rate"] == pytest.approx(1.0)
    assert trainer._formal_actor_guard_last_metrics["high_throttle_rate"] == pytest.approx(1.0)
    assert trainer._formal_actor_guard_last_metrics["large_turn_rate"] == pytest.approx(1.0)


def test_formal_actor_health_guard_allows_early_short_bad_pattern_without_action_collapse():
    class DummyAlgo:
        learning_steps_sac = 100
        formal_steer_limit = 1.0

    trainer = object.__new__(Trainer)
    trainer.algo = DummyAlgo()
    trainer.formal_actor_health_guard_enabled = True
    trainer.formal_actor_health_guard_window = 512
    trainer.formal_actor_health_guard_min_samples = 256
    trainer.formal_actor_health_guard_min_actor_updates = 64
    trainer.formal_actor_health_guard_bad_terminal_rate = 0.80
    trainer.formal_actor_health_guard_saturated_action_rate = 0.95
    trainer.formal_actor_health_guard_directional_bad_terminal_rate = 0.95
    trainer.formal_actor_health_guard_directional_turn_rate = 0.95
    trainer.formal_actor_health_guard_high_throttle_turn_rate = 0.95
    trainer.formal_actor_health_guard_cooldown_sac_steps = 128
    trainer._formal_actor_health_window = deque(maxlen=512)
    trainer._formal_episode_window = deque(
        (
            {
                "length": 10,
                "offroad": 0.0,
                "collision": 1.0,
                "solid": 0.0,
                "route_deviation": 0.0,
                "terminal_reason": "collision",
            }
            for _ in range(6)
        ),
        maxlen=50,
    )
    trainer._formal_actor_guard_cooldown_until_sac = 0
    trainer._formal_actor_guard_last_reason = ""
    trainer._formal_actor_guard_last_metrics = {}
    trainer._formal_actor_updates_applied = 64
    trainer._runtime_event = lambda *args, **kwargs: None

    for _ in range(64):
        trainer._update_formal_actor_health(
            {
                "terminal_reason": "",
                "control_throttle": 0.35,
                "control_steer": 0.02,
                "raw_requested_action_accel": 1.05,
                "raw_requested_action_steer": 0.02,
                "policy_unshaped_action_accel": 0.20,
                "policy_unshaped_action_steer": 0.02,
                "route_progress_delta": 0.20,
                "speed_mps": 2.0,
            }
        )

    allowed, active, reason = trainer._formal_actor_health_guard_state()
    info = trainer._formal_actor_health_guard_info()

    assert allowed is False
    assert active is True
    assert "recent_short_failure_recovery_prior" in reason
    assert info["formal_actor_health_cooldown_remaining_sac"] == 128
    assert trainer._formal_actor_guard_last_metrics["recent_short_bad_rate"] == pytest.approx(1.0)
    assert trainer._formal_actor_guard_last_metrics["saturated_action_rate"] == pytest.approx(0.0)
    assert trainer._formal_actor_guard_last_metrics["large_turn_rate"] == pytest.approx(0.0)
    assert trainer._formal_actor_guard_last_metrics["high_throttle_rate"] == pytest.approx(0.0)
    assert trainer._formal_actor_guard_allow_actor_updates is False


def test_formal_resume_enforces_configured_optimizer_lrs_from_legacy_checkpoint():
    def _adam_with_scheduler(lr):
        param = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.Adam([param], lr=lr)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[400],
            gamma=0.5,
        )
        return optimizer, scheduler

    optim_actor, sched_actor = _adam_with_scheduler(1e-6)
    optim_critic, sched_critic = _adam_with_scheduler(1e-3)
    optim_safety_critic, sched_safety_critic = _adam_with_scheduler(1e-3)
    optim_alpha, sched_alpha = _adam_with_scheduler(1e-3)
    optim_latent, sched_latent = _adam_with_scheduler(1e-3)
    lagrange_param = torch.nn.Parameter(torch.zeros(()))
    optim_lagrange = torch.optim.SGD([lagrange_param], lr=1e-3)
    sched_lagrange = torch.optim.lr_scheduler.MultiStepLR(
        optim_lagrange,
        milestones=[400],
        gamma=0.5,
    )

    class DummyAlgo:
        pass

    algo = DummyAlgo()
    algo.lr_sac = 1e-4
    algo.lr_latent = 2e-4
    algo.lr_lagrange = 0.0
    algo.optim_actor = optim_actor
    algo.sched_actor = sched_actor
    algo.optim_critic = optim_critic
    algo.sched_critic = sched_critic
    algo.optim_safety_critic = optim_safety_critic
    algo.sched_safety_critic = sched_safety_critic
    algo.optim_alpha = optim_alpha
    algo.sched_alpha = sched_alpha
    algo.optim_latent = optim_latent
    algo.sched_latent = sched_latent
    algo.optim_lagrange = optim_lagrange
    algo.sched_lagrange = sched_lagrange

    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.algo = algo
    trainer._runtime_event = lambda *args, **kwargs: None

    trainer._enforce_formal_optimizer_learning_rates()

    assert optim_actor.param_groups[0]["lr"] == pytest.approx(_formal_actor_lr(1e-4))
    assert sched_actor.base_lrs == pytest.approx([_formal_actor_lr(1e-4)])

    for optimizer, scheduler in (
        (optim_critic, sched_critic),
        (optim_safety_critic, sched_safety_critic),
        (optim_alpha, sched_alpha),
    ):
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
        assert scheduler.base_lrs == pytest.approx([1e-4])

    assert optim_latent.param_groups[0]["lr"] == pytest.approx(2e-4)
    assert sched_latent.base_lrs == pytest.approx([2e-4])
    assert optim_lagrange.param_groups[0]["lr"] == pytest.approx(0.0)
    assert sched_lagrange.base_lrs == pytest.approx([0.0])


def test_formal_restart_restores_fresh_actor_critic_control_state():
    class DummyAlgo:
        pass

    algo = DummyAlgo()
    algo.device = torch.device("cpu")
    algo.lr_sac = 5e-5
    algo.lr_latent = 1e-4
    algo.lr_lagrange = 0.0
    algo.actor = torch.nn.Linear(2, 2)
    algo.critic = torch.nn.Linear(2, 2)
    algo.critic_target = torch.nn.Linear(2, 2)
    algo.safety_critic = torch.nn.Linear(2, 2)
    algo.safety_critic_target = torch.nn.Linear(2, 2)
    algo.log_alpha = torch.tensor([0.0], requires_grad=True)
    algo.raw_lag = torch.tensor([0.0], requires_grad=True)
    algo.alpha = algo.log_alpha.exp()
    algo.lagrange = torch.nn.functional.softplus(algo.raw_lag)
    algo.optim_actor = torch.optim.Adam(algo.actor.parameters(), lr=5e-5)
    algo.optim_critic = torch.optim.Adam(algo.critic.parameters(), lr=5e-5)
    algo.optim_safety_critic = torch.optim.Adam(algo.safety_critic.parameters(), lr=5e-5)
    algo.optim_alpha = torch.optim.Adam([algo.log_alpha], lr=5e-5)
    algo.optim_lagrange = torch.optim.SGD([algo.raw_lag], lr=0.0)
    algo.sched_actor = torch.optim.lr_scheduler.MultiStepLR(algo.optim_actor, [400])
    algo.sched_critic = torch.optim.lr_scheduler.MultiStepLR(algo.optim_critic, [400])
    algo.sched_safety_critic = torch.optim.lr_scheduler.MultiStepLR(
        algo.optim_safety_critic,
        [400],
    )
    algo.sched_alpha = torch.optim.lr_scheduler.MultiStepLR(algo.optim_alpha, [400])
    algo.sched_lagrange = torch.optim.lr_scheduler.MultiStepLR(
        algo.optim_lagrange,
        [400],
    )
    algo.learning_steps_sac = 0
    algo.random_action = np.array([0.65, 0.0], dtype=np.float32)
    algo.episode_costreturn = 0
    algo.episode_rewardreturn = 0
    algo.episode_length = 0

    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.algo = algo
    trainer._runtime_event = lambda *args, **kwargs: None

    fresh_state = trainer._snapshot_formal_control_state()
    fresh_actor = {
        key: value.detach().clone()
        for key, value in algo.actor.state_dict().items()
    }
    with torch.no_grad():
        for parameter in algo.actor.parameters():
            parameter.add_(10.0)
        for parameter in algo.critic.parameters():
            parameter.add_(10.0)
    algo.learning_steps_sac = 999
    algo.random_action = np.array([-1.0, 1.0], dtype=np.float32)

    trainer._restore_formal_control_state(fresh_state)

    for key, value in algo.actor.state_dict().items():
        assert torch.equal(value, fresh_actor[key])
    assert algo.learning_steps_sac == 0
    assert np.allclose(algo.random_action, np.array([0.65, 0.0], dtype=np.float32))


def test_formal_handoff_learning_reset_keeps_loaded_actor_state():
    class DummyAlgo:
        pass

    algo = DummyAlgo()
    algo.device = torch.device("cpu")
    algo.lr_sac = 5e-5
    algo.lr_latent = 1e-4
    algo.lr_lagrange = 0.0
    algo.actor = torch.nn.Linear(2, 2)
    algo.critic = torch.nn.Linear(2, 2)
    algo.critic_target = torch.nn.Linear(2, 2)
    algo.safety_critic = torch.nn.Linear(2, 2)
    algo.safety_critic_target = torch.nn.Linear(2, 2)
    algo.log_alpha = torch.tensor([0.0], requires_grad=True)
    algo.raw_lag = torch.tensor([0.0], requires_grad=True)
    algo.alpha = algo.log_alpha.exp()
    algo.lagrange = torch.nn.functional.softplus(algo.raw_lag)
    algo.optim_actor = torch.optim.Adam(algo.actor.parameters(), lr=5e-5)
    algo.optim_critic = torch.optim.Adam(algo.critic.parameters(), lr=5e-5)
    algo.optim_safety_critic = torch.optim.Adam(algo.safety_critic.parameters(), lr=5e-5)
    algo.optim_alpha = torch.optim.Adam([algo.log_alpha], lr=5e-5)
    algo.optim_lagrange = torch.optim.SGD([algo.raw_lag], lr=0.0)
    algo.sched_actor = torch.optim.lr_scheduler.MultiStepLR(algo.optim_actor, [400])
    algo.sched_critic = torch.optim.lr_scheduler.MultiStepLR(algo.optim_critic, [400])
    algo.sched_safety_critic = torch.optim.lr_scheduler.MultiStepLR(
        algo.optim_safety_critic,
        [400],
    )
    algo.sched_alpha = torch.optim.lr_scheduler.MultiStepLR(algo.optim_alpha, [400])
    algo.sched_lagrange = torch.optim.lr_scheduler.MultiStepLR(
        algo.optim_lagrange,
        [400],
    )
    algo.learning_steps_sac = 0
    algo.random_action = np.array([0.65, 0.0], dtype=np.float32)
    algo.episode_costreturn = 0
    algo.episode_rewardreturn = 0
    algo.episode_length = 0

    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.algo = algo
    trainer._runtime_event = lambda *args, **kwargs: None

    fresh_state = trainer._snapshot_formal_control_state()
    with torch.no_grad():
        for parameter in algo.actor.parameters():
            parameter.add_(10.0)
    loaded_actor = {
        key: value.detach().clone()
        for key, value in algo.actor.state_dict().items()
    }
    algo.learning_steps_sac = 999
    algo.random_action = np.array([-1.0, 1.0], dtype=np.float32)

    trainer._reset_formal_learning_state_after_handoff(fresh_state)

    for key, value in algo.actor.state_dict().items():
        assert torch.equal(value, loaded_actor[key])
    assert algo.learning_steps_sac == 0
    assert np.allclose(algo.random_action, np.array([0.65, 0.0], dtype=np.float32))


def test_formal_actor_start_ignores_critic_bc_warmup_counter():
    algo = object.__new__(LatentPolicySafetyCriticSlac)
    algo.learning_steps_sac = 96
    algo.formal_online_sac_updates = 0
    algo.formal_actor_update_start_steps = 64
    algo.formal_actor_update_interval = 1
    algo.formal_actor_q_loss_start_scale = 0.35
    algo.formal_actor_q_loss_ramp_steps = 20000

    assert algo._should_update_actor() is False
    assert algo._formal_actor_q_loss_scale() == pytest.approx(0.35)

    algo.formal_online_sac_updates = 64

    assert algo._should_update_actor() is True
    assert algo._formal_actor_q_loss_scale() == pytest.approx(0.35)


def test_formal_actor_q_loss_scale_normalizes_large_q_loss():
    algo = object.__new__(LatentPolicySafetyCriticSlac)
    algo.learning_steps_sac = 96
    algo.formal_online_sac_updates = 64
    algo.formal_actor_update_start_steps = 64
    algo.formal_actor_q_loss_start_scale = 0.35
    algo.formal_actor_q_loss_ramp_steps = 20000

    large_loss = torch.tensor(500.0, requires_grad=True)
    scaled_loss = algo._formal_scaled_actor_q_loss(large_loss)

    assert scaled_loss.item() == pytest.approx(0.35)
    scaled_loss.backward()
    assert large_loss.grad.item() == pytest.approx(0.35 / 500.0)


def test_cost_training_disabled_skips_safety_critic_update():
    class DummyBuffer:
        def sample_sac(self, batch_size):
            del batch_size
            batch = torch.zeros(2, 1)
            return batch, batch, batch, batch, batch

    algo = object.__new__(LatentPolicySafetyCriticSlac)
    algo.cost_training_enabled = False
    algo.learning_steps_sac = 0
    algo.batch_size_sac = 2
    algo.buffer = DummyBuffer()
    algo.tau = 0.5
    algo.critic = torch.nn.Linear(1, 1)
    algo.critic_target = torch.nn.Linear(1, 1)
    algo.last_actor_update_applied = None
    calls = {"critic": 0}

    def prepare_batch(state, action):
        del state, action
        batch = torch.zeros(2, 1)
        return batch, batch, batch, batch, batch

    def update_critic(*args, **kwargs):
        del args, kwargs
        calls["critic"] += 1

    def update_safety_critic(*args, **kwargs):
        del args, kwargs
        raise AssertionError("safety critic must not update when cost training is disabled")

    algo.prepare_batch = prepare_batch
    algo.update_critic = update_critic
    algo.update_safety_critic = update_safety_critic
    algo._should_update_actor = lambda: False

    algo.update_sac(None)

    assert calls["critic"] == 1
    assert algo.last_actor_update_applied is False


def test_formal_critic_update_interval_skips_intermediate_sac_updates():
    class DummyBuffer:
        def sample_sac(self, batch_size):
            del batch_size
            batch = torch.zeros(2, 1)
            return batch, batch, batch, batch, batch

    algo = object.__new__(LatentPolicySafetyCriticSlac)
    algo.cost_training_enabled = False
    algo.learning_steps_sac = 0
    algo.batch_size_sac = 2
    algo.buffer = DummyBuffer()
    algo.tau = 0.5
    algo.formal_critic_update_interval = 2
    algo.critic = torch.nn.Linear(1, 1)
    algo.critic_target = torch.nn.Linear(1, 1)
    calls = {"critic": 0}

    def prepare_batch(state, action):
        del state, action
        batch = torch.zeros(2, 1)
        return batch, batch, batch, batch, batch

    def update_critic(*args, **kwargs):
        del args, kwargs
        calls["critic"] += 1

    algo.prepare_batch = prepare_batch
    algo.update_critic = update_critic
    algo.update_safety_critic = lambda *args, **kwargs: None
    algo._should_update_actor = lambda: False

    algo.update_sac(None)
    assert calls["critic"] == 0
    assert algo.last_critic_update_applied is False

    algo.update_sac(None)
    assert calls["critic"] == 1
    assert algo.last_critic_update_applied is True


def test_formal_reward_window_draws_reward_average_and_episode_length(monkeypatch):
    trainer = object.__new__(Trainer)
    trainer.show_formal_reward_window = True
    trainer._formal_total_reward_history = []
    trainer._formal_reward_window_name = "Formal RL Total Reward"
    trainer._formal_reward_window_ready = False
    overlays = []

    class DisplayManager:
        def set_overlay_image(self, image):
            overlays.append(image)

    class Env:
        display_manager = DisplayManager()

    trainer.env = Env()
    calls = []

    def draw_curve(self, canvas, values, **kwargs):
        del self, canvas
        calls.append(
            {
                "values": values.tolist(),
                "label": kwargs["label"],
                "last_value": kwargs["last_value"],
                "y_axis_label": kwargs["y_axis_label"],
                "moving_average_label": kwargs["moving_average_label"],
            }
        )

    monkeypatch.setattr(Trainer, "_draw_episode_curve", draw_curve)

    trainer._update_formal_reward_window(100, reward_return=12.5, episode_length=88)

    assert trainer._formal_reward_window_ready is True
    assert len(overlays) == 1
    assert overlays[0].shape == (520, 920, 3)
    assert trainer._formal_total_reward_history == [(100, 12.5, 88.0)]
    assert calls == [
        {
            "values": [12.5],
            "label": "Total reward return",
            "last_value": 12.5,
            "y_axis_label": "Total reward return (reward)",
            "moving_average_label": "Moving average reward (20 episodes)",
        },
        {
            "values": [88.0],
            "label": "Episode length",
            "last_value": 88.0,
            "y_axis_label": "Episode length (env steps)",
            "moving_average_label": None,
        }
    ]


def test_formal_step_debug_rotates_legacy_header(tmp_path):
    path = tmp_path / "formal_step_debug.csv"
    path.write_text("formal_env_step\\n10832\\n", encoding="utf-8")

    trainer = object.__new__(Trainer)
    trainer.formal_step_debug_path = str(path)
    trainer._formal_step_debug_fields = ("formal_env_step", "actor_lr")
    trainer._runtime_event = lambda *args, **kwargs: None

    trainer._ensure_formal_step_debug_schema()

    backups = list(tmp_path.glob("formal_step_debug.csv.schema-*.bak"))
    assert backups
    assert not path.exists()


def test_formal_csv_rows_flush_in_batches(tmp_path):
    path = tmp_path / "formal_step_debug.csv"
    trainer = object.__new__(Trainer)
    trainer._csv_row_buffers = {}
    trainer._csv_buffer_flush_rows = 2

    trainer._append_csv_row(str(path), ("formal_env_step", "actor_lr"), {
        "formal_env_step": 4,
        "actor_lr": 0.1,
    })
    assert not path.exists()

    trainer._append_csv_row(str(path), ("formal_env_step", "actor_lr"), {
        "formal_env_step": 8,
        "actor_lr": 0.2,
    })
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert lines == ["formal_env_step,actor_lr", "4,0.1", "8,0.2"]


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
