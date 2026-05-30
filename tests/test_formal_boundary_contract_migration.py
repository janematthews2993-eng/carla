import pytest

from slac.trainer import FORMAL_RL_REWARD_COST_RUNTIME_OVERRIDE_CONTRACT_PATHS, Trainer


def _trainer_for_contract_migration():
    trainer = object.__new__(Trainer)
    trainer.training_phase = "formal_rl"
    trainer.training_contract_hash = "current"
    trainer.action_repeat = 4
    trainer._formal_contract_semantically_compatible = lambda contract: False
    trainer._validate_formal_env_model_snapshot = lambda payload, path: None
    return trainer


def test_boundary_checkpoint_contract_migration_rejects_exact_random_boundary(
    monkeypatch,
):
    trainer = _trainer_for_contract_migration()
    payload = {
        "phase": "formal_rl_training",
        "train_step": 250,
        "training_contract_hash": "old",
        "progress": {"formal_rl_env_step": 1000, "action_repeat": 4},
    }
    monkeypatch.setenv("SAFE_E2E_ALLOW_BOUNDARY_CONTRACT_MIGRATION", "1")
    monkeypatch.setenv("SAFE_E2E_RANDOM_BOUNDARY_ENV_STEPS", "1000")

    with pytest.raises(RuntimeError, match="Reward/cost contract mismatch"):
        trainer._validate_checkpoint_contract(payload, "checkpoint.pt")


def test_boundary_checkpoint_contract_migration_rejects_non_boundary(
    monkeypatch,
):
    trainer = _trainer_for_contract_migration()
    payload = {
        "phase": "formal_rl_training",
        "train_step": 1500,
        "training_contract_hash": "old",
        "progress": {"formal_rl_env_step": 6000, "action_repeat": 4},
    }
    monkeypatch.setenv("SAFE_E2E_ALLOW_BOUNDARY_CONTRACT_MIGRATION", "1")
    monkeypatch.setenv("SAFE_E2E_RANDOM_BOUNDARY_ENV_STEPS", "1000")

    with pytest.raises(RuntimeError, match="Reward/cost contract mismatch"):
        trainer._validate_checkpoint_contract(payload, "checkpoint.pt")


def test_formal_stuck_grace_is_allowed_runtime_contract_override():
    assert (
        "terminal.formal_no_progress_stuck.grace_steps"
        in FORMAL_RL_REWARD_COST_RUNTIME_OVERRIDE_CONTRACT_PATHS
    )


def test_formal_no_progress_stall_is_allowed_runtime_contract_override():
    assert (
        "reward.task_reward.no_progress_stall.formula"
        in FORMAL_RL_REWARD_COST_RUNTIME_OVERRIDE_CONTRACT_PATHS
    )
    assert (
        "reward.task_reward.no_progress_stall.weight"
        in FORMAL_RL_REWARD_COST_RUNTIME_OVERRIDE_CONTRACT_PATHS
    )
