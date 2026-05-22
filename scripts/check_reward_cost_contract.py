#!/usr/bin/env python
# ruff: noqa: E402
import os
import sys
import tempfile

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from slac.trainer import Trainer
import envparameter as envcfg


class _DummyWriter:
    def add_text(self, *args, **kwargs):
        pass


def _contract(speed_mps):
    trainer = Trainer.__new__(Trainer)
    payload = {
        "schema_version": 1,
        "environment": {
            "cost": {
                "fast": {
                    "desired_speed_mps": float(speed_mps),
                    "value": 10.0,
                }
            },
            "reward": {
                "step": -0.1,
                "waypoint_update": 1.0,
            },
        },
    }
    payload["sha256"] = trainer._contract_hash(payload)
    return payload


def _trainer(contract, root):
    trainer = Trainer.__new__(Trainer)
    trainer.training_contract = contract
    trainer.training_contract_hash = trainer._validated_contract_hash(contract)
    trainer.training_contract_path = os.path.join(root, "reward_cost_contract.json")
    trainer.training_context_path = os.path.join(root, "training_context.json")
    trainer.training_context_diff_path = os.path.join(root, "training_context_resume_diff.json")
    trainer.training_context = {}
    trainer.writer = _DummyWriter()
    return trainer


def _expect_runtime_error(fn, text):
    try:
        fn()
    except RuntimeError as exc:
        if text not in str(exc):
            raise AssertionError(f"unexpected RuntimeError: {exc}") from exc
        return
    raise AssertionError("expected RuntimeError")


def main():
    base = _contract(envcfg.USER_FORMAL_RL_COST_DESIRED_SPEED_MPS)
    same = {
        "environment": base["environment"],
        "schema_version": 1,
        "sha256": base["sha256"],
    }
    trainer = Trainer.__new__(Trainer)
    assert trainer._validated_contract_hash(same) == base["sha256"]

    with tempfile.TemporaryDirectory() as tmpdir:
        current = _trainer(_contract(envcfg.USER_FORMAL_RL_EGO_TARGET_SPEED_MPS), tmpdir)
        current._atomic_json_save(base, current.training_contract_path)
        _expect_runtime_error(
            current._validate_existing_training_contract_file,
            "Reward/cost contract mismatch",
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        current = _trainer(base, tmpdir)
        _expect_runtime_error(
            lambda: current._validate_checkpoint_contract({"phase": "formal_rl_training"}, "legacy.pt"),
            "no reward/cost contract snapshot",
        )

    print("reward/cost contract checks passed")


if __name__ == "__main__":
    main()
