import json
import os
from pathlib import Path

import pytest

import scripts.train_ego_rl_guardian as guardian


def _write_progress(run_dir: Path, env_step: int, phase: str = "formal_rl_training"):
    progress_dir = run_dir / "results"
    progress_dir.mkdir(parents=True, exist_ok=True)
    with (progress_dir / "progress.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "phase": phase,
                "formal_rl_env_step": env_step,
                "train_step": env_step // 4,
                "action_repeat": 4,
            },
            f,
        )


def _checkpoint_payload(env_step: int):
    return {
        "phase": "formal_rl_training",
        "train_step": env_step // 4,
        "replay_buffer_samples": 128,
        "progress": {
            "formal_rl_env_step": env_step,
            "train_env_step": env_step,
            "action_repeat": 4,
        },
    }


def _make_archive_run(root: Path, name: str, env_step: int, stamp: int):
    run_dir = root / "roundabout" / name
    checkpoint = (
        run_dir
        / "checkpoints"
        / "archive"
        / f"formal_rl_training_step_{env_step:08d}.pt"
    )
    replay = (
        run_dir
        / "replay_buffer"
        / "archive"
        / f"formal_rl_training_step_{env_step:08d}.pt"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    replay.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(f"checkpoint-{name}", encoding="utf-8")
    replay.write_text(f"replay-{name}", encoding="utf-8")
    os.utime(checkpoint, (stamp, stamp))
    os.utime(replay, (stamp, stamp))
    _write_progress(run_dir, env_step)
    return run_dir, checkpoint, replay


def test_select_next_run_resumes_latest_unfinished_checkpoint(tmp_path):
    output_root = tmp_path / "training_runs"
    run_dir = output_root / "roundabout" / "active-formal-20260529-010000"
    checkpoint = run_dir / "checkpoints" / "latest.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text("checkpoint", encoding="utf-8")
    _write_progress(run_dir, 12000)

    run_name, start_mode = guardian._select_next_run(
        output_root,
        "active",
        300000,
        restart_from_random_boundary=False,
        random_boundary_env_steps=1000,
    )

    assert run_name == "active-formal-20260529-010000"
    assert start_mode == "resume_latest"


def test_select_next_run_uses_checkpoint_step_when_progress_lags(monkeypatch, tmp_path):
    output_root = tmp_path / "training_runs"
    older = output_root / "roundabout" / "active-formal-20260529-010000"
    newer_bad_restart = output_root / "roundabout" / "active-formal-20260529-020000"
    older_checkpoint = older / "checkpoints" / "latest.pt"
    newer_checkpoint = newer_bad_restart / "checkpoints" / "latest.pt"
    older_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    newer_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    older_checkpoint.write_text("checkpoint", encoding="utf-8")
    newer_checkpoint.write_text("checkpoint", encoding="utf-8")
    _write_progress(older, 100)
    _write_progress(newer_bad_restart, 28)
    payloads = {
        older_checkpoint: _checkpoint_payload(10588),
        newer_checkpoint: _checkpoint_payload(28),
    }
    monkeypatch.setattr(
        guardian,
        "_load_checkpoint_payload",
        lambda path: payloads[Path(path)],
    )

    run_name, start_mode = guardian._select_next_run(
        output_root,
        "active",
        300000,
        restart_from_random_boundary=False,
        random_boundary_env_steps=1000,
    )

    assert run_name == "active-formal-20260529-010000"
    assert start_mode == "resume_latest"


def test_select_next_run_fresh_start_ignores_latest_unfinished_checkpoint(tmp_path):
    output_root = tmp_path / "training_runs"
    run_dir = output_root / "roundabout" / "active-formal-20260529-010000"
    checkpoint = run_dir / "checkpoints" / "latest.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text("checkpoint", encoding="utf-8")
    _write_progress(run_dir, 12000)

    run_name, start_mode = guardian._select_next_run(
        output_root,
        "active",
        300000,
        restart_from_random_boundary=False,
        random_boundary_env_steps=1000,
        fresh_start=True,
    )

    assert run_name == "active"
    assert start_mode == "restart_formal_rl"


def test_carla_actor_registry_traceback_is_recoverable(tmp_path):
    log_path = tmp_path / "attempt.log"
    log_path.write_text(
        "\n".join(
            [
                "Traceback (most recent call last):",
                "what(): Responding error from function set_actor_simulate_physics:",
                "Actor could not be found in the registry.",
            ]
        ),
        encoding="utf-8",
    )

    assert guardian._is_recoverable(1, log_path)


def test_random_boundary_materialization_is_disabled(monkeypatch, tmp_path):
    output_root = tmp_path / "training_runs"
    _, too_new_checkpoint, _ = _make_archive_run(
        output_root,
        "active-too-new",
        20000,
        300,
    )
    _, old_boundary_checkpoint, _ = _make_archive_run(
        output_root,
        "active-boundary-old",
        1000,
        100,
    )
    _, newest_boundary_checkpoint, _ = _make_archive_run(
        output_root,
        "active-boundary-new",
        1000,
        200,
    )
    payloads = {
        too_new_checkpoint: _checkpoint_payload(20000),
        old_boundary_checkpoint: _checkpoint_payload(1000),
        newest_boundary_checkpoint: _checkpoint_payload(1000),
    }
    monkeypatch.setattr(
        guardian,
        "_load_checkpoint_payload",
        lambda path: payloads[Path(path)],
    )

    with pytest.raises(RuntimeError, match="Random-boundary formal RL resume is disabled"):
        guardian._select_next_run(
            output_root,
            "active",
            300000,
            restart_from_random_boundary=True,
            random_boundary_env_steps=1000,
        )


def test_random_boundary_existing_target_is_disabled(
    monkeypatch,
    tmp_path,
):
    output_root = tmp_path / "training_runs"
    target = output_root / "roundabout" / "active-from-random-1000"
    (target / "checkpoints").mkdir(parents=True)
    (target / "checkpoints" / "latest.pt").write_text("existing", encoding="utf-8")
    _write_progress(target, 12000)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("boundary source search should not run after materialization")

    monkeypatch.setattr(guardian, "_find_random_boundary_checkpoint", fail_if_called)

    with pytest.raises(RuntimeError, match="Random-boundary formal RL resume is disabled"):
        guardian._select_next_run(
            output_root,
            "active",
            300000,
            restart_from_random_boundary=True,
            random_boundary_env_steps=1000,
        )
    assert (target / "checkpoints" / "latest.pt").read_text(
        encoding="utf-8"
    ) == "existing"


def test_contract_mismatch_archives_existing_boundary_target(tmp_path):
    output_root = tmp_path / "training_runs"
    target = output_root / "roundabout" / "active-from-random-1000"
    (target / "checkpoints").mkdir(parents=True)
    (target / "checkpoints" / "latest.pt").write_text("existing", encoding="utf-8")

    archived = guardian._archive_boundary_target_for_contract_mismatch(
        output_root,
        "active",
        1000,
    )

    assert archived is not None
    assert archived.name.startswith("active-from-random-1000-contract-mismatch-")
    assert not target.exists()
    assert (archived / "checkpoints" / "latest.pt").read_text(
        encoding="utf-8"
    ) == "existing"
    marker = json.loads(
        (archived / "contract_mismatch_archive.json").read_text(encoding="utf-8")
    )
    assert marker["reason"] == guardian.CONTRACT_MISMATCH_MARKER


def test_carla_reset_traceback_is_recoverable(tmp_path):
    log_path = tmp_path / "attempt.log"
    log_path.write_text(
        "\n".join(
            [
                "Traceback (most recent call last):",
                "RuntimeError: CARLA reset traffic-manager setup timed out "
                "(attempt 3/3): rpc::timeout",
                "RuntimeError: Formal RL reset failed after terminal episode; "
                "diagnostics were attached to the last episode summary.",
            ]
        ),
        encoding="utf-8",
    )

    assert guardian._is_recoverable(1, log_path) is True


def test_entry_guard_traceback_stays_non_recoverable(tmp_path):
    log_path = tmp_path / "attempt.log"
    log_path.write_text(
        "\n".join(
            [
                "Traceback (most recent call last):",
                "FORMAL_RL_ENTRY_GUARD=FAIL",
            ]
        ),
        encoding="utf-8",
    )

    assert guardian._is_recoverable(1, log_path) is False
