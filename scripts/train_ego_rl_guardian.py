#!/usr/bin/env python3
"""Run formal ego RL and resume after recoverable CARLA failures."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TRAIN_SCRIPT = PROJECT_ROOT / "train_ego_rl.py"
ENV_PYTHON = Path("/home/li/桌面/safe_e2e_env/bin/python")
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "training_runs"
DEFAULT_RUN_NAME = "active"
DEFAULT_SCENARIO = "roundabout"
DEFAULT_TARGET_STEPS = 300000
CARLA_PORTS = (2000, 2001, 8000)
RECOVERABLE_MARKERS = (
    "timeout",
    "time-out",
    "timed out",
    "waiting for the simulator",
    "killed",
    "localhost:2000",
)
FORCE_RECOVERABLE_MARKERS = (
    "formal rl reset failed after terminal episode",
    "carla reset traffic-manager setup timed out",
    "carla reset traffic-manager timeout",
    "rpc::timeout",
    "set_actor_simulate_physics",
    "actor could not be found in the registry",
)
CONTRACT_MISMATCH_MARKER = "reward/cost contract mismatch"
NON_RECOVERABLE_MARKERS = (
    "formal rl environment model semantic contract mismatch",
    "formal_rl_entry_guard=fail",
    "traceback (most recent call last)",
)


def _load_progress(run_dir: Path) -> dict | None:
    progress_path = run_dir / "results" / "progress.json"
    try:
        with progress_path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _progress_env_step(progress: dict | None) -> int:
    if not progress:
        return 0
    if "formal_rl_env_step" in progress:
        return int(progress["formal_rl_env_step"])
    if "train_env_step" in progress:
        return int(progress["train_env_step"])
    return int(progress.get("train_step", 0)) * int(progress.get("action_repeat", 1))


def _is_formal_progress(progress: dict | None) -> bool:
    phase = str((progress or {}).get("phase", ""))
    return "formal" in phase or "rl" in phase


def _current_envmodel_contract_hash() -> str | None:
    try:
        import envparameter as envcfg  # noqa: PLC0415

        metadata_path = Path(envcfg.USER_ENV_MODEL_DIR) / "metadata.json"
        with metadata_path.open(encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, RuntimeError, json.JSONDecodeError):
        return None
    contract_hash = metadata.get("training_contract_hash")
    return str(contract_hash) if contract_hash else None


def _run_contract_hash(run_dir: Path, progress: dict | None) -> str | None:
    if progress:
        progress_hash = progress.get("training_contract_hash")
        if progress_hash:
            return str(progress_hash)
    contract_path = run_dir / "reward_cost_contract.json"
    try:
        with contract_path.open(encoding="utf-8") as f:
            contract = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    contract_hash = contract.get("sha256")
    return str(contract_hash) if contract_hash else None


def _run_matches_current_contract(
    run_dir: Path,
    progress: dict | None,
    current_contract_hash: str | None,
) -> bool:
    if not current_contract_hash:
        return True
    return _run_contract_hash(run_dir, progress) == current_contract_hash


def _contract_filter_hash_for_output_root(output_root: Path) -> str | None:
    try:
        if output_root.resolve() != DEFAULT_OUTPUT_ROOT.resolve():
            return None
    except OSError:
        return None
    return _current_envmodel_contract_hash()


def _is_complete(run_dir: Path, target_steps: int) -> bool:
    progress = _load_progress(run_dir)
    return (
        progress is not None
        and progress.get("phase") == "formal_rl_training_complete"
        and _progress_env_step(progress) >= int(target_steps)
    )


def _latest_checkpoint_state(checkpoint: Path) -> tuple[bool, int] | None:
    try:
        payload = _load_checkpoint_payload(checkpoint)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    phase = str(payload.get("phase", ""))
    progress = payload.get("progress", {})
    if not phase and isinstance(progress, dict):
        phase = str(progress.get("phase", ""))
    is_formal = "formal" in phase or "rl" in phase
    return is_formal, _checkpoint_env_step(payload)


def _latest_unfinished_run(output_root: Path, run_prefix: str, target_steps: int) -> str | None:
    scenario_root = output_root / DEFAULT_SCENARIO
    if not scenario_root.is_dir():
        return None
    current_contract_hash = _contract_filter_hash_for_output_root(output_root)
    candidates: list[tuple[int, float, str]] = []
    for run_dir in scenario_root.iterdir():
        if not run_dir.is_dir():
            continue
        if run_dir.name != run_prefix and not run_dir.name.startswith(f"{run_prefix}-"):
            continue
        checkpoint = run_dir / "checkpoints" / "latest.pt"
        if not checkpoint.exists():
            continue
        progress = _load_progress(run_dir)
        checkpoint_state = _latest_checkpoint_state(checkpoint)
        checkpoint_is_formal = bool(checkpoint_state and checkpoint_state[0])
        if not _is_formal_progress(progress) and not checkpoint_is_formal:
            continue
        if not _run_matches_current_contract(run_dir, progress, current_contract_hash):
            continue
        progress_step = _progress_env_step(progress)
        checkpoint_step = int(checkpoint_state[1]) if checkpoint_state else 0
        env_step = max(progress_step, checkpoint_step)
        if env_step >= int(target_steps):
            continue
        candidates.append((env_step, checkpoint.stat().st_mtime, run_dir.name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


def _latest_completed_run(output_root: Path, run_prefix: str, target_steps: int) -> str | None:
    scenario_root = output_root / DEFAULT_SCENARIO
    if not scenario_root.is_dir():
        return None
    current_contract_hash = _contract_filter_hash_for_output_root(output_root)
    candidates: list[tuple[float, str]] = []
    for run_dir in scenario_root.iterdir():
        if not run_dir.is_dir():
            continue
        if run_dir.name != run_prefix and not run_dir.name.startswith(f"{run_prefix}-"):
            continue
        progress = _load_progress(run_dir)
        if (
            progress is not None
            and progress.get("phase") == "formal_rl_training_complete"
            and _run_matches_current_contract(run_dir, progress, current_contract_hash)
            and _progress_env_step(progress) >= int(target_steps)
        ):
            candidates.append(((run_dir / "results" / "progress.json").stat().st_mtime, run_dir.name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _latest_run_dir(output_root: Path, run_name: str) -> Path:
    return output_root / DEFAULT_SCENARIO / run_name


def _boundary_run_name(run_name: str, boundary_env_steps: int) -> str:
    return f"{run_name}-from-random-{int(boundary_env_steps)}"


def _run_name_matches_prefix(run_name: str, run_prefix: str) -> bool:
    return run_name == run_prefix or run_name.startswith(f"{run_prefix}-")


def _checkpoint_env_step(payload: dict) -> int:
    progress = payload.get("progress", {}) if isinstance(payload, dict) else {}
    if isinstance(progress, dict):
        if "formal_rl_env_step" in progress:
            return int(progress["formal_rl_env_step"])
        if "train_env_step" in progress:
            return int(progress["train_env_step"])
        action_repeat = int(progress.get("action_repeat", 1))
    else:
        action_repeat = 1
    return int(payload.get("train_step", 0)) * action_repeat


def _checkpoint_replay_samples(payload: dict) -> int:
    try:
        return int(payload.get("replay_buffer_samples", 0))
    except (TypeError, ValueError):
        return 0


def _load_checkpoint_payload(path: Path) -> dict:
    import torch  # noqa: PLC0415

    try:
        return torch.load(path, map_location="cpu", weights_only=False)  # noqa: S614
    except TypeError:
        return torch.load(path, map_location="cpu")  # noqa: S614


def _candidate_checkpoint_paths(run_dir: Path, boundary_env_steps: int) -> list[Path]:
    boundary_name = f"formal_rl_training_step_{int(boundary_env_steps):08d}.pt"
    paths: list[Path] = []
    latest = run_dir / "checkpoints" / "latest.pt"
    progress = _load_progress(run_dir)
    if latest.exists() and _progress_env_step(progress) == int(boundary_env_steps):
        paths.append(latest)
    archive = run_dir / "checkpoints" / "archive" / boundary_name
    if archive.exists():
        paths.append(archive)
    return paths


def _matching_replay_buffer_path(run_dir: Path, checkpoint_path: Path) -> Path:
    if checkpoint_path.name == "latest.pt":
        return run_dir / "replay_buffer" / "latest.pt"
    return run_dir / "replay_buffer" / "archive" / checkpoint_path.name


def _find_random_boundary_checkpoint(
    output_root: Path,
    run_prefix: str,
    boundary_env_steps: int,
    target_run_name: str,
) -> tuple[Path, Path, Path, dict]:
    scenario_root = output_root / DEFAULT_SCENARIO
    if not scenario_root.is_dir():
        raise FileNotFoundError(f"training scenario root not found: {scenario_root}")

    candidates: list[tuple[float, Path, Path, Path, dict]] = []
    for run_dir in scenario_root.iterdir():
        if not run_dir.is_dir() or run_dir.name == target_run_name:
            continue
        if not _run_name_matches_prefix(run_dir.name, run_prefix):
            continue
        for checkpoint_path in _candidate_checkpoint_paths(
            run_dir,
            boundary_env_steps,
        ):
            replay_path = _matching_replay_buffer_path(run_dir, checkpoint_path)
            if not replay_path.exists():
                continue
            payload = _load_checkpoint_payload(checkpoint_path)
            if not isinstance(payload, dict):
                continue
            if "formal" not in str(payload.get("phase", "")):
                continue
            if _checkpoint_env_step(payload) != int(boundary_env_steps):
                continue
            if _checkpoint_replay_samples(payload) <= 0:
                continue
            score = max(checkpoint_path.stat().st_mtime, replay_path.stat().st_mtime)
            candidates.append((score, run_dir, checkpoint_path, replay_path, payload))

    if not candidates:
        raise RuntimeError(
            "No verified formal RL random-boundary checkpoint was found: "
            f"run_prefix={run_prefix} boundary_env_steps={boundary_env_steps}"
        )
    candidates.sort(reverse=True, key=lambda item: item[0])
    _, run_dir, checkpoint_path, replay_path, payload = candidates[0]
    return run_dir, checkpoint_path, replay_path, payload


def _materialize_random_boundary_run(
    output_root: Path,
    run_prefix: str,
    boundary_env_steps: int,
) -> str:
    target_run_name = _boundary_run_name(run_prefix, boundary_env_steps)
    target_run_dir = _latest_run_dir(output_root, target_run_name)
    target_checkpoint = target_run_dir / "checkpoints" / "latest.pt"
    if target_checkpoint.exists():
        return target_run_name

    source_run_dir, source_checkpoint, source_replay, payload = (
        _find_random_boundary_checkpoint(
            output_root,
            run_prefix,
            boundary_env_steps,
            target_run_name,
        )
    )
    target_replay = target_run_dir / "replay_buffer" / "latest.pt"
    target_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    target_replay.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_checkpoint, target_checkpoint)
    shutil.copy2(source_replay, target_replay)
    boundary_start = {
        "version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "target_run_name": target_run_name,
        "boundary_env_steps": int(boundary_env_steps),
        "source_run_dir": str(source_run_dir),
        "source_checkpoint": str(source_checkpoint),
        "source_replay_buffer": str(source_replay),
        "source_phase": str(payload.get("phase", "")),
        "source_train_step": int(payload.get("train_step", 0)),
        "source_formal_rl_env_step": _checkpoint_env_step(payload),
        "source_replay_buffer_samples": _checkpoint_replay_samples(payload),
    }
    with (target_run_dir / "boundary_start.json").open("w", encoding="utf-8") as f:
        json.dump(boundary_start, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    print(
        "FORMAL_RL_BOUNDARY_RUN=READY "
        f"run={target_run_dir} boundary_env_steps={int(boundary_env_steps)} "
        f"source_checkpoint={source_checkpoint}"
    )
    return target_run_name


def _select_next_run(
    output_root: Path,
    run_prefix: str,
    target_steps: int,
    restart_from_random_boundary: bool,
    random_boundary_env_steps: int,
    fresh_start: bool = False,
) -> tuple[str, str]:
    if restart_from_random_boundary:
        raise RuntimeError(
            "Random-boundary formal RL resume is disabled because it can reuse "
            "old replay/checkpoints under a new reward-cost contract. Retrain "
            "envmodel, then start formal RL with --training-start-mode restart_formal_rl."
        )

    if fresh_start:
        return run_prefix, "restart_formal_rl"

    run_name = _latest_unfinished_run(output_root, run_prefix, target_steps)
    return run_name or run_prefix, "resume_latest" if run_name else "restart_formal_rl"


def _tail_text(path: Path, max_bytes: int = 20000) -> str:
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode("utf-8", errors="replace").lower()
    except OSError:
        return ""


def _is_contract_mismatch(log_path: Path) -> bool:
    return CONTRACT_MISMATCH_MARKER in _tail_text(log_path)


def _archive_boundary_target_for_contract_mismatch(
    output_root: Path,
    run_prefix: str,
    boundary_env_steps: int,
) -> Path | None:
    target_run_name = _boundary_run_name(run_prefix, boundary_env_steps)
    target_run_dir = _latest_run_dir(output_root, target_run_name)
    if not target_run_dir.exists():
        return None

    scenario_root = output_root / DEFAULT_SCENARIO
    stamp = time.strftime("%Y%m%d-%H%M%S")
    archive_dir = scenario_root / f"{target_run_name}-contract-mismatch-{stamp}"
    suffix = 1
    while archive_dir.exists():
        suffix += 1
        archive_dir = scenario_root / (
            f"{target_run_name}-contract-mismatch-{stamp}-{suffix}"
        )
    target_run_dir.rename(archive_dir)
    record = {
        "version": 1,
        "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "reason": CONTRACT_MISMATCH_MARKER,
        "source_run_name": target_run_name,
        "boundary_env_steps": int(boundary_env_steps),
    }
    with (archive_dir / "contract_mismatch_archive.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(record, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    print(
        "FORMAL_RL_BOUNDARY_RUN=ARCHIVED_CONTRACT_MISMATCH "
        f"old_run={archive_dir}"
    )
    return archive_dir


def _is_recoverable(returncode: int, log_path: Path) -> bool:
    if returncode == 0:
        return True
    text = _tail_text(log_path)
    if any(marker in text for marker in FORCE_RECOVERABLE_MARKERS):
        return True
    if any(marker in text for marker in NON_RECOVERABLE_MARKERS):
        return False
    return any(marker in text for marker in RECOVERABLE_MARKERS)


def _cleanup_carla() -> None:
    sys.path.insert(0, str(PROJECT_ROOT))
    import envparameter as envcfg  # noqa: PLC0415
    from carla_server import (  # noqa: PLC0415
        _kill_carla_root_processes,
        _kill_port_owners,
        _wait_ports_closed,
    )

    _kill_carla_root_processes(envcfg.USER_CARLA_ROOT, timeout=10)
    _kill_port_owners(*CARLA_PORTS)
    _wait_ports_closed("127.0.0.1", CARLA_PORTS, timeout=10)


def _base_env() -> dict:
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    env["SAFE_E2E_EXPECT_ENTRYPOINT"] = "train_ego_rl.py"
    env["SAFE_E2E_EXPECT_PHASE"] = "formal_rl"
    return env


def _run_streamed(cmd: list[str], log_path: Path, env: dict) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"\nCOMMAND: {' '.join(cmd)}\n")
        proc = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        return proc.wait()


def _train_command(run_name: str, start_mode: str) -> list[str]:
    cmd = [
        str(ENV_PYTHON),
        str(TRAIN_SCRIPT),
        "--run-name",
        run_name,
        "--training-start-mode",
        start_mode,
    ]
    if start_mode == "resume_latest":
        cmd.append("--resume-training")
    else:
        cmd.append("--no-resume-training")
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-steps", type=int, default=DEFAULT_TARGET_STEPS)
    parser.add_argument("--run-name", type=str, default=DEFAULT_RUN_NAME)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--max-restarts", type=int, default=0)
    parser.add_argument("--restart-sleep", type=float, default=5.0)
    parser.add_argument(
        "--fresh-start",
        action="store_true",
        help=(
            "Ignore existing unfinished formal RL checkpoints and retry by "
            "starting formal RL from step 0."
        ),
    )
    parser.add_argument(
        "--restart-from-random-boundary",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--random-boundary-env-steps", type=int, default=1000)
    args = parser.parse_args(argv)

    if not ENV_PYTHON.is_file():
        raise FileNotFoundError(f"training python not found: {ENV_PYTHON}")

    env = _base_env()
    if args.restart_from_random_boundary:
        raise RuntimeError(
            "--restart-from-random-boundary is disabled; restart formal RL only "
            "from a freshly retrained envmodel."
        )
    guardian_log_dir = args.output_root / "guardian_logs"
    attempt = 0

    preflight_log = guardian_log_dir / f"preflight-{time.strftime('%Y%m%d-%H%M%S')}.log"
    preflight_cmd = [str(ENV_PYTHON), str(TRAIN_SCRIPT), "--formal-rl-preflight"]
    preflight_code = _run_streamed(preflight_cmd, preflight_log, env)
    if preflight_code != 0:
        return preflight_code

    fresh_start_next = bool(args.fresh_start)
    while True:
        completion_prefix = (
            _boundary_run_name(args.run_name, args.random_boundary_env_steps)
            if args.restart_from_random_boundary
            else args.run_name
        )
        if not fresh_start_next:
            completed_run = _latest_completed_run(
                args.output_root,
                completion_prefix,
                args.target_steps,
            )
            if completed_run:
                run_dir = _latest_run_dir(args.output_root, completed_run)
                print(f"FORMAL_RL_GUARDIAN=COMPLETE run={run_dir}")
                return 0

        run_name, start_mode = _select_next_run(
            args.output_root,
            args.run_name,
            args.target_steps,
            args.restart_from_random_boundary,
            args.random_boundary_env_steps,
            fresh_start=fresh_start_next,
        )
        fresh_start_next = False
        run_dir = _latest_run_dir(args.output_root, run_name)

        attempt += 1
        log_path = guardian_log_dir / (
            f"attempt-{attempt:03d}-{run_name}-{time.strftime('%Y%m%d-%H%M%S')}.log"
        )
        code = _run_streamed(_train_command(run_name, start_mode), log_path, env)
        completed_run = _latest_completed_run(
            args.output_root,
            completion_prefix,
            args.target_steps,
        )
        if completed_run:
            run_dir = _latest_run_dir(args.output_root, completed_run)
            print(f"FORMAL_RL_GUARDIAN=COMPLETE run={run_dir}")
            return 0

        if args.restart_from_random_boundary and _is_contract_mismatch(log_path):
            _archive_boundary_target_for_contract_mismatch(
                args.output_root,
                args.run_name,
                args.random_boundary_env_steps,
            )
            _cleanup_carla()
            time.sleep(max(0.0, float(args.restart_sleep)))
            continue

        if args.max_restarts > 0 and attempt >= args.max_restarts:
            print(f"FORMAL_RL_GUARDIAN=STOP max_restarts={args.max_restarts}")
            return code or 1
        if not _is_recoverable(code, log_path):
            print(f"FORMAL_RL_GUARDIAN=STOP non_recoverable log={log_path}")
            return code or 1

        print(f"FORMAL_RL_GUARDIAN=RECOVER code={code} log={log_path}")
        _cleanup_carla()
        time.sleep(max(0.0, float(args.restart_sleep)))


if __name__ == "__main__":
    raise SystemExit(main())
