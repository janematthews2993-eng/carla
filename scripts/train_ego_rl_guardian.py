#!/usr/bin/env python3
"""Run formal ego RL and resume after recoverable CARLA failures."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "train_ego_rl.py"
ENV_PYTHON = Path("/home/li/桌面/safe_e2e_env/bin/python")
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "training_runs"
DEFAULT_RUN_NAME = "active"
DEFAULT_SCENARIO = "roundabout"
DEFAULT_TARGET_STEPS = 300000
CARLA_PORTS = (2000, 2001, 8000)
RECOVERABLE_MARKERS = (
    "carla",
    "timeout",
    "time-out",
    "timed out",
    "waiting for the simulator",
    "killed",
    "localhost:2000",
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


def _is_complete(run_dir: Path, target_steps: int) -> bool:
    progress = _load_progress(run_dir)
    return (
        progress is not None
        and progress.get("phase") == "formal_rl_training_complete"
        and _progress_env_step(progress) >= int(target_steps)
    )


def _latest_unfinished_run(output_root: Path, run_prefix: str, target_steps: int) -> str | None:
    scenario_root = output_root / DEFAULT_SCENARIO
    if not scenario_root.is_dir():
        return None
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
        if not _is_formal_progress(progress):
            continue
        progress_step = _progress_env_step(progress)
        if progress_step >= int(target_steps):
            continue
        candidates.append((progress_step, checkpoint.stat().st_mtime, run_dir.name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


def _latest_completed_run(output_root: Path, run_prefix: str, target_steps: int) -> str | None:
    scenario_root = output_root / DEFAULT_SCENARIO
    if not scenario_root.is_dir():
        return None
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
            and _progress_env_step(progress) >= int(target_steps)
        ):
            candidates.append(((run_dir / "results" / "progress.json").stat().st_mtime, run_dir.name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _latest_run_dir(output_root: Path, run_name: str) -> Path:
    return output_root / DEFAULT_SCENARIO / run_name


def _tail_text(path: Path, max_bytes: int = 20000) -> str:
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode("utf-8", errors="replace").lower()
    except OSError:
        return ""


def _is_recoverable(returncode: int, log_path: Path) -> bool:
    if returncode == 0:
        return True
    text = _tail_text(log_path)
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
    args = parser.parse_args(argv)

    if not ENV_PYTHON.is_file():
        raise FileNotFoundError(f"training python not found: {ENV_PYTHON}")

    env = _base_env()
    guardian_log_dir = args.output_root / "guardian_logs"
    attempt = 0

    preflight_log = guardian_log_dir / f"preflight-{time.strftime('%Y%m%d-%H%M%S')}.log"
    preflight_cmd = [str(ENV_PYTHON), str(TRAIN_SCRIPT), "--formal-rl-preflight"]
    preflight_code = _run_streamed(preflight_cmd, preflight_log, env)
    if preflight_code != 0:
        return preflight_code

    while True:
        completed_run = _latest_completed_run(
            args.output_root,
            args.run_name,
            args.target_steps,
        )
        if completed_run:
            run_dir = _latest_run_dir(args.output_root, completed_run)
            print(f"FORMAL_RL_GUARDIAN=COMPLETE run={run_dir}")
            return 0

        run_name = _latest_unfinished_run(args.output_root, args.run_name, args.target_steps)
        start_mode = "resume_latest" if run_name else "restart_formal_rl"
        run_name = run_name or args.run_name
        run_dir = _latest_run_dir(args.output_root, run_name)

        attempt += 1
        log_path = guardian_log_dir / (
            f"attempt-{attempt:03d}-{run_name}-{time.strftime('%Y%m%d-%H%M%S')}.log"
        )
        code = _run_streamed(_train_command(run_name, start_mode), log_path, env)
        completed_run = _latest_completed_run(
            args.output_root,
            args.run_name,
            args.target_steps,
        )
        if completed_run:
            run_dir = _latest_run_dir(args.output_root, completed_run)
            print(f"FORMAL_RL_GUARDIAN=COMPLETE run={run_dir}")
            return 0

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
