import csv
import json
from pathlib import Path

import pytest

from scripts import analyze_formal_rl_metrics as metrics


def _write_run(tmp_path: Path, name: str, stdout_text: str, rewards: dict[int, float]):
    run_dir = tmp_path / name
    results = run_dir / "results"
    results.mkdir(parents=True)
    path = results / "formal_step_debug.csv"
    fields = (
        "formal_env_step",
        "episode_index",
        "episode_step",
        "terminal",
        "terminal_reason",
        "total_reward",
        "route_progress",
        "lateral_distance",
        "yaw_error",
        "speed_mps",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        step = 0
        for episode, reward in sorted(rewards.items()):
            for episode_step in (1, 2):
                step += 2
                writer.writerow(
                    {
                        "formal_env_step": step,
                        "episode_index": episode,
                        "episode_step": episode_step,
                        "terminal": "False",
                        "terminal_reason": "",
                        "total_reward": reward / 2.0,
                        "route_progress": episode * 10 + episode_step,
                        "lateral_distance": "0.5",
                        "yaw_error": "0.1",
                        "speed_mps": "3.0",
                    }
                )
    stdout_log = tmp_path / f"{name}.log"
    stdout_log.write_text(stdout_text, encoding="utf-8")
    return run_dir, stdout_log


def test_analyze_run_parses_stdout_events_and_success_steps(tmp_path):
    run_dir, stdout_log = _write_run(
        tmp_path,
        "candidate",
        "\n".join(
            [
                "Get destination! Episode 1 cost 10 steps in route .",
                "Collision happened! Episode 2 cost 6 steps .",
                "Time out! Episode 3 cost 20 steps .",
            ]
        ),
        {1: 30.0, 2: -5.0, 3: 12.0},
    )

    result = metrics.analyze_run(run_dir, stdout_log, window=2)

    assert result["terminal_episode_count"] == 3
    assert result["counts"] == {"success": 1, "collision": 1, "timeout": 1}
    assert result["windows"][0]["reward_mean"] == pytest.approx(12.5)
    assert result["last"]["100"]["success_length_median"] == pytest.approx(10.0)
    assert result["last"]["100"]["collision_rate"] == pytest.approx(1 / 3)


def test_compare_reports_baseline_deltas(tmp_path):
    current_dir, current_stdout = _write_run(
        tmp_path,
        "current",
        "\n".join(
            [
                "Get destination! Episode 1 cost 8 steps in route .",
                "Get destination! Episode 2 cost 9 steps in route .",
            ]
        ),
        {1: 40.0, 2: 42.0},
    )
    baseline_dir, baseline_stdout = _write_run(
        tmp_path,
        "baseline",
        "\n".join(
            [
                "Get destination! Episode 1 cost 12 steps in route .",
                "Collision happened! Episode 2 cost 5 steps .",
            ]
        ),
        {1: 30.0, 2: -10.0},
    )
    current = metrics.analyze_run(current_dir, current_stdout)
    baseline = metrics.analyze_run(baseline_dir, baseline_stdout)

    diff = metrics._compare(current, baseline)

    assert diff["last100_success_rate_delta"] == pytest.approx(0.5)
    assert diff["last100_collision_rate_delta"] == pytest.approx(-0.5)
    assert diff["success_median_length_delta"] == pytest.approx(-3.5)


def test_latest_matching_runs_filter_contract_hash(tmp_path):
    envmodel = tmp_path / "envmodel"
    envmodel.mkdir()
    (envmodel / "metadata.json").write_text(
        json.dumps({"training_contract_hash": "current"}),
        encoding="utf-8",
    )
    current_dir, current_stdout = _write_run(
        tmp_path,
        "active-formal-20260605-010002",
        "\n".join(
            [
                "Get destination! Episode 1 cost 20 steps in route .",
                "Collision happened! Episode 2 cost 5 steps .",
            ]
        ),
        {1: 20.0, 2: -10.0},
    )
    stale_dir, _ = _write_run(
        tmp_path,
        "active-formal-20260605-020002",
        "Get destination! Episode 1 cost 10 steps in route .",
        {1: 30.0},
    )
    runs_root = tmp_path / "training_runs" / "roundabout"
    stdout_root = tmp_path / "training_runs"
    stdout_root.mkdir(exist_ok=True)
    target_current = runs_root / current_dir.name
    target_stale = runs_root / stale_dir.name
    target_current.parent.mkdir(parents=True)
    current_dir.rename(target_current)
    stale_dir.rename(target_stale)
    (target_current / "training_context.json").write_text(
        json.dumps({"algorithm_learning": {"train_steps_per_iter": 2}}),
        encoding="utf-8",
    )
    (target_stale / "training_context.json").write_text("{}", encoding="utf-8")
    for run_dir, contract_hash in ((target_current, "current"), (target_stale, "old")):
        (run_dir / "results" / "progress.json").write_text(
            json.dumps({"training_contract_hash": contract_hash}),
            encoding="utf-8",
        )
    current_stdout.rename(stdout_root / "formal_rl_stdout_20260605-010000.log")

    result = metrics.analyze_latest_matching_runs(tmp_path, max_runs=5)

    assert result["matched_run_count"] == 1
    assert result["runs"][0]["run_dir"].endswith("active-formal-20260605-010002")
    assert result["runs"][0]["counts"] == {"success": 1, "collision": 1}


def test_analyze_run_missing_step_debug_is_incomplete(tmp_path):
    run_dir = tmp_path / "active-formal-20260605-030000"
    (run_dir / "results").mkdir(parents=True)

    result = metrics.analyze_run(run_dir)

    assert result["incomplete"] is True
    assert result["terminal_episode_count"] == 0
    assert "formal_step_debug.csv" in result["recommendations"][0]


def test_recommends_for_reward_progress_collapse(tmp_path):
    run_dir = tmp_path / "collapse"
    results = run_dir / "results"
    results.mkdir(parents=True)
    fields = (
        "formal_env_step",
        "episode_index",
        "episode_step",
        "terminal",
        "terminal_reason",
        "total_reward",
        "route_progress",
    )
    with (results / "formal_step_debug.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        step = 0
        for episode in range(1, 26):
            step += 1
            writer.writerow(
                {
                    "formal_env_step": step,
                    "episode_index": episode,
                    "episode_step": 1,
                    "terminal": "True",
                    "terminal_reason": "collision",
                    "total_reward": -float(episode * 10),
                    "route_progress": float(30 - episode),
                }
            )

    result = metrics.analyze_run(run_dir)

    assert any("弱初始化过低" in item for item in result["recommendations"])


def test_recommends_when_actor_base_overpowers_prior(tmp_path):
    run_dir = tmp_path / "actor-collapse"
    results = run_dir / "results"
    results.mkdir(parents=True)
    fields = (
        "formal_env_step",
        "episode_index",
        "episode_step",
        "terminal",
        "terminal_reason",
        "total_reward",
        "route_progress",
        "formal_actor_updated_this_step",
        "loss_actor_base",
        "loss_actor_prior",
    )
    with (results / "formal_step_debug.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode in range(1, 26):
            writer.writerow(
                {
                    "formal_env_step": episode,
                    "episode_index": episode,
                    "episode_step": 1,
                    "terminal": "True",
                    "terminal_reason": "collision",
                    "total_reward": -100.0,
                    "route_progress": 5.0,
                    "formal_actor_updated_this_step": "True",
                    "loss_actor_base": -120.0,
                    "loss_actor_prior": 10.0,
                }
            )

    result = metrics.analyze_run(run_dir)

    assert any("actor_update_start" in item for item in result["recommendations"])


def test_recommends_when_health_guard_is_too_weak(tmp_path):
    run_dir = tmp_path / "weak-guard"
    results = run_dir / "results"
    results.mkdir(parents=True)
    fields = (
        "formal_env_step",
        "episode_index",
        "episode_step",
        "terminal",
        "terminal_reason",
        "total_reward",
        "route_progress",
        "formal_actor_updated_this_step",
        "formal_actor_health_guard_active",
    )
    with (results / "formal_step_debug.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode in range(1, 26):
            writer.writerow(
                {
                    "formal_env_step": episode,
                    "episode_index": episode,
                    "episode_step": 1,
                    "terminal": "True",
                    "terminal_reason": "off_drivable_road",
                    "total_reward": -100.0,
                    "route_progress": 5.0,
                    "formal_actor_updated_this_step": "True",
                    "formal_actor_health_guard_active": "True",
                }
            )

    result = metrics.analyze_run(run_dir)

    assert any("health guard" in item for item in result["recommendations"])


def test_recommends_when_health_guard_takes_over_after_actor_collapse(tmp_path):
    run_dir = tmp_path / "guard-takeover"
    results = run_dir / "results"
    results.mkdir(parents=True)
    fields = (
        "formal_env_step",
        "episode_index",
        "episode_step",
        "terminal",
        "terminal_reason",
        "total_reward",
        "route_progress",
        "formal_actor_updated_this_step",
        "formal_actor_health_guard_active",
        "loss_actor_base",
        "loss_actor_prior",
    )
    with (results / "formal_step_debug.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode in range(1, 26):
            writer.writerow(
                {
                    "formal_env_step": episode,
                    "episode_index": episode,
                    "episode_step": 1,
                    "terminal": "True",
                    "terminal_reason": "collision",
                    "total_reward": -100.0,
                    "route_progress": 8.0,
                    "formal_actor_updated_this_step": "False",
                    "formal_actor_health_guard_active": "True",
                    "loss_actor_base": 180.0,
                    "loss_actor_prior": 30.0,
                }
            )

    result = metrics.analyze_run(run_dir)

    assert any("health guard 长时间接管" in item for item in result["recommendations"])
