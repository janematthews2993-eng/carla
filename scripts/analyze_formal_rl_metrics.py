#!/usr/bin/env python3
"""Summarize formal RL training metrics from real run logs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path


EVENT_PATTERNS = (
    ("success", re.compile(r"Get destination! Episode (\d+) cost (\d+) steps")),
    ("collision", re.compile(r"Collision happened! Episode (\d+) cost (\d+) steps")),
    ("timeout", re.compile(r"Time out! Episode (\d+) cost (\d+) steps")),
    ("offroad", re.compile(r"Off road! Episode (\d+) cost (\d+) steps")),
    (
        "route_deviation",
        re.compile(r"Out of global route! Episode (\d+) cost (\d+) steps"),
    ),
    (
        "stuck",
        re.compile(r"Formal no-progress stuck! Episode (\d+) cost (\d+) steps"),
    ),
)

TERMINAL_REASON_MAP = {
    "success": "success",
    "collision": "collision",
    "timeout": "timeout",
    "off_drivable_road": "offroad",
    "route_deviation": "route_deviation",
    "solid_line_touch": "offroad",
    "solid_or_offroad_route_deviation": "offroad",
    "solid_or_offroad_wheel": "offroad",
    "actor_brake_no_progress_stuck": "stuck",
    "idle_no_action_stuck": "stuck",
}


def _float_value(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _optional_float(row: dict[str, str], key: str) -> float | None:
    raw = row.get(key)
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _int_value(row: dict[str, str], key: str) -> int:
    try:
        return int(float(row.get(key) or 0))
    except (TypeError, ValueError):
        return 0


def _bool_value(row: dict[str, str], key: str) -> bool:
    return str(row.get(key) or "").strip().lower() in {"1", "true", "yes"}


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _std(values: list[float]) -> float:
    return float(statistics.pstdev(values)) if len(values) >= 2 else 0.0


def _slope(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean_x = (len(values) - 1) / 2.0
    mean_y = _mean(values)
    denom = sum((idx - mean_x) ** 2 for idx in range(len(values)))
    if denom <= 0.0:
        return 0.0
    return float(
        sum((idx - mean_x) * (value - mean_y) for idx, value in enumerate(values))
        / denom
    )


def _parse_stdout_events(path: Path | None) -> dict[int, dict[str, int | str]]:
    if path is None or not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    events: dict[int, dict[str, int | str]] = {}
    for event, pattern in EVENT_PATTERNS:
        for match in pattern.finditer(text):
            events[int(match.group(1))] = {
                "event": event,
                "steps": int(match.group(2)),
            }
    return events


def _parse_step_debug(path: Path) -> dict[int, dict[str, float | int | str]]:
    episodes: dict[int, dict[str, float | int | str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            episode = _int_value(row, "episode_index")
            if episode <= 0:
                continue
            item = episodes.setdefault(
                episode,
                {
                    "rows": 0,
                    "return": 0.0,
                    "max_step": 0,
                    "max_progress": 0.0,
                    "lat_abs_sum": 0.0,
                    "yaw_abs_sum": 0.0,
                    "speed_sum": 0.0,
                    "actor_update_rows": 0,
                    "critic_updates": 0,
                    "latent_updates": 0,
                    "health_guard_rows": 0,
                    "actor_prior_loss_sum": 0.0,
                    "actor_prior_loss_count": 0,
                    "actor_base_loss_sum": 0.0,
                    "actor_base_loss_count": 0,
                    "update_wall_time_sum": 0.0,
                    "update_wall_time_count": 0,
                },
            )
            item["rows"] = int(item["rows"]) + 1
            item["return"] = float(item["return"]) + _float_value(row, "total_reward")
            item["max_step"] = max(int(item["max_step"]), _int_value(row, "episode_step"))
            item["max_progress"] = max(
                float(item["max_progress"]),
                _float_value(row, "route_progress"),
            )
            item["lat_abs_sum"] = float(item["lat_abs_sum"]) + abs(
                _float_value(row, "lateral_distance")
            )
            item["yaw_abs_sum"] = float(item["yaw_abs_sum"]) + abs(
                _float_value(row, "yaw_error")
            )
            item["speed_sum"] = float(item["speed_sum"]) + _float_value(row, "speed_mps")
            if _bool_value(row, "formal_actor_updated_this_step"):
                item["actor_update_rows"] = int(item["actor_update_rows"]) + 1
            item["critic_updates"] = int(item["critic_updates"]) + _int_value(
                row,
                "formal_critic_updates_this_step",
            )
            item["latent_updates"] = int(item["latent_updates"]) + _int_value(
                row,
                "formal_latent_updates_this_step",
            )
            if _bool_value(row, "formal_actor_health_guard_active"):
                item["health_guard_rows"] = int(item["health_guard_rows"]) + 1
            prior_loss = _optional_float(row, "loss_actor_prior")
            if prior_loss is not None:
                item["actor_prior_loss_sum"] = (
                    float(item["actor_prior_loss_sum"]) + prior_loss
                )
                item["actor_prior_loss_count"] = int(item["actor_prior_loss_count"]) + 1
            base_loss = _optional_float(row, "loss_actor_base")
            if base_loss is not None:
                item["actor_base_loss_sum"] = (
                    float(item["actor_base_loss_sum"]) + base_loss
                )
                item["actor_base_loss_count"] = int(item["actor_base_loss_count"]) + 1
            update_wall_time = _optional_float(row, "formal_training_update_wall_time_s")
            if update_wall_time is not None and update_wall_time > 0.0:
                item["update_wall_time_sum"] = (
                    float(item["update_wall_time_sum"]) + update_wall_time
                )
                item["update_wall_time_count"] = int(item["update_wall_time_count"]) + 1
            if str(row.get("terminal", "")).lower() == "true":
                reason = str(row.get("terminal_reason") or "")
                mapped = TERMINAL_REASON_MAP.get(reason)
                if mapped:
                    item["event"] = mapped
                    item["steps"] = int(item["max_step"])
    return episodes


def _summarize_window(items: list[tuple[int, dict[str, float | int | str]]]) -> dict:
    returns = [float(item["return"]) for _, item in items]
    lengths = [int(item.get("steps") or item["max_step"]) for _, item in items]
    counts = Counter(str(item["event"]) for _, item in items)
    success_lengths = [
        int(item.get("steps") or item["max_step"])
        for _, item in items
        if item["event"] == "success"
    ]
    rows = [max(1, int(item["rows"])) for _, item in items]
    total_rows = sum(rows)
    actor_update_rows = sum(int(item.get("actor_update_rows", 0)) for _, item in items)
    health_guard_rows = sum(int(item.get("health_guard_rows", 0)) for _, item in items)
    prior_count = sum(int(item.get("actor_prior_loss_count", 0)) for _, item in items)
    base_count = sum(int(item.get("actor_base_loss_count", 0)) for _, item in items)
    update_wall_count = sum(
        int(item.get("update_wall_time_count", 0)) for _, item in items
    )
    return {
        "episodes": len(items),
        "range": [items[0][0], items[-1][0]] if items else [0, 0],
        "reward_mean": _mean(returns),
        "reward_std": _std(returns),
        "length_mean": _mean([float(value) for value in lengths]),
        "length_std": _std([float(value) for value in lengths]),
        "counts": dict(counts),
        "success_rate": counts.get("success", 0) / len(items) if items else 0.0,
        "collision_rate": counts.get("collision", 0) / len(items) if items else 0.0,
        "offroad_rate": counts.get("offroad", 0) / len(items) if items else 0.0,
        "route_deviation_rate": (
            counts.get("route_deviation", 0) / len(items) if items else 0.0
        ),
        "timeout_rate": counts.get("timeout", 0) / len(items) if items else 0.0,
        "stuck_rate": counts.get("stuck", 0) / len(items) if items else 0.0,
        "success_length_mean": _mean([float(value) for value in success_lengths]),
        "success_length_median": (
            float(statistics.median(success_lengths)) if success_lengths else 0.0
        ),
        "success_length_min": min(success_lengths) if success_lengths else 0,
        "route_progress_mean": _mean(
            [float(item["max_progress"]) for _, item in items]
        ),
        "lateral_abs_mean": _mean(
            [float(item["lat_abs_sum"]) / rows[idx] for idx, (_, item) in enumerate(items)]
        ),
        "yaw_abs_mean": _mean(
            [float(item["yaw_abs_sum"]) / rows[idx] for idx, (_, item) in enumerate(items)]
        ),
        "speed_mean": _mean(
            [float(item["speed_sum"]) / rows[idx] for idx, (_, item) in enumerate(items)]
        ),
        "actor_update_row_rate": actor_update_rows / total_rows if total_rows else 0.0,
        "critic_updates": sum(int(item.get("critic_updates", 0)) for _, item in items),
        "latent_updates": sum(int(item.get("latent_updates", 0)) for _, item in items),
        "health_guard_row_rate": health_guard_rows / total_rows if total_rows else 0.0,
        "actor_prior_loss_mean": (
            sum(float(item.get("actor_prior_loss_sum", 0.0)) for _, item in items)
            / prior_count
            if prior_count
            else 0.0
        ),
        "actor_base_loss_mean": (
            sum(float(item.get("actor_base_loss_sum", 0.0)) for _, item in items)
            / base_count
            if base_count
            else 0.0
        ),
        "update_wall_time_mean": (
            sum(float(item.get("update_wall_time_sum", 0.0)) for _, item in items)
            / update_wall_count
            if update_wall_count
            else 0.0
        ),
    }


def _rolling_stats(
    terminal: list[tuple[int, dict[str, float | int | str]]],
    size: int,
) -> dict:
    windows = [
        _summarize_window(terminal[idx : idx + size])
        for idx in range(0, max(0, len(terminal) - size + 1))
    ]
    if not windows:
        return {
            "window": size,
            "count": 0,
            "reward_start": 0.0,
            "reward_end": 0.0,
            "reward_slope": 0.0,
            "length_start": 0.0,
            "length_end": 0.0,
            "length_slope": 0.0,
            "route_progress_start": 0.0,
            "route_progress_end": 0.0,
            "route_progress_slope": 0.0,
        }
    rewards = [float(window["reward_mean"]) for window in windows]
    lengths = [float(window["length_mean"]) for window in windows]
    progress = [float(window["route_progress_mean"]) for window in windows]
    return {
        "window": size,
        "count": len(windows),
        "reward_start": rewards[0],
        "reward_end": rewards[-1],
        "reward_slope": _slope(rewards),
        "length_start": lengths[0],
        "length_end": lengths[-1],
        "length_slope": _slope(lengths),
        "route_progress_start": progress[0],
        "route_progress_end": progress[-1],
        "route_progress_slope": _slope(progress),
    }


def _bad_terminal_rate(window: dict) -> float:
    return float(window["collision_rate"]) + float(window["offroad_rate"]) + float(
        window.get("route_deviation_rate", 0.0)
    )


def _recommend(summary: dict) -> list[str]:
    first10 = summary["first"]["10"]
    first5 = summary["first"]["5"]
    last10 = summary["last"]["10"]
    last20 = summary["last"]["20"]
    rolling10 = summary["rolling"]["10"]
    recommendations: list[str] = []
    first_success_high = (
        float(first5["success_rate"]) >= 0.6 or float(first10["success_rate"]) >= 0.4
    )
    actor_updates_low = float(first10.get("actor_update_row_rate", 0.0)) < 0.7
    later_bad_up = _bad_terminal_rate(last10) > _bad_terminal_rate(first10)
    reward_down = float(last10["reward_mean"]) < float(first10["reward_mean"]) * 0.85
    length_down = float(last10["length_mean"]) < float(first10["length_mean"]) * 0.85
    progress_low = float(last10["route_progress_mean"]) < 50.0
    collision_low = float(last10["collision_rate"]) < 0.2
    offroad_low = (
        float(last10["offroad_rate"]) + float(last10.get("route_deviation_rate", 0.0))
        < 0.2
    )
    last20_non_success_rate = 1.0 - float(last20["success_rate"])
    last20_bad_or_timeout_rate = _bad_terminal_rate(last20) + float(
        last20.get("timeout_rate", 0.0)
    )
    actor_base_dominates_prior = abs(float(last20.get("actor_base_loss_mean", 0.0))) >= (
        4.0 * max(1.0, abs(float(last20.get("actor_prior_loss_mean", 0.0))))
    )
    if first_success_high and actor_updates_low:
        recommendations.append(
            "first5/first10 success 偏高但 actor 在线更新不足：继续降低 BC/prior。"
        )
    if reward_down and length_down and later_bad_up:
        recommendations.append(
            "last10 reward/episode_len 下降且坏终止上升：降低 prior，并降低更新强度。"
        )
    if (
        float(rolling10["reward_slope"]) < 0.0
        and float(rolling10["route_progress_slope"]) < 0.0
        and _bad_terminal_rate(last10) >= 0.8
    ):
        recommendations.append(
            "rolling10 reward/route_progress 同时下降且坏终止很高：弱初始化过低或 actor 更新过猛；小幅提高 BC/prior，并降低 actor 更新强度。"
        )
    if (
        float(last10["collision_rate"]) >= 0.8
        and float(last10["route_progress_mean"]) < 15.0
        and float(last10.get("actor_update_row_rate", 0.0)) >= 0.8
    ):
        recommendations.append(
            "collision 主导且 route_progress 极低：启用衰减 online replay action prior，并小幅提高 BC/prior，防止 actor 早期偏离采样动作。"
        )
    if (
        _bad_terminal_rate(last20) >= 0.8
        and float(last20.get("actor_update_row_rate", 0.0)) >= 0.8
        and actor_base_dominates_prior
    ):
        recommendations.append(
            "actor_base 明显压过 action prior 且 last20 坏终止很高：把 actor_update_start 设在 4k-8k，formal_actor_lr_scale 降到 0.01-0.03，并降低 actor 更新频率。"
        )
    if (
        last20_non_success_rate >= 0.9
        and last20_bad_or_timeout_rate >= 0.8
        and float(last20.get("health_guard_row_rate", 0.0)) >= 0.5
    ):
        if actor_base_dominates_prior:
            recommendations.append(
                "health guard 长时间接管且 success 仍低：actor 初始更新过猛；把 formal_actor_lr_scale 降到 0.01-0.03，actor_update_interval 提到 2-4，并把 guard_min_actor_updates 降到 16-32。"
            )
        else:
            recommendations.append(
                "health guard 长时间接管但 success 仍低：降低 actor/update density，并检查 action prior 恢复策略是否足够贴近成功轨迹。"
            )
    if (
        _bad_terminal_rate(last20) >= 0.8
        and float(last20.get("health_guard_row_rate", 0.0)) >= 0.25
        and float(last20.get("actor_update_row_rate", 0.0)) >= 0.25
    ):
        recommendations.append(
            "health guard 已介入但 last20 仍崩：延长 guard cooldown，降低 actor_lr/update density，并继续推迟 actor_update_start。"
        )
    if progress_low and collision_low and offroad_low:
        recommendations.append(
            "route_progress 低且碰撞/出路少：提高策略熵/探索自由度，不恢复强 BC。"
        )
    if (
        float(last10["success_rate"]) >= 0.7
        and _bad_terminal_rate(last10) <= 0.2
        and float(rolling10["reward_slope"]) >= 0.0
    ):
        recommendations.append("success 已稳定：下一步优化 success time-to-goal。")
    if not recommendations:
        recommendations.append("未达到稳定收敛；优先观察 rolling10/20 是否继续上升。")
    return recommendations


def analyze_run(run_dir: Path, stdout_log: Path | None = None, window: int = 50) -> dict:
    step_debug = run_dir / "results" / "formal_step_debug.csv"
    if not step_debug.exists():
        return {
            "run_dir": str(run_dir),
            "stdout_log": str(stdout_log) if stdout_log else "",
            "episode_count": 0,
            "terminal_episode_count": 0,
            "unfinished_episode_count": 0,
            "counts": {},
            "reward_slope_per_episode": 0.0,
            "length_slope_per_episode": 0.0,
            "windows": [],
            "first": {},
            "last": {},
            "rolling": {},
            "recommendations": [
                f"run 尚未生成 formal_step_debug.csv，等待短跑产生 episode 数据：{step_debug}"
            ],
            "incomplete": True,
        }
    episodes = _parse_step_debug(step_debug)
    for episode, event in _parse_stdout_events(stdout_log).items():
        if episode in episodes:
            episodes[episode].update(event)
    terminal = sorted(
        (episode, item) for episode, item in episodes.items() if "event" in item
    )
    returns = [float(item["return"]) for _, item in terminal]
    lengths = [float(item.get("steps") or item["max_step"]) for _, item in terminal]
    summary = {
        "run_dir": str(run_dir),
        "stdout_log": str(stdout_log) if stdout_log else "",
        "episode_count": len(episodes),
        "terminal_episode_count": len(terminal),
        "unfinished_episode_count": len(episodes) - len(terminal),
        "counts": dict(Counter(str(item["event"]) for _, item in terminal)),
        "reward_slope_per_episode": _slope(returns),
        "length_slope_per_episode": _slope(lengths),
        "windows": [
            _summarize_window(terminal[idx : idx + window])
            for idx in range(0, len(terminal), window)
            if terminal[idx : idx + window]
        ],
        "first": {},
        "last": {},
        "rolling": {},
        "recommendations": [],
    }
    for size in (5, 10, 20):
        summary["first"][str(size)] = _summarize_window(terminal[:size])
    for size in (10, 20, 50, 100):
        summary["last"][str(size)] = _summarize_window(terminal[-size:])
    for size in (10, 20):
        summary["rolling"][str(size)] = _rolling_stats(terminal, size)
    summary["recommendations"] = _recommend(summary)
    return summary


def _compare(current: dict, baseline: dict) -> dict:
    current_last100 = current["last"]["100"]
    baseline_last100 = baseline["last"]["100"]
    current_last50 = current["last"]["50"]
    baseline_last50 = baseline["last"]["50"]
    return {
        "last100_success_rate_delta": (
            current_last100["success_rate"] - baseline_last100["success_rate"]
        ),
        "last100_collision_rate_delta": (
            current_last100["collision_rate"] - baseline_last100["collision_rate"]
        ),
        "last50_reward_std_delta": (
            current_last50["reward_std"] - baseline_last50["reward_std"]
        ),
        "success_median_length_delta": (
            current_last100["success_length_median"]
            - baseline_last100["success_length_median"]
        ),
    }


def _timestamp_from_name(name: str) -> datetime | None:
    match = re.search(r"(\d{8}-\d{6})", name)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%d-%H%M%S")
    except ValueError:
        return None


def _nearest_stdout_log(project_root: Path, run_dir: Path) -> Path | None:
    run_ts = _timestamp_from_name(run_dir.name)
    if run_ts is None:
        return None
    candidates: list[tuple[float, Path]] = []
    for path in (project_root / "training_runs").glob("formal_rl_stdout_*.log"):
        log_ts = _timestamp_from_name(path.name)
        if log_ts is None:
            continue
        delta = abs((run_ts - log_ts).total_seconds())
        candidates.append((delta, path))
    if not candidates:
        return None
    delta, path = min(candidates, key=lambda item: item[0])
    return path if delta <= 300.0 else None


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def analyze_latest_matching_runs(project_root: Path, max_runs: int = 5) -> dict:
    metadata_path = project_root / "envmodel" / "metadata.json"
    metadata = _read_json(metadata_path)
    contract_hash = str(metadata.get("training_contract_hash") or "")
    if not contract_hash:
        raise RuntimeError(f"missing training_contract_hash: {metadata_path}")
    matches: list[Path] = []
    for progress_path in (
        project_root / "training_runs" / "roundabout"
    ).glob("active-formal-*/results/progress.json"):
        progress = _read_json(progress_path)
        if progress.get("training_contract_hash") == contract_hash:
            matches.append(progress_path.parent.parent)
    matches = sorted(matches, key=lambda path: path.name)[-max(1, max_runs) :]
    runs = []
    for run_dir in matches:
        stdout_log = _nearest_stdout_log(project_root, run_dir)
        analysis = analyze_run(run_dir, stdout_log, window=10)
        context_path = run_dir / "training_context.json"
        context = _read_json(context_path) if context_path.exists() else {}
        analysis["training_context"] = str(context_path)
        analysis["algorithm_learning"] = context.get("algorithm_learning", {})
        runs.append(analysis)
    return {
        "project_root": str(project_root),
        "envmodel_metadata": str(metadata_path),
        "training_contract_hash": contract_hash,
        "matched_run_count": len(matches),
        "runs": runs,
        "overall_recommendations": _overall_recommendations(runs),
    }


def _overall_recommendations(runs: list[dict]) -> list[str]:
    if not runs:
        return ["没有找到匹配当前 envmodel contract hash 的正式 RL run。"]
    advice = Counter()
    for run in runs:
        advice.update(run.get("recommendations", []))
    return [item for item, _ in advice.most_common()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--stdout-log", type=Path, default=None)
    parser.add_argument("--baseline-run-dir", type=Path, default=None)
    parser.add_argument("--baseline-stdout-log", type=Path, default=None)
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--latest-matching", action="store_true")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--max-runs", type=int, default=5)
    args = parser.parse_args()

    if args.latest_matching:
        result = analyze_latest_matching_runs(args.project_root.resolve(), args.max_runs)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.run_dir is None:
        parser.error("run_dir is required unless --latest-matching is used")
    result = analyze_run(args.run_dir, args.stdout_log, args.window)
    if args.baseline_run_dir:
        baseline = analyze_run(
            args.baseline_run_dir,
            args.baseline_stdout_log,
            args.window,
        )
        result["baseline_compare"] = _compare(result, baseline)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
