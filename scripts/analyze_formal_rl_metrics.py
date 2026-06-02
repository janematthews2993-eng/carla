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
from pathlib import Path


EVENT_PATTERNS = (
    ("success", re.compile(r"Get destination! Episode (\d+) cost (\d+) steps")),
    ("collision", re.compile(r"Collision happened! Episode (\d+) cost (\d+) steps")),
    ("timeout", re.compile(r"Time out! Episode (\d+) cost (\d+) steps")),
    ("offroad", re.compile(r"Off road! Episode (\d+) cost (\d+) steps")),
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
    "route_deviation": "offroad",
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


def _int_value(row: dict[str, str], key: str) -> int:
    try:
        return int(float(row.get(key) or 0))
    except (TypeError, ValueError):
        return 0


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
    }


def analyze_run(run_dir: Path, stdout_log: Path | None = None, window: int = 50) -> dict:
    step_debug = run_dir / "results" / "formal_step_debug.csv"
    if not step_debug.exists():
        raise FileNotFoundError(f"missing formal_step_debug.csv: {step_debug}")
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
        "last": {},
    }
    for size in (20, 50, 100):
        summary["last"][str(size)] = _summarize_window(terminal[-size:])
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--stdout-log", type=Path, default=None)
    parser.add_argument("--baseline-run-dir", type=Path, default=None)
    parser.add_argument("--baseline-stdout-log", type=Path, default=None)
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()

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
