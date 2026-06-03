# ruff: noqa: E402
import gzip
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from gym_carla.envs.carla_env import CarlaEnv
from runtime_logging import (
    LOG_ROOT,
    RotatingNdjsonWriter,
    current_run_logger,
    json_safe,
    runtime_logging_context,
)
from slac.env import CarlaWrapper


def _read_ndjson(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_json_safe_handles_numpy_payloads():
    payload = {
        "array": np.array([1, 2], dtype=np.int64),
        "scalar": np.float32(1.5),
        "set": {"b", "a"},
    }

    safe = json_safe(payload)

    assert safe["array"] == [1, 2]
    assert safe["scalar"] == pytest.approx(1.5)
    assert safe["set"] == ["a", "b"]


def test_runtime_logging_rotates_and_records_exception():
    with pytest.raises(ValueError, match="boom"):
        with runtime_logging_context(
            "test_runtime_logging",
            argv=["--unit-test"],
            user_runtime_config={"name": "unit"},
            max_ndjson_bytes=1024,
        ) as logger:
            for index in range(30):
                logger.write_event(
                    "large_event",
                    {"index": index, "payload": "x" * 300},
                )
            logger.write_training_step({"step": 1, "value": np.array([3, 4])})
            raise ValueError("boom")

    run_dirs = sorted((LOG_ROOT / "test_runtime_logging").iterdir(), key=os.path.getmtime)
    run_dir = run_dirs[-1]
    status = json.loads((run_dir / "latest_status.json").read_text(encoding="utf-8"))
    event_paths = sorted(run_dir.glob("events*.ndjson*"))
    events = []
    for path in event_paths:
        events.extend(_read_ndjson(path))

    assert status["status"] == "exception"
    assert any(path.suffix == ".gz" for path in event_paths)
    assert any(event["event"] == "run_exception" for event in events)
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "parameters_snapshot.json").is_file()


def test_runtime_logging_accepts_custom_log_root(tmp_path):
    log_root = tmp_path / "envmodel" / "runtime_logs"
    with runtime_logging_context("custom_runtime_root", log_root=log_root) as logger:
        logger.write_event("custom_event")

    run_dirs = list((log_root / "custom_runtime_root").iterdir())
    assert len(run_dirs) == 1
    assert run_dirs[0] == logger.run_dir
    assert (run_dirs[0] / "stdout.log").is_file()
    assert (run_dirs[0] / "events.ndjson").is_file()


def test_runtime_logging_flushes_async_carla_ticks(tmp_path):
    log_root = tmp_path / "envmodel" / "runtime_logs"
    with runtime_logging_context("async_carla_ticks", log_root=log_root) as logger:
        for frame in range(5):
            assert logger.write_carla_tick(
                {
                    "frame": frame,
                    "episode_index": 2,
                    "episode_step": frame + 10,
                    "vehicles": [{"id": 1, "role": "ego"}],
                }
            )
        logger.flush()
        ticks = _read_ndjson(logger.run_dir / "carla_ticks" / "ticks.ndjson")
        status = json.loads(
            (logger.run_dir / "latest_status.json").read_text(encoding="utf-8")
        )

        assert [tick["frame"] for tick in ticks] == [0, 1, 2, 3, 4]
        assert status["last_carla_frame"] == 4
        assert status["last_episode_index"] == 2
        assert status["last_episode_step"] == 14


def test_rotating_ndjson_writer_recovers_unexpected_closed_file(tmp_path):
    path = tmp_path / "ticks.ndjson"
    writer = RotatingNdjsonWriter(path, max_bytes=1024)
    writer.write({"step": 1})
    writer._file.close()

    assert writer.write({"step": 2}) is True

    writer.close()
    assert writer.write({"step": 3}) is False
    assert [record["step"] for record in _read_ndjson(path)] == [1, 2]


def test_closed_runtime_logger_is_not_reused_by_env(tmp_path):
    with runtime_logging_context("closed_runtime", log_root=tmp_path) as logger:
        logger.write_carla_tick({"frame": 1})

    env = object.__new__(CarlaEnv)
    env._runtime_logger = logger

    assert current_run_logger() is None
    assert env._active_runtime_logger() is None


def test_vehicle_actor_snapshot_contains_kinematics_and_position():
    vector = SimpleNamespace(x=3.0, y=4.0, z=0.0)
    actor = SimpleNamespace(
        id=7,
        type_id="vehicle.test",
        is_alive=True,
        bounding_box=SimpleNamespace(
            location=SimpleNamespace(x=0.1, y=0.2, z=0.3),
            extent=SimpleNamespace(x=1.0, y=2.0, z=3.0),
            rotation=SimpleNamespace(pitch=0.0, yaw=1.0, roll=2.0),
        ),
        get_transform=lambda: SimpleNamespace(
            location=SimpleNamespace(x=1.0, y=2.0, z=3.0),
            rotation=SimpleNamespace(pitch=4.0, yaw=5.0, roll=6.0),
        ),
        get_velocity=lambda: vector,
        get_acceleration=lambda: SimpleNamespace(x=0.1, y=0.2, z=0.3),
        get_angular_velocity=lambda: SimpleNamespace(x=0.4, y=0.5, z=0.6),
        get_control=lambda: SimpleNamespace(
            throttle=0.7,
            steer=-0.1,
            brake=0.0,
            hand_brake=False,
            reverse=False,
            manual_gear_shift=False,
            gear=1,
        ),
    )

    snapshot = CarlaEnv._vehicle_actor_snapshot(actor, role="ego")

    assert snapshot["id"] == 7
    assert snapshot["role"] == "ego"
    assert snapshot["transform"]["location"]["x"] == pytest.approx(1.0)
    assert snapshot["velocity"]["y"] == pytest.approx(4.0)
    assert snapshot["speed_mps"] == pytest.approx(5.0)
    assert snapshot["control"]["throttle"] == pytest.approx(0.7)
    assert snapshot["motion"]["turn_state"] == "left"
    assert snapshot["motion"]["speed_state"] == "accelerating"
    assert snapshot["motion"]["is_accelerating"] is True
    assert snapshot["bounding_box"]["extent"]["z"] == pytest.approx(3.0)


def test_carla_wrapper_exposes_vehicle_snapshots_from_wrapped_env():
    class InnerEnv:
        def _vehicle_snapshots(self):
            return [{"id": 1, "role": "ego"}]

    wrapper = object.__new__(CarlaWrapper)
    wrapper.env = InnerEnv()

    assert wrapper._vehicle_snapshots() == [{"id": 1, "role": "ego"}]


def test_carla_wrapper_contract_schema_follows_wrapped_env():
    class InnerEnv:
        env_model_contract_schema_version = 8

        def reward_cost_contract(self):
            return {"schema_version": 8, "environment": "CarlaEnv"}

    wrapper = object.__new__(CarlaWrapper)
    wrapper.env = InnerEnv()
    wrapper.action_repeat = 4
    wrapper.action_space = SimpleNamespace(
        low=np.array([-1.0, -1.0], dtype=np.float32),
        high=np.array([1.0, 1.0], dtype=np.float32),
    )
    wrapper.low = np.array([-3.0, -0.5], dtype=np.float32)
    wrapper.high = np.array([3.0, 0.5], dtype=np.float32)
    wrapper.replay_action_source = CarlaWrapper.REPLAY_ACTION_MEAN

    contract = wrapper.reward_cost_contract()

    assert contract["schema_version"] == 8
    assert contract["environment"]["schema_version"] == 8


def test_vehicle_snapshots_prefers_tracked_vehicle_list():
    actor = SimpleNamespace(
        id=11,
        type_id="vehicle.test",
        is_alive=True,
        bounding_box=None,
        get_transform=lambda: SimpleNamespace(
            location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            rotation=SimpleNamespace(pitch=0.0, yaw=0.0, roll=0.0),
        ),
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        get_acceleration=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        get_angular_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        get_control=lambda: SimpleNamespace(
            throttle=0.0,
            steer=0.0,
            brake=0.0,
            hand_brake=False,
            reverse=False,
            manual_gear_shift=False,
            gear=0,
        ),
    )

    class FailingWorld:
        def get_actors(self):
            raise AssertionError("world actor scan should not run")

    env = object.__new__(CarlaEnv)
    env.ego = actor
    env.vehicle_list = [actor]
    env.world = FailingWorld()

    snapshots = env._vehicle_snapshots()

    assert snapshots[0]["id"] == 11
    assert snapshots[0]["role"] == "ego"
