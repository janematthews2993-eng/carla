# ruff: noqa: E402
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import carla_server


def test_visible_carla_launch_checks_existing_process_before_restart(monkeypatch, tmp_path):
    carla_root = tmp_path / "CARLA_0.9.16"
    carla_root.mkdir()
    (carla_root / "CarlaUE4.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (carla_root / "VERSION").write_text("0.9.16", encoding="utf-8")
    calls = []

    monkeypatch.setattr(
        carla_server,
        "_recover_existing_carla_server",
        lambda *args, **kwargs: calls.append("recover"),
    )
    monkeypatch.setattr(
        carla_server,
        "_kill_carla_root_processes",
        lambda *args, **kwargs: calls.append("kill_root"),
    )
    monkeypatch.setattr(
        carla_server,
        "_port_is_open",
        lambda host, port: int(port) == 2000,
    )
    monkeypatch.setattr(
        carla_server,
        "_kill_port_owners",
        lambda *ports: calls.append(("kill_ports", ports)),
    )
    monkeypatch.setattr(
        carla_server,
        "_wait_ports_closed",
        lambda *args, **kwargs: calls.append("wait_ports"),
    )
    monkeypatch.setattr(
        carla_server,
        "_build_carla_launch_envs",
        lambda root: ({}, {}, {}, {}),
    )
    monkeypatch.setattr(
        carla_server,
        "_build_carla_launch_attempts",
        lambda render_offscreen, quality_level: [("Low", render_offscreen, "visible")],
    )
    monkeypatch.setattr(
        carla_server,
        "_launch_carla_server_with_retries",
        lambda **kwargs: calls.append(("launch", kwargs["attempts"])) or object(),
    )

    proc = carla_server.start_carla_server(
        carla_root=carla_root,
        port=2000,
        render_offscreen=False,
    )

    assert proc is not None
    assert "recover" in calls
    assert "kill_root" in calls
    assert ("kill_ports", (2000, 2001, 2002)) in calls
    assert ("launch", [("Low", False, "visible")]) in calls


def test_carla_launch_reuses_responsive_existing_server(monkeypatch, tmp_path):
    carla_root = tmp_path / "CARLA_0.9.16"
    carla_root.mkdir()
    (carla_root / "CarlaUE4.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (carla_root / "VERSION").write_text("0.9.16", encoding="utf-8")
    calls = []

    monkeypatch.setattr(
        carla_server,
        "_recover_existing_carla_server",
        lambda *args, **kwargs: calls.append("recover") or True,
    )
    monkeypatch.setattr(
        carla_server,
        "_kill_carla_root_processes",
        lambda *args, **kwargs: calls.append("kill_root"),
    )
    monkeypatch.setattr(
        carla_server,
        "_launch_carla_server_with_retries",
        lambda **kwargs: calls.append("launch") or object(),
    )

    proc = carla_server.start_carla_server(carla_root=carla_root, port=2000)

    assert proc is None
    assert calls == ["recover"]


def test_managed_carla_server_without_auto_start_waits_for_existing_server(monkeypatch):
    calls = []

    monkeypatch.setattr(
        carla_server,
        "wait_for_carla",
        lambda **kwargs: calls.append(kwargs) or "0.9.16",
    )

    with carla_server.managed_carla_server(
        auto_start=False,
        host="127.0.0.1",
        port=2000,
        timeout=7,
        town="Town03",
    ):
        pass

    assert calls == [
        {"host": "127.0.0.1", "port": 2000, "timeout": 7, "town": "Town03"}
    ]
