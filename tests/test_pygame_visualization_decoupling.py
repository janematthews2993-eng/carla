import queue
from types import SimpleNamespace

import numpy as np

import envparameter as envcfg
from gym_carla.envs.sensors_manger import DisplayManager


def _fake_process(alive=True):
    return SimpleNamespace(is_alive=lambda: alive)


def test_pygame_process_config_is_visual_only_contract():
    formal = envcfg.phase_visualization_params("formal_rl")
    env_model = envcfg.phase_visualization_params("env_model")

    assert formal["pygame_render_mode"] == "process"
    assert env_model["pygame_render_mode"] == "direct"
    assert formal["pygame_process_fps"] > 0
    assert formal["pygame_queue_size"] >= 1
    assert "pygame_render_mode" not in envcfg.CARLA_ENVIRONMENT_SIGNATURE_KEYS
    assert "pygame_process_fps" not in envcfg.CARLA_ENVIRONMENT_SIGNATURE_KEYS
    assert "pygame_queue_size" not in envcfg.CARLA_ENVIRONMENT_SIGNATURE_KEYS


def test_process_publish_drops_old_frame_without_blocking():
    display = object.__new__(DisplayManager)
    display.enabled = True
    display.render_mode = DisplayManager.PROCESS_RENDER_MODE
    display.window_size = [4, 4]
    display.grid_size = [1, 1]
    display.sensor_list = []
    display.queue_size = 1
    display._frame_queue = queue.Queue(maxsize=1)
    display._display_process = _fake_process(True)
    display._publish_frame_count = 0
    display._dropped_frame_count = 0

    display._frame_queue.put_nowait(np.ones((4, 4, 3), dtype=np.uint8))
    display._publish_frame()

    assert display._publish_frame_count == 1
    assert display._dropped_frame_count == 1
    assert display._frame_queue.qsize() == 1


def test_process_compose_appends_single_window_metrics_overlay():
    display = object.__new__(DisplayManager)
    display.window_size = [4, 4]
    display.grid_size = [1, 1]
    display.sensor_list = []

    display.set_overlay_image(np.full((8, 12, 3), 200, dtype=np.uint8))
    frame = display._compose_frame()

    assert frame.shape[0] == 4
    assert frame.shape[1] > 4
    assert np.any(frame[:, 4:, :] == 200)


def test_process_mode_falls_back_to_direct(monkeypatch):
    called = {"direct": False}

    monkeypatch.setattr(DisplayManager, "_start_process_display", lambda self: False)

    def fake_start_direct(self):
        called["direct"] = True
        self.display = object()

    monkeypatch.setattr(DisplayManager, "_start_direct_display", fake_start_direct)

    display = DisplayManager([1, 1], [4, 4], enable=True, render_mode="process")

    assert display.get_render_mode() == "direct"
    assert called["direct"] is True


def test_display_disabled_has_no_queue_or_publish_overhead():
    display = DisplayManager([1, 1], [4, 4], enable=False, render_mode="process")

    display.render()
    metrics = display.metrics()

    assert display.get_render_mode() == "off"
    assert display._frame_queue is None
    assert metrics["pygame_publish_frame_count"] == 0
    assert metrics["pygame_drop_frame_count"] == 0
    assert metrics["pygame_queue_maxsize"] == 0
