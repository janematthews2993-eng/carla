#!/usr/bin/env python

# Copyright (c) 2023: Changmeng Hou (houchangmeng@gmail.edu).
#
# This file is modified from <https://github.com/carla-simulator/carla>:
# Copyright (c) 2020 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
Script that render multiple sensors in the same pygame window

By default, it renders four cameras, one LiDAR and one Semantic LiDAR.
It can easily be configure for any different number of sensors. 
To do that, check lines 290-308.
"""

import glob
import os
import sys

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla
import argparse
import multiprocessing as mp
import queue
import random
import time
import numpy as np
import weakref
from carla import ColorConverter as cc
import collections
import math

try:
    import pygame
    from pygame.locals import K_ESCAPE
    from pygame.locals import K_q
except ImportError as exc:
    raise RuntimeError('cannot import pygame, make sure pygame package is installed') from exc


def safe_stop_sensor(sensor):
    if sensor is None:
        return
    try:
        if hasattr(sensor, "is_listening") and not sensor.is_listening:
            return
        sensor.stop()
    except Exception:
        pass


class CustomTimer:
    def __init__(self):
        try:
            self.timer = time.perf_counter
        except AttributeError:
            self.timer = time.time

    def time(self):
        return self.timer()


def _prepare_visible_pygame_display():
    if os.name == "nt":
        return
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError(
            "Pygame sensor window is enabled, but DISPLAY/WAYLAND_DISPLAY is missing."
        )
    os.environ.setdefault("SDL_RENDER_VSYNC", "0")
    driver = os.environ.get("SDL_VIDEODRIVER", "").lower()
    if driver in ("dummy", "offscreen"):
        os.environ.pop("SDL_VIDEODRIVER", None)


def _pygame_display_worker(frame_queue, stop_event, fps_value, frame_count_value, window_size, target_fps):
    _prepare_visible_pygame_display()
    pygame.init()
    pygame.font.init()
    display = pygame.display.set_mode(window_size, pygame.SHOWN)
    driver = pygame.display.get_driver().lower()
    if driver in ("dummy", "offscreen"):
        raise RuntimeError(
            "Pygame sensor window is enabled, but SDL selected a hidden "
            f"video driver: {driver}"
        )
    pygame.display.set_caption("Safe E2E CARLA Sensors")
    display.fill((0, 0, 0))
    pygame.display.update()
    clock = pygame.time.Clock()
    latest_frame = None
    surface = None
    rendered = 0
    fps_window_start = time.monotonic()
    fps_window_frames = 0
    fps_limit = max(1.0, float(target_fps))
    print(f"Pygame sensor window enabled: driver={driver} size={window_size} mode=process")
    try:
        while not stop_event.is_set():
            while True:
                try:
                    latest_frame = frame_queue.get_nowait()
                except queue.Empty:
                    break
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    stop_event.set()
                elif event.type == pygame.KEYDOWN and event.key in (K_ESCAPE, K_q):
                    stop_event.set()
            if latest_frame is not None:
                frame = np.ascontiguousarray(latest_frame)
                surface_size = (int(frame.shape[0]), int(frame.shape[1]))
                if display.get_size() != surface_size:
                    display = pygame.display.set_mode(surface_size, pygame.SHOWN)
                if surface is None or surface.get_size() != surface_size:
                    surface = pygame.Surface(surface_size).convert()
                pygame.surfarray.blit_array(surface, frame)
                display.blit(surface, (0, 0))
                pygame.display.update()
                rendered += 1
                fps_window_frames += 1
                frame_count_value.value = rendered
            now = time.monotonic()
            if now - fps_window_start >= 1.0:
                fps_value.value = fps_window_frames / max(1e-6, now - fps_window_start)
                fps_window_frames = 0
                fps_window_start = now
            clock.tick(fps_limit)
    finally:
        pygame.quit()


class DisplayManager:
    DIRECT_RENDER_MODE = "direct"
    PROCESS_RENDER_MODE = "process"
    OFF_RENDER_MODE = "off"

    def __init__(
        self,
        grid_size,
        window_size,
        enable=True,
        render_mode="direct",
        process_fps=30.0,
        queue_size=2,
    ):
        self.enabled = bool(enable)
        self.grid_size = grid_size
        self.window_size = window_size
        self.sensor_list = []
        self.render_mode = self._normalize_render_mode(render_mode)
        if not self.enabled:
            self.render_mode = self.OFF_RENDER_MODE
        self.process_fps = max(1.0, float(process_fps))
        self.queue_size = max(1, int(queue_size))
        self.display = None
        self._frame_queue = None
        self._stop_event = None
        self._display_process = None
        self._display_fps_value = None
        self._display_frame_count_value = None
        self._publish_frame_count = 0
        self._dropped_frame_count = 0
        self._overlay_image = None
        self._direct_render_count = 0
        self._direct_fps = 0.0
        self._direct_fps_window_start = time.monotonic()
        self._direct_fps_window_frames = 0

        if self.render_mode == self.OFF_RENDER_MODE:
            return

        pygame.init()
        pygame.font.init()

        if self.render_mode == self.PROCESS_RENDER_MODE:
            if self._start_process_display():
                return
            self.render_mode = self.DIRECT_RENDER_MODE

        self._start_direct_display()

    def _prepare_visible_display(self):
        _prepare_visible_pygame_display()

    @classmethod
    def _normalize_render_mode(cls, render_mode):
        mode = str(render_mode or cls.DIRECT_RENDER_MODE).strip().lower()
        if mode not in (cls.DIRECT_RENDER_MODE, cls.PROCESS_RENDER_MODE, cls.OFF_RENDER_MODE):
            return cls.DIRECT_RENDER_MODE
        return mode

    def _start_direct_display(self):
        self._prepare_visible_display()
        self.display = pygame.display.set_mode(self.window_size, pygame.SHOWN)
        driver = pygame.display.get_driver().lower()
        if driver in ("dummy", "offscreen"):
            raise RuntimeError(
                "Pygame sensor window is enabled, but SDL selected a hidden "
                f"video driver: {driver}"
            )
        pygame.display.set_caption("Safe E2E CARLA Sensors")
        self.display.fill((0, 0, 0))
        pygame.display.update()
        pygame.event.pump()
        print(f"Pygame sensor window enabled: driver={driver} size={self.window_size} mode=direct")

    def _start_process_display(self):
        try:
            ctx = mp.get_context("spawn")
            self._frame_queue = ctx.Queue(maxsize=self.queue_size)
            self._stop_event = ctx.Event()
            self._display_fps_value = ctx.Value("d", 0.0)
            self._display_frame_count_value = ctx.Value("i", 0)
            self._display_process = ctx.Process(
                target=_pygame_display_worker,
                args=(
                    self._frame_queue,
                    self._stop_event,
                    self._display_fps_value,
                    self._display_frame_count_value,
                    tuple(self.window_size),
                    float(self.process_fps),
                ),
                daemon=True,
            )
            self._display_process.start()
            return True
        except Exception as exc:
            print(f"Pygame process display unavailable, falling back to direct mode: {exc}")
            self.close()
            return False

    def get_window_size(self):
        return [int(self.window_size[0]), int(self.window_size[1])]

    def get_display_size(self):
        return [int(self.window_size[0]/self.grid_size[1]), int(self.window_size[1]/self.grid_size[0])] # 2*3

    def get_display_offset(self, gridPos):
        dis_size = self.get_display_size()
        return [int(gridPos[1] * dis_size[0]), int(gridPos[0] * dis_size[1])]

    def add_sensor(self, sensor):
        self.sensor_list.append(sensor)

    def get_sensor_list(self):
        return self.sensor_list

    def set_overlay_image(self, image):
        if image is None:
            self._overlay_image = None
            return
        image = np.asarray(image, dtype=np.uint8)
        if image.ndim != 3 or image.shape[2] < 3:
            self._overlay_image = None
            return
        self._overlay_image = np.ascontiguousarray(image[:, :, :3])

    def render(self):
        if not self.enabled or self.render_mode == self.OFF_RENDER_MODE:
            return

        if self.render_mode == self.PROCESS_RENDER_MODE:
            self._publish_frame()
            return

        if not self.render_enabled():
            return
        pygame.event.pump()
        for s in self.sensor_list:
            s.render()
        pygame.display.update()
        self._record_direct_render()

    def clear(self):
        self.sensor_list.clear()

    def render_enabled(self):
        return (
            self.enabled
            and self.render_mode == self.DIRECT_RENDER_MODE
            and self.display is not None
        )

    def process_render_enabled(self):
        return self.enabled and self.render_mode == self.PROCESS_RENDER_MODE

    def get_render_mode(self):
        return self.render_mode

    def _record_direct_render(self):
        self._direct_render_count += 1
        self._direct_fps_window_frames += 1
        now = time.monotonic()
        elapsed = now - self._direct_fps_window_start
        if elapsed >= 1.0:
            self._direct_fps = self._direct_fps_window_frames / max(1e-6, elapsed)
            self._direct_fps_window_frames = 0
            self._direct_fps_window_start = now

    def _queue_size(self):
        if self._frame_queue is None:
            return 0
        try:
            return int(self._frame_queue.qsize())
        except (NotImplementedError, AttributeError, OSError):
            return -1

    def _process_alive(self):
        process = self._display_process
        return bool(process is not None and process.is_alive())

    def _compose_frame(self):
        frame = np.zeros(
            (int(self.window_size[0]), int(self.window_size[1]), 3),
            dtype=np.uint8,
        )
        for sensor in list(self.sensor_list):
            image_provider = getattr(sensor, "display_image", None)
            if image_provider is None:
                continue
            image = image_provider()
            if image is None:
                continue
            image = np.asarray(image, dtype=np.uint8)
            offset = self.get_display_offset(getattr(sensor, "display_pos", [0, 0]))
            x0, y0 = int(offset[0]), int(offset[1])
            x1 = min(frame.shape[0], x0 + image.shape[0])
            y1 = min(frame.shape[1], y0 + image.shape[1])
            if x1 <= x0 or y1 <= y0:
                continue
            frame[x0:x1, y0:y1, :] = image[: x1 - x0, : y1 - y0, :3]
        return self._append_overlay(frame)

    def _append_overlay(self, frame):
        overlay = getattr(self, "_overlay_image", None)
        if overlay is None:
            return np.ascontiguousarray(frame)
        try:
            import cv2

            target_width = int(frame.shape[0])
            target_height = max(180, min(int(frame.shape[1]), int(frame.shape[1] * 0.72)))
            resized = cv2.resize(
                overlay,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
            resized = np.transpose(resized, (1, 0, 2))
            combined = np.zeros(
                (int(frame.shape[0]), int(frame.shape[1]) + target_height, 3),
                dtype=np.uint8,
            )
            combined[:, : int(frame.shape[1]), :] = frame
            combined[:, int(frame.shape[1]) :, :] = resized
            return np.ascontiguousarray(combined)
        except Exception:
            return np.ascontiguousarray(frame)

    def _publish_frame(self):
        if self._frame_queue is None or not self._process_alive():
            return
        frame = self._compose_frame()
        try:
            self._frame_queue.put_nowait(frame)
            self._publish_frame_count += 1
            return
        except queue.Full:
            pass
        try:
            self._frame_queue.get_nowait()
            self._dropped_frame_count += 1
        except queue.Empty:
            pass
        try:
            self._frame_queue.put_nowait(frame)
            self._publish_frame_count += 1
        except queue.Full:
            self._dropped_frame_count += 1

    def metrics(self):
        visual_fps = float(self._direct_fps)
        display_count = int(self._direct_render_count)
        if self.render_mode == self.PROCESS_RENDER_MODE:
            if self._display_fps_value is not None:
                visual_fps = float(self._display_fps_value.value)
            if self._display_frame_count_value is not None:
                display_count = int(self._display_frame_count_value.value)
        return {
            "pygame_render_mode": self.render_mode,
            "pygame_publish_frame_count": int(self._publish_frame_count),
            "pygame_drop_frame_count": int(self._dropped_frame_count),
            "pygame_visual_fps": visual_fps,
            "pygame_display_frame_count": display_count,
            "pygame_queue_size": int(self._queue_size()),
            "pygame_queue_maxsize": int(self.queue_size if self.process_render_enabled() else 0),
            "pygame_process_alive": bool(self._process_alive()),
        }

    def close(self):
        if self._stop_event is not None:
            try:
                self._stop_event.set()
            except Exception:
                pass
        if self._display_process is not None:
            try:
                self._display_process.join(timeout=1.0)
            except Exception:
                pass
            if self._display_process.is_alive():
                try:
                    self._display_process.terminate()
                except Exception:
                    pass
        self._display_process = None
        self._frame_queue = None
        self._stop_event = None


Cameras = \
{
    'rgb':  ['sensor.camera.rgb', cc.Raw, 'Camera RGB', {}],
    'depth1': ['sensor.camera.depth', cc.Raw, 'Camera Depth (Raw)', {}],
    'depth2': ['sensor.camera.depth', cc.Depth, 'Camera Depth (Gray Scale)', {}],
    'depth3': ['sensor.camera.depth', cc.LogarithmicDepth, 'Camera Depth (Logarithmic Gray Scale)', {}],
    'semantic1': ['sensor.camera.semantic_segmentation', cc.Raw, 'Camera Semantic Segmentation (Raw)', {}],
    'semantic2': ['sensor.camera.semantic_segmentation', cc.CityScapesPalette, 'Camera Semantic Segmentation (CityScapes Palette)', {}],
    'instance1': ['sensor.camera.instance_segmentation', cc.Raw, 'Camera Instance Segmentation (Raw)', {}],
    'instance2': ['sensor.camera.instance_segmentation', cc.CityScapesPalette, 'Camera Instance Segmentation (CityScapes Palette)', {}],
    'lidar': ['sensor.lidar.ray_cast', None, 'Lidar (Ray-Cast)', {'range': '50','channels': '32'}],
    'dvs': ['sensor.camera.dvs', cc.Raw, 'Dynamic Vision Sensor', {}],
    'rgb_distorted': ['sensor.camera.rgb', cc.Raw, 'Camera RGB Distorted',
        {'lens_circle_multiplier': '3.0',
        'lens_circle_falloff': '3.0',
        'chromatic_aberration_intensity': '0.5',
        'chromatic_aberration_offset': '0'}],
    'optical_flow': ['sensor.camera.optical_flow', cc.Raw, 'Optical Flow', {}],
}


class CameraManager(object):
    def __init__(
        self, 
        sensor_type, 
        parent_actor,transform, 
        display_man, display_pos, options=None,
        episode_token=None,
        episode_token_getter=None):
        self.surface = None
        self._parent = parent_actor
        self.world = self._parent.get_world()
        self.bp_library = self.world.get_blueprint_library()

        self.display_man = display_man
        self.display_pos = display_pos
        self.timer = CustomTimer()

        self.data = None
        self.birdeye = None
        self.frame = None
        self.active = True
        self.episode_token = episode_token
        self.episode_token_getter = episode_token_getter

        self.time_processing = 0.0
        self.tics_processing = 0
        self.display_man.add_sensor(self)

        self.sensor_item = sensor_type
        sensor_options = {} if options is None else options
        self.sensor = self.init_sensor(
            sensor_type, transform, self._parent, sensor_options
        )

    def init_sensor(self,sensor_item, transform, attached, sensor_options):

        sensor_bp = self.bp_library.find(sensor_item[0])
        if sensor_item[0].startswith('sensor.camera'):
            disp_size = self.display_man.get_display_size()
            sensor_bp.set_attribute('image_size_x', str(disp_size[0]))
            sensor_bp.set_attribute('image_size_y', str(disp_size[1]))
            if sensor_bp.has_attribute('gamma'):
                gamma_correction = 2.2
                sensor_bp.set_attribute('gamma', str(gamma_correction))
        elif sensor_item[0].startswith('sensor.lidar'):
            sensor_bp.set_attribute('dropoff_general_rate', '0.05')
            sensor_bp.set_attribute('points_per_second', '86000')
            sensor_bp.set_attribute('rotation_frequency', '10')
            sensor_bp.set_attribute('dropoff_intensity_limit', sensor_bp.get_attribute('dropoff_intensity_limit').recommended_values[0])
            sensor_bp.set_attribute('dropoff_zero_intensity', sensor_bp.get_attribute('dropoff_zero_intensity').recommended_values[0])
            
        for attr_name, attr_value in sensor_item[3].items():
            sensor_bp.set_attribute(attr_name, attr_value)
            
        for key in sensor_options:
            sensor_bp.set_attribute(key, sensor_options[key])

        sensor = self.world.spawn_actor(sensor_bp,transform,attach_to=attached)
        weak_self = weakref.ref(self)
        sensor.listen(lambda image: CameraManager._parse_image(weak_self, image))
        return sensor

    @staticmethod
    def _parse_image(weak_self, image):
        self = weak_self()
        if not self:
            return
        if not self.active:
            return
        if (
            self.episode_token_getter is not None
            and self.episode_token is not None
            and self.episode_token_getter() != self.episode_token
        ):
            return

        t_start = self.timer.time()
        frame = image.frame
        if self.sensor_item[0].startswith('sensor.lidar'):
            
            disp_size = self.display_man.get_display_size() # 256
            points = np.frombuffer(image.raw_data, dtype=np.float32).reshape(-1, 4)

            d_behind = 8
            obs_range = 40
            pixel_per_meter = disp_size[0] / obs_range
            image = np.zeros((256, 256, 3), dtype=np.uint8)

            # set background is black
            image.fill(0)  
            # render points that is above ground with green.
            high_points = points[points[:, 2] >-2.0]
            high_x = (high_points[:, 0] + d_behind) * pixel_per_meter
            high_y = (high_points[:, 1] + obs_range / 2) * pixel_per_meter
            high_x = np.int32(np.clip(high_x, 0, disp_size[0] - 1))
            high_y = np.int32(np.clip(high_y, 0, disp_size[0] - 1))
            image[high_y, high_x, 1] = 255

            # render points that is below ground with green.
            ground_points = points[points[:, 2] <-2.0]
            ground_x = (ground_points[:, 0] + d_behind) * pixel_per_meter
            ground_y = (ground_points[:, 1] + obs_range / 2) * pixel_per_meter
            ground_x = np.int32(np.clip(ground_x, 0, disp_size[0] - 1))
            ground_y = np.int32(np.clip(ground_y, 0, disp_size[0] - 1))
            image[ground_y, ground_x, 0] = 255

            lidar_img = np.flip(image, axis=1)
            lidar_img = lidar_img.swapaxes(0, 1)
            self.data = lidar_img
            

        elif self.sensor_item[0].startswith('sensor.camera.dvs'):

            # Example of converting the raw_data from a carla.DVSEventArray
            # sensor into a NumPy array and using it as an image
            dvs_events = np.frombuffer(image.raw_data, dtype=np.dtype([
                ('x', np.uint16), ('y', np.uint16), ('t', np.int64), ('pol', bool)]))
            dvs_img = np.zeros((image.height, image.width, 3), dtype=np.uint8)
            # Blue is positive, red is negative
            dvs_img[dvs_events[:]['y'], dvs_events[:]['x'], dvs_events[:]['pol'] * 2] = 255
            
            self.data = dvs_img

        
        elif self.sensor_item[0].startswith('sensor.camera.optical_flow'):
            image = image.get_color_coded_flow()
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            self.data = array
            
        else:

            if len(image.raw_data) == 0:
                disp_size = self.display_man.get_display_size()
                self.data = np.zeros((disp_size[1], disp_size[0], 3), dtype=np.uint8)
                self.frame = frame
                return
            image.convert(self.sensor_item[1])
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            self.data = array

        t_end = self.timer.time()
        self.frame = frame
        self.time_processing += (t_end-t_start)
        self.tics_processing += 1
        pass

    def get_sensor(self):
        return self.sensor

    def get_data(self):
        return self.data

    def wait_for_frame(self, frame, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.frame is not None and self.frame >= frame:
                return True
            time.sleep(0.001)
        return self.frame is not None and self.frame >= frame

    def render(self):
        # if self.surface is not None:
        img = self.display_image()
        if img is None:
            return
        if not self.display_man.render_enabled():
            return
        surface_size = (int(img.shape[0]), int(img.shape[1]))
        if self.surface is None or self.surface.get_size() != surface_size:
            self.surface = pygame.Surface(surface_size).convert()
        pygame.surfarray.blit_array(self.surface, img)
        offset = self.display_man.get_display_offset(self.display_pos)
        self.display_man.display.blit(self.surface, offset)

    def display_image(self):
        if self.data is None:
            return None
        img = self.data.swapaxes(0, 1).copy()

        if self.sensor_item[0].startswith('sensor.lidar') and self.birdeye is not None:
            birdeye = np.flip(self.birdeye, axis=1)
            birdeye = np.rot90(birdeye, 1)
            img[:, :, 2] = (
                (birdeye[:, :, 0] <= 10)
                * (birdeye[:, :, 1] <= 10)
                * (birdeye[:, :, 2] >= 240)
                * 255
            )
        return np.ascontiguousarray(img)

    def destroy(self):
        self.deactivate()
        if self.sensor is not None:
            safe_stop_sensor(self.sensor)
            self.sensor.destroy()

    def deactivate(self):
        self.active = False

class LaneInvasionSensor(object):
    def __init__(self, parent_actor, hud = None):
        self.sensor = None
        self.active = True
        self.history = []

        # If the spawn object is not a vehicle, we cannot use the Lane Invasion Sensor
        if parent_actor.type_id.startswith("vehicle."):
            self._parent = parent_actor
            #self.hud = hud
            world = self._parent.get_world()
            bp = world.get_blueprint_library().find('sensor.other.lane_invasion')
            self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
            # We need to pass the lambda a weak reference to self to avoid circular
            # reference.
            weak_self = weakref.ref(self)
            self.sensor.listen(lambda event: LaneInvasionSensor._on_invasion(weak_self, event))
    
    def get_invasion_history(self):
        return self.history

    def deactivate(self):
        self.active = False

    def destroy(self):
        if self.sensor is not None:
            safe_stop_sensor(self.sensor)
            self.sensor.destroy()

    @staticmethod
    def _on_invasion(weak_self, event):
        self = weak_self()
        if not self or not self.active:
            return
        lane_types = set(x.type for x in event.crossed_lane_markings)
        self.history.append(
            {
                "frame": getattr(event, "frame", None),
                "types": lane_types,
            }
        )
        if len(self.history) > 4000:
            self.history.pop(0)

class CollisionSensor(object):
    def __init__(self, parent_actor, episode_token=None, episode_token_getter=None):
        self.sensor = None
        self.history = []
        self._parent = parent_actor
        self.active = True
        self.episode_token = episode_token
        self.episode_token_getter = episode_token_getter
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.collision')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: CollisionSensor._on_collision(weak_self, event))

    def get_collision_history(self):
        history = collections.defaultdict(int)
        for frame, intensity in self.history:
            history[frame] += intensity
        return history
    
    def destroy(self):
        self.deactivate()
        if self.sensor is not None:
            safe_stop_sensor(self.sensor)
            self.sensor.destroy()

    def deactivate(self):
        self.active = False

    @staticmethod
    def _on_collision(weak_self, event):
        self = weak_self()
        if not self:
            return
        if not self.active:
            return
        if (
            self.episode_token_getter is not None
            and self.episode_token is not None
            and self.episode_token_getter() != self.episode_token
        ):
            return
        impulse = event.normal_impulse
        intensity = math.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)
        self.history.append((event.frame, intensity))
        if len(self.history) > 4000:
            self.history.pop(0)
        # print('collision intensity:' ,intensity)

class GnssSensor(object):
    def __init__(self, parent_actor):
        self.sensor = None
        self._parent = parent_actor
        self.lat = 0.0
        self.lon = 0.0
        self.data = None
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.gnss')
        self.sensor = world.spawn_actor(bp, carla.Transform(carla.Location(x=1.0, z=2.8)), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: GnssSensor._on_gnss_event(weak_self, event))

    def destroy(self):
        safe_stop_sensor(self.sensor)
        self.sensor.destroy()
    
    def get_data(self):
        return self.data

    @staticmethod
    def _on_gnss_event(weak_self, event):
        self = weak_self()
        if not self:
            return
        self.lat = event.latitude
        self.lon = event.longitude
        self.data = [self.lat, self.lon]
        # print('gnss lat %.4f ,lon %.4f'%(self.lat,self.lon ))

class IMUSensor(object):
    def __init__(self, parent_actor):
        self.sensor = None
        self._parent = parent_actor
        self.accelerometer = (0.0, 0.0, 0.0)
        self.gyroscope = (0.0, 0.0, 0.0)
        self.compass = 0.0
        self.data = []
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.imu')
        self.sensor = world.spawn_actor(
            bp, carla.Transform(), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(
            lambda sensor_data: IMUSensor._IMU_callback(weak_self, sensor_data))
    
    def get_data(self):
        return self.data
    
    def destroy(self):
        safe_stop_sensor(self.sensor)
        self.sensor.destroy()

    @staticmethod
    def _IMU_callback(weak_self, sensor_data):
        self = weak_self()
        if not self:
            return
        limits = (-99.9, 99.9)
        self.accelerometer = (
            max(limits[0], min(limits[1], sensor_data.accelerometer.x)),
            max(limits[0], min(limits[1], sensor_data.accelerometer.y)),
            max(limits[0], min(limits[1], sensor_data.accelerometer.z)))
        self.gyroscope = (
            max(limits[0], min(limits[1], math.degrees(sensor_data.gyroscope.x))),
            max(limits[0], min(limits[1], math.degrees(sensor_data.gyroscope.y))),
            max(limits[0], min(limits[1], math.degrees(sensor_data.gyroscope.z))))
        self.compass = math.degrees(sensor_data.compass)
        self.data = [self.accelerometer,self.gyroscope,self.compass]
        # print('acc , gyroscope  , compass f' ,
        #     self.accelerometer,self.gyroscope,self.compass)
        
class RadarSensor(object):
    def __init__(self, parent_actor):
        self.sensor = None
        self._parent = parent_actor
        bound_x = 0.5 + self._parent.bounding_box.extent.x
        bound_z = 0.5 + self._parent.bounding_box.extent.z
        self.data = None

        self.velocity_range = 7.5 # m/s
        world = self._parent.get_world()
        self.debug = world.debug
        bp = world.get_blueprint_library().find('sensor.other.radar')
        bp.set_attribute('horizontal_fov', str(35))
        bp.set_attribute('vertical_fov', str(20))
        self.sensor = world.spawn_actor(
            bp,
            carla.Transform(
                carla.Location(x=bound_x + 0.05, z=bound_z+0.05),
                carla.Rotation(pitch=5)),
            attach_to=self._parent)
        # We need a weak reference to self to avoid circular reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(
            lambda radar_data: RadarSensor._Radar_callback(weak_self, radar_data))
    
    def destroy(self):
        safe_stop_sensor(self.sensor)
        self.sensor.destroy()
    
    def get_data(self):
        return self.data
    
    def render(self):
        if self.surface is not None:
            offset = self.display_man.get_display_offset(self.display_pos)
            self.display_man.display.blit(self.surface, offset)

    @staticmethod
    def _Radar_callback(weak_self, radar_data):
        self = weak_self()
        if not self:
            return
        # To get a numpy [[vel, altitude, azimuth, depth],...[,,,]]:
        points = np.frombuffer(radar_data.raw_data, dtype=np.dtype('f4'))
        self.data = np.reshape(points, (len(radar_data), 4))

        current_rot = radar_data.transform.rotation
        for detect in radar_data:
            azi = math.degrees(detect.azimuth)
            alt = math.degrees(detect.altitude)
            # The 0.25 adjusts a bit the distance so the dots can
            # be properly seen
            fw_vec = carla.Vector3D(x=detect.depth - 0.25)
            carla.Transform(
                carla.Location(),
                carla.Rotation(
                    pitch=current_rot.pitch + alt,
                    yaw=current_rot.yaw + azi,
                    roll=current_rot.roll)).transform(fw_vec)

            def clamp(min_v, max_v, value):
                return max(min_v, min(value, max_v))

            norm_velocity = detect.velocity / self.velocity_range # range [-1, 1]
            r = int(clamp(0.0, 1.0, 1.0 - norm_velocity) * 255.0)
            g = int(clamp(0.0, 1.0, 1.0 - abs(norm_velocity)) * 255.0)
            b = int(abs(clamp(- 1.0, 0.0, - 1.0 - norm_velocity)) * 255.0)
            self.debug.draw_point(
                radar_data.transform.location + fw_vec,
                size=0.075,
                life_time=0.06,
                persistent_lines=False,
                color=carla.Color(r, g, b))

def run_simulation(args, client):
    """
    This function performed one test run using the args parameters
    and connecting to the carla client passed.
    """

    display_manager = None
    vehicle = None
    vehicle_list = []

    try:
        # Getting the world and
        world = client.get_world()
        original_settings = world.get_settings()

        if args.sync:
            traffic_manager = client.get_trafficmanager(8000)
            settings = world.get_settings()
            traffic_manager.set_synchronous_mode(True)
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 0.05
            world.apply_settings(settings)


        # Instanciating the vehicle to which we attached the sensors
        bp = world.get_blueprint_library().filter('charger_2020')[0]
        vehicle = world.spawn_actor(bp, random.choice(world.get_map().get_spawn_points()))
        vehicle_list.append(vehicle)
        vehicle.set_autopilot(True)

        # Display Manager organize all the sensors an its display in a window
        # If can easily configure the grid and the total window size
        display_manager = DisplayManager(grid_size=[2, 3], window_size=[args.width, args.height])
        sensor_list = []
        camera1 = CameraManager(Cameras['rgb'], vehicle, carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=-90)), 
                      display_manager,  display_pos=[0, 0])
        sensor_list.append(camera1.sensor)
        camera2 = CameraManager(Cameras['rgb'], vehicle, carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=0)), 
                      display_manager,  display_pos=[0, 1])
        sensor_list.append(camera2.sensor)
        camera3 = CameraManager(Cameras['rgb'], vehicle, carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=90)), 
                      display_manager,  display_pos=[0, 2])
        sensor_list.append(camera3.sensor)
        camera4 = CameraManager(Cameras['rgb'], vehicle, carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=180)), 
                      display_manager,  display_pos=[1, 1])
        sensor_list.append(camera4.sensor)
        # camera5 = CameraManager(Cameras['lidar'], vehicle, carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=0)), 
        #               display_manager,  display_pos=[1, 0])
        # sensor_list.append(camera5.sensor)
        camera6 = CameraManager(Cameras['semantic2'], vehicle,carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=0)), 
                      display_manager,  display_pos=[1, 2])
        sensor_list.append(camera6.sensor)

        # collisin = CollisionSensor(vehicle)
        # sensor_list.append(collisin.sensor)
        # laneinvasion = LaneInvasionSensor(vehicle)
        # sensor_list.append(laneinvasion.sensor)
        # gnss = GnssSensor(vehicle)
        # sensor_list.append(gnss.sensor)
        # imu = IMUSensor(vehicle)
        # sensor_list.append(imu.sensor)
        # radar = RadarSensor(vehicle)
        # sensor_list.append(radar.sensor)

        #Simulation loop
        call_exit = False
        while True:
            # Carla Tick
            if args.sync:
                world.tick()
            else:
                world.wait_for_tick()

            # act = carla.VehicleControl(
            #     throttle=float(2.0),
            #     steer=float(0.0),
            #     brake=float(0.0))
            # vehicle.apply_control(act)
            # Render received data
            display_manager.render()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    call_exit = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == K_ESCAPE or event.key == K_q:
                        call_exit = True
                        break

            if call_exit:
                break

    finally:
        for s in sensor_list:
            safe_stop_sensor(s)
            s.destroy()
        for v in vehicle_list:
            v.destroy()


        client.apply_batch([carla.command.DestroyActor(x) for x in vehicle_list])
        world.apply_settings(original_settings)

def main():
    argparser = argparse.ArgumentParser(
        description='CARLA Sensor tutorial')
    argparser.add_argument(
        '--host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '-p', '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')
    argparser.add_argument(
        '--sync',
        action='store_true',
        help='Synchronous mode execution')
    argparser.add_argument(
        '--async',
        dest='sync',
        action='store_false',
        help='Asynchronous mode execution')
    argparser.set_defaults(sync=True)
    argparser.add_argument(
        '--res',
        metavar='WIDTHxHEIGHT',
        default='1280x720',
        help='window resolution (default: 1280x720)')

    args = argparser.parse_args()

    args.width, args.height = [int(x) for x in args.res.split('x')]

    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(5.0)

        run_simulation(args, client)

    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')


if __name__ == '__main__':
    print(__name__)
    main()
