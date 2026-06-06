#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from multiprocessing import Process, Queue
from queue import Empty
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pygame

try:
    import carla
except ImportError as e:
    raise SystemExit(
        "未找到 carla Python API。请先将 CARLA_0.9.16/PythonAPI/carla/dist/*.egg 加入 PYTHONPATH。"
    ) from e


CARLA_SH = "/home/li/桌面/CARLA_0.9.16/CarlaUE4.sh"
CARLA_HOST = "127.0.0.1"
RPC_PORT = 2000
STREAMING_PORT = 2001
TM_PORT = 8000
MAP_NAME = "Town03"
WINDOW_W = 1720
WINDOW_H = 980
SERVER_BOOT_WAIT = 18.0
CLIENT_TIMEOUT = 20.0
ROAD_SAMPLE = 0.35
GRID_TARGET_PX = 150
MIN_SCALE = 0.03
MAX_SCALE = 220.0
INITIAL_MARGIN_M = 70.0
CLICK_DRAG_THRESHOLD = 5.0
FPS = 120
STATIC_BASE_PPM = 6.0
LANE_MARKING_MIN_PX = 1
LANE_MARKING_MAX_PX = 6
SPAWN_POINT_RADIUS_PX = 3
SPAWN_LABEL_MIN_SCALE = 0.75
ACTOR_REFRESH_HZ = 30.0
TILE_MARGIN_PX = 128

BG = (247, 247, 247)
ROAD_FILL = (66, 66, 66)
ROAD_EDGE = (90, 90, 90)
LANE_WHITE = (255, 255, 255)
LANE_YELLOW = (245, 220, 70)
GRID = (194, 194, 194)
AXIS = (0, 0, 0)
TEXT = (10, 10, 10)
PANEL = (255, 255, 255, 235)
POINT_COLOR = (210, 20, 20)
SPAWN_POINT_COLOR = (30, 30, 30)
OBSTACLE_VEHICLE = (0, 0, 0)
OBSTACLE_WALKER = (70, 70, 70)
OBSTACLE_OTHER = (110, 110, 110)


@dataclass
class Ports:
    host: str = CARLA_HOST
    rpc: int = RPC_PORT
    streaming: int = STREAMING_PORT
    traffic_manager: int = TM_PORT


@dataclass
class Segment:
    pts: np.ndarray
    bbox: Tuple[float, float, float, float]
    color: Tuple[int, int, int]
    width_m: float
    dashed: bool = False


class CarlaServer:
    def __init__(self, sh_path: str, ports: Ports):
        self.sh_path = sh_path
        self.ports = ports
        self.proc: Optional[subprocess.Popen] = None

    def start(self) -> None:
        if not os.path.exists(self.sh_path):
            raise FileNotFoundError(f"CARLA 启动脚本不存在: {self.sh_path}")
        cmd = [
            self.sh_path,
            f"-carla-rpc-port={self.ports.rpc}",
            "-quality-level=Epic",
            "-windowed",
            "-ResX=1280",
            "-ResY=720",
            "-RenderOffScreen=false",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass


def popup_worker(q: Queue) -> None:
    import tkinter as tk

    root = tk.Tk()
    root.title("点击点坐标记录")
    root.geometry("500x460")

    title = tk.Label(root, text="顺序记录点击坐标", font=("DejaVu Sans", 12, "bold"))
    title.pack(pady=8)

    listbox = tk.Listbox(root, font=("DejaVu Sans Mono", 11), width=52, height=17)
    listbox.pack(fill="both", expand=True, padx=10, pady=4)

    footer_var = tk.StringVar(value="关闭此窗口可结束记录")
    footer = tk.Label(root, textvariable=footer_var, anchor="w")
    footer.pack(fill="x", padx=10, pady=(0, 8))

    def poll_queue() -> None:
        try:
            while True:
                item = q.get_nowait()
                if item is None:
                    root.destroy()
                    return
                idx, x, y = item
                listbox.insert(tk.END, f"{idx:03d}: x={x: .4f} m, y={y: .4f} m")
                listbox.see(tk.END)
                footer_var.set(f"已记录 {idx} 个点")
        except Empty:
            pass
        root.after(35, poll_queue)

    root.after(35, poll_queue)
    root.mainloop()


class PointRecorder:
    def __init__(self):
        self.queue: Optional[Queue] = None
        self.proc: Optional[Process] = None
        self.count = 0
        self.points: List[Tuple[float, float]] = []

    def _ensure(self) -> None:
        if self.proc is not None and self.proc.is_alive():
            return
        self.close()
        self.queue = Queue()
        self.proc = Process(target=popup_worker, args=(self.queue,), daemon=True)
        self.proc.start()
        time.sleep(0.05)

    def add_point(self, x: float, y: float) -> None:
        self._ensure()
        self.count += 1
        self.points.append((float(x), float(y)))
        if self.proc is not None and self.proc.is_alive() and self.queue is not None:
            self.queue.put((self.count, float(x), float(y)))

    def close(self) -> None:
        if self.queue is not None:
            try:
                self.queue.put(None)
            except Exception:
                pass
        if self.proc is not None:
            self.proc.join(timeout=0.2)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(timeout=0.2)
        self.proc = None
        self.queue = None


class CarlaMapViewer:
    def __init__(self):
        self.ports = Ports()
        self.server = CarlaServer(CARLA_SH, self.ports)
        self.client: Optional[carla.Client] = None
        self.world: Optional[carla.World] = None
        self.carla_map: Optional[carla.Map] = None

        self.font = None
        self.small_font = None
        self.tiny_font = None
        self.screen: Optional[pygame.Surface] = None
        self.clock: Optional[pygame.time.Clock] = None

        self.bounds: Optional[Tuple[float, float, float, float]] = None
        self.base_ppm = STATIC_BASE_PPM
        self.base_surface: Optional[pygame.Surface] = None
        self.pyramid: List[Tuple[float, pygame.Surface]] = []

        self.scale = 1.0
        self.offset = np.zeros(2, dtype=np.float64)
        self.dragging = False
        self.mouse_down: Optional[np.ndarray] = None
        self.offset_on_mouse_down: Optional[np.ndarray] = None
        self.mouse_world = np.zeros(2, dtype=np.float64)

        self.road_segments: List[Segment] = []
        self.left_mark_segments: List[Segment] = []
        self.right_mark_segments: List[Segment] = []
        self.dynamic_actor_cache: List[Tuple[np.ndarray, Tuple[int, int, int]]] = []
        self.last_actor_refresh = 0.0
        self.recorder = PointRecorder()

        self.spawn_points_xy: Optional[np.ndarray] = None
        self.spawn_label_cache: Dict[int, pygame.Surface] = {}
        self.last_clicked_world: Optional[np.ndarray] = None

    def connect(self) -> None:
        self.server.start()
        time.sleep(SERVER_BOOT_WAIT)
        t0 = time.time()
        last_error = None
        while time.time() - t0 < 45.0:
            try:
                client = carla.Client(self.ports.host, self.ports.rpc)
                client.set_timeout(CLIENT_TIMEOUT)
                world = client.load_world(MAP_NAME)
                time.sleep(1.5)
                self.client = client
                self.world = world
                self.carla_map = world.get_map()
                settings = world.get_settings()
                if settings.no_rendering_mode:
                    settings.no_rendering_mode = False
                    world.apply_settings(settings)
                return
            except Exception as e:
                last_error = e
                time.sleep(1.0)
        raise RuntimeError(f"CARLA 连接失败: {last_error}")

    def init_pygame(self) -> None:
        pygame.init()
        pygame.font.init()
        pygame.display.set_caption("CARLA Town03 官方全局坐标系俯视图")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H), pygame.RESIZABLE | pygame.DOUBLEBUF)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("DejaVu Sans", 18)
        self.small_font = pygame.font.SysFont("DejaVu Sans", 15)
        self.tiny_font = pygame.font.SysFont("DejaVu Sans Mono", 13)

    def _mark_color(self, lane_marking) -> Optional[Tuple[int, int, int]]:
        if lane_marking is None:
            return None
        try:
            if int(lane_marking.type) == int(carla.LaneMarkingType.NONE):
                return None
        except Exception:
            return None
        try:
            return LANE_YELLOW if lane_marking.color == carla.LaneMarkingColor.Yellow else LANE_WHITE
        except Exception:
            return LANE_WHITE

    def _mark_dashed(self, lane_marking) -> bool:
        if lane_marking is None:
            return False
        dashed_types = {
            carla.LaneMarkingType.Broken,
            carla.LaneMarkingType.BrokenBroken,
            carla.LaneMarkingType.SolidBroken,
            carla.LaneMarkingType.BrokenSolid,
        }
        try:
            return lane_marking.type in dashed_types
        except Exception:
            return False

    def _bbox_from_points(self, pts: np.ndarray) -> Tuple[float, float, float, float]:
        mn = pts.min(axis=0)
        mx = pts.max(axis=0)
        return (float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1]))

    def _follow_lane_chain(self, wp: carla.Waypoint) -> List[carla.Waypoint]:
        chain = [wp]
        current = wp
        seen = {(wp.road_id, wp.section_id, wp.lane_id, round(wp.s, 2))}
        while True:
            nxt = current.next(ROAD_SAMPLE)
            if not nxt:
                break
            candidate = nxt[0]
            key = (candidate.road_id, candidate.section_id, candidate.lane_id, round(candidate.s, 2))
            if key in seen:
                break
            if candidate.road_id != wp.road_id or candidate.section_id != wp.section_id or candidate.lane_id != wp.lane_id:
                break
            chain.append(candidate)
            seen.add(key)
            current = candidate
        return chain

    def build_geometry(self) -> None:
        assert self.carla_map is not None
        spawn_points = self.carla_map.get_spawn_points()
        self.spawn_points_xy = np.array([[p.location.x, p.location.y] for p in spawn_points], dtype=np.float64)

        waypoints = self.carla_map.generate_waypoints(ROAD_SAMPLE)
        if not waypoints:
            raise RuntimeError("地图 waypoint 为空")

        pts = np.array([[w.transform.location.x, w.transform.location.y] for w in waypoints], dtype=np.float64)
        all_pts = np.vstack([pts, self.spawn_points_xy]) if len(self.spawn_points_xy) else pts
        mn = all_pts.min(axis=0) - INITIAL_MARGIN_M
        mx = all_pts.max(axis=0) + INITIAL_MARGIN_M
        self.bounds = (float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1]))

        topology = self.carla_map.get_topology()
        starts = []
        seen = set()
        for a, _ in topology:
            key = (a.road_id, a.section_id, a.lane_id)
            if key not in seen:
                seen.add(key)
                starts.append(a)

        roads: List[Segment] = []
        left_marks: List[Segment] = []
        right_marks: List[Segment] = []
        for start in starts:
            chain = self._follow_lane_chain(start)
            if len(chain) < 2:
                continue
            centers = []
            left_pts = []
            right_pts = []
            widths = []
            left_color = None
            right_color = None
            left_dashed = False
            right_dashed = False

            for w in chain:
                loc = w.transform.location
                yaw = math.radians(w.transform.rotation.yaw)
                right = np.array([math.sin(yaw), -math.cos(yaw)], dtype=np.float64)
                center = np.array([loc.x, loc.y], dtype=np.float64)
                half = max(1.4, float(w.lane_width) * 0.5)
                centers.append(center)
                left_pts.append(center - right * half)
                right_pts.append(center + right * half)
                widths.append(float(w.lane_width))
                if left_color is None:
                    left_color = self._mark_color(w.left_lane_marking)
                    left_dashed = self._mark_dashed(w.left_lane_marking)
                if right_color is None:
                    right_color = self._mark_color(w.right_lane_marking)
                    right_dashed = self._mark_dashed(w.right_lane_marking)

            centers_np = np.asarray(centers, dtype=np.float64)
            left_np = np.asarray(left_pts, dtype=np.float64)
            right_np = np.asarray(right_pts, dtype=np.float64)
            width_m = max(3.0, float(np.median(widths)))
            roads.append(Segment(centers_np, self._bbox_from_points(centers_np), ROAD_FILL, width_m, False))
            if left_color is not None:
                left_marks.append(Segment(left_np, self._bbox_from_points(left_np), left_color, 0.18, left_dashed))
            if right_color is not None:
                right_marks.append(Segment(right_np, self._bbox_from_points(right_np), right_color, 0.18, right_dashed))

        self.road_segments = roads
        self.left_mark_segments = left_marks
        self.right_mark_segments = right_marks

    def world_to_base_px(self, pts: np.ndarray) -> np.ndarray:
        x0, y0, _, y1 = self.bounds
        x = (pts[:, 0] - x0) * self.base_ppm
        y = (y1 - pts[:, 1]) * self.base_ppm
        return np.column_stack([x, y])

    def world_to_screen(self, pts: np.ndarray) -> np.ndarray:
        if pts.ndim == 1:
            pts = pts.reshape(1, 2)
        x0, _, _, y1 = self.bounds
        out = np.empty_like(pts, dtype=np.float64)
        out[:, 0] = (pts[:, 0] - x0) * self.scale + self.offset[0]
        out[:, 1] = (y1 - pts[:, 1]) * self.scale + self.offset[1]
        return out

    def screen_to_world(self, pos: Tuple[int, int]) -> np.ndarray:
        x0, _, _, y1 = self.bounds
        return np.array([
            (pos[0] - self.offset[0]) / self.scale + x0,
            y1 - (pos[1] - self.offset[1]) / self.scale,
        ], dtype=np.float64)

    def _visible_world_rect(self) -> Tuple[float, float, float, float]:
        assert self.screen is not None
        tl = self.screen_to_world((0, 0))
        br = self.screen_to_world(self.screen.get_size())
        return (
            float(min(tl[0], br[0])),
            float(min(tl[1], br[1])),
            float(max(tl[0], br[0])),
            float(max(tl[1], br[1])),
        )

    def _intersects(self, a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], margin: float = 0.0) -> bool:
        return not (a[2] < b[0] - margin or a[0] > b[2] + margin or a[3] < b[1] - margin or a[1] > b[3] + margin)

    def _draw_world_polyline(self, surface: pygame.Surface, pts_world: np.ndarray, color: Tuple[int, int, int], width_px: int, dashed: bool) -> None:
        pts = self.world_to_base_px(pts_world)
        if len(pts) < 2:
            return
        if not dashed:
            pygame.draw.lines(surface, color, False, pts.astype(np.int32).tolist(), width_px)
            return
        dash_px = max(6, int(round(2.5 * self.base_ppm)))
        gap_px = max(4, int(round(1.4 * self.base_ppm)))
        for i in range(len(pts) - 1):
            p0 = pts[i]
            p1 = pts[i + 1]
            vec = p1 - p0
            seg_len = float(np.linalg.norm(vec))
            if seg_len < 1e-6:
                continue
            direction = vec / seg_len
            dist = 0.0
            while dist < seg_len:
                a = p0 + direction * dist
                b = p0 + direction * min(seg_len, dist + dash_px)
                pygame.draw.line(surface, color, a, b, width_px)
                dist += dash_px + gap_px

    def build_static_pyramid(self) -> None:
        x0, y0, x1, y1 = self.bounds
        w = max(1, int(math.ceil((x1 - x0) * self.base_ppm)))
        h = max(1, int(math.ceil((y1 - y0) * self.base_ppm)))
        base = pygame.Surface((w, h)).convert()
        base.fill(BG)

        for seg in self.road_segments:
            pts = self.world_to_base_px(seg.pts)
            width_px = max(2, int(round(seg.width_m * self.base_ppm * 1.10)))
            pygame.draw.lines(base, ROAD_FILL, False, pts.astype(np.int32).tolist(), width_px)
            edge_px = max(1, int(round(width_px * 0.15)))
            pygame.draw.lines(base, ROAD_EDGE, False, pts.astype(np.int32).tolist(), edge_px)

        for seg in self.left_mark_segments:
            width_px = max(1, min(3, int(round(seg.width_m * self.base_ppm * 2.2))))
            self._draw_world_polyline(base, seg.pts, seg.color, width_px, seg.dashed)
        for seg in self.right_mark_segments:
            width_px = max(1, min(3, int(round(seg.width_m * self.base_ppm * 2.2))))
            self._draw_world_polyline(base, seg.pts, seg.color, width_px, seg.dashed)

        if self.spawn_points_xy is not None:
            sp = self.world_to_base_px(self.spawn_points_xy)
            for p in sp.astype(np.int32):
                pygame.draw.circle(base, SPAWN_POINT_COLOR, p, SPAWN_POINT_RADIUS_PX)

        self.base_surface = base
        self.pyramid = [(self.base_ppm, base)]
        current_ppm = self.base_ppm
        current = base
        while current.get_width() > 900 and current.get_height() > 900:
            current_ppm /= 2.0
            next_size = (max(1, current.get_width() // 2), max(1, current.get_height() // 2))
            current = pygame.transform.smoothscale(current, next_size)
            self.pyramid.append((current_ppm, current))

    def fit_initial_view(self) -> None:
        assert self.screen is not None
        x0, y0, x1, y1 = self.bounds
        ww, wh = self.screen.get_size()
        sx = max(1e-6, (ww - 100) / (x1 - x0))
        sy = max(1e-6, (wh - 100) / (y1 - y0))
        self.scale = max(0.35, min(sx, sy))
        map_px = np.array([(x1 - x0) * self.scale, (y1 - y0) * self.scale], dtype=np.float64)
        self.offset = (np.array([ww, wh], dtype=np.float64) - map_px) * 0.5

    def choose_grid_step(self) -> float:
        raw = GRID_TARGET_PX / max(self.scale, 1e-9)
        exp = math.floor(math.log10(max(raw, 1e-9)))
        base = 10 ** exp
        for m in (1, 2, 5, 10):
            step = m * base
            if step * self.scale >= 95:
                return step
        return 10 * base

    def _select_pyramid_surface(self) -> Tuple[float, pygame.Surface]:
        target = self.scale
        best = self.pyramid[-1]
        for ppm, surf in self.pyramid:
            best = (ppm, surf)
            if ppm >= target:
                break
        return best

    def _draw_static(self) -> None:
        assert self.screen is not None
        ppm, surf = self._select_pyramid_surface()
        ratio = self.scale / ppm
        sw, sh = self.screen.get_size()
        left_world, min_y, max_x_world, max_y = self._visible_world_rect()
        x0, _, _, y1 = self.bounds

        src_x = (left_world - x0) * ppm
        src_y = (y1 - max_y) * ppm
        src_w = sw / ratio
        src_h = sh / ratio

        x_start = max(0.0, src_x - TILE_MARGIN_PX / max(ratio, 1e-6))
        y_start = max(0.0, src_y - TILE_MARGIN_PX / max(ratio, 1e-6))
        x_end = min(float(surf.get_width()), src_x + src_w + TILE_MARGIN_PX / max(ratio, 1e-6))
        y_end = min(float(surf.get_height()), src_y + src_h + TILE_MARGIN_PX / max(ratio, 1e-6))

        rect = pygame.Rect(
            int(math.floor(x_start)),
            int(math.floor(y_start)),
            max(1, int(math.ceil(x_end - x_start))),
            max(1, int(math.ceil(y_end - y_start))),
        )
        tile = surf.subsurface(rect)
        dst_size = (
            max(1, int(round(rect.width * ratio))),
            max(1, int(round(rect.height * ratio))),
        )
        scaled = pygame.transform.scale(tile, dst_size)
        dst_x = int(round((rect.x - src_x) * ratio))
        dst_y = int(round((rect.y - src_y) * ratio))
        self.screen.blit(scaled, (dst_x, dst_y))

    def _draw_dashed_polyline(self, pts: np.ndarray, color: Tuple[int, int, int], width_px: int) -> None:
        assert self.screen is not None
        dash_px = max(8, int(2.4 * self.scale))
        gap_px = max(5, int(1.4 * self.scale))
        for i in range(len(pts) - 1):
            p0 = pts[i]
            p1 = pts[i + 1]
            vec = p1 - p0
            seg_len = float(np.linalg.norm(vec))
            if seg_len < 1e-6:
                continue
            direction = vec / seg_len
            dist = 0.0
            while dist < seg_len:
                a = p0 + direction * dist
                b = p0 + direction * min(seg_len, dist + dash_px)
                pygame.draw.line(self.screen, color, a, b, width_px)
                dist += dash_px + gap_px

    def _draw_polyline_segments(self, segments: Sequence[Segment]) -> None:
        assert self.screen is not None
        if self.scale < self.base_ppm * 0.85:
            return
        vr = self._visible_world_rect()
        margin = 10.0 / max(self.scale, 1e-9)
        for seg in segments:
            if not self._intersects(seg.bbox, vr, margin):
                continue
            pts = self.world_to_screen(seg.pts)
            width_px = max(LANE_MARKING_MIN_PX, min(LANE_MARKING_MAX_PX, int(round(seg.width_m * self.scale * 2.1))))
            if seg.dashed:
                self._draw_dashed_polyline(pts, seg.color, width_px)
            else:
                pygame.draw.lines(self.screen, seg.color, False, pts.astype(np.int32).tolist(), width_px)

    def _draw_axes(self) -> None:
        assert self.screen is not None
        axis_len = max(35.0, 160.0 / max(self.scale, 1e-6))
        o = self.world_to_screen(np.array([[0.0, 0.0]], dtype=np.float64))[0]
        px = self.world_to_screen(np.array([[axis_len, 0.0]], dtype=np.float64))[0]
        py = self.world_to_screen(np.array([[0.0, axis_len]], dtype=np.float64))[0]
        pygame.draw.line(self.screen, AXIS, o, px, 3)
        pygame.draw.line(self.screen, AXIS, o, py, 3)
        pygame.draw.circle(self.screen, AXIS, o.astype(np.int32), 4)
        self.screen.blit(self.font.render("+X", True, AXIS), (px[0] + 6, px[1] - 12))
        self.screen.blit(self.font.render("+Y", True, AXIS), (py[0] + 6, py[1] - 12))
        self.screen.blit(self.small_font.render("O(0,0)", True, AXIS), (o[0] + 6, o[1] + 4))

    def _draw_grid(self) -> None:
        assert self.screen is not None
        step = self.choose_grid_step()
        min_x, min_y, max_x, max_y = self._visible_world_rect()
        x = math.floor(min_x / step) * step
        y = math.floor(min_y / step) * step
        label_step = 1 if step >= 20 else 2 if step >= 5 else 4 if step >= 1 else 8
        ix = 0
        while x <= max_x + 1e-9:
            p0 = self.world_to_screen(np.array([[x, min_y]], dtype=np.float64))[0]
            p1 = self.world_to_screen(np.array([[x, max_y]], dtype=np.float64))[0]
            pygame.draw.line(self.screen, GRID, p0, p1, 1)
            if ix % label_step == 0:
                txt = self.tiny_font.render(f"x={x:.3f}", True, TEXT)
                self.screen.blit(txt, (p0[0] + 3, 4))
            x += step
            ix += 1
        iy = 0
        while y <= max_y + 1e-9:
            p0 = self.world_to_screen(np.array([[min_x, y]], dtype=np.float64))[0]
            p1 = self.world_to_screen(np.array([[max_x, y]], dtype=np.float64))[0]
            pygame.draw.line(self.screen, GRID, p0, p1, 1)
            if iy % label_step == 0:
                txt = self.tiny_font.render(f"y={y:.3f}", True, TEXT)
                self.screen.blit(txt, (5, p0[1] + 2))
            y += step
            iy += 1

    def _actor_polygon_world(self, actor) -> Optional[np.ndarray]:
        try:
            bb = actor.bounding_box
            tf = actor.get_transform()
            verts = [
                carla.Location(x=bb.extent.x, y=bb.extent.y, z=0.0),
                carla.Location(x=-bb.extent.x, y=bb.extent.y, z=0.0),
                carla.Location(x=-bb.extent.x, y=-bb.extent.y, z=0.0),
                carla.Location(x=bb.extent.x, y=-bb.extent.y, z=0.0),
            ]
            out = []
            for v in verts:
                p = tf.transform(bb.location + v)
                out.append([p.x, p.y])
            return np.asarray(out, dtype=np.float64)
        except Exception:
            return None

    def _refresh_dynamic_actors(self) -> None:
        now = time.time()
        if now - self.last_actor_refresh < 1.0 / ACTOR_REFRESH_HZ:
            return
        assert self.world is not None
        vr = self._visible_world_rect()
        expanded = (vr[0] - 35.0, vr[1] - 35.0, vr[2] + 35.0, vr[3] + 35.0)
        cache: List[Tuple[np.ndarray, Tuple[int, int, int]]] = []
        actors = self.world.get_actors()
        for actor in actors:
            tid = actor.type_id
            if tid.startswith("sensor.") or tid.startswith("spectator"):
                continue
            poly = self._actor_polygon_world(actor)
            if poly is None:
                continue
            bbox = self._bbox_from_points(poly)
            if not self._intersects(bbox, expanded):
                continue
            if tid.startswith("vehicle."):
                color = OBSTACLE_VEHICLE
            elif tid.startswith("walker."):
                color = OBSTACLE_WALKER
            else:
                color = OBSTACLE_OTHER
            cache.append((poly, color))
        self.dynamic_actor_cache = cache
        self.last_actor_refresh = now

    def _draw_dynamic_actors(self) -> None:
        assert self.screen is not None
        self._refresh_dynamic_actors()
        for poly_world, color in self.dynamic_actor_cache:
            pts = self.world_to_screen(poly_world)
            pygame.draw.polygon(self.screen, color, pts.astype(np.int32).tolist(), 0)
            pygame.draw.polygon(self.screen, LANE_WHITE, pts.astype(np.int32).tolist(), 1 if self.scale > 1.5 else 0)

    def _draw_spawn_points(self) -> None:
        assert self.screen is not None
        if self.spawn_points_xy is None or len(self.spawn_points_xy) == 0:
            return
        vr = self._visible_world_rect()
        mask = (
            (self.spawn_points_xy[:, 0] >= vr[0])
            & (self.spawn_points_xy[:, 0] <= vr[2])
            & (self.spawn_points_xy[:, 1] >= vr[1])
            & (self.spawn_points_xy[:, 1] <= vr[3])
        )
        idxs = np.nonzero(mask)[0]
        if len(idxs) == 0:
            return
        pts = self.world_to_screen(self.spawn_points_xy[idxs]).astype(np.int32)
        for idx, p in zip(idxs.tolist(), pts.tolist()):
            pygame.draw.circle(self.screen, POINT_COLOR, p, max(2, int(round(2.4 + 0.12 * self.scale))))
            if self.scale >= SPAWN_LABEL_MIN_SCALE:
                if idx not in self.spawn_label_cache:
                    self.spawn_label_cache[idx] = self.tiny_font.render(str(idx), True, TEXT)
                self.screen.blit(self.spawn_label_cache[idx], (p[0] + 5, p[1] - 4))

    def _draw_clicked_points(self) -> None:
        assert self.screen is not None
        if not self.recorder.points:
            return
        pts = np.asarray(self.recorder.points[-64:], dtype=np.float64)
        sp = self.world_to_screen(pts).astype(np.int32)
        r = max(3, min(7, int(round(2.0 + 0.10 * self.scale))))
        for p in sp[:-1]:
            pygame.draw.circle(self.screen, POINT_COLOR, p.tolist(), r, 1)
        pygame.draw.circle(self.screen, POINT_COLOR, sp[-1].tolist(), r + 1, 0)

    def _draw_status(self) -> None:
        assert self.screen is not None
        grid = self.choose_grid_step()
        lines = [
            f"Map={MAP_NAME}",
            f"Host={self.ports.host} RPC={self.ports.rpc} Stream={self.ports.streaming} TM={self.ports.traffic_manager}",
            f"Scale={self.scale:.4f} px/m Grid={grid:.4f} m FPS={self.clock.get_fps():.1f}",
            f"Mouse x={self.mouse_world[0]:.4f} m  y={self.mouse_world[1]:.4f} m",
            f"Actors={len(self.dynamic_actor_cache)} SpawnPts={0 if self.spawn_points_xy is None else len(self.spawn_points_xy)} ClickPts={self.recorder.count}",
            "Right=+X  Up=+Y  Wheel=缩放  LeftDrag=平移  LeftClick=记录点  Esc/Q=退出",
        ]
        renders = [self.small_font.render(s, True, TEXT) for s in lines]
        w = max(r.get_width() for r in renders) + 18
        h = sum(r.get_height() for r in renders) + 6 * (len(renders) - 1) + 18
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        panel.fill(PANEL)
        y = 9
        for r in renders:
            panel.blit(r, (9, y))
            y += r.get_height() + 6
        self.screen.blit(panel, (12, self.screen.get_height() - h - 12))

    def render(self) -> None:
        assert self.screen is not None
        self.screen.fill(BG)
        self.mouse_world = self.screen_to_world(pygame.mouse.get_pos())
        self._draw_static()
        self._draw_grid()
        self._draw_polyline_segments(self.left_mark_segments)
        self._draw_polyline_segments(self.right_mark_segments)
        self._draw_dynamic_actors()
        self._draw_spawn_points()
        self._draw_clicked_points()
        self._draw_axes()
        self._draw_status()
        pygame.display.flip()

    def zoom_at(self, pos: Tuple[int, int], factor: float) -> None:
        old_scale = self.scale
        new_scale = max(MIN_SCALE, min(MAX_SCALE, old_scale * factor))
        if abs(new_scale - old_scale) < 1e-12:
            return
        mouse = np.array(pos, dtype=np.float64)
        world = self.screen_to_world(pos)
        x0, _, _, y1 = self.bounds
        self.scale = new_scale
        self.offset[0] = mouse[0] - (world[0] - x0) * self.scale
        self.offset[1] = mouse[1] - (y1 - world[1]) * self.scale

    def on_click(self, pos: Tuple[int, int]) -> None:
        world = self.screen_to_world(pos)
        self.last_clicked_world = world.copy()
        self.recorder.add_point(float(world[0]), float(world[1]))

    def run(self) -> None:
        self.connect()
        self.init_pygame()
        self.build_geometry()
        self.build_static_pyramid()
        self.fit_initial_view()

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    self.screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE | pygame.DOUBLEBUF)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.dragging = True
                    self.mouse_down = np.array(event.pos, dtype=np.float64)
                    self.offset_on_mouse_down = self.offset.copy()
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    if self.dragging and self.mouse_down is not None:
                        delta = np.linalg.norm(np.array(event.pos, dtype=np.float64) - self.mouse_down)
                        if delta <= CLICK_DRAG_THRESHOLD:
                            self.on_click(event.pos)
                    self.dragging = False
                    self.mouse_down = None
                    self.offset_on_mouse_down = None
                elif event.type == pygame.MOUSEMOTION and self.dragging and self.mouse_down is not None and self.offset_on_mouse_down is not None:
                    self.offset = self.offset_on_mouse_down + (np.array(event.pos, dtype=np.float64) - self.mouse_down)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 4:
                    self.zoom_at(event.pos, 1.18)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 5:
                    self.zoom_at(event.pos, 1.0 / 1.18)
                elif event.type == pygame.MOUSEWHEEL:
                    self.zoom_at(pygame.mouse.get_pos(), 1.15 if event.y > 0 else 1.0 / 1.15)

            self.render()
            self.clock.tick(FPS)

        self.cleanup()

    def cleanup(self) -> None:
        self.recorder.close()
        pygame.quit()
        self.server.stop()


def main() -> None:
    viewer = CarlaMapViewer()
    try:
        viewer.run()
    except KeyboardInterrupt:
        viewer.cleanup()
    except Exception:
        viewer.cleanup()
        raise


if __name__ == "__main__":
    main()
