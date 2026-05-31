#!/usr/bin/env python

# Copyright (c) 2023: Changmeng Hou (houchangmeng@gmail.com).
#
# This file is modified from <https://github.com/carla-simulator/carla>:
# Copyright (c) 2018 Intel Labs.
# authors: German Ros (german.ros@intel.com)
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

import random
import numpy as np

import carla
import fnmatch
import math
import weakref
import hashlib
import os
import glob
from gym_carla.envs.misc import display_to_rgb
from gym_carla.envs.sensors_manger import safe_stop_sensor

try:
    import pygame
    from pygame.locals import K_ESCAPE
    from pygame.locals import K_q
except ImportError as exc:
    raise RuntimeError('cannot import pygame, make sure pygame package is installed') from exc

# Colors
COLOR_BUTTER_0 = pygame.Color(252, 233, 79)
COLOR_BUTTER_1 = pygame.Color(237, 212, 0)
COLOR_BUTTER_2 = pygame.Color(196, 160, 0)

COLOR_ORANGE_0 = pygame.Color(252, 175, 62)
COLOR_ORANGE_1 = pygame.Color(245, 121, 0)
COLOR_ORANGE_2 = pygame.Color(209, 92, 0)

COLOR_CHOCOLATE_0 = pygame.Color(233, 185, 110)
COLOR_CHOCOLATE_1 = pygame.Color(193, 125, 17)
COLOR_CHOCOLATE_2 = pygame.Color(143, 89, 2)

COLOR_CHAMELEON_0 = pygame.Color(138, 226, 52)
COLOR_CHAMELEON_1 = pygame.Color(115, 210, 22)
COLOR_CHAMELEON_2 = pygame.Color(78, 154, 6)

COLOR_SKY_BLUE_0 = pygame.Color(114, 159, 207)
COLOR_SKY_BLUE_1 = pygame.Color(52, 101, 164)
COLOR_SKY_BLUE_2 = pygame.Color(32, 74, 135)

COLOR_PLUM_0 = pygame.Color(173, 127, 168)
COLOR_PLUM_1 = pygame.Color(117, 80, 123)
COLOR_PLUM_2 = pygame.Color(92, 53, 102)

COLOR_SCARLET_RED_0 = pygame.Color(239, 41, 41)
COLOR_SCARLET_RED_1 = pygame.Color(204, 0, 0)
COLOR_SCARLET_RED_2 = pygame.Color(164, 0, 0)

COLOR_ALUMINIUM_0 = pygame.Color(238, 238, 236)
COLOR_ALUMINIUM_1 = pygame.Color(211, 215, 207)
COLOR_ALUMINIUM_2 = pygame.Color(186, 189, 182)
COLOR_ALUMINIUM_3 = pygame.Color(136, 138, 133)
COLOR_ALUMINIUM_4 = pygame.Color(85, 87, 83)
COLOR_ALUMINIUM_4_5 = pygame.Color(66, 62, 64)
COLOR_ALUMINIUM_5 = pygame.Color(46, 52, 54)


COLOR_WHITE = pygame.Color(255, 255, 255)
COLOR_BLACK = pygame.Color(0, 0, 0)


class Util(object):

    @staticmethod
    def blits(destination_surface, source_surfaces, rect=None, blend_mode=0):
        for surface in source_surfaces:
            destination_surface.blit(surface[0], surface[1], rect, blend_mode)

    @staticmethod
    def length(v):
        return math.sqrt(v.x**2 + v.y**2 + v.z**2)

    @staticmethod
    def get_bounding_box(actor):
        bb = actor.trigger_volume.extent
        corners = [carla.Location(x=-bb.x, y=-bb.y),
                   carla.Location(x=bb.x, y=-bb.y),
                   carla.Location(x=bb.x, y=bb.y),
                   carla.Location(x=-bb.x, y=bb.y),
                   carla.Location(x=-bb.x, y=-bb.y)]
        corners = [x + actor.trigger_volume.location for x in corners]
        t = actor.get_transform()
        t.transform(corners)
        return corners


def _shifted_location(transform, shift):
    shifted_rotation = carla.Rotation(
        pitch=transform.rotation.pitch,
        yaw=transform.rotation.yaw + 90.0,
        roll=transform.rotation.roll)
    shifted_transform = carla.Transform(transform.location, shifted_rotation)
    return shifted_transform.location + shift * shifted_transform.get_forward_vector()


def _collect_road_waypoints(waypoint, precision):
    waypoints = [waypoint]
    next_waypoints = waypoint.next(precision)
    if not next_waypoints:
        return waypoints

    next_waypoint = next_waypoints[0]
    while next_waypoint.road_id == waypoint.road_id:
        waypoints.append(next_waypoint)
        next_waypoints = next_waypoint.next(precision)
        if not next_waypoints:
            break
        next_waypoint = next_waypoints[0]
    return waypoints


def _topology_waypoint_paths(carla_topology, index, precision):
    topology = sorted(
        (segment[index] for segment in carla_topology),
        key=lambda waypoint: waypoint.transform.location.z)
    return [_collect_road_waypoints(waypoint, precision) for waypoint in topology]


def _road_polygon(waypoints, world_to_pixel):
    road_left_side = [
        _shifted_location(waypoint.transform, -waypoint.lane_width * 0.5)
        for waypoint in waypoints]
    road_right_side = [
        _shifted_location(waypoint.transform, waypoint.lane_width * 0.5)
        for waypoint in waypoints]
    polygon = road_left_side + list(reversed(road_right_side))
    return [world_to_pixel(location) for location in polygon]


def _draw_filled_polygon(surface, color, polygon):
    if len(polygon) > 2:
        pygame.draw.polygon(surface, color, polygon, 5)
        pygame.draw.polygon(surface, color, polygon)


def _make_surface(size, convert=False):
    surface = pygame.Surface(size)
    if convert and pygame.display.get_surface() is not None:
        return surface.convert()
    return surface


def _convert_surface(surface):
    if pygame.display.get_surface() is not None:
        return surface.convert()
    return surface


class MapImage(object):

    def __init__(self, carla_world, carla_map, pixels_per_meter):
        self._pixels_per_meter = pixels_per_meter
        self.scale = 1.0

        waypoints = carla_map.generate_waypoints(2)
        margin = 10
        max_x = max(
            waypoints,
            key=lambda x: x.transform.location.x).transform.location.x + margin
        max_y = max(
            waypoints,
            key=lambda x: x.transform.location.y).transform.location.y + margin
        min_x = min(
            waypoints,
            key=lambda x: x.transform.location.x).transform.location.x - margin
        min_y = min(
            waypoints,
            key=lambda x: x.transform.location.y).transform.location.y - margin

        self.width = max(max_x - min_x, max_y - min_y)
        self._world_offset = (min_x, min_y)

        width_in_pixels = min((1 << 14) - 1, int(self._pixels_per_meter * self.width))

        self.big_map_surface = _make_surface((width_in_pixels, width_in_pixels), convert=True)
        
        # Load OpenDrive content
        opendrive_content = carla_map.to_opendrive()

        # Get hash based on content
        hash_func = hashlib.sha1()
        hash_func.update(opendrive_content.encode("UTF-8"))
        opendrive_hash = str(hash_func.hexdigest())

        # Build path for saving or loading the cached rendered map
        filename = carla_map.name.split('/')[-1] + "_" + opendrive_hash + ".tga"
        dirname = os.path.join("cache", "map_image")
        full_path = str(os.path.join(dirname, filename))

        if os.path.isfile(full_path):
            # Load Image
            self.big_map_surface = pygame.image.load(full_path)
        else:
            # Render map
            self.draw_road_map(
                self.big_map_surface,
                carla_map,
                self.world_to_pixel)

            # If folders path does not exist, create it
            if not os.path.exists(dirname):
                os.makedirs(dirname)

            # Remove files if selected town had a previous version saved
            list_filenames = glob.glob(os.path.join(dirname, carla_map.name) + "*")
            for town_filename in list_filenames:
                os.remove(town_filename)

            # Save rendered map for next executions of same map
            pygame.image.save(self.big_map_surface, full_path)

        self.surface = self.big_map_surface

    def delete(self):
        # MapImage owns only pygame surfaces; Python releases them with the object.
        return

    def draw_road_map(
            self,
            map_surface,
            carla_map,
            world_to_pixel):
        map_surface.fill(COLOR_BLACK)
        for waypoints in _topology_waypoint_paths(carla_map.get_topology(), 0, precision=0.05):
            _draw_filled_polygon(
                map_surface,
                COLOR_ALUMINIUM_5,
                _road_polygon(waypoints, world_to_pixel))

    def world_to_pixel(self, location, offset=(0, 0)):
        x = self.scale * self._pixels_per_meter * \
            (location.x - self._world_offset[0])
        y = self.scale * self._pixels_per_meter * \
            (location.y - self._world_offset[1])
        return [int(x - offset[0]), int(y - offset[1])]

    def world_to_pixel_width(self, width):
        return int(self.scale * self._pixels_per_meter * width)


class BirdeyeRender(object):
    def __init__(self, world, params, display_man, display_pos,global_view=False):
        self.params = params
        self.server_fps = 0.0
        self.simulation_time = 0
        self.server_clock = pygame.time.Clock()

        # Display Manager
        self.display_man = display_man
        self.display_pos = display_pos
        self.display_man.add_sensor(self)
        self.disp_size = self.display_man.get_display_size()  # width hight
        self.global_view = global_view

        # World data
        self.world = world
        self.town_map = self.world.get_map()
        self.actors_with_transforms = []

        # Hero actor
        self.hero_actor = None
        self.hero_id = None
        self.hero_transform = None

        # The actors and map information
        self.max_past_step = self.params['max_past_step']
        self.vehicle_polygons = []
        self.walker_polygons = []
        self.waypoints = None
        self.red_light = False

        # Create Surfaces
        self.map_image = MapImage(
            carla_world=self.world,
            carla_map=self.town_map,
            pixels_per_meter=self.params['pixels_per_meter'])

        self.original_surface_size = min(self.disp_size[0], self.disp_size[1])
        self.surface_size = self.map_image.big_map_surface.get_width()

        # Render Actors
        self.actors_surface = pygame.Surface(
            (self.map_image.surface.get_width(),
             self.map_image.surface.get_height()))
        self.actors_surface.set_colorkey(COLOR_BLACK)

        self.waypoints_surface = pygame.Surface(
            (self.map_image.surface.get_width(),
             self.map_image.surface.get_height()))
        self.waypoints_surface.set_colorkey(COLOR_BLACK)

        scaled_original_size = self.original_surface_size * (1.0 / 0.62)
        self.hero_surface = _make_surface((scaled_original_size, scaled_original_size), convert=True)

        self.result_surface = _make_surface((self.surface_size, self.surface_size), convert=True)
        self.result_surface.set_colorkey(COLOR_BLACK)

        self.local_surface = _make_surface((self.disp_size[0], self.disp_size[0]), convert=True)

        self.data = None
        self.simulation_frame = None
        self._last_render_signature = None

        weak_self = weakref.ref(self)
        self.world.on_tick(
            lambda timestamp: BirdeyeRender.on_world_tick(
                weak_self, timestamp))

    def reset_surface(self):
        
        self.data = None
        self._last_render_signature = None
        self.vehicle_polygons = []
        self.walker_polygons = []
        self.waypoints = None
        
        self.result_surface = _make_surface((self.surface_size, self.surface_size), convert=True)
        self.result_surface.set_colorkey(COLOR_BLACK)
        
        self.global_surface = _make_surface((self.disp_size[0], self.disp_size[0]), convert=True)
        self.local_surface = _make_surface((self.disp_size[0], self.disp_size[0]), convert=True)
        

    def set_hero(self, hero_actor):
        self.hero_actor = hero_actor
        self.hero_id = hero_actor.id

    def tick(self):
        actors = self.world.get_actors()
        self.actors_with_transforms = [
            (actor, actor.get_transform()) for actor in actors]
        if self.hero_actor is not None:
            try:
                if self.hero_actor.is_alive:
                    self.hero_transform = self.hero_actor.get_transform()
            except Exception:
                self.hero_transform = None

    @staticmethod
    def on_world_tick(weak_self, timestamp):
        self = weak_self()
        if not self:
            return

        self.server_clock.tick()
        self.server_fps = self.server_clock.get_fps()
        self.simulation_time = timestamp.elapsed_seconds
        self.simulation_frame = getattr(timestamp, 'frame', None)

    def _render_hist_actors(
            self,
            surface,
            actor_polygons,
            actor_type,
            world_to_pixel,
            num):
        lp = len(actor_polygons)
        color = COLOR_SKY_BLUE_0

        for i in range(max(0, lp - num), lp):
            for actor_id, poly in actor_polygons[i].items():
                corners = []
                for p in poly:
                    corners.append(carla.Location(x=p[0], y=p[1]))
                corners.append(carla.Location(x=poly[0][0], y=poly[0][1]))
                corners = [world_to_pixel(p) for p in corners]
                color_value = max(0.8 - 0.8 / lp * (i + 1), 0)
                if actor_id == self.hero_id:
                    # red
                    color = pygame.Color(  255, math.floor(color_value *255),math.floor(color_value *255))
                else:
                    if actor_type == 'vehicle':
                        # green
                        color = pygame.Color(math.floor(color_value *255),255,math.floor(color_value *255))
                    elif actor_type == 'walker':
                        # yellow
                        color = pygame.Color(255, 255, math.floor(color_value * 255))

                pygame.draw.polygon(surface, color, corners)

    def render_waypoints(self, surface, waypoints, world_to_pixel, width=20):
        if self.red_light:
            # purple
            color = pygame.Color(
                math.floor(
                    0.5 * 255),
                0,
                math.floor(
                    0.5 * 255))
        else:
            # blue
            color = pygame.Color(0, 0, 255)
        corners = []
        while len(waypoints) < 40 :
            # ==============annotation to continue render roadmap========== #
            waypoints.append(waypoints[-1].next(3)[0])
        for w in waypoints:
            p = [w.transform.location.x, w.transform.location.y, w.transform.rotation.yaw]
            corners.append(carla.Location(x=p[0], y=p[1]))
        corners = [world_to_pixel(p) for p in corners]
        pygame.draw.lines(surface, color, False, corners, width=width) # waypoints width

    def render_actors(self, surface, vehicles, walkers):
        self._render_hist_actors(
            surface,
            vehicles,
            'vehicle',
            self.map_image.world_to_pixel,
            10)
        self._render_hist_actors(
            surface,
            walkers,
            'walker',
            self.map_image.world_to_pixel,
            10)

    def clip_surfaces(self, clipping_rect):
        self.actors_surface.set_clip(clipping_rect)
        self.result_surface.set_clip(clipping_rect)
    
    def _get_actor_polygons(self, filt):
        """
        Get the bounding box polygon of actors.
        """

        actor_poly_dict={}
        actors_with_transforms = self.actors_with_transforms or []
        for actor, trans in actors_with_transforms:
            if not fnmatch.fnmatchcase(getattr(actor, 'type_id', ''), filt):
                continue
            # Get x, y and yaw of the actor
            x=trans.location.x
            y=trans.location.y
            yaw=trans.rotation.yaw/180*np.pi
            # Get length and width
            bb=actor.bounding_box
            half_length=bb.extent.x
            half_width=bb.extent.y
            # Get bounding box polygon in the actor's local coordinate
            poly_local=np.array([
                [half_length, half_width],
                [half_length, -half_width],
                [-half_length, -half_width],
                [-half_length, half_width]]).transpose()
            # Get rotation matrix to transform to global coordinate
            rotation_matrix=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
            # Get global bounding box polygon
            poly=np.matmul(rotation_matrix,poly_local).transpose()+np.repeat([[x,y]],4,axis=0)
            actor_poly_dict[actor.id]=poly
        return actor_poly_dict

    @staticmethod
    def _should_render(render_types, render_type):
        return render_types is None or render_type in render_types

    def _trim_actor_history(self):
        while len(self.vehicle_polygons) > self.max_past_step:
            self.vehicle_polygons.pop(0)
        while len(self.walker_polygons) > self.max_past_step:
            self.walker_polygons.pop(0)

    def _render_actor_layer(self, render_types):
        if not self._should_render(render_types, 'actors'):
            return

        self.vehicle_polygons.append(self._get_actor_polygons('vehicle.*'))
        self.walker_polygons.append(self._get_actor_polygons('walker.*'))
        self._trim_actor_history()
        self.actors_surface.fill(COLOR_BLACK)
        self.render_actors(
            self.actors_surface,
            self.vehicle_polygons,
            self.walker_polygons)

    def _render_waypoint_layer(self, render_types):
        if not self._should_render(render_types, 'waypoints'):
            return

        self.waypoints_surface.fill(COLOR_BLACK)
        if self.waypoints is not None:
            self.render_waypoints(
                self.waypoints_surface,
                self.waypoints,
                self.map_image.world_to_pixel)

    def _surface_layers(self, render_types):
        layers = {
            'roadmap': (self.map_image.surface, (0, 0)),
            'waypoints': (self.waypoints_surface, (0, 0)),
            'actors': (self.actors_surface, (0, 0)),
        }
        ordered_names = ('roadmap', 'waypoints', 'actors')
        if render_types is None:
            return [layers[name] for name in ordered_names]
        return [layers[name] for name in ordered_names if name in render_types]

    def _hero_angle(self):
        try:
            hero_alive = self.hero_actor is not None and self.hero_actor.is_alive
        except Exception:
            hero_alive = False
        if hero_alive and self.hero_transform is not None:
            return self.hero_transform.rotation.yaw + 90.0
        return 0.0

    def _blit_to_display(self, surface):
        if self.display_man.render_enabled():
            offset = self.display_man.get_display_offset(self.display_pos)
            self.display_man.display.blit(surface, offset)

    def _render_signature(self, render_types):
        if render_types is None:
            render_types_key = None
        else:
            render_types_key = tuple(render_types)
        waypoints = self.waypoints
        try:
            waypoints_len = len(waypoints) if waypoints is not None else 0
        except TypeError:
            waypoints_len = 0
        return (
            self.simulation_frame,
            bool(self.global_view),
            render_types_key,
            id(waypoints),
            waypoints_len,
        )

    def _blit_cached_render(self):
        if not self.display_man.render_enabled():
            return
        if self.global_view:
            surface = getattr(self, 'global_surface', None)
        else:
            surface = getattr(self, 'local_surface', None)
        if surface is not None:
            self._blit_to_display(surface)

    def _render_global_view(self, surfaces):
        Util.blits(self.result_surface, surfaces)
        self.global_surface = pygame.transform.smoothscale(
            self.result_surface, self.disp_size)
        self._blit_to_display(self.global_surface)

    def _render_local_view(self, surfaces, angle):
        if self.hero_transform is None:
            return

        hero_location_screen = self.map_image.world_to_pixel(
            self.hero_transform.location)
        hero_front = self.hero_transform.get_forward_vector()
        translation_offset = (
            hero_location_screen[0] -
            self.hero_surface.get_width() /
            2 +
            hero_front.x *
            self.params['pixels_ahead_vehicle'],
            (hero_location_screen[1] -
                self.hero_surface.get_height() /
                2 +
                hero_front.y *
                self.params['pixels_ahead_vehicle']))
        clipping_rect = pygame.Rect(translation_offset[0],
                                    translation_offset[1],
                                    self.hero_surface.get_width(),
                                    self.hero_surface.get_height())
        self.clip_surfaces(clipping_rect)
        Util.blits(self.result_surface, surfaces)
        self.hero_surface.fill(COLOR_BLACK)
        self.hero_surface.blit(
            self.result_surface, (-translation_offset[0], -translation_offset[1]))
        rotated_result_surface = _convert_surface(
            pygame.transform.rotozoom(self.hero_surface, angle, 1.0))
        center = (self.disp_size[0] / 2, self.disp_size[1] / 2)
        rotation_pivot = rotated_result_surface.get_rect(center=center)
        self.local_surface.blit(rotated_result_surface, rotation_pivot)
        self._blit_to_display(self.local_surface)
        birdeye = pygame.surfarray.array3d(self.local_surface)
        self.data = display_to_rgb(birdeye, self.disp_size).astype('uint8')

    def render(self, render_types=('roadmap', 'actors', 'waypoints')):
        signature = self._render_signature(render_types)
        if signature == self._last_render_signature:
            self._blit_cached_render()
            return
        self.tick()

        if self.actors_with_transforms is None:
            return
        self.result_surface.fill(COLOR_BLACK)
        self._render_actor_layer(render_types)
        self._render_waypoint_layer(render_types)
        surfaces = self._surface_layers(render_types)
        angle = self._hero_angle()

        if self.global_view:
            self._render_global_view(surfaces)
        else:
            self._render_local_view(surfaces, angle)
        self._last_render_signature = signature

    def destroy(self):
        self.map_image.delete()

    def get_data(self):
        return self.data

    def display_image(self):
        surface_name = "global_surface" if self.global_view else "local_surface"
        surface = getattr(self, surface_name, None)
        if surface is None:
            return None
        return np.ascontiguousarray(pygame.surfarray.array3d(surface))


def _enable_sync_mode(client, world):
    traffic_manager = client.get_trafficmanager(8000)
    settings = world.get_settings()
    traffic_manager.set_synchronous_mode(True)
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)


def _spawn_demo_vehicle(world):
    blueprint = world.get_blueprint_library().filter('charger_2020')[0]
    vehicle = world.spawn_actor(blueprint, random.choice(world.get_map().get_spawn_points()))
    vehicle.set_autopilot(True)
    return vehicle


def _create_demo_camera(sensor_type, vehicle, transform, display_manager, display_pos, sensor_list):
    camera = CameraManager(sensor_type, vehicle, transform, display_manager, display_pos=display_pos)
    sensor_list.append(camera.sensor)


def _demo_birdeye_params(display_manager):
    display_size = display_manager.get_display_size()[0]
    obs_range = 32
    pixels_per_meter = display_size / obs_range
    d_behind = 12
    return {
        'screen_size': display_manager.get_display_size(),
        'pixels_per_meter': pixels_per_meter,
        'pixels_ahead_vehicle': (obs_range / 2 - d_behind) * pixels_per_meter,
        'global': True,
    }


def _create_demo_sensors(world, vehicle, args):
    display_manager = DisplayManager(grid_size=[2, 3], window_size=[args.width, args.height])
    sensor_list = []
    camera_specs = (
        (Cameras['rgb'], carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=-90)), [0, 0]),
        (Cameras['rgb'], carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=0)), [0, 1]),
        (Cameras['rgb'], carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=90)), [0, 2]),
        (Cameras['dvs'], carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=0)), [1, 1]),
        (Cameras['optical_flow'], carla.Transform(carla.Location(x=0, z=2.4), carla.Rotation(yaw=0)), [1, 2]),
    )
    for sensor_type, transform, display_pos in camera_specs:
        _create_demo_camera(sensor_type, vehicle, transform, display_manager, display_pos, sensor_list)

    birdeye_render = BirdeyeRender(
        world,
        _demo_birdeye_params(display_manager),
        display_manager,
        display_pos=[1, 0])
    birdeye_render.set_hero(vehicle)

    for sensor_cls in (CollisionSensor, LaneInvasionSensor, GnssSensor, IMUSensor, RadarSensor):
        sensor_list.append(sensor_cls(vehicle).sensor)
    return display_manager, birdeye_render, sensor_list


def _next_demo_waypoints(world, vehicle, count=10, distance=2.0):
    current_waypoint = world.get_map().get_waypoint(
        vehicle.get_location(),
        project_to_road=True,
        lane_type=(carla.LaneType.Driving | carla.LaneType.Shoulder | carla.LaneType.Sidewalk))
    waypoints = []
    waypoint = current_waypoint
    for _ in range(count):
        next_waypoints = waypoint.next(distance)
        if not next_waypoints:
            break
        waypoint = next_waypoints[0]
        waypoints.append(waypoint)
    return waypoints


def _demo_exit_requested():
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return True
        if event.type == pygame.KEYDOWN and event.key in (K_ESCAPE, K_q):
            return True
    return False


def _destroy_demo_actors(client, world, original_settings, vehicle_list, sensor_list):
    for sensor in sensor_list:
        safe_stop_sensor(sensor)
        sensor.destroy()
    for vehicle in vehicle_list:
        vehicle.destroy()
    client.apply_batch([carla.command.DestroyActor(vehicle) for vehicle in vehicle_list])
    if world is not None and original_settings is not None:
        world.apply_settings(original_settings)


def run_simulation(args, client):
    """
    Initialized, Starts and runs all the needed modules for BEV Rendering Mode.
    """
    world = None
    vehicle_list = []
    sensor_list = []
    original_settings = None

    try:
        world = client.get_world()
        original_settings = world.get_settings()

        if args.sync:
            _enable_sync_mode(client, world)
        
        vehicle = _spawn_demo_vehicle(world)
        vehicle_list.append(vehicle)
        display_manager, birdeye_render, sensor_list = _create_demo_sensors(world, vehicle, args)

        while True:
            if args.sync:
                world.tick()
            else:
                world.wait_for_tick()

            birdeye_render.waypoints = _next_demo_waypoints(world, vehicle)
            display_manager.render()
            if _demo_exit_requested():
                break

    finally:
        _destroy_demo_actors(client, world, original_settings, vehicle_list, sensor_list)
 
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
        client.set_timeout(10.0)

        run_simulation(args, client)

    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')


if __name__ == '__main__':
    from sensors_manger import DisplayManager,CameraManager,Cameras,CollisionSensor,LaneInvasionSensor,GnssSensor,IMUSensor,RadarSensor
    import argparse
   
    from misc import display_to_rgb
    main()
