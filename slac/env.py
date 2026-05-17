# ruff: noqa: E402
import math

import numpy as np

np.bool8 = np.bool_  # type: ignore[attr-defined]

import gym
from gym.spaces.box import Box
import gym_carla  # noqa: F401  # registers the custom CARLA gym environments.
import cv2

gym.logger.set_level(40)

class CarlaWrapper(gym.Wrapper):
    def __init__(self, env, action_repeat=4, image_size=64):
        super().__init__(env)
        self.env = env
        self.low = self.action_space.low
        self.high = self.action_space.high
        self.action_space = Box(shape=self.env.action_space.shape, low=-1.0, high=1.0,dtype=np.float32)
        self.action_repeat = action_repeat
        self.image_size = image_size
        self.observation_space = Box(shape=(3, image_size, image_size), low=0, high=255,dtype=np.uint8)
        self._max_episode_steps = self._resolve_max_episode_steps()

    def _resolve_max_episode_steps(self):
        max_time_episode = getattr(self.env, "max_time_episode", None)
        if max_time_episode is None and hasattr(self.env, "unwrapped"):
            max_time_episode = getattr(self.env.unwrapped, "max_time_episode", None)
        if max_time_episode is None:
            max_time_episode = 1000
        return int(math.ceil(float(max_time_episode) / float(self.action_repeat)))
        
    def _action(self, action):
        """Map action space [-1, 1] of model output to new action space
        [low_bound, high_bound].
        """
        action = self.low + (action + 1.0) * 0.5 * (self.high - self.low)
        action = np.clip(action, self.low, self.high)
        return action

    def _normalize_action(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = 2.0 * (action - self.low) / (self.high - self.low) - 1.0
        return np.clip(action, self.action_space.low, self.action_space.high)

    @property
    def route_guided_collection(self):
        return bool(getattr(self.env, "route_guided_collection", False))

    @property
    def collection_mode(self):
        return bool(getattr(self.env, "collection_mode", False))

    def set_collection_mode(self, enabled: bool):
        if hasattr(self.env, "set_collection_mode"):
            self.env.set_collection_mode(enabled)

    def reward_cost_contract(self):
        contract_provider = getattr(self.env, "reward_cost_contract", None)
        if contract_provider is None:
            raise RuntimeError("Wrapped CARLA environment does not expose a reward/cost contract.")
        return {
            "schema_version": 1,
            "wrapper": "CarlaWrapper",
            "action_repeat": int(self.action_repeat),
            "reward_aggregation": "sum",
            "cost_aggregation": "sum",
            "environment": contract_provider(),
        }

    def sample_route_guided_action(self):
        route_guided_action = getattr(self.env, "route_guided_action", None)
        if route_guided_action is None:
            return None
        action = route_guided_action()
        if action is None:
            return None
        return self._normalize_action(action)

    def step(self, action):
        action = self._action(action)
        total_reward = 0
        done = False
        truncated = False
        info = {}
        cost_totals = {}
        route_guided_used = False
        actor_used = False
        for _ in range(self.action_repeat):
            next_observation, reward, done, truncated, info  = self.env.step(action)
            total_reward += reward
            for key, value in info.items():
                if key == "cost" or key.startswith("cost_"):
                    cost_totals[key] = cost_totals.get(key, 0.0) + float(value)
            route_guided_used = route_guided_used or bool(info.get("route_guided_used", False))
            actor_used = actor_used or bool(info.get("actor_used", False))
            if done or truncated:
                done = True
                break

        state = self.parse_observation(next_observation)
        info = dict(info)
        info.update(cost_totals)
        info["route_guided_used"] = route_guided_used
        info["actor_used"] = actor_used
        
        return state, total_reward, done, truncated, info
    
    def reset(self,seed=None, options=None):
        observation,info = self.env.reset()
        state = self.parse_observation(observation)
        return state, info
    
    def parse_observation(self,observation):

        camera  = cv2.resize(observation['camera'],
                             (self.image_size,self.image_size)).transpose((2, 0, 1))
        lidar   = cv2.resize(observation['lidar'],
                             (self.image_size,self.image_size)).transpose((2, 0, 1))
        birdeye = cv2.resize(observation['birdeye'],
                             (self.image_size,self.image_size)).transpose((2, 0, 1))
        
        state = {'camera': camera, 
                 'lidar':lidar,
                 'birdeye':birdeye}

        return state


def make_carla(env_name, params, action_repeat=4, image_size=64, seed =0):

    env =CarlaWrapper(
        gym.make('carla-bev', params=params),
        action_repeat=action_repeat,
        image_size=image_size)
    setattr(env, 'action_repeat', action_repeat)
    setattr(env, 'seed', seed)
    setattr(env, '_max_episode_steps', env._max_episode_steps)
    return env
