# ruff: noqa: E402
import math

import numpy as np

np.bool8 = np.bool_  # type: ignore[attr-defined]

from gym_compat import gym, spaces
import gym_carla  # noqa: F401  # registers the custom CARLA gym environments.
import cv2

Box = spaces.Box

class CarlaWrapper(gym.Wrapper):
    REPLAY_ACTION_LAST = "normalized_executed_action"
    REPLAY_ACTION_MEAN = "normalized_mean_executed_action_over_action_repeat"

    def __init__(
        self,
        env,
        action_repeat=4,
        image_size=64,
        replay_action_source=REPLAY_ACTION_MEAN,
    ):
        super().__init__(env)
        self.env = env
        self.low = self.action_space.low
        self.high = self.action_space.high
        self.action_space = Box(shape=self.env.action_space.shape, low=-1.0, high=1.0,dtype=np.float32)
        self.action_repeat = action_repeat
        self.image_size = image_size
        if replay_action_source not in (self.REPLAY_ACTION_LAST, self.REPLAY_ACTION_MEAN):
            raise ValueError(f"Unknown replay_action_source: {replay_action_source}")
        self.replay_action_source = replay_action_source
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

    def _normalize_action_info(self, info):
        info = dict(info)
        action_keys = (
            "requested_action",
            "smoothed_action",
            "executed_action",
        )
        for key in action_keys:
            accel_key = f"{key}_accel"
            steer_key = f"{key}_steer"
            if key in info:
                raw_action = np.asarray(info[key], dtype=np.float32)
            elif accel_key in info and steer_key in info:
                raw_action = np.array([info[accel_key], info[steer_key]], dtype=np.float32)
            else:
                continue
            normalized_action = self._normalize_action(raw_action)
            info[f"raw_{key}"] = raw_action.astype(np.float32, copy=True)
            info[key] = normalized_action.astype(np.float32, copy=True)
            info[f"raw_{accel_key}"] = float(raw_action[0])
            info[f"raw_{steer_key}"] = float(raw_action[1])
            info[accel_key] = float(normalized_action[0])
            info[steer_key] = float(normalized_action[1])
        return info

    @property
    def route_guided_collection(self):
        return bool(getattr(self.env, "route_guided_collection", False))

    @property
    def collection_mode(self):
        return bool(getattr(self.env, "collection_mode", False))

    @property
    def collection_strict_route_enabled(self):
        return bool(getattr(self.env, "collection_strict_route_enabled", False))

    @property
    def collection_strict_route_start_fraction(self):
        return float(getattr(self.env, "collection_strict_route_start_fraction", 1.0))

    @property
    def collection_recovery_active(self):
        return bool(getattr(self.env, "collection_recovery_active", False))

    @property
    def collection_recovery_reason(self):
        return str(getattr(self.env, "collection_recovery_reason", ""))

    @property
    def collection_low_speed_no_progress_active(self):
        return bool(getattr(self.env, "collection_low_speed_no_progress_active", False))

    @property
    def collection_low_speed_brake_suppressed(self):
        return bool(getattr(self.env, "collection_low_speed_brake_suppressed", False))

    def set_collection_mode(self, enabled: bool):
        if hasattr(self.env, "set_collection_mode"):
            self.env.set_collection_mode(enabled)

    def set_collection_progress(self, step, total_steps=None):
        if hasattr(self.env, "set_collection_progress"):
            self.env.set_collection_progress(step, total_steps)

    def set_collection_curriculum_diagnostics(self, diagnostics):
        if hasattr(self.env, "set_collection_curriculum_diagnostics"):
            self.env.set_collection_curriculum_diagnostics(diagnostics)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.env, name)

    def set_formal_curriculum_step(self, total_steps):
        if hasattr(self.env, "set_formal_curriculum_step"):
            self.env.set_formal_curriculum_step(total_steps)

    def _vehicle_snapshots(self):
        provider = getattr(self.env, "_vehicle_snapshots", None)
        if provider is None and hasattr(self.env, "unwrapped"):
            provider = getattr(self.env.unwrapped, "_vehicle_snapshots", None)
        if provider is None:
            return []
        return provider()

    def reward_cost_contract(self):
        contract_provider = getattr(self.env, "reward_cost_contract", None)
        if contract_provider is None:
            raise RuntimeError("Wrapped CARLA environment does not expose a reward/cost contract.")
        env_contract = contract_provider()
        schema_version = int(
            env_contract.get(
                "schema_version",
                getattr(self.env, "env_model_contract_schema_version", 5),
            )
        )
        return {
            "schema_version": schema_version,
            "wrapper": "CarlaWrapper",
            "action_repeat": int(self.action_repeat),
            "agent_action_space": {
                "low": self.action_space.low.astype(float).tolist(),
                "high": self.action_space.high.astype(float).tolist(),
                "raw_low": self.low.astype(float).tolist(),
                "raw_high": self.high.astype(float).tolist(),
                "replay_action_source": self.replay_action_source,
            },
            "reward_aggregation": "sum_total_reward",
            "cost_aggregation": "sum_diagnostic_only",
            "environment": env_contract,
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
        executed_actions = []
        for _ in range(self.action_repeat):
            next_observation, reward, done, truncated, info  = self.env.step(action)
            total_reward += reward
            for key, value in info.items():
                if (
                    key in ("cost", "task_reward", "total_reward", "cost_penalty")
                    or key.startswith("cost_")
                ):
                    cost_totals[key] = cost_totals.get(key, 0.0) + float(value)
            if (
                self.replay_action_source == self.REPLAY_ACTION_MEAN
                and "executed_action" in info
            ):
                executed_actions.append(np.asarray(info["executed_action"], dtype=np.float32))
            route_guided_used = route_guided_used or bool(info.get("route_guided_used", False))
            actor_used = actor_used or bool(info.get("actor_used", False))
            if done or truncated:
                done = True
                break

        state = self.parse_observation(next_observation)
        info = self._normalize_action_info(info)
        if executed_actions:
            raw_executed_action = np.mean(np.stack(executed_actions, axis=0), axis=0).astype(np.float32)
            normalized_executed_action = self._normalize_action(raw_executed_action)
            info["raw_executed_action"] = raw_executed_action.astype(np.float32, copy=True)
            info["executed_action"] = normalized_executed_action.astype(np.float32, copy=True)
            info["raw_executed_action_accel"] = float(raw_executed_action[0])
            info["raw_executed_action_steer"] = float(raw_executed_action[1])
            info["executed_action_accel"] = float(normalized_executed_action[0])
            info["executed_action_steer"] = float(normalized_executed_action[1])
            info["executed_action_aggregation"] = "mean_over_action_repeat"
            info["executed_action_substeps"] = len(executed_actions)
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
        image_size=image_size,
        replay_action_source=params["replay_action_source"])
    env.action_repeat = action_repeat
    env.seed = seed
    return env
