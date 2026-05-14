#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from carla_server import DEFAULT_CARLA_ROOT, managed_carla_server
from slac.env import make_carla
from train_safe import params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--carla-root", default=str(DEFAULT_CARLA_ROOT))
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--keep-carla-alive", action="store_true")
    parser.add_argument("--enable-display", action="store_true")
    parser.add_argument("--carla-render-offscreen", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--carla-sound", action="store_true")
    args = parser.parse_args()

    env_params = dict(params)
    env_params.update(
        {
            "number_of_vehicles": 0,
            "number_of_walkers": 0,
            "port": args.port,
            "enable_display": args.enable_display,
            "env_mode": "train",
            "max_time_episode": 5,
        }
    )

    with managed_carla_server(
        carla_root=args.carla_root,
        port=args.port,
        timeout=args.timeout,
        keep_alive=args.keep_carla_alive,
        town=env_params["town"],
        render_offscreen=args.carla_render_offscreen,
        no_sound=not args.carla_sound,
    ):
        env = make_carla("Carla-Birdeye", params=env_params, action_repeat=1, image_size=64)
        try:
            state, _ = env.reset()
            action = env.action_space.sample()
            next_state, reward, done, truncated, _ = env.step(action)
            print(
                "OK "
                f"camera={state['camera'].shape} next={next_state['camera'].shape} "
                f"reward={reward:.4f} done={done} truncated={truncated}"
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()
