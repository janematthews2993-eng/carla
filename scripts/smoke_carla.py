#!/usr/bin/env python3
# ruff: noqa: E402
import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import envparameter as envcfg
from carla_server import managed_carla_server
from slac.env import make_carla


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--enable-display", action="store_true")
    args = parser.parse_args()

    env_params = envcfg.get_locked_environment_params()
    env_params.update(
        {
            "enable_display": args.enable_display,
            "env_mode": "train",
        }
    )

    with managed_carla_server(
        carla_root=envcfg.USER_CARLA_ROOT,
        port=env_params["port"],
        timeout=envcfg.USER_CARLA_START_TIMEOUT,
        keep_alive=False,
        quality_level=envcfg.USER_CARLA_QUALITY_LEVEL,
        town=env_params["town"],
        render_offscreen=not bool(args.enable_display),
        no_sound=not bool(envcfg.USER_CARLA_SOUND),
        res_x=envcfg.USER_CARLA_RES_X,
        res_y=envcfg.USER_CARLA_RES_Y,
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
