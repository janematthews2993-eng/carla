import argparse
import json
import os
from datetime import datetime

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch

from carla_server import managed_carla_server
from configuration import get_default_config
import envparameter as envcfg
from slac.algo import LatentPolicySlac
from slac.env import make_carla
from slac.trainer import Trainer

# comparison 入口不提供独立环境调参；这里仅保留显示默认值，避免引用已删除的用户窗口按钮。
COMPARISON_SHOW_CARLA_UE4_WINDOW = envcfg.DEFAULT_SHOW_CARLA_UE4_WINDOW
COMPARISON_SHOW_OPENCV_DISPLAY = envcfg.DEFAULT_SHOW_OPENCV_DISPLAY
COMPARISON_SHOW_ALL_VISUALIZATION_PAGES = (
    COMPARISON_SHOW_CARLA_UE4_WINDOW
    and envcfg.DEFAULT_SHOW_PYGAME_WINDOW
    and COMPARISON_SHOW_OPENCV_DISPLAY
)


def _require_gpu_device(args):
    if not args.cuda:
        raise RuntimeError(
            "--no-cuda is disabled: this project is permanently configured to run on GPU."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required but unavailable. Fix the NVIDIA driver first; CPU fallback is disabled."
        )
    torch.cuda.set_device(0)
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(f"Using CUDA GPU 0: {name}, capability={capability[0]}.{capability[1]}")
    return torch.device("cuda:0")


params = envcfg.get_comparison_environment_params()


def main(args):
    env_params = dict(params)
    env_params.update(
        {
            "port": args.port,
            "town": args.town,
            "enable_display": bool(args.enable_display),
            "show_pygame_window": bool(args.enable_display),
            "show_opencv_display": COMPARISON_SHOW_OPENCV_DISPLAY,
            "show_carla_ue4_window": COMPARISON_SHOW_CARLA_UE4_WINDOW,
            "show_all_visualization_pages": COMPARISON_SHOW_ALL_VISUALIZATION_PAGES,
            "env_mode": "evaluate" if args.play else "train",
        }
    )

    config = get_default_config()
    config["domain_name"] = args.domain_name
    config["task_name"] = args.task_name
    config["initial_collection_steps"] = args.initial_collection_steps
    config["initial_learning_steps"] = args.initial_learning_steps
    config["num_steps"] = args.num_steps
    config["eval_interval"] = args.eval_interval
    config["record_interval"] = args.record_interval
    config["num_eval_episodes"] = args.num_eval_episodes
    config["seed"] = args.seed
    config["buffer_size"] = args.buffer_size

    device = _require_gpu_device(args)

    with managed_carla_server(
        carla_root=args.carla_root,
        port=env_params["port"],
        auto_start=args.auto_start_carla,
        keep_alive=args.keep_carla_alive,
        timeout=args.carla_start_timeout,
        quality_level=args.carla_quality_level,
        town=env_params["town"],
        render_offscreen=not (
            COMPARISON_SHOW_CARLA_UE4_WINDOW
            or COMPARISON_SHOW_ALL_VISUALIZATION_PAGES
        ),
        no_sound=not (
            COMPARISON_SHOW_CARLA_UE4_WINDOW
            or COMPARISON_SHOW_ALL_VISUALIZATION_PAGES
        ),
        res_x=envcfg.USER_CARLA_RES_X,
        res_y=envcfg.USER_CARLA_RES_Y,
    ):
        env = make_carla(
            env_name=f"{config['domain_name']}-{config['task_name']}",
            params=env_params,
            action_repeat=config["action_repeat"],
            image_size=config["image_size"],
        )

        env_test = env

        log_dir = os.path.join(
            "logs",
            "slac-03",
            f"{config['domain_name']}-{config['task_name']}",
            f'slac-seed{config["seed"]}-{datetime.now().strftime("%Y%m%d-%H%M")}',
        )

        algo = LatentPolicySlac(
            state_shape=env.observation_space.shape,
            action_shape=env.action_space.shape,
            action_repeat=config["action_repeat"],
            device=device,
            seed=config["seed"],
            batch_size_latent=config["batch_size_latent"],
            batch_size_sac=config["batch_size_sac"],
            buffer_size=config["buffer_size"],
            num_sequences=config["num_sequences"],
            lr_sac=config["lr_sac"],
            lr_latent=config["lr_latent"],
            feature_dim=config["feature_dim"],
            z1_dim=config["z1_dim"],
            z2_dim=config["z2_dim"],
            hidden_units=config["hidden_units"],
            tau=config["tau"],
            record_interval=config["record_interval"],
        )

        trainer = Trainer(
            num_sequences=config["num_sequences"],
            env=env,
            env_test=env_test,
            algo=algo,
            log_dir=log_dir,
            seed=config["seed"],
            num_steps=config["num_steps"],
            initial_learning_steps=config["initial_learning_steps"],
            initial_collection_steps=config["initial_collection_steps"],
            collect_with_policy=config["collect_with_policy"],
            eval_interval=config["eval_interval"],
            num_eval_episodes=config["num_eval_episodes"],
            action_repeat=config["action_repeat"],
            train_steps_per_iter=config["train_steps_per_iter"],
            env_steps_per_train_step=config["env_steps_per_train_step"],
        )

        trainer.writer.add_text("algo_config", json.dumps(config), 0)
        trainer.writer.add_text("env_parms", json.dumps(env_params), 0)
        try:
            if args.play:
                algo.load_model(args.model_dir)
                trainer.play(args.play_episodes)
            else:
                trainer.train()
        finally:
            trainer.env.close()
            if trainer.env_test is not trainer.env:
                trainer.env_test.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain_name", type=str, default="Carla", help="Name of the domain")
    parser.add_argument("--task_name", type=str, default="Sensors", help="Name of the task")
    parser.add_argument("--initial_collection_steps", type=int, default=5 * 10 **3, help="Number of initial collection steps")#3
    parser.add_argument("--initial_learning_steps", type=int, default=1 * 10 ** 4, help="Number of initial learning steps")#4
    parser.add_argument("--num_steps", type=int, default=3 * 10 ** 5, help="Number of training steps")
    parser.add_argument("--eval_interval", type=int, default=25 * 10 ** 3, help="Evaluate interval steps")#3
    parser.add_argument("--record_interval", type=int, default= 1 * 10 ** 3, help="Record interval steps")#3
    parser.add_argument("--num_eval_episodes", type=int, default= 3, help="Number of evaluate episodes")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--buffer_size", type=int, default=get_default_config()["buffer_size"], help="Replay buffer size")
    parser.add_argument("--cuda", action=argparse.BooleanOptionalAction, default=True, help="Require CUDA GPU; CPU fallback is disabled")
    parser.add_argument("--play", action="store_true", help="Load a model and evaluate instead of training")
    parser.add_argument("--play_episodes", type=int, default=50, help="Number of evaluation episodes for --play")
    parser.add_argument("--model_dir", type=str, default="./models/model_merge", help="Model directory for --play")
    parser.add_argument("--port", type=int, default=params["port"], help="CARLA RPC port")
    parser.add_argument("--town", type=str, default=params["town"], help="CARLA town")
    parser.add_argument("--enable-display", action=argparse.BooleanOptionalAction, default=params["enable_display"], help="Enable pygame display manager")
    parser.add_argument("--carla-root", type=str, default=envcfg.USER_CARLA_ROOT, help="CARLA 0.9.16 root")
    parser.add_argument("--auto-start-carla", action=argparse.BooleanOptionalAction, default=envcfg.USER_AUTO_START_CARLA, help="Start CARLA server automatically")
    parser.add_argument("--keep-carla-alive", action="store_true", help="Do not stop CARLA if this command started it")
    parser.add_argument("--carla-start-timeout", type=int, default=envcfg.USER_CARLA_START_TIMEOUT, help="Seconds to wait for CARLA startup")
    parser.add_argument("--carla-quality-level", type=str, default=envcfg.USER_CARLA_QUALITY_LEVEL, choices=["Low", "Epic"], help="CARLA graphics quality")
    args = parser.parse_args()
    main(args)
