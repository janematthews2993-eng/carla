# Safe End-to-End Driving

This checkout is pinned for this machine:

- Environment: `/home/li/桌面/safe_e2e_env`
- Python: `3.12`
- CARLA: `/home/li/桌面/CARLA_0.9.16`, version `0.9.16`
- PyTorch: `2.12.0+cu130`
- GPU target: NVIDIA RTX 5060 Ti, CUDA 13.0 driver stack

## Setup

```bash
./scripts/setup_env.sh
```

The script creates the fixed venv, installs `requirements.txt`, runs `pip check`, and prints hardware/package checks.

## Validate CARLA

```bash
/home/li/桌面/safe_e2e_env/bin/python scripts/smoke_carla.py
```

CARLA is started automatically with:

```bash
/home/li/桌面/CARLA_0.9.16/CarlaUE4.sh -preferNvidia -RenderOffScreen -quality-level=Low -nosound -carla-rpc-port=2000
```

The launcher also forces the NVIDIA Vulkan ICD when available. The process is stopped when the command exits unless `--keep-carla-alive` is used. For visible playback, `train_safe.py --play --enable-display` starts CARLA without `-RenderOffScreen`.

## Play Trained Models

Run all paper scenarios without training:

```bash
./scripts/play_safe.sh --play_episodes 1
```

Equivalent manual command:

```bash
./scripts/train_safe.sh --play --scenario all --enable-display --no-carla-render-offscreen
```

Single scenarios use `--scenario roundabout`, `--scenario merge`, or `--scenario intersection`. Each scenario automatically selects the matching route and pretrained directory under `models/`.

## Train Roundabout From Scratch

```bash
cd /home/li/桌面/safe-e2e-driving-main
source /home/li/桌面/safe_e2e_env/bin/activate
./scripts/train_safe.sh
```

This runs the paper-style roundabout training flow from scratch:

- initial collection: route-guided PID with small control noise fills the replay buffer across the route
- formal training: actor-only control from the latent state
- evaluation/playback: actor-only control

Do not pass `--play` when training.

Useful overrides:

```bash
./scripts/train_safe.sh --port 2000 --carla-root /home/li/桌面/CARLA_0.9.16
./scripts/train_safe.sh --play --scenario merge
```

## Git Rule

This project is a permanent git repository. Every Codex code/config change must be committed so the project can always be rolled back.
