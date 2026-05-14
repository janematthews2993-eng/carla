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

The launcher also forces the NVIDIA Vulkan ICD when available. The process is stopped when the command exits unless `--keep-carla-alive` is used.

## Train

```bash
./scripts/train_safe.sh
```

`train_safe.py` and `train_comparison.py` default to real training. Use `--play` only for model evaluation.

Useful overrides:

```bash
./scripts/train_safe.sh --port 2000 --carla-root /home/li/桌面/CARLA_0.9.16
./scripts/train_safe.sh --play --model_dir ./models/model_merge
```

## Git Rule

This project is a permanent git repository. Every Codex code/config change must be committed so the project can always be rolled back.
