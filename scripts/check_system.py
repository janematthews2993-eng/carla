#!/usr/bin/env python3
import importlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ENV_DIR = Path("/home/li/桌面/safe_e2e_env")
CARLA_ROOT = Path("/home/li/桌面/CARLA_0.9.16")
EXPECTED_CARLA_VERSION = "0.9.16"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def run(cmd):
    try:
        return subprocess.check_output(
            cmd,
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable: {exc}"


def module_version(name):
    mod = importlib.import_module(name)
    return getattr(mod, "__version__", "unknown")


def main():
    errors = []
    print(f"python={sys.version.split()[0]} exe={sys.executable}")
    print(f"venv={sys.prefix}")
    if Path(sys.prefix).resolve() != ENV_DIR.resolve():
        errors.append(f"wrong venv: expected {ENV_DIR}")

    print(f"os={platform.platform()}")
    print(run(["lsb_release", "-ds"]))
    print(run(["lscpu"]))
    print(run(["free", "-h"]))
    disk = shutil.disk_usage("/")
    print(f"disk_root_total_gb={disk.total // 2**30} used_gb={disk.used // 2**30} free_gb={disk.free // 2**30}")
    print(run(["nvidia-smi"]))

    if not CARLA_ROOT.is_dir():
        errors.append(f"missing CARLA root: {CARLA_ROOT}")
    version_file = CARLA_ROOT / "VERSION"
    version = version_file.read_text(encoding="utf-8").strip() if version_file.is_file() else "missing"
    print(f"carla_root={CARLA_ROOT} version={version}")
    if version != EXPECTED_CARLA_VERSION:
        errors.append(f"CARLA version must be {EXPECTED_CARLA_VERSION}")
    print(f"nvidia_vulkan_icd={Path('/usr/share/vulkan/icd.d/nvidia_icd.json').is_file()}")

    imports = {
        "carla": "carla",
        "gym_backend": "gym_compat",
        "cv2": "cv2",
        "networkx": "networkx",
        "numpy": "numpy",
        "pandas": "pandas",
        "pygame": "pygame",
        "scipy": "scipy",
        "skimage": "skimage",
        "tensorboardX": "tensorboardX",
        "torch": "torch",
        "torchvision": "torchvision",
        "tqdm": "tqdm",
    }
    for label, module_name in imports.items():
        try:
            print(f"{label}={module_version(module_name)}")
        except Exception as exc:
            errors.append(f"import failed: {label}: {exc}")

    try:
        import torch

        print(f"torch_cuda_available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"torch_gpu={torch.cuda.get_device_name(0)} capability={torch.cuda.get_device_capability(0)}")
    except Exception as exc:
        errors.append(f"torch cuda check failed: {exc}")

    if errors:
        print("FAILED")
        for error in errors:
            print(error)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
