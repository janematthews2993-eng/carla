import os
import shlex
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


DEFAULT_CARLA_ROOT = Path("/home/li/桌面/CARLA_0.9.16")
DEFAULT_HOST = "127.0.0.1"
EXPECTED_CARLA_VERSION = "0.9.16"
NVIDIA_VULKAN_ICD = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
CARLA_READY_POLL_SECONDS = 0.5


def _port_is_open(host, port):
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _kill_port_owners(*ports):
    for port in ports:
        subprocess.run(
            ["fuser", "-k", f"{int(port)}/tcp"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def _wait_ports_closed(host, ports, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(_port_is_open(host, port) for port in ports):
            return
        time.sleep(0.5)


def _check_carla_root(carla_root):
    carla_root = Path(carla_root).expanduser().resolve()
    launcher = carla_root / "CarlaUE4.sh"
    version_file = carla_root / "VERSION"
    if not launcher.is_file():
        raise FileNotFoundError(f"CARLA launcher not found: {launcher}")
    if version_file.is_file():
        version = version_file.read_text(encoding="utf-8").strip()
        if version != EXPECTED_CARLA_VERSION:
            raise RuntimeError(f"CARLA root version is {version}, expected {EXPECTED_CARLA_VERSION}")
    return carla_root, launcher


def wait_for_carla(host=DEFAULT_HOST, port=2000, timeout=180, town=None):
    import carla

    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            client = carla.Client(host, port)
            client.set_timeout(5.0)
            version = client.get_server_version()
            if not version.startswith(EXPECTED_CARLA_VERSION):
                raise RuntimeError(f"CARLA server version is {version}, expected {EXPECTED_CARLA_VERSION}")
            if town:
                world = client.get_world()
                if world.get_map().name.split("/")[-1] != town:
                    client.load_world(town)
            return version
        except Exception as exc:
            last_error = exc
            time.sleep(CARLA_READY_POLL_SECONDS)
    raise TimeoutError(f"CARLA did not become ready on {host}:{port}: {last_error}")


def _tail_log(log_path, lines=60):
    if not log_path or not Path(log_path).is_file():
        return ""
    content = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def wait_for_carla_process(host=DEFAULT_HOST, port=2000, timeout=180, town=None, proc=None, log_path=None):
    import carla

    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = _tail_log(log_path)
            raise RuntimeError(
                f"CARLA server exited with code {proc.returncode}. Log: {log_path}\n{tail}"
            )
        try:
            client = carla.Client(host, port)
            client.set_timeout(5.0)
            version = client.get_server_version()
            if not version.startswith(EXPECTED_CARLA_VERSION):
                raise RuntimeError(f"CARLA server version is {version}, expected {EXPECTED_CARLA_VERSION}")
            if town:
                world = client.get_world()
                if world.get_map().name.split("/")[-1] != town:
                    client.load_world(town)
            return version
        except Exception as exc:
            last_error = exc
            time.sleep(CARLA_READY_POLL_SECONDS)
    raise TimeoutError(f"CARLA did not become ready on {host}:{port}: {last_error}")


def start_carla_server(
    carla_root=DEFAULT_CARLA_ROOT,
    host=DEFAULT_HOST,
    port=2000,
    timeout=180,
    quality_level="Low",
    town=None,
    render_offscreen=True,
    no_sound=True,
    res_x=1024,
    res_y=576,
):
    carla_root, launcher = _check_carla_root(carla_root)
    stream_port = port + 1
    secondary_port = port + 2
    if _port_is_open(host, port):
        try:
            wait_for_carla(host=host, port=port, timeout=min(timeout, 60), town=town)
            return None
        except Exception:
            _kill_port_owners(port, stream_port, secondary_port)
            _wait_ports_closed(host, (port, stream_port, secondary_port))
    if _port_is_open(host, stream_port):
        raise RuntimeError(f"CARLA streaming port is already in use: {host}:{stream_port}")

    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"carla_server_{port}.log"
    base_env = os.environ.copy()
    base_env["CARLA_ROOT"] = str(carla_root)
    base_env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    base_env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    gpu_env = base_env.copy()
    gpu_env.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")
    gpu_env.setdefault("__GLX_VENDOR_LIBRARY_NAME", "nvidia")
    gpu_env.setdefault("__VK_LAYER_NV_optimus", "NVIDIA_only")
    gpu_env.setdefault("VK_LOADER_DRIVERS_SELECT", "nvidia_icd.json")
    offscreen_env = gpu_env.copy()
    if NVIDIA_VULKAN_ICD.is_file():
        offscreen_env.setdefault("VK_ICD_FILENAMES", str(NVIDIA_VULKAN_ICD))

    attempts = []

    def add_attempt(attempt):
        if attempt not in attempts:
            attempts.append(attempt)

    if quality_level == "Low":
        add_attempt(("Epic", render_offscreen))
    else:
        add_attempt((quality_level, render_offscreen))
    if render_offscreen:
        add_attempt(("Epic", True))
    add_attempt(("Epic", False))
    add_attempt(("Low", False))

    last_error = None
    for attempt, (attempt_quality, attempt_offscreen) in enumerate(attempts, start=1):
        cmd = [str(launcher)]
        if town:
            cmd.append(str(town))
        cmd.extend(
            [
                "-preferNvidia",
                f"-quality-level={attempt_quality}",
                f"-carla-rpc-port={port}",
                f"-carla-streaming-port={stream_port}",
                "-NoVSync",
                "-NoSplash",
                "-vulkan",
            ]
        )
        if attempt_offscreen:
            cmd.append("-RenderOffScreen")
        else:
            cmd.extend(
                [
                    "-windowed",
                    f"-ResX={int(res_x)}",
                    f"-ResY={int(res_y)}",
                    "-RenderOffScreen=false",
                ]
            )
        if no_sound:
            cmd.append("-nosound")

        log_file = log_path.open("ab", buffering=0)
        log_file.write(f"attempt: {attempt}/{len(attempts)}\n".encode("utf-8"))
        log_file.write(f"command: {shlex.join(cmd)}\n".encode("utf-8"))
        log_file.write(f"cwd: {carla_root}\n".encode("utf-8"))
        proc = subprocess.Popen(
            cmd,
            cwd=str(carla_root),
            env=offscreen_env if attempt_offscreen else gpu_env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_file.close()
        try:
            wait_for_carla_process(host=host, port=port, timeout=timeout, town=town, proc=proc, log_path=log_path)
            return proc
        except Exception as exc:
            last_error = exc
            stop_carla_server(proc, ports=(port, stream_port, secondary_port))
            _wait_ports_closed(host, (port, stream_port, secondary_port))
            if attempt == len(attempts):
                raise
            next_quality, next_offscreen = attempts[attempt]
            next_mode = "offscreen" if next_offscreen else "visible"
            with log_path.open("ab", buffering=0) as retry_log:
                retry_log.write(
                    f"retry: requested CARLA launch failed; trying {next_quality} {next_mode} Vulkan mode\n".encode("utf-8")
                )
    raise last_error


def stop_carla_server(proc, timeout=20, ports=()):
    if proc is None:
        return
    if proc.poll() is not None:
        if ports:
            _kill_port_owners(*ports)
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        proc.wait(timeout=timeout)
    if ports:
        _kill_port_owners(*ports)


@contextmanager
def managed_carla_server(
    carla_root=DEFAULT_CARLA_ROOT,
    host=DEFAULT_HOST,
    port=2000,
    auto_start=True,
    keep_alive=False,
    timeout=180,
    quality_level="Low",
    town=None,
    render_offscreen=True,
    no_sound=True,
    res_x=1024,
    res_y=576,
):
    proc = None
    if auto_start:
        proc = start_carla_server(
            carla_root=carla_root,
            host=host,
            port=port,
            timeout=timeout,
            quality_level=quality_level,
            town=town,
            render_offscreen=render_offscreen,
            no_sound=no_sound,
            res_x=res_x,
            res_y=res_y,
        )
    try:
        yield
    finally:
        if proc is not None and not keep_alive:
            stop_carla_server(proc, ports=(port, port + 1, port + 2))
