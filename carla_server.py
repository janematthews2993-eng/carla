import os
import shlex
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CARLA_ROOT = Path("/home/li/桌面/CARLA_0.9.16")
DEFAULT_HOST = "127.0.0.1"
EXPECTED_CARLA_VERSION = "0.9.16"
NVIDIA_VULKAN_ICD = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
CARLA_READY_POLL_SECONDS = 0.5


@dataclass(frozen=True)
class _CarlaLaunchContext:
    launcher: object
    carla_root: object
    host: str
    port: int
    stream_port: int
    secondary_port: int
    timeout: int
    town: object
    no_sound: bool
    res_x: int
    res_y: int
    log_path: object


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


def _carla_root_process_ids(carla_root):
    root = str(Path(carla_root).expanduser().resolve())
    current_pid = os.getpid()
    process_ids = []
    for proc_dir in Path("/proc").iterdir():
        if not proc_dir.name.isdigit():
            continue
        pid = int(proc_dir.name)
        if pid == current_pid:
            continue
        try:
            cmdline = (proc_dir / "cmdline").read_bytes().replace(b"\x00", b" ").decode(
                "utf-8",
                errors="replace",
            )
        except OSError:
            continue
        if root in cmdline and "CarlaUE4" in cmdline:
            process_ids.append(pid)
    return process_ids


def _kill_carla_root_processes(carla_root, timeout=10):
    process_ids = _carla_root_process_ids(carla_root)
    for pid in process_ids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _carla_root_process_ids(carla_root):
            return
        time.sleep(0.5)
    for pid in _carla_root_process_ids(carla_root):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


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


def _build_carla_launch_envs(carla_root):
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
    offscreen_env.pop("DISPLAY", None)
    offscreen_env.pop("WAYLAND_DISPLAY", None)
    offscreen_env["SDL_VIDEODRIVER"] = "offscreen"
    offscreen_env["SDL_AUDIODRIVER"] = "dummy"
    offscreen_env["SDL_HINT_CUDA_DEVICE"] = "0"
    return base_env, gpu_env, offscreen_env


def _build_carla_launch_attempts(render_offscreen, quality_level):
    if render_offscreen:
        # Offscreen training is more stable here without an explicit quality-level flag.
        return [(None, True), ("Low", True)]
    return [(quality_level or "Low", False), (None, True), ("Low", True)]


def _build_carla_launch_command(
    launch_context,
    attempt_quality,
    attempt_offscreen,
):
    cmd = [str(launch_context.launcher)]
    cmd.extend(
        [
            "-preferNvidia",
            f"-carla-rpc-port={launch_context.port}",
            f"-carla-streaming-port={launch_context.stream_port}",
            "-NoVSync",
            "-NoSplash",
            "-vulkan",
        ]
    )
    if attempt_quality is not None:
        cmd.insert(2, f"-quality-level={attempt_quality}")
    if attempt_offscreen:
        cmd.append("-RenderOffScreen")
    else:
        cmd.extend(
            [
                "-windowed",
                f"-ResX={int(launch_context.res_x)}",
                f"-ResY={int(launch_context.res_y)}",
                "-RenderOffScreen=false",
            ]
        )
    if launch_context.no_sound:
        cmd.append("-nosound")
    return cmd


def _start_carla_launch_process(
    launch_context,
    attempt_index,
    total_attempts,
    attempt_quality,
    attempt_offscreen,
    env,
):
    cmd = _build_carla_launch_command(
        launch_context=launch_context,
        attempt_quality=attempt_quality,
        attempt_offscreen=attempt_offscreen,
    )
    log_file = launch_context.log_path.open("ab", buffering=0)
    try:
        log_file.write(f"attempt: {attempt_index}/{total_attempts}\n".encode("utf-8"))
        log_file.write(f"command: {shlex.join(cmd)}\n".encode("utf-8"))
        log_file.write(f"cwd: {launch_context.carla_root}\n".encode("utf-8"))
        log_file.write(
            (
                "env: "
                f"DISPLAY={env.get('DISPLAY')} "
                f"WAYLAND_DISPLAY={env.get('WAYLAND_DISPLAY')} "
                f"SDL_VIDEODRIVER={env.get('SDL_VIDEODRIVER')} "
                f"SDL_AUDIODRIVER={env.get('SDL_AUDIODRIVER')} "
                f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}\n"
            ).encode("utf-8")
        )
        return subprocess.Popen(
            cmd,
            cwd=str(launch_context.carla_root),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_file.close()


def _recover_existing_carla_server(host, port, stream_port, secondary_port, town, timeout):
    if not _port_is_open(host, port):
        return False
    try:
        wait_for_carla(host=host, port=port, timeout=min(timeout, 60), town=town)
        return True
    except Exception:
        _kill_port_owners(port, stream_port, secondary_port)
        _wait_ports_closed(host, (port, stream_port, secondary_port))
        return False


def _launch_carla_server_with_retries(
    launch_context,
    attempts,
    gpu_env,
    offscreen_env,
):
    last_error = None
    for attempt, (attempt_quality, attempt_offscreen) in enumerate(attempts, start=1):
        proc = _start_carla_launch_process(
            launch_context=launch_context,
            attempt_index=attempt,
            total_attempts=len(attempts),
            attempt_quality=attempt_quality,
            attempt_offscreen=attempt_offscreen,
            env=offscreen_env if attempt_offscreen else gpu_env,
        )
        try:
            wait_for_carla_process(
                host=launch_context.host,
                port=launch_context.port,
                timeout=launch_context.timeout,
                town=launch_context.town,
                proc=proc,
                log_path=launch_context.log_path,
            )
            return proc
        except Exception as exc:
            last_error = exc
            stop_carla_server(
                proc,
                ports=(
                    launch_context.port,
                    launch_context.stream_port,
                    launch_context.secondary_port,
                ),
            )
            _wait_ports_closed(
                launch_context.host,
                (
                    launch_context.port,
                    launch_context.stream_port,
                    launch_context.secondary_port,
                ),
            )
            if attempt == len(attempts):
                raise
            next_quality, next_offscreen = attempts[attempt]
            next_mode = "offscreen" if next_offscreen else "visible"
            with launch_context.log_path.open("ab", buffering=0) as retry_log:
                retry_log.write(
                    f"retry: requested CARLA launch failed; trying {next_quality} {next_mode} Vulkan mode\n".encode(
                        "utf-8"
                    )
                )
    raise last_error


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
    if render_offscreen:
        _kill_carla_root_processes(carla_root)
        if any(_port_is_open(host, used_port) for used_port in (port, stream_port, secondary_port)):
            _kill_port_owners(port, stream_port, secondary_port)
            _wait_ports_closed(host, (port, stream_port, secondary_port))
    elif _recover_existing_carla_server(host, port, stream_port, secondary_port, town, timeout):
        return None
    if _port_is_open(host, stream_port):
        raise RuntimeError(f"CARLA streaming port is already in use: {host}:{stream_port}")

    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"carla_server_{port}.log"
    log_path.write_text("", encoding="utf-8")
    _, gpu_env, offscreen_env = _build_carla_launch_envs(carla_root)
    attempts = _build_carla_launch_attempts(render_offscreen, quality_level)
    launch_context = _CarlaLaunchContext(
        launcher=launcher,
        carla_root=carla_root,
        host=host,
        port=port,
        stream_port=stream_port,
        secondary_port=secondary_port,
        timeout=timeout,
        town=town,
        no_sound=no_sound,
        res_x=res_x,
        res_y=res_y,
        log_path=log_path,
    )
    return _launch_carla_server_with_retries(
        launch_context=launch_context,
        attempts=attempts,
        gpu_env=gpu_env,
        offscreen_env=offscreen_env,
    )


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
