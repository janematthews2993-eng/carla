import os
import shutil
import shlex
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

try:
    import envparameter as envcfg
except Exception:
    envcfg = None


DEFAULT_CARLA_ROOT = Path("/home/li/桌面/CARLA_0.9.16")
DEFAULT_HOST = "127.0.0.1"
EXPECTED_CARLA_VERSION = "0.9.16"
NVIDIA_VULKAN_ICD = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
CARLA_READY_POLL_SECONDS = 0.5
RUNTIME_LOG_DIR_ENV = "SAFE_E2E_RUNTIME_LOG_DIR"
REUSE_RUNNING_CARLA_ENV = "SAFE_E2E_REUSE_RUNNING_CARLA"
CARLA_CLEANUP_TIMEOUT_ENV = "SAFE_E2E_CARLA_CLEANUP_TIMEOUT"
DEFAULT_CARLA_CLEANUP_TIMEOUT = 2.0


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


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value.strip().lower() not in ("0", "false", "no", "off")


def _env_float(name, default):
    value = os.environ.get(name)
    if value is None:
        return float(default)
    try:
        return float(value)
    except ValueError:
        return float(default)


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


def _kill_carla_root_processes(carla_root, timeout=DEFAULT_CARLA_CLEANUP_TIMEOUT):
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
        time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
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
    base_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    base_env["CUDA_VISIBLE_DEVICES"] = "0"

    gpu_env = base_env.copy()
    gpu_env.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")
    gpu_env.setdefault("__GLX_VENDOR_LIBRARY_NAME", "nvidia")
    gpu_env.setdefault("__VK_LAYER_NV_optimus", "NVIDIA_only")
    gpu_env.setdefault("VK_LOADER_DRIVERS_SELECT", "nvidia_icd.json")

    native_offscreen_env = gpu_env.copy()
    if NVIDIA_VULKAN_ICD.is_file():
        native_offscreen_env.setdefault("VK_ICD_FILENAMES", str(NVIDIA_VULKAN_ICD))
    native_offscreen_env.pop("DISPLAY", None)
    native_offscreen_env.pop("WAYLAND_DISPLAY", None)
    native_offscreen_env.pop("SDL_VIDEODRIVER", None)
    native_offscreen_env["SDL_AUDIODRIVER"] = "dummy"
    native_offscreen_env["SDL_HINT_CUDA_DEVICE"] = "0"

    xvfb_offscreen_env = native_offscreen_env.copy()
    return base_env, gpu_env, native_offscreen_env, xvfb_offscreen_env


def _build_carla_launch_attempts(render_offscreen, quality_level):
    if render_offscreen:
        attempts = []
        if shutil.which("xvfb-run"):
            attempts.extend([(None, True, "xvfb"), ("Low", True, "xvfb")])
        # Native offscreen keeps DISPLAY unset. It is the fallback when Xvfb is unavailable.
        attempts.extend([(None, True, "native"), ("Low", True, "native")])
        return attempts
    return [
        (quality_level or "Low", False, "visible"),
        (None, False, "visible"),
    ]


def _build_carla_launch_command(
    launch_context,
    attempt_quality,
    attempt_offscreen,
    attempt_backend,
):
    carla_cmd = [str(launch_context.launcher)]
    carla_cmd.extend(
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
        carla_cmd.insert(2, f"-quality-level={attempt_quality}")
    if attempt_offscreen:
        carla_cmd.append("-RenderOffScreen")
    else:
        carla_cmd.extend(
            [
                "-windowed",
                f"-ResX={int(launch_context.res_x)}",
                f"-ResY={int(launch_context.res_y)}",
                "-RenderOffScreen=false",
            ]
        )
    if launch_context.no_sound:
        carla_cmd.append("-nosound")
    if attempt_offscreen and attempt_backend == "xvfb":
        xvfb_run = shutil.which("xvfb-run")
        if xvfb_run is None:
            raise RuntimeError("xvfb-run is required for Xvfb CARLA offscreen launch.")
        return [
            xvfb_run,
            "-a",
            "-s",
            f"-screen 0 {int(launch_context.res_x)}x{int(launch_context.res_y)}x24 -nolisten tcp",
            *carla_cmd,
        ]
    return carla_cmd


def _start_carla_launch_process(
    launch_context,
    attempt_index,
    total_attempts,
    attempt_quality,
    attempt_offscreen,
    attempt_backend,
    env,
):
    cmd = _build_carla_launch_command(
        launch_context=launch_context,
        attempt_quality=attempt_quality,
        attempt_offscreen=attempt_offscreen,
        attempt_backend=attempt_backend,
    )
    log_file = launch_context.log_path.open("ab", buffering=0)
    try:
        log_file.write(f"attempt: {attempt_index}/{total_attempts}\n".encode("utf-8"))
        log_file.write(f"backend: {attempt_backend}\n".encode("utf-8"))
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
            preexec_fn=_carla_preexec_fn(),
        )
    finally:
        log_file.close()


def _carla_preexec_fn():
    if envcfg is None or not bool(
        getattr(envcfg, "USER_RESOURCE_CPU_AFFINITY_ENABLED", False)
    ):
        return None
    cpu_count = os.cpu_count() or 1
    affinity = [
        int(cpu)
        for cpu in getattr(envcfg, "USER_CARLA_CPU_AFFINITY", [])
        if 0 <= int(cpu) < cpu_count
    ]
    if not affinity or not hasattr(os, "sched_setaffinity"):
        return None

    def _apply():
        try:
            os.sched_setaffinity(0, set(affinity))
        except Exception:
            pass

    return _apply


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
    native_offscreen_env,
    xvfb_offscreen_env,
):
    last_error = None
    for attempt, (attempt_quality, attempt_offscreen, attempt_backend) in enumerate(
        attempts,
        start=1,
    ):
        if attempt_backend == "visible":
            env = gpu_env
        elif attempt_backend == "xvfb":
            env = xvfb_offscreen_env
        else:
            env = native_offscreen_env
        proc = _start_carla_launch_process(
            launch_context=launch_context,
            attempt_index=attempt,
            total_attempts=len(attempts),
            attempt_quality=attempt_quality,
            attempt_offscreen=attempt_offscreen,
            attempt_backend=attempt_backend,
            env=env,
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
            next_quality, next_offscreen, next_backend = attempts[attempt]
            next_mode = next_backend if next_offscreen else "visible"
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
    reuse_running=None,
    cleanup_timeout=None,
):
    carla_root, launcher = _check_carla_root(carla_root)
    stream_port = port + 1
    secondary_port = port + 2
    if reuse_running is None:
        reuse_running = _env_bool(REUSE_RUNNING_CARLA_ENV, True)
    if cleanup_timeout is None:
        cleanup_timeout = _env_float(
            CARLA_CLEANUP_TIMEOUT_ENV,
            DEFAULT_CARLA_CLEANUP_TIMEOUT,
        )
    if reuse_running and _recover_existing_carla_server(
        host,
        port,
        stream_port,
        secondary_port,
        town,
        timeout,
    ):
        return None
    _kill_carla_root_processes(carla_root, timeout=max(0.0, float(cleanup_timeout)))
    if any(
        _port_is_open(host, used_port)
        for used_port in (port, stream_port, secondary_port)
    ):
        _kill_port_owners(port, stream_port, secondary_port)
        _wait_ports_closed(host, (port, stream_port, secondary_port))
    if _port_is_open(host, stream_port):
        raise RuntimeError(f"CARLA streaming port is already in use: {host}:{stream_port}")

    runtime_log_dir = os.environ.get(RUNTIME_LOG_DIR_ENV)
    log_dir = Path(runtime_log_dir) / "carla_server" if runtime_log_dir else Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"carla_server_{port}.log"
    log_path.write_text("", encoding="utf-8")
    _, gpu_env, native_offscreen_env, xvfb_offscreen_env = _build_carla_launch_envs(
        carla_root
    )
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
        native_offscreen_env=native_offscreen_env,
        xvfb_offscreen_env=xvfb_offscreen_env,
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
    reuse_running=None,
    cleanup_timeout=None,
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
            reuse_running=reuse_running,
            cleanup_timeout=cleanup_timeout,
        )
    else:
        wait_for_carla(host=host, port=port, timeout=timeout, town=town)
    try:
        yield
    finally:
        if proc is not None and not keep_alive:
            stop_carla_server(proc, ports=(port, port + 1, port + 2))
