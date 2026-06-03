import gzip
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
import traceback
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
LOG_ROOT = PROJECT_ROOT / "log"
ENV_LOG_DIR = "SAFE_E2E_RUNTIME_LOG_DIR"
ENV_LOG_ENTRYPOINT = "SAFE_E2E_RUNTIME_ENTRYPOINT"
DEFAULT_MAX_NDJSON_BYTES = 64 * 1024 * 1024

_CURRENT_RUN_LOGGER = None


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _local_run_stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [json_safe(v) for v in sorted(value, key=str)]
    if hasattr(value, "tolist"):
        try:
            return json_safe(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        try:
            return json_safe(value.detach().cpu().tolist())
        except Exception:
            pass
    return repr(value)


def atomic_json_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _git_value(args):
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return ""


def _git_status_short():
    status = _git_value(["status", "--short"])
    return status.splitlines() if status else []


class RotatingNdjsonWriter:
    def __init__(self, path, max_bytes=DEFAULT_MAX_NDJSON_BYTES):
        self.path = Path(path)
        self.max_bytes = max(1024, int(max_bytes))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._part = 0
        self._file = self.path.open("a", encoding="utf-8", buffering=1)
        self._closed = False

    def write(self, payload):
        line = json.dumps(json_safe(payload), ensure_ascii=False, sort_keys=True) + "\n"
        encoded_len = len(line.encode("utf-8"))
        with self._lock:
            if self._closed:
                return False
            self._ensure_open_locked()
            if self._file.tell() > 0 and self._file.tell() + encoded_len > self.max_bytes:
                self._rotate_locked()
                self._ensure_open_locked()
            self._file.write(line)
            self._file.flush()
            return True

    def flush(self):
        with self._lock:
            if not self._closed and self._file is not None and not self._file.closed:
                self._file.flush()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._file is not None and not self._file.closed:
                self._file.flush()
                self._file.close()

    @property
    def closed(self):
        return self._closed

    def _rotate_locked(self):
        self._file.flush()
        self._file.close()
        try:
            self._part += 1
            rotated = self.path.with_name(
                f"{self.path.stem}.{self._part:06d}{self.path.suffix}.gz"
            )
            with self.path.open("rb") as src, gzip.open(rotated, "wb") as dst:
                shutil.copyfileobj(src, dst)
            self.path.unlink(missing_ok=True)
        finally:
            if not self._closed:
                self._file = self.path.open("a", encoding="utf-8", buffering=1)

    def _ensure_open_locked(self):
        if self._file is None or self._file.closed:
            self._file = self.path.open("a", encoding="utf-8", buffering=1)


class TeeStream:
    def __init__(self, original, log_path):
        self.original = original
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.log_path.open("a", encoding="utf-8", buffering=1)
        self._lock = threading.RLock()
        self._closed = False

    def write(self, data):
        with self._lock:
            self.original.write(data)
            if not self._closed and not self._file.closed:
                self._file.write(data)

    def flush(self):
        with self._lock:
            self.original.flush()
            if not self._closed and not self._file.closed:
                self._file.flush()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if not self._file.closed:
                self._file.flush()
                self._file.close()

    def isatty(self):
        return self.original.isatty()

    @property
    def encoding(self):
        return getattr(self.original, "encoding", "utf-8")


class AsyncRuntimeLogWriter:
    _SENTINEL = object()

    def __init__(self, owner):
        self.owner = owner
        self._queue = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name=f"runtime-log-writer-{os.getpid()}",
            daemon=True,
        )
        self._thread.start()

    def submit_write(self, writer, payload):
        return self._submit(("write", writer, payload))

    def submit_status(self, payload):
        return self._submit(("status", payload))

    def flush(self):
        if self._closed:
            return
        completed = threading.Event()
        self._queue.put(("flush", completed))
        completed.wait()

    def close(self):
        if self._closed:
            return
        self.flush()
        self._closed = True
        self._queue.put(self._SENTINEL)
        self._thread.join(timeout=5.0)

    def _submit(self, item):
        if self._closed:
            return False
        self._queue.put(item)
        return True

    def _run(self):
        while True:
            item = self._queue.get()
            try:
                if item is self._SENTINEL:
                    return
                op = item[0]
                if op == "write":
                    _, writer, payload = item
                    writer.write(payload)
                elif op == "status":
                    _, payload = item
                    self.owner._update_status_direct(payload)
                elif op == "flush":
                    _, completed = item
                    self.owner._flush_writers_direct()
                    completed.set()
            except Exception as exc:
                self._report_error(exc)
            finally:
                try:
                    if item is not self._SENTINEL and item[0] == "flush":
                        item[1].set()
                except Exception:
                    pass
                self._queue.task_done()

    def _report_error(self, exc):
        stream = self.owner._old_stderr or sys.__stderr__
        try:
            print(f"Runtime async logging failed: {exc}", file=stream)
        except Exception:
            pass


class RuntimeRunLogger(AbstractContextManager):
    def __init__(
        self,
        entrypoint,
        argv=None,
        user_runtime_config=None,
        environment_params=None,
        algorithm_config=None,
        cli_defaults=None,
        max_ndjson_bytes=None,
        log_root=None,
    ):
        self.entrypoint = str(entrypoint)
        self.argv = list(sys.argv[1:] if argv is None else argv)
        self.user_runtime_config = user_runtime_config or {}
        self.environment_params = environment_params or {}
        self.algorithm_config = algorithm_config or {}
        self.cli_defaults = cli_defaults or {}
        self.max_ndjson_bytes = int(
            max_ndjson_bytes
            or os.environ.get("SAFE_E2E_LOG_MAX_NDJSON_BYTES", DEFAULT_MAX_NDJSON_BYTES)
        )
        self.run_id = f"{_local_run_stamp()}-pid{os.getpid()}"
        self.log_root = Path(log_root) if log_root is not None else LOG_ROOT
        self.run_dir = self.log_root / self.entrypoint / self.run_id
        self._old_stdout = None
        self._old_stderr = None
        self._old_env_dir = None
        self._old_env_entrypoint = None
        self.stdout_tee = None
        self.stderr_tee = None
        self.events = None
        self.training_steps = None
        self.carla_ticks = None
        self._async_writer = None
        self._status_lock = threading.RLock()
        self._closed = False

    def __enter__(self):
        global _CURRENT_RUN_LOGGER
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "carla_ticks").mkdir(parents=True, exist_ok=True)
        self.events = RotatingNdjsonWriter(
            self.run_dir / "events.ndjson",
            max_bytes=self.max_ndjson_bytes,
        )
        self.training_steps = RotatingNdjsonWriter(
            self.run_dir / "training_steps.ndjson",
            max_bytes=self.max_ndjson_bytes,
        )
        self.carla_ticks = RotatingNdjsonWriter(
            self.run_dir / "carla_ticks" / "ticks.ndjson",
            max_bytes=self.max_ndjson_bytes,
        )
        self._async_writer = AsyncRuntimeLogWriter(self)
        self._old_stdout = sys.stdout
        self._old_stderr = sys.stderr
        self._old_env_dir = os.environ.get(ENV_LOG_DIR)
        self._old_env_entrypoint = os.environ.get(ENV_LOG_ENTRYPOINT)
        os.environ[ENV_LOG_DIR] = str(self.run_dir)
        os.environ[ENV_LOG_ENTRYPOINT] = self.entrypoint
        self.stdout_tee = TeeStream(sys.stdout, self.run_dir / "stdout.log")
        self.stderr_tee = TeeStream(sys.stderr, self.run_dir / "stderr.log")
        sys.stdout = self.stdout_tee
        sys.stderr = self.stderr_tee
        _CURRENT_RUN_LOGGER = self
        self.write_manifest()
        self.write_parameters_snapshot(
            {
                "entrypoint_runtime_config": self.user_runtime_config,
                "entrypoint_environment_params": self.environment_params,
                "entrypoint_algorithm_config": self.algorithm_config,
                "entrypoint_cli_defaults": self.cli_defaults,
            }
        )
        self.write_event("run_start", {"run_dir": str(self.run_dir)})
        return self

    def __exit__(self, exc_type, exc, tb):
        global _CURRENT_RUN_LOGGER
        if exc_type is None:
            self.write_event("run_exit", {"status": "success"})
            self.update_status({"status": "success", "finished_at": utc_now_iso()})
        elif exc_type is SystemExit and getattr(exc, "code", 1) in (0, None):
            self.write_event("run_exit", {"status": "system_exit_0"})
            self.update_status({"status": "system_exit_0", "finished_at": utc_now_iso()})
        else:
            self.write_exception("run_exception", exc_type, exc, tb)
            self.update_status(
                {
                    "status": "exception",
                    "finished_at": utc_now_iso(),
                    "exception_type": getattr(exc_type, "__name__", str(exc_type)),
                    "exception": str(exc),
                }
            )
        self.flush()
        _CURRENT_RUN_LOGGER = None
        if self._old_env_dir is None:
            os.environ.pop(ENV_LOG_DIR, None)
        else:
            os.environ[ENV_LOG_DIR] = self._old_env_dir
        if self._old_env_entrypoint is None:
            os.environ.pop(ENV_LOG_ENTRYPOINT, None)
        else:
            os.environ[ENV_LOG_ENTRYPOINT] = self._old_env_entrypoint
        sys.stdout = self._old_stdout
        sys.stderr = self._old_stderr
        self.stdout_tee.close()
        self.stderr_tee.close()
        if self._async_writer is not None:
            self._async_writer.close()
        self.events.close()
        self.training_steps.close()
        self.carla_ticks.close()
        self._closed = True
        return False

    def write_manifest(self):
        manifest = {
            "entrypoint": self.entrypoint,
            "argv": self.argv,
            "command": [sys.executable, *sys.argv],
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "cwd": os.getcwd(),
            "project_root": str(PROJECT_ROOT),
            "run_dir": str(self.run_dir),
            "created_at": utc_now_iso(),
            "python": sys.version,
            "platform": platform.platform(),
            "venv": sys.prefix,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "required_device": "cuda:0",
            "carla_root": "/home/li/桌面/CARLA_0.9.16",
            "carla_version": "0.9.16",
            "git_commit": _git_value(["rev-parse", "HEAD"]),
            "git_branch": _git_value(["branch", "--show-current"]),
            "git_status_short": _git_status_short(),
        }
        atomic_json_save(manifest, self.run_dir / "manifest.json")
        self.update_status({"status": "started", "created_at": manifest["created_at"]})

    def write_parameters_snapshot(self, payload):
        atomic_json_save(payload, self.run_dir / "parameters_snapshot.json")
        self.write_event("parameters_snapshot", {"path": str(self.run_dir / "parameters_snapshot.json")})

    def update_parameters_snapshot(self, section, payload):
        path = self.run_dir / "parameters_snapshot.json"
        current = {}
        if path.exists():
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                current = {}
        current[str(section)] = json_safe(payload)
        self.write_parameters_snapshot(current)

    def update_status(self, payload):
        self._update_status_direct(payload)

    def _update_status_direct(self, payload):
        with self._status_lock:
            self._update_status_direct_locked(payload)

    def _update_status_direct_locked(self, payload):
        current = {}
        path = self.run_dir / "latest_status.json"
        if path.exists():
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                current = {}
        current.update(json_safe(payload))
        current["updated_at"] = utc_now_iso()
        atomic_json_save(current, path)

    def _enqueue_status_update(self, payload):
        if self._async_writer is None:
            self.update_status(payload)
            return True
        return self._async_writer.submit_status(payload)

    def _enqueue_record_write(self, writer, record):
        if self._async_writer is None:
            return writer.write(record)
        return self._async_writer.submit_write(writer, record)

    def write_event(self, event_type, payload=None):
        if self._closed:
            return False
        record = {
            "timestamp": utc_now_iso(),
            "event": str(event_type),
            "entrypoint": self.entrypoint,
            "run_dir": str(self.run_dir),
        }
        if payload:
            record.update(payload)
        if self._enqueue_record_write(self.events, record) is False:
            return False
        self._enqueue_status_update(
            {
                "last_event": str(event_type),
                "last_event_at": record["timestamp"],
            }
        )
        return True

    def write_exception(self, event_type, exc_type, exc, tb):
        payload = {
            "exception_type": getattr(exc_type, "__name__", str(exc_type)),
            "exception": str(exc),
            "traceback": "".join(traceback.format_exception(exc_type, exc, tb)),
        }
        self.write_event(event_type, payload)

    def write_training_step(self, payload):
        if self._closed:
            return False
        record = {
            "timestamp": utc_now_iso(),
            "entrypoint": self.entrypoint,
        }
        record.update(payload or {})
        if self._enqueue_record_write(self.training_steps, record) is False:
            return False
        self._enqueue_status_update({"last_training_step": record})
        return True

    def write_carla_tick(self, payload):
        if self._closed:
            return False
        record = {
            "timestamp": utc_now_iso(),
            "entrypoint": self.entrypoint,
        }
        record.update(payload or {})
        if self._enqueue_record_write(self.carla_ticks, record) is False:
            return False
        self._enqueue_status_update(
            {
                "last_carla_frame": record.get("frame"),
                "last_episode_index": record.get("episode_index"),
                "last_episode_step": record.get("episode_step"),
            }
        )
        return True

    def flush(self):
        for stream in (self.stdout_tee, self.stderr_tee):
            if stream is not None:
                stream.flush()
        if self._async_writer is not None:
            self._async_writer.flush()
        self._flush_writers_direct()

    def _flush_writers_direct(self):
        for writer in (self.events, self.training_steps, self.carla_ticks):
            if writer is not None:
                writer.flush()

    @property
    def closed(self):
        return self._closed

    def is_active(self):
        return not self._closed


def current_run_logger():
    if _CURRENT_RUN_LOGGER is not None and _CURRENT_RUN_LOGGER.is_active():
        return _CURRENT_RUN_LOGGER
    return None


def runtime_logging_context(
    entrypoint,
    argv=None,
    user_runtime_config=None,
    environment_params=None,
    algorithm_config=None,
    cli_defaults=None,
    max_ndjson_bytes=None,
    log_root=None,
):
    return RuntimeRunLogger(
        entrypoint=entrypoint,
        argv=argv,
        user_runtime_config=user_runtime_config,
        environment_params=environment_params,
        algorithm_config=algorithm_config,
        cli_defaults=cli_defaults,
        max_ndjson_bytes=max_ndjson_bytes,
        log_root=log_root,
    )
