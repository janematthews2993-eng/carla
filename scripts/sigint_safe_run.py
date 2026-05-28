#!/usr/bin/env python3
"""Run a Python script after restoring normal SIGINT handling.

The shell launcher starts Python with SIGINT ignored so a stray terminal
interrupt cannot abort interpreter startup while it imports site.py. Once this
file is running, Python startup is complete and Ctrl+C can be restored.
"""

from __future__ import annotations

import runpy
import signal
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: sigint_safe_run.py SCRIPT [ARGS...]", file=sys.stderr)
        return 2
    script = str(Path(sys.argv[1]).resolve())
    script_dir = str(Path(script).parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    sys.argv = [script, *sys.argv[2:]]
    signal.signal(signal.SIGINT, signal.default_int_handler)
    runpy.run_path(script, run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
