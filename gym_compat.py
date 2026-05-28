"""Gym/Gymnasium compatibility layer.

Prefer Gymnasium. If the fixed local environment still only has legacy Gym,
import it without printing Gym's unmaintained-package notice.
"""

from __future__ import annotations

import contextlib
import io


try:
    import gymnasium as gym  # type: ignore[import-not-found]

    BACKEND = "gymnasium"
except ModuleNotFoundError as exc:
    if exc.name != "gymnasium":
        raise
    with contextlib.redirect_stderr(io.StringIO()):
        import gym  # type: ignore[no-redef]

    BACKEND = "gym"


spaces = gym.spaces
Env = gym.Env
Wrapper = gym.Wrapper
make = gym.make
register = gym.register
__version__ = getattr(gym, "__version__", "unknown")

try:
    gym.logger.set_level(40)
except AttributeError:
    pass
