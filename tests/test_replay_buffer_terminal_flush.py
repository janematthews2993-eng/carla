# ruff: noqa: E402
import os
import sys

import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from slac.buffer import CostReplayBuffer


def _state(value):
    image = np.full((3, 4, 4), value, dtype=np.uint8)
    return {"camera": image, "lidar": image, "birdeye": image}


def test_short_terminal_episode_is_flushed_into_cost_replay():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    buffer = CostReplayBuffer(
        buffer_size=8,
        num_sequences=4,
        state_shape=(3, 4, 4),
        action_shape=(2,),
        device=device,
    )
    buffer.reset_episode(_state(0))
    buffer.append(
        np.array([0.1, 0.0], dtype=np.float32),
        reward=1.0,
        done=False,
        next_state=_state(1),
        episode_done=False,
        cost=0.0,
    )
    buffer.append(
        np.array([0.2, 0.1], dtype=np.float32),
        reward=-0.1,
        done=True,
        next_state=_state(2),
        episode_done=True,
        cost=1.0,
    )

    assert len(buffer) == 1
    assert buffer.action_[0].shape == (4, 2)
    assert torch.all(buffer.done_[0, 1:, 0] == 1)
    assert torch.all(buffer.cost_[0, 1:, 0] == 1)


if __name__ == "__main__":
    test_short_terminal_episode_is_flushed_into_cost_replay()
    print("buffer terminal flush checks passed")
