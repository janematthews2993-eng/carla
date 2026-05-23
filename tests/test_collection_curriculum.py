# ruff: noqa: E402
import os
import sys

import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from slac.algo import LatentPolicySafetyCriticSlac


class _ActionSpace:
    low = np.array([-1.0, -1.0], dtype=np.float32)
    high = np.array([1.0, 1.0], dtype=np.float32)
    shape = (2,)


class _CollectionEnv:
    action_space = _ActionSpace()
    collection_mode = True
    route_guided_collection = True
    collection_route_mix_start = 0.10
    collection_route_mix_end = 0.90
    collection_action_noise_start = 0.0
    collection_action_noise_end = 0.0
    collection_random_burst_prob_start = 0.0
    collection_random_burst_prob_end = 0.0

    def __init__(self):
        self.collection_progress_fraction = 0.0
        self.diagnostics = {}

    def sample_route_guided_action(self):
        return np.array([0.25, 0.50], dtype=np.float32)

    def set_collection_curriculum_diagnostics(self, diagnostics):
        self.diagnostics = dict(diagnostics)


def _algo():
    algo = object.__new__(LatentPolicySafetyCriticSlac)
    algo.rng = np.random.default_rng(0)
    algo.action_shape = (2,)
    algo.random_action = np.zeros(2, dtype=np.float32)
    algo.last_collection_curriculum_info = {}
    return algo


def test_collection_curriculum_weights_grow_and_actions_stay_bounded():
    env = _CollectionEnv()
    algo = _algo()

    early = algo._sample_collection_action(env)
    early_weight = algo.last_collection_curriculum_info["collection_route_weight"]

    env.collection_progress_fraction = 1.0
    late = algo._sample_collection_action(env)
    late_weight = algo.last_collection_curriculum_info["collection_route_weight"]

    assert early_weight == pytest.approx(0.10)
    assert late_weight == pytest.approx(0.90)
    assert late_weight > early_weight
    assert np.all(early >= env.action_space.low)
    assert np.all(early <= env.action_space.high)
    assert np.all(late >= env.action_space.low)
    assert np.all(late <= env.action_space.high)
    assert env.diagnostics["collection_random_weight"] == pytest.approx(0.10)
