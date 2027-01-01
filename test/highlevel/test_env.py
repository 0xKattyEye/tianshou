from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from tianshou.exploration import GaussianNoise
from tianshou.highlevel.env import ContinuousEnvironments, VectorEnvType
from tianshou.highlevel.params.env_param import FloatEnvValueFactoryMaxActionScaled
from tianshou.highlevel.params.noise import NoiseFactoryMaxActionScaledGaussian


class _CustomContinuousEnv(gym.Env):
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
    ) -> None:
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape or (), dtype=np.float32), {}

    def step(
        self,
        action: Any,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return np.zeros(self.observation_space.shape or (), dtype=np.float32), 0.0, False, False, {}


@pytest.mark.parametrize(
    ("action_space", "expected_max_action"),
    [
        # Symmetric 1D Box
        (gym.spaces.Box(low=-2.0, high=2.0, shape=(3,), dtype=np.float32), 2.0),
        # Asymmetric Box where high[0] == 0.0
        (
            gym.spaces.Box(
                low=np.array([-1.0, 0.0], dtype=np.float32),
                high=np.array([0.0, 2.0], dtype=np.float32),
            ),
            2.0,
        ),
        # All-negative bounds where high[0] < 0
        (
            gym.spaces.Box(
                low=np.array([-3.0, -2.0], dtype=np.float32),
                high=np.array([-1.0, -0.5], dtype=np.float32),
            ),
            3.0,
        ),
        # Heterogeneous bounds where |low[1]| > |high[0]|
        (
            gym.spaces.Box(
                low=np.array([-1.0, -5.0], dtype=np.float32),
                high=np.array([1.0, 2.0], dtype=np.float32),
            ),
            5.0,
        ),
        # Multi-dimensional 2D Box
        (
            gym.spaces.Box(
                low=np.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=np.float32),
                high=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            ),
            4.0,
        ),
        # 0-d scalar Box
        (gym.spaces.Box(low=-2.5, high=1.5, shape=(), dtype=np.float32), 2.5),
    ],
)
def test_continuous_env_info_max_action(
    action_space: gym.spaces.Box,
    expected_max_action: float,
) -> None:
    obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
    env = _CustomContinuousEnv(obs_space, action_space)
    state_shape, action_shape, max_action = ContinuousEnvironments._get_continuous_env_info(env)
    assert state_shape == (4,)
    assert action_shape == action_space.shape
    assert isinstance(max_action, float)
    assert max_action == pytest.approx(expected_max_action)


def test_continuous_env_max_action_downstream_scaling() -> None:
    obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
    action_space = gym.spaces.Box(
        low=np.array([-1.0, -4.0], dtype=np.float32),
        high=np.array([0.0, 2.0], dtype=np.float32),
    )
    envs = ContinuousEnvironments.from_factory(
        lambda _mode: _CustomContinuousEnv(obs_space, action_space),
        venv_type=VectorEnvType.DUMMY,
        num_training_envs=1,
        num_test_envs=1,
    )
    try:
        assert envs.max_action == pytest.approx(4.0)
        assert envs.info()["max_action"] == pytest.approx(4.0)
        noise = NoiseFactoryMaxActionScaledGaussian(std_fraction=0.25).create_noise(envs)
        assert isinstance(noise, GaussianNoise)
        assert noise._mu == 0.0
        # Sampling with sigma = 4.0 * 0.25 = 1.0 succeeds (negative/zero max_action would fail or collapse)
        sample = noise(action_space.shape)
        assert sample.shape == action_space.shape
        scaled = FloatEnvValueFactoryMaxActionScaled(0.5).create_value(envs)
        assert scaled == pytest.approx(2.0)
    finally:
        envs.training_envs.close()
        envs.test_envs.close()
