import numpy as np
import pytest

from tianshou.env import DummyVectorEnv
from tianshou.highlevel.env import EnvFactoryRegistered, EnvMode, VectorEnvType


@pytest.mark.parametrize("num_envs", [0, 1, 2, 4])
@pytest.mark.parametrize("venv_type", [VectorEnvType.DUMMY, VectorEnvType.SUBPROC])
def test_create_venv_watch_mode_seeds_single_env(
    num_envs: int,
    venv_type: VectorEnvType,
) -> None:
    factory = EnvFactoryRegistered(task="CartPole-v1", venv_type=venv_type)
    venv = factory.create_venv(num_envs=num_envs, mode=EnvMode.WATCH, seed=42)
    try:
        assert isinstance(venv, DummyVectorEnv)
        assert venv.env_num == 1
        obs, _ = venv.reset()
        assert obs.shape[0] == 1
    finally:
        venv.close()


def test_create_venv_watch_mode_is_deterministic() -> None:
    factory = EnvFactoryRegistered(
        task="CartPole-v1",
        venv_type=VectorEnvType.SUBPROC,
        render_mode_watch="rgb_array",
    )
    venv1 = factory.create_venv(num_envs=3, mode=EnvMode.WATCH, seed=123)
    venv2 = factory.create_venv(num_envs=3, mode=EnvMode.WATCH, seed=123)
    try:
        obs1, _ = venv1.reset()
        obs2, _ = venv2.reset()
        np.testing.assert_allclose(obs1, obs2)
        assert venv1.action_space[0].sample() == venv2.action_space[0].sample()
    finally:
        venv1.close()
        venv2.close()
