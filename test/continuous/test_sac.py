import re

import gymnasium as gym
import pytest

from tianshou.algorithm.modelfree.sac import SAC, SACPolicy, SACTrainingStats
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousCritic


@pytest.mark.parametrize(
    "action_space",
    [
        gym.spaces.Discrete(3),
        gym.spaces.MultiDiscrete([2, 3]),
    ],
)
def test_sac_non_box_action_space_raises_value_error(action_space: gym.Space) -> None:
    policy = SACPolicy(
        actor=Net(state_shape=4, action_shape=2),
        action_space=action_space,
        action_scaling=False,
    )
    critic = ContinuousCritic(
        preprocess_net=Net(state_shape=4, action_shape=1, concat=True),
    )
    with pytest.raises(
        ValueError,
        match=(
            "SACPolicy only supports gym\\.spaces\\.Box, "
            f"but got self\\.policy\\.action_space={re.escape(str(action_space))}\\."
        ),
    ):
        SAC(
            policy=policy,
            policy_optim=AdamOptimizerFactory(),
            critic=critic,
            critic_optim=AdamOptimizerFactory(),
        )


def test_sac_box_action_space_succeeds() -> None:
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,))
    policy = SACPolicy(
        actor=Net(state_shape=4, action_shape=4),
        action_space=action_space,
    )
    critic = ContinuousCritic(
        preprocess_net=Net(state_shape=4, action_shape=2, concat=True),
    )
    algorithm: SAC[SACTrainingStats] = SAC(
        policy=policy,
        policy_optim=AdamOptimizerFactory(),
        critic=critic,
        critic_optim=AdamOptimizerFactory(),
    )
    assert algorithm.policy.action_space == action_space
