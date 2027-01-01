from pettingzoo.classic import tictactoe_v3

from tianshou.env.pettingzoo_env import PettingZooEnv


def test_pettingzoo_env_reset_clears_rewards_and_step_returns_copy() -> None:
    env = PettingZooEnv(tictactoe_v3.env())
    try:
        env.reset(seed=0)
        assert env.rewards == [0, 0]

        # Play a short deterministic Tic-Tac-Toe game won by player_2 (actions 0..8).
        # Record the step-1 rewards list ([0, 0]) and ensure later steps never mutate it.
        scripted_actions = [0, 3, 1, 4, 8, 5]
        rew_step1: list[int] | None = None
        final_rewards: list[int] | None = None
        done = False
        for step_idx, action in enumerate(scripted_actions):
            _, rew, term, trunc, _ = env.step(action)
            if step_idx == 0:
                rew_step1 = rew
                assert rew_step1 == [0, 0]
            final_rewards = rew
            if term or trunc:
                done = True
                break

        assert done
        assert rew_step1 is not None
        assert final_rewards is not None
        assert any(r != 0 for r in final_rewards)
        assert rew_step1 is not final_rewards
        assert rew_step1 is not env.rewards
        assert rew_step1 == [0, 0]

        # Subsequent reset() must clear stale terminal rewards from the finished episode.
        env.reset()
        assert env.rewards == [0] * len(env.agents)
    finally:
        env.close()
