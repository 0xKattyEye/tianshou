from typing import Any

import gymnasium as gym
import numpy as np

from tianshou.env.atari.atari_wrapper import EpisodicLifeEnv, FireResetEnv


class _FakeALE:
    def __init__(self, lives: int) -> None:
        self._lives = lives

    def lives(self) -> int:
        return self._lives


class _FakeAtariBase(gym.Env):
    def __init__(self, meanings: tuple[str, ...] = ("NOOP", "FIRE", "UP")) -> None:
        self.ale = _FakeALE(2)
        self._meanings = list(meanings)
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(4,), dtype=np.uint8)
        self.action_space = gym.spaces.Discrete(len(self._meanings))
        self.reset_calls = 0
        self.last_reset_kwargs: dict[str, Any] = {}
        self.actions: list[int] = []

    def get_action_meanings(self) -> list[str]:
        return self._meanings


class _FakeFiveTupleAtariEnv(_FakeAtariBase):
    def __init__(
        self,
        meanings: tuple[str, ...] = ("NOOP", "FIRE", "UP"),
        *,
        noop_truncated: bool = False,
    ) -> None:
        super().__init__(meanings=meanings)
        self.noop_truncated = noop_truncated

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.reset_calls += 1
        self.last_reset_kwargs = {"seed": seed, "options": options}
        self.ale._lives = 2
        return np.zeros(4, dtype=np.uint8), {"from": "reset", "reset_calls": self.reset_calls}

    def step(
        self,
        action: Any,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.actions.append(int(action))
        if int(action) == 0:
            # Simulate the no-op on reset ending the episode (e.g. time limit or last life).
            self.ale._lives = 0
            return (
                np.full(4, 2, dtype=np.uint8),
                0.0,
                not self.noop_truncated,
                self.noop_truncated,
                {"from": "noop_done"},
            )
        return np.full(4, 1, dtype=np.uint8), 0.0, False, False, {"from": f"step_{action}"}


class _FakeFourTupleAtariEnv(_FakeAtariBase):
    def reset(self, **kwargs: Any) -> np.ndarray:  # type: ignore[override]
        self.reset_calls += 1
        self.ale._lives = 2
        return np.zeros(4, dtype=np.uint8)

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, dict[str, Any]]:  # type: ignore[override]
        self.actions.append(int(action))
        if int(action) == 0:
            self.ale._lives = 0
            return np.full(4, 2, dtype=np.uint8), 0.0, True, {"from": "legacy_noop_done"}
        return np.full(4, 1, dtype=np.uint8), 0.0, False, {"from": f"legacy_step_{action}"}


class _LoseLifeAtariEnv(_FakeAtariBase):
    def __init__(self) -> None:
        super().__init__()
        self._steps = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.reset_calls += 1
        self._steps = 0
        self.ale._lives = 2
        return np.zeros(4, dtype=np.uint8), {"from": "reset", "reset_calls": self.reset_calls}

    def step(
        self,
        action: Any,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._steps += 1
        if self._steps == 2:
            self.ale._lives = 1
        return np.full(4, self._steps, dtype=np.uint8), 0.0, False, False, {"step": self._steps}


def test_episodic_life_reset_resets_when_noop_ends_episode() -> None:
    raw = _FakeFiveTupleAtariEnv()
    env = EpisodicLifeEnv(raw)
    obs, info = env.reset(seed=7)
    assert obs[0] == 0
    assert info == {"from": "reset", "reset_calls": 1}
    assert env.was_real_done is True
    assert env.lives == 2

    # Simulate a lost life without true game over.
    env.was_real_done = False
    obs, info = env.reset(seed=99)
    assert raw.actions == [0]
    assert raw.reset_calls == 2
    assert raw.last_reset_kwargs == {"seed": 99, "options": None}
    assert env.was_real_done is True
    assert env.lives == 2
    assert obs[0] == 0
    assert info == {"from": "reset", "reset_calls": 2}


def test_episodic_life_reset_advances_without_reset_while_alive() -> None:
    raw = _LoseLifeAtariEnv()
    env = EpisodicLifeEnv(raw)
    env.reset()
    _, _, term, trunc, info = env.step(2)
    assert term is False
    assert trunc is False
    assert info == {"step": 1}
    _, _, term, trunc, info = env.step(2)
    assert term is True
    assert trunc is False
    assert info == {"step": 2}
    assert env.was_real_done is False

    obs, info = env.reset()
    assert raw.reset_calls == 1
    assert env.was_real_done is False
    assert env.lives == 1
    assert obs[0] == 3
    assert info == {"step": 3}


def test_episodic_life_reset_legacy_four_tuple_env() -> None:
    raw = _FakeFourTupleAtariEnv()
    env = EpisodicLifeEnv(raw)
    obs, info = env.reset()
    assert obs[0] == 0
    assert info == {}
    assert env._return_info is False

    env.was_real_done = False
    obs, info = env.reset()
    assert raw.actions == [0]
    assert raw.reset_calls == 2
    assert env.was_real_done is True
    assert obs[0] == 0
    assert info == {}


def test_episodic_life_reset_resets_when_noop_truncates_episode() -> None:
    raw = _FakeFiveTupleAtariEnv(noop_truncated=True)
    env = EpisodicLifeEnv(raw)
    env.reset()
    env.was_real_done = False
    obs, info = env.reset()
    assert raw.reset_calls == 2
    assert env.was_real_done is True
    assert env.lives == 2
    assert obs[0] == 0
    assert info == {"from": "reset", "reset_calls": 2}


def test_fire_reset_propagates_step_info() -> None:
    raw = _FakeFiveTupleAtariEnv()
    env = FireResetEnv(raw)
    obs, info = env.reset()
    assert raw.actions == [1]
    assert obs[0] == 1
    assert info == {"from": "step_1"}


def test_episodic_life_wrapped_by_fire_reset() -> None:
    raw = _LoseLifeAtariEnv()
    env = FireResetEnv(EpisodicLifeEnv(raw))
    obs, info = env.reset()
    assert obs[0] == 1
    assert info == {"step": 1}
    _, _, term, _, _ = env.step(2)
    assert term is True
    obs, info = env.reset()
    assert raw.reset_calls == 1
    assert obs[0] == 4
    assert info == {"step": 4}


def test_fire_reset_respects_legacy_four_tuple_return_info() -> None:
    raw = _FakeFourTupleAtariEnv()
    env = FireResetEnv(raw)
    obs, info = env.reset()
    assert raw.actions == [1]
    assert obs[0] == 1
    assert info == {}
