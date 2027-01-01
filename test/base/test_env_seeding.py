from collections.abc import Callable
from typing import Any, cast

import gymnasium as gym
import numpy as np
import pytest

from tianshou.env import (
    DummyVectorEnv,
    ShmemVectorEnv,
    SubprocVectorEnv,
    VectorEnvNormObs,
)
from tianshou.env.worker import ray as ray_worker_mod
from tianshou.env.worker.ray import RayEnvWorker, _SetAttrWrapper


def _make_cartpole_venv(
    venv_cls: type[DummyVectorEnv] | type[SubprocVectorEnv] | type[ShmemVectorEnv],
    num_envs: int = 2,
) -> Any:
    return venv_cls([lambda: gym.make("CartPole-v1") for _ in range(num_envs)])


@pytest.mark.parametrize("venv_cls", [DummyVectorEnv, SubprocVectorEnv, ShmemVectorEnv])
@pytest.mark.parametrize(
    ("seed", "dummy_expected", "subproc_expected"),
    [
        (np.int64(42), [[42], [43]], [None, None]),
        (np.int32(7), [[7], [8]], [None, None]),
        (10, [[10], [11]], [None, None]),
        ([np.int64(100), np.int64(200)], [[100], [200]], [None, None]),
        ([1, None], [[1], [None]], [None, None]),
        (None, [[None], [None]], [None, None]),
    ],
)
def test_venv_seed_accepts_numpy_and_python_ints(
    venv_cls: type[DummyVectorEnv] | type[SubprocVectorEnv] | type[ShmemVectorEnv],
    seed: Any,
    dummy_expected: list[list[int | None]],
    subproc_expected: list[list[int | None] | None],
) -> None:
    venv = _make_cartpole_venv(venv_cls)
    try:
        result = venv.seed(seed)
        expected = dummy_expected if venv_cls is DummyVectorEnv else subproc_expected
        assert result == expected
    finally:
        venv.close()


@pytest.mark.parametrize("venv_cls", [DummyVectorEnv, SubprocVectorEnv, ShmemVectorEnv])
def test_venv_reset_accepts_numpy_integer_seed(
    venv_cls: type[DummyVectorEnv] | type[SubprocVectorEnv] | type[ShmemVectorEnv],
) -> None:
    venv = _make_cartpole_venv(venv_cls, num_envs=1)
    try:
        obs1, _ = venv.reset(seed=np.int64(123))
        obs2, _ = venv.reset(seed=np.int64(123))
        np.testing.assert_allclose(obs1, obs2)
    finally:
        venv.close()


@pytest.mark.parametrize("venv_cls", [DummyVectorEnv, SubprocVectorEnv, ShmemVectorEnv])
def test_venv_reset_seeds_action_space_deterministically(
    venv_cls: type[DummyVectorEnv] | type[SubprocVectorEnv] | type[ShmemVectorEnv],
) -> None:
    venv1 = _make_cartpole_venv(venv_cls)
    venv2 = _make_cartpole_venv(venv_cls)
    try:
        venv1.reset(seed=42)
        venv2.reset(seed=42)
        samples1 = [space.sample() for space in venv1.action_space]
        samples2 = [space.sample() for space in venv2.action_space]
        assert samples1 == samples2
    finally:
        venv1.close()
        venv2.close()


def test_venv_wrapper_seed_accepts_numpy_integer() -> None:
    raw = DummyVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(2)])
    wrapped = VectorEnvNormObs(raw)
    try:
        assert wrapped.seed(np.int64(5)) == [[5], [6]]
    finally:
        wrapped.close()


class _FakeRemoteMethod:
    def __init__(
        self,
        fn: Callable[..., Any],
        calls: list[str],
        name: str,
    ) -> None:
        self._fn = fn
        self._calls = calls
        self._name = name

    def remote(self, *args: Any, **kwargs: Any) -> Callable[[], tuple[str, Any]]:
        self._calls.append(self._name)

        def _run() -> tuple[str, Any]:
            return (self._name, self._fn(*args, **kwargs))

        return _run


class _FakeRayActor:
    def __init__(self, target: Any) -> None:
        self._target = target
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> _FakeRemoteMethod:
        attr = getattr(self._target, name)
        return _FakeRemoteMethod(attr, self.calls, name)


class _FakeRemoteClass:
    def __init__(self, cls: type) -> None:
        self._cls = cls

    def options(self, **_kwargs: Any) -> "_FakeRemoteClass":
        return self

    def remote(self, *args: Any, **kwargs: Any) -> _FakeRayActor:
        return _FakeRayActor(self._cls(*args, **kwargs))


class _FakeTaskError(Exception):
    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


class _FakeRayModule:
    def __init__(self) -> None:
        self.get_calls: list[str] = []
        self.raise_on_seed: BaseException | None = None
        self.raise_on_reset: BaseException | None = None

    def remote(self, cls: type) -> _FakeRemoteClass:
        return _FakeRemoteClass(cls)

    def get(self, ref: Callable[[], tuple[str, Any]]) -> Any:
        try:
            name, value = ref()
        except BaseException:
            self.get_calls.append("seed")
            raise
        self.get_calls.append(name)
        if self.raise_on_seed is not None and name == "seed":
            raise self.raise_on_seed
        if self.raise_on_reset is not None and name == "reset":
            raise self.raise_on_reset
        return value


class _SimpleGymEnv(gym.Env):
    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(3)
        self.reset_seeds: list[int | None] = []

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.reset_seeds.append(seed)
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return np.zeros(2, dtype=np.float32), 0.0, False, False, {}


class _LegacySeedEnv(_SimpleGymEnv):
    def __init__(self) -> None:
        super().__init__()
        self.seeded_with: list[int | None] = []

    def seed(self, seed: int | None = None) -> list[int | None]:
        self.seeded_with.append(seed)
        return [seed]


def test_ray_env_worker_send_reset_seeds_action_space(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ray = _FakeRayModule()
    monkeypatch.setattr(ray_worker_mod, "ray", fake_ray, raising=False)

    worker1 = RayEnvWorker(_SimpleGymEnv)
    worker2 = RayEnvWorker(_SimpleGymEnv)
    try:
        worker1.send(None, seed=42)
        worker2.send(None, seed=42)
        assert worker1.action_space.sample() == worker2.action_space.sample()
        worker1.recv()
        worker2.recv()
        assert (
            worker1.get_env_attr("action_space").sample()
            == worker2.get_env_attr(
                "action_space",
            ).sample()
        )
    finally:
        worker1.close()
        worker2.close()


def test_ray_env_worker_seed_fallback_awaits_reset_and_handles_task_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_ray = _FakeRayModule()
    fake_ray.raise_on_seed = _FakeTaskError(AttributeError("no seed"))
    monkeypatch.setattr(ray_worker_mod, "ray", fake_ray, raising=False)

    gym_env = _SimpleGymEnv()
    worker = RayEnvWorker(lambda: gym_env)
    actor = cast(_FakeRayActor, worker.env)
    try:
        actor.calls.clear()
        fake_ray.get_calls.clear()
        result = worker.seed(42)
        assert result is None
        assert gym_env.reset_seeds == [42]
        assert gym_env.action_space._np_random is not None
        assert actor.calls == ["seed", "reset"]
        assert fake_ray.get_calls == ["seed", "reset"]
    finally:
        worker.close()

    # Also verify RayTaskError(cause=AttributeError) raised inside ray.get triggers fallback
    fake_ray2 = _FakeRayModule()
    fake_ray2.raise_on_seed = _FakeTaskError(AttributeError("wrapped"))
    monkeypatch.setattr(ray_worker_mod, "ray", fake_ray2, raising=False)
    legacy_env = _LegacySeedEnv()
    worker2 = RayEnvWorker(lambda: legacy_env)
    actor2 = cast(_FakeRayActor, worker2.env)
    try:
        actor2.calls.clear()
        fake_ray2.get_calls.clear()
        assert worker2.seed(99) is None
        assert actor2.calls == ["seed", "reset"]
        assert fake_ray2.get_calls == ["seed", "reset"]
        assert legacy_env.reset_seeds == [99]
    finally:
        worker2.close()


def test_ray_env_worker_seed_uses_legacy_seed_and_propagates_unexpected_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_ray = _FakeRayModule()
    monkeypatch.setattr(ray_worker_mod, "ray", fake_ray, raising=False)

    legacy_env = _LegacySeedEnv()
    worker = RayEnvWorker(lambda: legacy_env)
    actor = cast(_FakeRayActor, worker.env)
    try:
        actor.calls.clear()
        assert worker.seed(7) == [7]
        assert legacy_env.seeded_with == [7]
        assert legacy_env.reset_seeds == []
        assert actor.calls == ["seed"]

        fake_ray.raise_on_seed = ValueError("invalid seed")
        with pytest.raises(ValueError, match="invalid seed"):
            worker.seed(7)

        fake_ray.raise_on_seed = _FakeTaskError(NotImplementedError("no seed"))
        fake_ray.raise_on_reset = RuntimeError("reset failed")
        with pytest.raises(RuntimeError, match="reset failed"):
            worker.seed(7)
    finally:
        worker.close()


def test_set_attr_wrapper_seed_and_reset() -> None:
    env = _LegacySeedEnv()
    wrapped = _SetAttrWrapper(env)
    assert wrapped.seed(9) == [9]
    assert env.seeded_with == [9]
    wrapped.reset(seed=11)
    assert env.reset_seeds == [11]
    assert env.action_space._np_random is not None
