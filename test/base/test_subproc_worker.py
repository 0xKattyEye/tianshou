import contextlib
import signal
import time
from collections.abc import Iterator
from typing import Any

import gymnasium as gym
import numpy as np

from tianshou.env.worker.subproc import SubprocEnvWorker


class _DelayedStepEnv(gym.Env):
    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(
        self,
        action: Any,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.delay > 0:
            time.sleep(self.delay)
        return np.ones(1, dtype=np.float32), 1.0, True, False, {"delay": self.delay}


@contextlib.contextmanager
def _alarm_timeout(seconds: int) -> Iterator[None]:
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handle_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"SubprocEnvWorker.wait did not return within {seconds}s")

    prev_handler = signal.signal(signal.SIGALRM, _handle_timeout)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def test_subproc_worker_wait_zero_timeout_does_not_hang() -> None:
    worker = SubprocEnvWorker(lambda: _DelayedStepEnv(delay=0.5))
    try:
        with _alarm_timeout(2):
            t0 = time.monotonic()
            ready = SubprocEnvWorker.wait([worker], wait_num=1, timeout=0.0)
            elapsed = time.monotonic() - t0
        assert ready == []
        assert elapsed < 0.5
    finally:
        worker.close_env()


def test_subproc_worker_wait_zero_timeout_returns_already_ready_workers() -> None:
    fast = SubprocEnvWorker(lambda: _DelayedStepEnv(delay=0.0))
    slow = SubprocEnvWorker(lambda: _DelayedStepEnv(delay=0.5))
    try:
        fast.send(np.array(1))
        assert SubprocEnvWorker.wait([fast], wait_num=1, timeout=1.0) == [fast]
        slow.send(np.array(1))

        with _alarm_timeout(2):
            t0 = time.monotonic()
            ready = SubprocEnvWorker.wait([fast, slow], wait_num=2, timeout=0.0)
            elapsed = time.monotonic() - t0

        assert ready == [fast]
        assert elapsed < 0.25
        # Drain both workers cleanly before closing.
        assert SubprocEnvWorker.wait([fast, slow], wait_num=2, timeout=None) == [fast, slow]
        fast.recv()
        slow.recv()
    finally:
        fast.close_env()
        slow.close_env()


def test_subproc_worker_wait_positive_timeout_partial_ready() -> None:
    fast = SubprocEnvWorker(lambda: _DelayedStepEnv(delay=0.0))
    slow = SubprocEnvWorker(lambda: _DelayedStepEnv(delay=0.5))
    try:
        fast.send(np.array(1))
        slow.send(np.array(1))

        t0 = time.monotonic()
        ready = SubprocEnvWorker.wait([fast, slow], wait_num=2, timeout=0.05)
        elapsed = time.monotonic() - t0

        assert ready == [fast]
        assert elapsed >= 0.04
        assert SubprocEnvWorker.wait([slow], wait_num=1, timeout=None) == [slow]
        fast.recv()
        slow.recv()
    finally:
        fast.close_env()
        slow.close_env()


def test_subproc_worker_wait_edge_parameters() -> None:
    worker = SubprocEnvWorker(lambda: _DelayedStepEnv(delay=0.0))
    try:
        worker.send(np.array(1))
        assert SubprocEnvWorker.wait([worker], wait_num=1, timeout=None) == [worker]
        worker.recv()

        assert SubprocEnvWorker.wait([], wait_num=1, timeout=0.0) == []
        assert SubprocEnvWorker.wait([worker], wait_num=0, timeout=0.0) == []
        assert SubprocEnvWorker.wait([worker], wait_num=-1, timeout=1.0) == []
        assert SubprocEnvWorker.wait([worker], wait_num=1, timeout=-0.1) == []
    finally:
        worker.close_env()
