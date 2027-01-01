from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import torch

from tianshou.data import Batch
from tianshou.utils.net.common import Net, get_dict_state_decorator


@pytest.mark.parametrize("container", [dict, Batch])
def test_dict_state_decorator_unbatched_heterogeneous_shapes(container: Any) -> None:
    state_shape: dict[str, int | Sequence[int]] = {
        "vec": (4,),
        "grid": (2, 2),
        "scalar": (1,),
    }
    keys = ["vec", "scalar", "grid"]
    decorator, new_state_shape = get_dict_state_decorator(state_shape, keys)
    assert new_state_shape == 9

    captured: list[torch.Tensor] = []

    class Recorder(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            captured.append(x)
            return x

    rec = decorator(Recorder)()
    obs = container(
        {
            "vec": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            "scalar": np.array([5.0], dtype=np.float32),
            "grid": np.array([[6.0, 7.0], [8.0, 9.0]], dtype=np.float32),
        },
    )
    out = rec(obs)
    assert out.shape == (9,)
    torch.testing.assert_close(out, torch.arange(1.0, 10.0))


def test_dict_state_decorator_unbatched_2d_and_1d() -> None:
    state_shape: dict[str, int | Sequence[int]] = {"grid": (2, 2), "vec": (3,)}
    decorator, new_state_shape = get_dict_state_decorator(state_shape, ["grid", "vec"])
    assert new_state_shape == 7

    rec = decorator(torch.nn.Identity)()
    obs = {
        "grid": np.arange(4, dtype=np.float32).reshape(2, 2),
        "vec": np.array([4.0, 5.0, 6.0], dtype=np.float32),
    }
    out = rec(obs)
    assert out.shape == (7,)
    torch.testing.assert_close(out, torch.arange(7.0))


@pytest.mark.parametrize(
    "scalar_val",
    [5.0, np.array(5.0, dtype=np.float32), np.array([5.0], dtype=np.float32)],
)
def test_dict_state_decorator_unbatched_scalar_int_shape(scalar_val: Any) -> None:
    state_shape: dict[str, int | Sequence[int]] = {"a": 1, "b": 3}
    decorator, new_state_shape = get_dict_state_decorator(state_shape, ["a", "b"])
    assert new_state_shape == 4

    rec = decorator(torch.nn.Identity)()
    obs = {"a": scalar_val, "b": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    out = rec(obs)
    assert out.shape == (4,)
    torch.testing.assert_close(out, torch.tensor([5.0, 1.0, 2.0, 3.0]))


@pytest.mark.parametrize("bsz", [1, 4])
def test_dict_state_decorator_batched_and_bsz_one(bsz: int) -> None:
    state_shape: dict[str, int | Sequence[int]] = {"a": (1,), "b": (3,)}
    decorator, new_state_shape = get_dict_state_decorator(state_shape, ["a", "b"])
    assert new_state_shape == 4

    captured: list[torch.Tensor] = []

    class Recorder(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            captured.append(x)
            return x

    rec = decorator(Recorder)()
    obs = {
        "a": np.arange(bsz, dtype=np.float32),
        "b": np.arange(bsz * 3, dtype=np.float32).reshape(bsz, 3),
    }
    out = rec(obs)
    assert out.shape == (bsz, 4)
    expected = torch.tensor(
        [[float(i), float(3 * i), float(3 * i + 1), float(3 * i + 2)] for i in range(bsz)],
    )
    torch.testing.assert_close(out, expected)

    # Also verify end-to-end through decorated Net (both dict and Batch)
    net = decorator(Net)(state_shape=new_state_shape, action_shape=2)
    for wrapped in (obs, Batch(obs)):
        logits, _ = net(wrapped)
        assert logits.shape == (bsz, 2)


def test_dict_state_decorator_scalar_int_shape_batched() -> None:
    state_shape: dict[str, int | Sequence[int]] = {"a": 1, "b": 3}
    decorator, new_state_shape = get_dict_state_decorator(state_shape, ["a", "b"])
    net = decorator(Net)(state_shape=new_state_shape, action_shape=2)

    obs_bsz1 = {
        "a": np.array([5.0], dtype=np.float32),
        "b": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
    }
    logits1, _ = net(obs_bsz1)
    assert logits1.shape == (1, 2)

    obs_bsz2 = {
        "a": np.array([5.0, 6.0], dtype=np.float32),
        "b": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
    }
    logits2, _ = net(obs_bsz2)
    assert logits2.shape == (2, 2)


def test_dict_state_decorator_mismatched_batch_sizes_raises() -> None:
    decorator, _ = get_dict_state_decorator({"a": (4,), "b": (1,)}, ["a", "b"])
    net = decorator(Net)(state_shape=5, action_shape=2)
    bad_obs = {"a": np.zeros((2, 4), dtype=np.float32), "b": np.zeros((3, 1), dtype=np.float32)}
    with pytest.raises(ValueError, match="Inconsistent batch sizes"):
        net(bad_obs)


def test_dict_state_decorator_passthrough_tensor_and_empty_keys() -> None:
    decorator, new_state_shape = get_dict_state_decorator({"a": (2,), "b": (3,)}, ["a", "b"])
    assert new_state_shape == 5
    net = decorator(Net)(state_shape=new_state_shape, action_shape=2)
    logits, _ = net(torch.zeros(3, 5))
    assert logits.shape == (3, 2)

    empty_decorator, empty_dim = get_dict_state_decorator({}, [])
    assert empty_dim == 0
    assert empty_decorator(torch.nn.Identity)()({}).shape == (0,)
