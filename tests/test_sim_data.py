"""Tests for sim data bridge."""

from dataclasses import dataclass

import pytest
import torch
import warp as wp
from conftest import get_test_device

from mjlab.sim.sim_data import TorchArray, WarpBridge


@dataclass
class MockData:
  arr: wp.array
  val: float = 1.0


@pytest.fixture
def device():
  """Test device fixture."""
  return get_test_device()


@pytest.fixture
def mock_data(device):
  with wp.ScopedDevice(device):
    return MockData(arr=wp.array([[1.0, 2.0], [3.0, 4.0]], dtype=wp.float32))


def test_torch_array_shares_memory(device):
  """TorchArray modifications affect underlying warp array."""
  with wp.ScopedDevice(device):
    wp_arr = wp.array([1.0, 2.0], dtype=wp.float32)
  torch_arr = TorchArray(wp_arr)
  torch_arr[0] = 99.0
  assert wp_arr.numpy()[0] == 99.0


def test_torch_array_ops_work(device):
  """TorchArray supports PyTorch operations."""
  with wp.ScopedDevice(device):
    wp_arr = wp.array([1.0, 2.0], dtype=wp.float32)
  torch_arr = TorchArray(wp_arr)
  assert torch.allclose(torch_arr * 2, torch.tensor([2.0, 4.0], device=device))
  assert torch.sum(torch_arr).item() == 3.0  # ty: ignore[invalid-argument-type]


def test_torch_array_expands_batched_singleton_world_dim(device):
  """Size-1 world dim expands to nworld when mjwarp marks the array batched."""
  with wp.ScopedDevice(device):
    wp_arr = wp.array([[1.0, 2.0]], dtype=wp.float32)
  setattr(wp_arr, "_is_batched", True)  # noqa: B010
  torch_arr = TorchArray(wp_arr, nworld=4)
  assert torch_arr.shape == (4, 2)


def test_torch_array_keeps_unbatched_singleton_dim(device):
  """A real size-1 leading dim without the batched marker is not expanded."""
  with wp.ScopedDevice(device):
    wp_arr = wp.array([[1.0, 2.0]], dtype=wp.float32)
  torch_arr = TorchArray(wp_arr, nworld=4)
  assert torch_arr.shape == (1, 2)


def test_bridge_wraps_arrays(mock_data):
  """WarpBridge wraps warp arrays as TorchArray."""
  bridge = WarpBridge(mock_data)
  assert isinstance(bridge.arr, TorchArray)
  assert bridge.val == 1.0  # Non-arrays pass through.


def test_bridge_preserves_memory_on_slice_assign(mock_data, device):
  """Slice assignment preserves memory addresses (CUDA graph safe)."""
  bridge = WarpBridge(mock_data)
  initial_ptr = bridge.arr._tensor.data_ptr()

  bridge.arr[:] = torch.zeros((2, 2), device=device)

  assert bridge.arr._tensor.data_ptr() == initial_ptr
  assert torch.all(bridge.arr._tensor == 0)


def test_bridge_raises_on_setattr(mock_data, device):
  """Direct assignment raises AttributeError with helpful message."""
  bridge = WarpBridge(mock_data)

  with pytest.raises(AttributeError, match="Cannot set attribute 'arr' on WarpBridge"):
    bridge.arr = torch.zeros((2, 2), device=device)

  with pytest.raises(AttributeError, match="Use in-place operations instead"):
    bridge.val = 42.0


def test_bridge_caches_wrappers(mock_data):
  """WarpBridge caches wrapper objects directly on the instance."""
  bridge = WarpBridge(mock_data)
  arr1 = bridge.arr
  arr2 = bridge.arr
  assert arr1 is arr2  # Same cached object.
  assert "arr" in bridge.__dict__
  # Read-only guard still blocks reassignment after caching.
  with pytest.raises(AttributeError, match="Cannot set attribute 'arr' on WarpBridge"):
    bridge.arr = arr2


def test_bridge_clear_cache_rewraps_replaced_arrays(mock_data, device):
  """clear_cache evicts bound attributes so replaced Warp arrays are re-wrapped."""
  bridge = WarpBridge(mock_data)
  arr1 = bridge.arr
  with wp.ScopedDevice(device):
    new_wp = wp.array([[5.0, 6.0], [7.0, 8.0]], dtype=wp.float32)
  mock_data.arr = new_wp

  bridge.clear_cache()
  assert "arr" not in bridge.__dict__

  arr2 = bridge.arr
  assert arr2 is not arr1
  assert torch.all(arr2 == torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device))


def test_torch_array_torch_function_multi_arg_and_kwargs(device):
  """Fast path handles single, multi-arg, and keyword torch.* calls."""
  with wp.ScopedDevice(device):
    a = TorchArray(wp.array([1.0, 2.0], dtype=wp.float32))
    b = TorchArray(wp.array([3.0, 4.0], dtype=wp.float32))
  assert torch.allclose(torch.add(a, b), torch.tensor([4.0, 6.0], device=device))
  assert torch.allclose(
    torch.clamp(a, min=1.5), torch.tensor([1.5, 2.0], device=device)
  )
  assert a.shape == (2,)
  assert a.dtype == torch.float32
  assert a.ndim == 1
