from __future__ import annotations

import warnings
from typing import Any

import torch
from packaging.version import parse


def configure_torch_backends(allow_tf32: bool = True, deterministic: bool = False):
  """Configure PyTorch CUDA and cuDNN backends for performance/reproducibility.

  Args:
    allow_tf32: If True, use TF32 precision for faster computation on Ampere+ GPUs. If
      False, use standard IEEE FP32 precision.
    deterministic: If True, use deterministic algorithms (slower but reproducible).
      If False, allow cuDNN to benchmark and select fastest algorithms.

  Note:
    TF32 uses reduced precision (10-bit mantissa vs 23-bit for FP32) for internal
    matrix multiplications providing a speedup with minimal impact on accuracy.

    See https://pytorch.org/docs/stable/notes/cuda.html#tf32-on-ampere for details.
  """
  torch_version = parse(torch.__version__.split("+")[0])  # Handle e.g., "2.9.0+cu118".
  if torch_version >= parse("2.9.0"):
    _configure_29(allow_tf32)
  else:
    _configure_pre29(allow_tf32)

  torch.backends.cudnn.benchmark = not deterministic  # Find fastest algorithms.
  torch.backends.cudnn.deterministic = deterministic  # Ensure reproducibility.


def _configure_29(allow_tf32: bool):
  """Configure PyTorch CUDA and cuDNN backends for PyTorch 2.9+."""
  # tf32 for performance, ieee for full FP32 accuracy.
  precision = "tf32" if allow_tf32 else "ieee"
  torch.backends.cuda.matmul.fp32_precision = precision
  torch.backends.cudnn.fp32_precision = precision

  # Mirror the setting into the legacy flags. torch.compile's max-autotune modes call
  # torch.get_float32_matmul_precision(), which raises once only the new per-backend
  # API has set TF32 ("PyTorch is checking the matmul precision without a specific
  # backend name"). Writing the legacy flags afterwards keeps both readers consistent.
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # Deprecation notice for the legacy setters.
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32


def _configure_pre29(allow_tf32: bool):
  """Configure PyTorch CUDA and cuDNN backends for PyTorch <2.9."""
  torch.backends.cuda.matmul.allow_tf32 = allow_tf32
  torch.backends.cudnn.allow_tf32 = allow_tf32


def fill_indexed(
  tensor: torch.Tensor,
  dim: int,
  ids: torch.Tensor | list[int] | slice | None,
  value: float | int | bool,
) -> None:
  """Fill indexed slices of ``tensor`` along ``dim`` with a scalar ``value``.

  Uses ``tensor.fill_`` for full slices and ``tensor.index_fill_`` for 1-D
  same-device ``torch.long`` index tensors, avoiding PyTorch's implicit
  CPU-to-CUDA scalar-copy synchronization on indexed scalar writes. Falls back
  to standard indexing for other supported index forms (Python lists, slices,
  boolean masks, or cross-device tensors).
  """
  if ids is None or (isinstance(ids, slice) and ids == slice(None)):
    tensor.fill_(value)
    return
  if (
    isinstance(ids, torch.Tensor)
    and ids.dtype == torch.long
    and ids.ndim == 1
    and ids.device == tensor.device
  ):
    tensor.index_fill_(dim, ids, value)
    return
  if dim == 0:
    tensor[ids] = value
  elif dim == 1:
    tensor[:, ids] = value
  else:
    idx: list[Any] = [slice(None)] * tensor.ndim
    idx[dim] = ids
    tensor[tuple(idx)] = value
