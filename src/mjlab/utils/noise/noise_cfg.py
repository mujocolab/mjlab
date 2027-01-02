from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import torch
from typing_extensions import override

from mjlab.utils.noise import noise_model

# Type alias for noise parameters: scalar or per-dimension values.
NoiseParam = float | tuple[float, ...]


@dataclass(kw_only=True)
class NoiseCfg(abc.ABC):
  """Base configuration for a noise term."""

  operation: Literal["add", "scale", "abs"] = "add"

  # Cache for converted tensors, keyed by device string.
  _tensor_cache: dict[str, dict[str, torch.Tensor]] = field(
    default_factory=dict, init=False, repr=False
  )
  # Fast hot-path cache keyed by (device, dtype) -> {name: (raw_value, tensor)}
  # to avoid str(device) allocations and nested dict lookups on every step.
  _fast_cache: (
    tuple[torch.device, torch.dtype, dict[str, tuple[NoiseParam, torch.Tensor]]] | None
  ) = field(default=None, init=False, repr=False)
  # Cached (n_min_tensor_id, n_max_tensor_id, span) for tuple UniformNoiseCfg.
  _span_cache: tuple[int, int, torch.Tensor] | None = field(
    default=None, init=False, repr=False
  )

  def _get_cached_tensor(
    self,
    name: str,
    value: NoiseParam,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
  ) -> torch.Tensor:
    """Get a cached tensor for the given parameter on the specified device and dtype."""
    fast = self._fast_cache
    if fast is not None and fast[0] == device and fast[1] == dtype:
      entry = fast[2].get(name)
      if entry is not None and entry[0] == value:
        return entry[1]

    device_key = str(device)
    by_name = self._tensor_cache.get(device_key)
    if by_name is None:
      by_name = {}
      self._tensor_cache[device_key] = by_name
    existing = by_name.get(name)
    if existing is not None and existing.dtype == dtype:
      expected = torch.tensor(value, device=device, dtype=dtype)
      if torch.equal(existing, expected):
        self._store_fast_cache(device, dtype, name, value, existing)
        return existing
    tensor = torch.tensor(value, device=device, dtype=dtype)
    by_name[name] = tensor
    self._store_fast_cache(device, dtype, name, value, tensor)
    return tensor

  def _store_fast_cache(
    self,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
    value: NoiseParam,
    tensor: torch.Tensor,
  ) -> None:
    fast = self._fast_cache
    if fast is not None and fast[0] == device and fast[1] == dtype:
      fast[2][name] = (value, tensor)
    else:
      self._fast_cache = (device, dtype, {name: (value, tensor)})

  @abc.abstractmethod
  def apply(self, data: torch.Tensor) -> torch.Tensor:
    """Apply noise to the input data."""


@dataclass
class ConstantNoiseCfg(NoiseCfg):
  bias: NoiseParam = 0.0

  @override
  def apply(self, data: torch.Tensor) -> torch.Tensor:
    bias = self._get_cached_tensor("bias", self.bias, data.device, data.dtype)

    if self.operation == "add":
      return data + bias
    elif self.operation == "scale":
      return data * bias
    elif self.operation == "abs":
      if isinstance(self.bias, (int, float)):
        return torch.full_like(data, float(self.bias))
      return bias.expand_as(data).clone()
    else:
      raise ValueError(f"Unsupported noise operation: {self.operation}")


@dataclass
class UniformNoiseCfg(NoiseCfg):
  n_min: NoiseParam = -1.0
  n_max: NoiseParam = 1.0

  def __post_init__(self):
    if isinstance(self.n_min, float) and isinstance(self.n_max, float):
      if self.n_min >= self.n_max:
        raise ValueError(f"n_min ({self.n_min}) must be less than n_max ({self.n_max})")

  @override
  def apply(self, data: torch.Tensor) -> torch.Tensor:
    if isinstance(self.n_min, (int, float)) and isinstance(self.n_max, (int, float)):
      fast = self._fast_cache
      if (
        fast is None
        or fast[0] != data.device
        or fast[1] != data.dtype
        or fast[2].get("n_min", (None, None))[0] != self.n_min
        or fast[2].get("n_max", (None, None))[0] != self.n_max
      ):
        self._get_cached_tensor("n_min", self.n_min, data.device, data.dtype)
        self._get_cached_tensor("n_max", self.n_max, data.device, data.dtype)
      noise = torch.empty_like(data).uniform_(float(self.n_min), float(self.n_max))
    else:
      n_min = self._get_cached_tensor("n_min", self.n_min, data.device, data.dtype)
      n_max = self._get_cached_tensor("n_max", self.n_max, data.device, data.dtype)
      span_cache = self._span_cache
      if (
        span_cache is not None
        and span_cache[0] == id(n_min)
        and span_cache[1] == id(n_max)
      ):
        span = span_cache[2]
      else:
        span = n_max - n_min
        self._span_cache = (id(n_min), id(n_max), span)
      noise = torch.rand_like(data).mul_(span).add_(n_min)

    if self.operation == "add":
      return data + noise
    elif self.operation == "scale":
      return data * noise
    elif self.operation == "abs":
      return noise
    else:
      raise ValueError(f"Unsupported noise operation: {self.operation}")


@dataclass
class GaussianNoiseCfg(NoiseCfg):
  mean: NoiseParam = 0.0
  std: NoiseParam = 1.0

  def __post_init__(self):
    if isinstance(self.std, float) and self.std <= 0:
      raise ValueError(f"std ({self.std}) must be positive")

  @override
  def apply(self, data: torch.Tensor) -> torch.Tensor:
    if isinstance(self.mean, (int, float)) and isinstance(self.std, (int, float)):
      fast = self._fast_cache
      if (
        fast is None
        or fast[0] != data.device
        or fast[1] != data.dtype
        or fast[2].get("mean", (None, None))[0] != self.mean
        or fast[2].get("std", (None, None))[0] != self.std
      ):
        self._get_cached_tensor("mean", self.mean, data.device, data.dtype)
        self._get_cached_tensor("std", self.std, data.device, data.dtype)
      noise = torch.empty_like(data).normal_(float(self.mean), float(self.std))
    else:
      mean = self._get_cached_tensor("mean", self.mean, data.device, data.dtype)
      std = self._get_cached_tensor("std", self.std, data.device, data.dtype)
      noise = mean + std * torch.randn_like(data)

    if self.operation == "add":
      return data + noise
    elif self.operation == "scale":
      return data * noise
    elif self.operation == "abs":
      return noise
    else:
      raise ValueError(f"Unsupported noise operation: {self.operation}")


##
# Noise models.
##


@dataclass(kw_only=True)
class NoiseModelCfg:
  """Configuration for a noise model."""

  noise_cfg: NoiseCfg

  class_type: ClassVar[type[noise_model.NoiseModel]] = noise_model.NoiseModel

  def __init_subclass__(cls, class_type: type[noise_model.NoiseModel]):
    cls.class_type = class_type


@dataclass(kw_only=True)
class NoiseModelWithAdditiveBiasCfg(
  NoiseModelCfg, class_type=noise_model.NoiseModelWithAdditiveBias
):
  """Configuration for an additive Gaussian noise with bias model."""

  bias_noise_cfg: NoiseCfg | None = None
  sample_bias_per_component: bool = True

  def __post_init__(self):
    if self.bias_noise_cfg is None:
      raise ValueError(
        "bias_noise_cfg must be specified for NoiseModelWithAdditiveBiasCfg"
      )
