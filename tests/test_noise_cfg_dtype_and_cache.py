"""Tests for NoiseCfg dtype preservation, parameter mutation invalidation, and fused sampling."""

from __future__ import annotations

import pytest
import torch

from mjlab.utils.noise.noise_cfg import (
  ConstantNoiseCfg,
  GaussianNoiseCfg,
  UniformNoiseCfg,
)


@pytest.mark.parametrize(
  "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_noise_cfg_preserves_input_dtype(dtype: torch.dtype) -> None:
  """Constant, uniform, and Gaussian noise preserve float16/bfloat16/float32/float64."""
  data = torch.ones((16, 4), dtype=dtype)

  c_add = ConstantNoiseCfg(bias=0.25, operation="add").apply(data)
  c_abs_s = ConstantNoiseCfg(bias=0.25, operation="abs").apply(data)
  c_abs_t = ConstantNoiseCfg(bias=(0.1, 0.2, 0.3, 0.4), operation="abs").apply(data)
  assert c_add.dtype == dtype
  assert c_abs_s.dtype == dtype
  assert c_abs_t.dtype == dtype
  torch.testing.assert_close(c_abs_s, torch.full_like(data, 0.25))
  torch.testing.assert_close(
    c_abs_t[0], torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=dtype)
  )

  u_sc = UniformNoiseCfg(n_min=-0.5, n_max=0.5, operation="abs").apply(data)
  u_tp = UniformNoiseCfg(
    n_min=(-0.5, -0.4, -0.3, -0.2), n_max=(0.5, 0.4, 0.3, 0.2), operation="abs"
  ).apply(data)
  assert u_sc.dtype == dtype
  assert u_tp.dtype == dtype
  assert (u_sc >= -0.5).all() and (u_sc <= 0.5).all()

  g_sc = GaussianNoiseCfg(mean=0.5, std=0.1, operation="abs").apply(data)
  g_tp = GaussianNoiseCfg(
    mean=(0.0, 0.5, -0.5, 1.0), std=(0.1, 0.1, 0.1, 0.1), operation="abs"
  ).apply(data)
  assert g_sc.dtype == dtype
  assert g_tp.dtype == dtype


def test_constant_noise_cfg_preserves_float64_bias_precision() -> None:
  """float64 bias is not truncated to float32 precision in the tensor cache."""
  precise_bias = 0.1 + 1e-12
  data = torch.zeros((4, 3), dtype=torch.float64)
  out = ConstantNoiseCfg(bias=precise_bias, operation="add").apply(data)
  expected = torch.full((4, 3), precise_bias, dtype=torch.float64)
  torch.testing.assert_close(out, expected, atol=1e-15, rtol=1e-15)


def test_noise_cfg_invalidates_cache_on_parameter_mutation() -> None:
  """Mutating a NoiseCfg parameter in place updates the cached tensor."""
  data = torch.ones((4, 3), dtype=torch.float32)

  c_cfg = ConstantNoiseCfg(bias=0.5, operation="add")
  torch.testing.assert_close(c_cfg.apply(data), torch.full_like(data, 1.5))
  c_cfg.bias = 2.0
  torch.testing.assert_close(c_cfg.apply(data), torch.full_like(data, 3.0))

  u_cfg = UniformNoiseCfg(
    n_min=(-1.0, -1.0, -1.0), n_max=(1.0, 1.0, 1.0), operation="abs"
  )
  out1 = u_cfg.apply(data)
  assert (out1 >= -1.0).all() and (out1 <= 1.0).all()
  u_cfg.n_min = (10.0, 10.0, 10.0)
  u_cfg.n_max = (11.0, 11.0, 11.0)
  out2 = u_cfg.apply(data)
  assert (out2 >= 10.0).all() and (out2 <= 11.0).all()


def test_uniform_and_gaussian_tuple_bounds_on_multidimensional_data() -> None:
  """Per-dimension tuple noise works on 3-D observations and non-contiguous views."""
  data = torch.zeros((8, 2, 3), dtype=torch.float32).transpose(0, 1)
  assert not data.is_contiguous()

  u_cfg = UniformNoiseCfg(
    n_min=(-1.0, -2.0, -3.0), n_max=(1.0, 2.0, 3.0), operation="abs"
  )
  u_out = u_cfg.apply(data)
  assert u_out.shape == data.shape
  lo = torch.tensor([-1.0, -2.0, -3.0])
  hi = torch.tensor([1.0, 2.0, 3.0])
  assert (u_out >= lo).all() and (u_out <= hi).all()

  g_cfg = GaussianNoiseCfg(
    mean=(0.0, 1.0, -1.0), std=(0.05, 0.05, 0.05), operation="add"
  )
  g_out = g_cfg.apply(data)
  assert g_out.shape == data.shape
