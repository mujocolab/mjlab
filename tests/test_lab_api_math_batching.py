"""Tests for N-D batching, numerical stability, and direct quaternion math ops."""

import math

import pytest
import torch
from conftest import get_test_device

from mjlab.utils.lab_api.math import (
  apply_delta_pose,
  compute_pose_error,
  convert_camera_frame_orientation_convention,
  euler_xyz_from_quat,
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_from_euler_xyz,
  skew_symmetric_matrix,
  yaw_quat,
)


@pytest.fixture
def device():
  return get_test_device()


def test_euler_xyz_from_quat_batched_and_gimbal_lock_grad(device):
  """Supports arbitrary leading dims and avoids NaN gradients at gimbal lock."""
  roll = torch.tensor([[[0.2, -0.4], [0.0, 0.7]]], device=device)
  pitch = torch.tensor([[[0.1, -0.5], [0.3, -0.2]]], device=device)
  yaw = torch.tensor([[[0.6, 0.9], [-1.1, 0.2]]], device=device)
  quat = quat_from_euler_xyz(roll, pitch, yaw)
  assert quat.shape == (1, 2, 2, 4)

  r, p, y = euler_xyz_from_quat(quat)
  assert r.shape == (1, 2, 2)
  torch.testing.assert_close(r, roll)
  torch.testing.assert_close(p, pitch)
  torch.testing.assert_close(y, yaw)

  # Slightly non-unit quaternion whose 2*(qw*qy - qz*qx) exceeds 1.0 in float32.
  q_gimbal = torch.tensor(
    [[math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0]],
    dtype=torch.float32,
    device=device,
  )
  q_gimbal = (q_gimbal * 1.0005).detach().requires_grad_(True)
  r_g, p_g, y_g = euler_xyz_from_quat(q_gimbal)
  assert torch.isfinite(r_g).all()
  assert torch.isfinite(p_g).all()
  assert torch.isfinite(y_g).all()
  (r_g.sum() + p_g.sum() + y_g.sum()).backward()
  assert q_gimbal.grad is not None
  assert torch.isfinite(q_gimbal.grad).all()


def test_skew_symmetric_matrix_nd_batching(device):
  """Handles (3,), (N, 3), and (B, N, 3) inputs consistently."""
  vecs = torch.randn(2, 5, 3, device=device)
  skew = skew_symmetric_matrix(vecs)
  assert skew.shape == (2, 5, 3, 3)
  # Skew-symmetric: S^T == -S, and S @ v == 0.
  torch.testing.assert_close(skew.transpose(-1, -2), -skew)
  torch.testing.assert_close(
    torch.matmul(skew, vecs.unsqueeze(-1)),
    torch.zeros(2, 5, 3, 1, device=device),
    atol=1e-6,
    rtol=0,
  )
  # Matches 2-D slice behavior.
  torch.testing.assert_close(skew[0], skew_symmetric_matrix(vecs[0]))


def test_compute_pose_error_nd_and_zero_quat(device):
  """Handles (B, N, 4) poses and produces finite output for zero source quats."""
  t01 = torch.randn(2, 4, 3, device=device)
  t02 = torch.randn(2, 4, 3, device=device)
  q01 = torch.nn.functional.normalize(torch.randn(2, 4, 4, device=device), dim=-1)
  q02 = torch.nn.functional.normalize(torch.randn(2, 4, 4, device=device), dim=-1)

  pos_err, aa_err = compute_pose_error(t01, q01, t02, q02, "axis_angle")
  assert pos_err.shape == (2, 4, 3)
  assert aa_err.shape == (2, 4, 3)
  torch.testing.assert_close(pos_err, t02 - t01)
  pos_err_0, aa_err_0 = compute_pose_error(t01[0], q01[0], t02[0], q02[0], "axis_angle")
  torch.testing.assert_close(aa_err[0], aa_err_0, atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(pos_err[0], pos_err_0)

  # Zero source quaternion must not produce 0/0 NaN.
  q_zero = torch.zeros(1, 4, device=device)
  pos_z, quat_z = compute_pose_error(
    torch.zeros(1, 3, device=device),
    q_zero,
    torch.ones(1, 3, device=device),
    q02[0, :1],
    "quat",
  )
  assert torch.isfinite(pos_z).all()
  assert torch.isfinite(quat_z).all()


def test_apply_delta_pose_nd_and_dtype(device):
  """Supports (B, N, ...) shapes and preserves float64 dtype."""
  pos = torch.randn(2, 3, 3, dtype=torch.float64, device=device)
  rot = torch.nn.functional.normalize(
    torch.randn(2, 3, 4, dtype=torch.float64, device=device), dim=-1
  )
  delta = torch.randn(2, 3, 6, dtype=torch.float64, device=device) * 0.2
  delta[0, 0, 3:] = 0.0  # Zero-rotation identity branch.

  new_pos, new_rot = apply_delta_pose(pos, rot, delta)
  assert new_pos.shape == (2, 3, 3)
  assert new_rot.shape == (2, 3, 4)
  assert new_rot.dtype == torch.float64
  torch.testing.assert_close(new_pos, pos + delta[..., :3])
  torch.testing.assert_close(new_rot[0, 0], rot[0, 0])


def test_quat_apply_and_yaw_quat_broadcast_and_noncontiguous(device):
  """quat_apply broadcasts mismatched batch dims; yaw_quat handles non-contiguous slices."""
  quat = torch.nn.functional.normalize(torch.randn(2, 1, 4, device=device), dim=-1)
  vecs = torch.randn(2, 5, 3, device=device)

  rot_fwd = quat_apply(quat, vecs)
  rot_inv = quat_apply_inverse(quat, vecs)
  assert rot_fwd.shape == (2, 5, 3)
  assert rot_inv.shape == (2, 5, 3)
  torch.testing.assert_close(
    quat_apply_inverse(quat, rot_fwd), vecs, atol=1e-5, rtol=1e-5
  )

  # Non-contiguous pose slice passed to yaw_quat.
  pose = torch.randn(2, 3, 7, device=device)
  q_slice = pose[..., 3:7]
  assert not q_slice.is_contiguous()
  yq = yaw_quat(q_slice)
  assert yq.shape == (2, 3, 4)
  assert yq[0, 0, 0].item() >= 0.0


@pytest.mark.parametrize("origin", ["opengl", "ros", "world"])
@pytest.mark.parametrize("target", ["opengl", "ros", "world"])
@pytest.mark.parametrize("shape", [(4,), (6, 4), (2, 3, 4)])
def test_convert_camera_frame_orientation_convention_shapes_and_dtypes(
  device, origin, target, shape
):
  """Supports (4,), (N, 4), (..., 4) and preserves float64 precision."""
  q = torch.nn.functional.normalize(
    torch.randn(*shape, dtype=torch.float64, device=device), dim=-1
  )
  out = convert_camera_frame_orientation_convention(q, origin=origin, target=target)
  assert out.shape == shape
  assert out.dtype == torch.float64
  assert torch.allclose(
    out.norm(dim=-1),
    torch.ones(shape[:-1], dtype=torch.float64, device=device),
    atol=1e-6,
  )

  if origin == target:
    torch.testing.assert_close(out, q)
  else:
    # Verify roundtrip back to origin recovers the exact same rotation.
    back = convert_camera_frame_orientation_convention(
      out, origin=target, target=origin
    )
    torch.testing.assert_close(
      matrix_from_quat(back), matrix_from_quat(q), atol=1e-6, rtol=1e-6
    )
