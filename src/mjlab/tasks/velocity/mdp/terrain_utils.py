"""Terrain normal estimation from raycast hit points."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import RayCastSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _smallest_eigh_3x3(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Analytical smallest eigenvalue and eigenvector for symmetric 3x3 matrices.

  Uses the trigonometric eigenvalue formula on scale-normalized matrices and
  extracts the null-space vector of ``(cov - lambda_0 I)`` via the largest-norm
  row cross product. This avoids per-batch LAPACK / cuSOLVER ``eigh`` overhead.
  """
  a00 = cov[:, 0, 0]
  a01 = cov[:, 0, 1]
  a02 = cov[:, 0, 2]
  a11 = cov[:, 1, 1]
  a12 = cov[:, 1, 2]
  a22 = cov[:, 2, 2]

  q = (a00 + a11 + a22) / 3.0
  b00 = a00 - q
  b11 = a11 - q
  b22 = a22 - q
  p1 = a01 * a01 + a02 * a02 + a12 * a12
  p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1
  p = torch.sqrt((p2 / 6.0).clamp(min=0.0))
  inv_p = torch.where(p > 0, 1.0 / p, torch.zeros_like(p))

  c00, c11, c22 = b00 * inv_p, b11 * inv_p, b22 * inv_p
  c01, c02, c12 = a01 * inv_p, a02 * inv_p, a12 * inv_p
  det_b = (
    c00 * (c11 * c22 - c12 * c12)
    - c01 * (c01 * c22 - c12 * c02)
    + c02 * (c01 * c12 - c11 * c02)
  )
  phi = torch.acos((det_b * 0.5).clamp(-1.0, 1.0)) / 3.0
  two_pi_3 = 2.0 * torch.pi / 3.0

  e2 = q + 2.0 * p * torch.cos(phi)
  e0 = q + 2.0 * p * torch.cos(phi + two_pi_3)
  e1 = 3.0 * q - e0 - e2

  # The smallest eigenvalue's eigenvector is orthogonal to every row of (cov - e0 I).
  d00 = a00 - e0
  d11 = a11 - e0
  d22 = a22 - e0
  r0 = torch.stack((d00, a01, a02), dim=-1)
  r1 = torch.stack((a01, d11, a12), dim=-1)
  r2 = torch.stack((a02, a12, d22), dim=-1)

  c01_v = torch.linalg.cross(r0, r1, dim=-1)
  c02_v = torch.linalg.cross(r0, r2, dim=-1)
  c12_v = torch.linalg.cross(r1, r2, dim=-1)
  n01 = (c01_v * c01_v).sum(dim=-1)
  n02 = (c02_v * c02_v).sum(dim=-1)
  n12 = (c12_v * c12_v).sum(dim=-1)

  normal = torch.where((n01 >= n02).unsqueeze(-1), c01_v, c02_v)
  normal = torch.where((n12 > torch.maximum(n01, n02)).unsqueeze(-1), c12_v, normal)
  return torch.stack((e0, e1, e2), dim=-1), normal


def fit_terrain_normal(
  points: torch.Tensor,
  valid_mask: torch.Tensor,
) -> torch.Tensor:
  """Fit a plane normal from 3D points via covariance eigendecomposition.

  Args:
    points: [B, N, 3] world-frame positions.
    valid_mask: [B, N] boolean (True = valid).

  Returns:
    [B, 3] unit normal oriented upward. Falls back to [0, 0, 1]
    when fewer than 3 valid points.
  """
  B = points.shape[0]
  device = points.device
  dtype = points.dtype

  count = valid_mask.sum(dim=1)
  enough = count >= 3

  mask_f = valid_mask.to(dtype).unsqueeze(-1)
  count_clamped = count.clamp(min=1).to(dtype).unsqueeze(-1)
  centroid = (points * mask_f).sum(dim=1) / count_clamped
  centered = (points - centroid.unsqueeze(1)) * mask_f

  cov = torch.bmm(centered.transpose(1, 2), centered)

  # ``torch.linalg.eigh`` raises when given non-finite input, so a single env
  # with a diverged state (NaN/Inf raycast hits) would take down the whole
  # batch. Replace non-finite covariances with the identity so the decomposition
  # stays well-defined; these rows fail the reliability check below and fall
  # back to the up vector.
  finite = torch.isfinite(cov).all(dim=(-2, -1))
  eye = torch.eye(3, device=device, dtype=dtype)
  cov = torch.where(finite.view(-1, 1, 1), cov, eye)

  # Normalize by the max entry before the closed-form 3x3 eigensolver so very
  # small or very large coordinate patches stay well-conditioned.
  scale = cov.abs().amax(dim=(-2, -1), keepdim=True)
  nonzero = scale > 0
  cov_norm = torch.where(nonzero, cov / scale.clamp(min=torch.finfo(dtype).tiny), eye)
  eigenvalues_norm, normal = _smallest_eigh_3x3(cov_norm)
  eigenvalues = eigenvalues_norm * scale.squeeze(-1)
  normal = normal / normal.norm(dim=-1, keepdim=True).clamp(min=1e-8)

  # Orient upward.
  normal = torch.where((normal[:, 2] < 0).unsqueeze(-1), -normal, normal)

  # Fall back when the fit is degenerate (collinear or near-duplicate
  # points). A valid plane has one small eigenvalue and two materially
  # larger ones; line-like or point-like clouds do not.
  eps = torch.finfo(eigenvalues.dtype).eps
  plane_like = (eigenvalues[:, 0] / eigenvalues[:, 1].clamp(min=eps)) < 0.1
  has_spread = eigenvalues[:, 1] > eigenvalues[:, 2].clamp(min=eps) * 1e-6
  reliable = enough & plane_like & has_spread & finite

  up = eye[2].expand(B, 3)
  return torch.where(reliable.unsqueeze(-1), normal, up)


# Cached subsample indices to avoid per-step allocation.
_subsample_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def _subsample_indices(
  total: int, max_points: int, device: torch.device
) -> torch.Tensor:
  key = (total, max_points, device)
  if key not in _subsample_cache:
    _subsample_cache[key] = torch.linspace(
      0, total - 1, max_points, device=device
    ).long()
  return _subsample_cache[key]


def terrain_normal_from_sensors(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, ...],
  max_points: int = 32,
) -> torch.Tensor:
  """Estimate terrain normal from one or more raycast sensors.

  Gathers hit positions, subsamples to *max_points* per sensor, and fits a plane
  normal via :func:`fit_terrain_normal`.

  Returns:
    [B, 3] unit terrain normal in world frame.
  """
  all_points: list[torch.Tensor] = []
  all_valid: list[torch.Tensor] = []

  for name in sensor_names:
    sensor = env.scene[name]
    if not isinstance(sensor, RayCastSensor):
      raise TypeError(
        f"Sensor '{name}' is {type(sensor).__name__}, expected RayCastSensor."
      )

    hit_pos = sensor.data.hit_pos_w
    valid = sensor.data.distances >= 0

    N = hit_pos.shape[1]
    if N > max_points:
      idx = _subsample_indices(N, max_points, hit_pos.device)
      hit_pos = hit_pos.index_select(1, idx)
      valid = valid.index_select(1, idx)

    all_points.append(hit_pos)
    all_valid.append(valid)

  if len(all_points) == 1:
    return fit_terrain_normal(all_points[0], all_valid[0])

  points = torch.cat(all_points, dim=1)
  valid_mask = torch.cat(all_valid, dim=1)
  return fit_terrain_normal(points, valid_mask)
