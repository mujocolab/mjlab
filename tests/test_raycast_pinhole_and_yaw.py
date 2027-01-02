"""Tests for PinholeCameraPatternCfg sensorsize/principal rays and RayCastSensor yaw/prepare paths."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
import torch
import warp as wp
from conftest import make_scene_and_sim
from mujoco_warp._src.render_util import _compute_pinhole_xy

from mjlab.sensor import (
  GridPatternCfg,
  ObjRef,
  PinholeCameraPatternCfg,
  RayCastSensor,
  RayCastSensorCfg,
  RingPatternCfg,
)


def _expected_mujoco_warp_pinhole_dirs(
  mj_model: mujoco.MjModel, cam_name: str
) -> torch.Tensor:
  cam_id = mj_model.camera(cam_name).id
  width = int(mj_model.cam_resolution[cam_id, 0])
  height = int(mj_model.cam_resolution[cam_id, 1])
  ss = mj_model.cam_sensorsize[cam_id]
  intr = mj_model.cam_intrinsic[cam_id]
  fovy = float(mj_model.cam_fovy[cam_id])
  ss_vec = wp.vec2(float(ss[0]), float(ss[1]))
  intr_vec = wp.vec4(float(intr[0]), float(intr[1]), float(intr[2]), float(intr[3]))

  rays = []
  for py in range(height):
    for px in range(width):
      x, y = _compute_pinhole_xy(fovy, ss_vec, intr_vec, width, height, px, py)
      rays.append([x, y, -1.0])
  arr = torch.tensor(rays, dtype=torch.float32)
  return arr / arr.norm(dim=1, keepdim=True)


def test_pinhole_from_mujoco_camera_matches_mujoco_warp_principal_and_aspect() -> None:
  """from_mujoco_camera with sensorsize > 0 preserves principal point and aspect fitting."""
  xml = """
    <mujoco>
      <worldbody>
        <body name="base" pos="0 0 1">
          <camera name="cal_cam" pos="0 0 0" resolution="8 6"
                  sensorsize="0.0036 0.0024" focal="0.0018 0.0024"
                  principal="0.0003 -0.0002"/>
          <camera name="wide_cam" pos="0 0 0" resolution="10 4"
                  sensorsize="0.0036 0.0024" focal="0.0018 0.0018"
                  principal="-0.0001 0.0002"/>
          <camera name="centered_cam" pos="0 0 0" resolution="64 48"
                  sensorsize="0.00389 0.00292" focal="0.00193 0.00193"/>
        </body>
      </worldbody>
    </mujoco>
  """
  mj_model = mujoco.MjModel.from_xml_string(xml)

  for cam_name in ("cal_cam", "wide_cam", "centered_cam"):
    cfg = PinholeCameraPatternCfg.from_mujoco_camera(cam_name)
    offsets, directions = cfg.generate_rays(mj_model, "cpu")
    expected = _expected_mujoco_warp_pinhole_dirs(mj_model, cam_name)
    assert torch.all(offsets == 0)
    torch.testing.assert_close(directions, expected, atol=1e-6, rtol=1e-5)


def test_ring_pattern_vectorized_offsets() -> None:
  """Vectorized RingPatternCfg produces exact polar offsets and normalized directions."""
  cfg = RingPatternCfg(
    rings=(RingPatternCfg.Ring(0.1, 4), RingPatternCfg.Ring(0.2, 6)),
    include_center=True,
    direction=(0.0, 0.0, -2.0),
  )
  offsets, directions = cfg.generate_rays(None, "cpu")
  assert offsets.shape == (11, 3)
  assert directions.shape == (11, 3)
  torch.testing.assert_close(offsets[0], torch.zeros(3))
  for i in range(4):
    angle = 2.0 * math.pi * i / 4
    expected = torch.tensor([0.1 * math.cos(angle), 0.1 * math.sin(angle), 0.0])
    torch.testing.assert_close(offsets[1 + i], expected, atol=1e-6, rtol=1e-5)
  for i in range(6):
    angle = 2.0 * math.pi * i / 6
    expected = torch.tensor([0.2 * math.cos(angle), 0.2 * math.sin(angle), 0.0])
    torch.testing.assert_close(offsets[5 + i], expected, atol=1e-6, rtol=1e-5)
  torch.testing.assert_close(directions, torch.tensor([0.0, 0.0, -1.0]).expand(11, 3))


def test_extract_yaw_rotation_regular_and_singular() -> None:
  """Branchless _extract_yaw_rotation handles regular orientations and +-90 deg pitch."""
  xml = """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 0.1"/>
        <body name="base" pos="0 0 2">
          <freejoint name="free_joint"/>
          <geom name="base_geom" type="sphere" size="0.1"/>
        </body>
      </worldbody>
    </mujoco>
  """
  cfg = RayCastSensorCfg(
    name="yaw_scan",
    frame=ObjRef(type="body", name="base", entity="robot"),
    pattern=GridPatternCfg(size=(0.4, 0.4), resolution=0.2),
    ray_alignment="yaw",
  )
  scene, _ = make_scene_and_sim("cpu", xml, sensors=(cfg,), num_envs=4)
  sensor = scene["yaw_scan"]
  assert isinstance(sensor, RayCastSensor)

  # Build 4 rotation matrices: yaw=30 deg, yaw=-45 deg, pitch=+90 deg (singular), pitch=-90 deg.
  def _rot_z(a: float) -> torch.Tensor:
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

  pitch_p90 = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
  pitch_m90 = torch.tensor([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
  rot_mats = torch.stack([_rot_z(0.5), _rot_z(-0.8), pitch_p90, pitch_m90], dim=0)

  yaw_mats = sensor._extract_yaw_rotation(rot_mats)
  assert yaw_mats.shape == (4, 3, 3)

  # Regular poses recover exact Z rotations.
  torch.testing.assert_close(yaw_mats[0], _rot_z(0.5), atol=1e-6, rtol=1e-5)
  torch.testing.assert_close(yaw_mats[1], _rot_z(-0.8), atol=1e-6, rtol=1e-5)

  # Singular poses produce orthonormal yaw matrices (R^T R = I, det = 1).
  for idx in (2, 3):
    r = yaw_mats[idx]
    torch.testing.assert_close(r.T @ r, torch.eye(3), atol=1e-6, rtol=1e-5)
    assert float(torch.linalg.det(r)) == pytest.approx(1.0, abs=1e-6)
    assert float(r[2, 2]) == pytest.approx(1.0, abs=1e-6)


def test_prepare_rays_zero_and_nonzero_offsets_match_reference() -> None:
  """prepare_rays fast path (zero offsets) and matmul path (nonzero offsets) match exact poses."""
  xml = """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 0.1"/>
        <body name="base" pos="0 0 2">
          <freejoint name="free_joint"/>
          <geom name="base_geom" type="sphere" size="0.1"/>
          <site name="s0" pos="0.1 0 0"/>
          <site name="s1" pos="-0.1 0 0"/>
        </body>
      </worldbody>
    </mujoco>
  """
  zero_cfg = RayCastSensorCfg(
    name="zero_off",
    frame=(
      ObjRef(type="site", name="s0", entity="robot"),
      ObjRef(type="site", name="s1", entity="robot"),
    ),
    pattern=PinholeCameraPatternCfg(width=3, height=2, fovy=60.0),
    ray_alignment="yaw",
  )
  raised_cfg = RayCastSensorCfg(
    name="raised_off",
    frame=ObjRef(type="body", name="base", entity="robot"),
    pattern=GridPatternCfg(size=(0.2, 0.2), resolution=0.2, offset=(0.1, -0.2, 0.3)),
    ray_alignment="base",
  )
  scene, sim = make_scene_and_sim(
    "cpu", xml, sensors=(zero_cfg, raised_cfg), num_envs=3
  )
  s_zero = scene["zero_off"]
  s_raised = scene["raised_off"]
  assert isinstance(s_zero, RayCastSensor) and isinstance(s_raised, RayCastSensor)
  assert not s_zero._has_nonzero_offsets
  assert s_raised._has_nonzero_offsets

  sim.data.qpos[:, 3:7] = torch.tensor([0.9238795, 0.0, 0.0, 0.3826834])  # 45 deg yaw
  sim.forward()
  s_zero.prepare_rays()
  s_raised.prepare_rays()

  assert s_zero._cached_world_origins is not None
  assert s_raised._cached_world_origins is not None
  # For zero-offset sensor, every ray origin equals its frame's world position.
  frame_pos = s_zero._cached_frame_pos
  assert frame_pos is not None
  expected_zero_origins = frame_pos[:, :, None, :].expand(3, 2, 6, 3).reshape(3, 12, 3)
  torch.testing.assert_close(s_zero._cached_world_origins, expected_zero_origins)
  # For raised-offset sensor, offset z=+0.3 raises world z by +0.3 (unrotated body).
  assert np.allclose(
    s_raised._cached_world_origins[0, :, 2].numpy(),
    s_raised._cached_frame_pos[0, 0, 2].item() + 0.3,
    atol=1e-5,
  )
