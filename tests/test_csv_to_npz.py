"""Tests for resampling in the csv_to_npz motion loader."""

from pathlib import Path

import numpy as np
import pytest
import torch

from mjlab.scripts.csv_to_npz import MotionLoader


@pytest.mark.parametrize(
  ("input_frames", "output_fps", "expected_frames"),
  [
    (91, 30, 91),
    (91, 50, 151),
    # duration / output_dt is 114.99999999999999 here, so this needs the tolerance.
    (70, 50, 116),
    # The clip ends between two output steps, so no frame goes past the end.
    (92, 50, 152),
  ],
)
def test_motion_loader_keeps_last_frame(
  tmp_path: Path, input_frames: int, output_fps: int, expected_frames: int
) -> None:
  input_fps = 30
  # Base xyz, identity quat (xyzw), and one dof equal to the input frame index.
  rows = np.zeros((input_frames, 8))
  rows[:, 6] = 1.0
  rows[:, 7] = np.arange(input_frames)
  csv_path = tmp_path / "motion.csv"
  np.savetxt(csv_path, rows, delimiter=",")

  loader = MotionLoader(
    motion_file=str(csv_path),
    input_fps=input_fps,
    output_fps=output_fps,
    device="cpu",
  )

  assert loader.output_frames == expected_frames
  last_input_frame = (expected_frames - 1) * input_fps / output_fps
  assert loader.motion_dof_poss[-1].item() == pytest.approx(last_input_frame, abs=1e-4)


@pytest.mark.parametrize(("input_frames", "output_fps"), [(2, 30), (3, 15)])
def test_motion_loader_two_frames_have_angular_velocities(
  tmp_path: Path, input_frames: int, output_fps: int
) -> None:
  angular_speed = 1.5
  rows = np.zeros((input_frames, 8))
  angles = angular_speed * np.arange(input_frames) / 30
  rows[:, 5] = np.sin(angles / 2)
  rows[:, 6] = np.cos(angles / 2)
  csv_path = tmp_path / "motion.csv"
  np.savetxt(csv_path, rows, delimiter=",")

  loader = MotionLoader(
    motion_file=str(csv_path), input_fps=30, output_fps=output_fps, device="cpu"
  )

  assert loader.output_frames == 2
  expected = torch.tensor([[0.0, 0.0, angular_speed]])
  for frame in range(2):
    state, reset = loader.get_next_state()
    torch.testing.assert_close(state[3], expected)
    assert reset == (frame == 1)


def test_motion_loader_resamples_small_rotations_smoothly(tmp_path: Path) -> None:
  """A constant, small angular speed must remain constant when upsampling."""
  input_fps, output_fps, angular_speed = 30, 90, 0.01
  rows = np.zeros((4, 8))
  angles = angular_speed * np.arange(len(rows)) / input_fps
  rows[:, 5] = np.sin(angles / 2)
  rows[:, 6] = np.cos(angles / 2)
  csv_path = tmp_path / "motion.csv"
  np.savetxt(csv_path, rows, delimiter=",")

  loader = MotionLoader(
    motion_file=str(csv_path),
    input_fps=input_fps,
    output_fps=output_fps,
    device="cpu",
  )

  assert loader.output_frames == 10
  expected_angles = angular_speed * torch.arange(10) / output_fps
  expected_rotations = torch.zeros(10, 4)
  expected_rotations[:, 0] = torch.cos(expected_angles / 2)
  expected_rotations[:, 3] = torch.sin(expected_angles / 2)
  torch.testing.assert_close(
    loader.motion_base_rots, expected_rotations, atol=1e-8, rtol=1e-5
  )
  expected_velocity = torch.zeros(10, 3)
  expected_velocity[:, 2] = angular_speed
  torch.testing.assert_close(
    loader.motion_base_ang_vels, expected_velocity, atol=1e-5, rtol=1e-4
  )
