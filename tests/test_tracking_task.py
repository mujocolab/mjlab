"""Tests specific to motion tracking tasks."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from mjlab.asset_zoo.robots import G1_ACTION_SCALE
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionLoader
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul


@pytest.fixture(scope="module")
def tracking_task_ids() -> list[str]:
  """Get all tracking task IDs."""
  return [t for t in list_tasks() if "Tracking" in t]


@pytest.fixture(scope="module")
def g1_tracking_task_ids(tracking_task_ids: list[str]) -> list[str]:
  """Get all G1 tracking task IDs."""
  return [t for t in tracking_task_ids if "G1" in t]


def test_tracking_tasks_have_motion_command(tracking_task_ids: list[str]) -> None:
  """All tracking tasks should have a 'motion' command of type MotionCommandCfg."""
  for task_id in tracking_task_ids:
    cfg = load_env_cfg(task_id)

    assert "motion" in cfg.commands, f"Task {task_id} missing 'motion' command"

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg), (
      f"Task {task_id} motion command is not MotionCommandCfg"
    )


def test_to_robot_heading_rotates_by_the_yaw_offset_only() -> None:
  yaw, tilt = torch.tensor([-3.0, -1.0, 0.4, 2.0]), torch.full((4,), 0.3)
  cmd = Mock(anchor_quat_w=quat_from_euler_xyz(*torch.randn(3, 4)))
  offset = quat_from_euler_xyz(tilt, tilt, yaw)
  cmd.robot_anchor_quat_w = quat_mul(offset, cmd.anchor_quat_w)
  cmd.yaw_offset_quat_w = MotionCommand.yaw_offset_quat_w.__get__(cmd)
  vec = torch.randn(4, 3, 3)
  heading = quat_from_euler_xyz(0 * yaw, 0 * yaw, yaw)[:, None].expand(-1, 3, -1)
  expected = quat_apply(heading, vec)
  torch.testing.assert_close(MotionCommand.to_robot_heading(cmd, vec), expected)


def test_tracking_tasks_have_self_collision_sensor(
  tracking_task_ids: list[str],
) -> None:
  """All tracking tasks should have a self_collision sensor."""
  for task_id in tracking_task_ids:
    cfg = load_env_cfg(task_id)

    assert cfg.scene.sensors is not None, f"Task {task_id} has no sensors"

    sensor_names = {s.name for s in cfg.scene.sensors}
    assert "self_collision" in sensor_names, (
      f"Task {task_id} missing self_collision sensor"
    )


def test_tracking_no_state_estimation_observations() -> None:
  """No-state-estimation tasks remove observations that depend on state estimation."""
  task_id = "Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation"

  # Test both training and play modes
  for play_mode in [False, True]:
    cfg = load_env_cfg(task_id, play=play_mode)
    mode_str = "play mode" if play_mode else "training mode"

    assert "actor" in cfg.observations, (
      f"Task {task_id} ({mode_str}) missing policy observations"
    )
    actor_terms = cfg.observations["actor"].terms

    assert "motion_anchor_pos_b" not in actor_terms, (
      f"Task {task_id} ({mode_str}) has motion_anchor_pos_b in policy, "
      "expected it to be removed for no-state-estimation variant"
    )
    assert "base_lin_vel" not in actor_terms, (
      f"Task {task_id} ({mode_str}) has base_lin_vel in policy, "
      "expected it to be removed for no-state-estimation variant"
    )


def test_tracking_play_disables_rsi_randomization() -> None:
  """Tracking play tasks should disable RSI randomization."""
  tracking_tasks = [
    "Mjlab-Tracking-Flat-Unitree-G1",
    "Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation",
  ]

  for task_id in tracking_tasks:
    cfg = load_env_cfg(task_id, play=True)

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg), (
      f"Task {task_id} (play mode) motion command is not MotionCommandCfg"
    )

    assert motion_cmd.pose_range == {}, (
      f"Task {task_id} (play mode) has non-empty pose_range={motion_cmd.pose_range}, "
      "expected empty dict for disabled RSI"
    )
    assert motion_cmd.velocity_range == {}, (
      f"Task {task_id} (play mode) has non-empty velocity_range={motion_cmd.velocity_range}, "
      "expected empty dict for disabled RSI"
    )


def test_tracking_play_uses_start_sampling_mode() -> None:
  """Tracking play tasks should use sampling_mode='start'."""
  tracking_tasks = [
    "Mjlab-Tracking-Flat-Unitree-G1",
    "Mjlab-Tracking-Flat-Unitree-G1-No-State-Estimation",
  ]

  for task_id in tracking_tasks:
    cfg = load_env_cfg(task_id, play=True)

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg), (
      f"Task {task_id} (play mode) motion command is not MotionCommandCfg"
    )

    assert motion_cmd.sampling_mode == "start", (
      f"Task {task_id} (play mode) sampling_mode={motion_cmd.sampling_mode}, expected 'start'"
    )


def test_g1_tracking_has_correct_action_scale(g1_tracking_task_ids: list[str]) -> None:
  """G1 tracking tasks should use G1_ACTION_SCALE."""
  for task_id in g1_tracking_task_ids:
    cfg = load_env_cfg(task_id)

    assert "joint_pos" in cfg.actions, f"Task {task_id} missing 'joint_pos' action"

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg), (
      f"Task {task_id} joint_pos action is not JointPositionActionCfg"
    )

    assert joint_pos_action.scale == G1_ACTION_SCALE, (
      f"Task {task_id} action scale mismatch, expected G1_ACTION_SCALE"
    )


def _reference_arrays(
  times: np.ndarray, num_joints: int = 1, num_bodies: int = 2
) -> dict[str, np.ndarray]:
  n = len(times)
  return {
    "joint_pos": np.broadcast_to(times[:, None], (n, num_joints)).copy(),
    "joint_vel": np.full((n, num_joints), 1.0, dtype=np.float32),
    "body_pos_w": np.broadcast_to((0.0, 0.0, 0.8), (n, num_bodies, 3)).copy(),
    "body_quat_w": np.broadcast_to((1.0, 0.0, 0.0, 0.0), (n, num_bodies, 4)).copy(),
    "body_lin_vel_w": np.full((n, num_bodies, 3), 2.0, dtype=np.float32),
    "body_ang_vel_w": np.full((n, num_bodies, 3), -3.0, dtype=np.float32),
  }


@pytest.mark.parametrize(
  ("fps", "decimation", "ticks"), [(25, 4, 14), (50, 2, 14), (30, 4, 12), (100, 4, 4)]
)
def test_tracking_motion_uses_control_timeline(
  tmp_path: Path, fps: int, decimation: int, ticks: int
) -> None:
  cfg = load_env_cfg("Mjlab-Tracking-Flat-Unitree-G1", play=True)
  cfg.scene.num_envs = 1
  cfg.decimation = decimation
  cfg.terminations = {}
  cfg.curriculum = {}
  robot = cfg.scene.entities["robot"].spec_fn().compile()
  times = np.arange(7, dtype=np.float32) / fps
  path = tmp_path / "reference.npz"
  np.savez(
    path,
    allow_pickle=False,
    fps=[fps],
    **_reference_arrays(times, robot.nv - 6, robot.nbody - 1),
  )
  motion_cfg = cfg.commands["motion"]
  assert isinstance(motion_cfg, MotionCommandCfg)
  motion_cfg.motion_file = str(path)

  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    env.reset()
    cmd = env.command_manager.get_term("motion")
    assert isinstance(cmd, MotionCommand)
    action = torch.zeros((1, env.action_manager.total_action_dim))
    for tick in range(1, ticks):
      assert cmd.joint_pos[0, 0].item() == pytest.approx(
        min(tick * env.step_dt, float(times[-1]))
      )
      env.step(action)
    assert cmd.motion.time_step_total == ticks
    assert cmd.time_steps.item() == 0
    assert cmd.joint_pos[0, 0].item() == 0.0
  finally:
    env.close()


def test_motion_resampling_interpolates_rotation_and_velocity(tmp_path: Path) -> None:
  arrays = _reference_arrays(np.arange(2, dtype=np.float32) / 25)
  half_angle = np.deg2rad(75)
  arrays["body_quat_w"][1, 0] = -np.array(
    [np.cos(half_angle), 0, 0, np.sin(half_angle)]
  )
  arrays["body_quat_w"][1, 1] *= -1
  arrays["joint_vel"][1] = 5
  arrays["body_lin_vel_w"][1] = 6
  arrays["body_ang_vel_w"][1] = 1
  path = tmp_path / "reference.npz"
  np.savez(path, allow_pickle=False, fps=25.0, **arrays)

  motion = MotionLoader(str(path), torch.tensor([1, 0]), step_dt=0.01)
  expected = torch.tensor(
    [[1.0, 0, 0, 0], [np.cos(half_angle / 4), 0, 0, np.sin(half_angle / 4)]],
    dtype=torch.float32,
  )
  torch.testing.assert_close(motion.body_quat_w[1], expected)
  torch.testing.assert_close(motion.joint_vel[1], torch.tensor([2.0]))
  torch.testing.assert_close(motion.body_lin_vel_w[1], torch.full((2, 3), 3.0))
  torch.testing.assert_close(motion.body_ang_vel_w[1], torch.full((2, 3), -2.0))


@pytest.mark.parametrize("fps", [None, 50.0])
def test_motion_retains_original_bits_at_control_rate_or_without_fps(
  tmp_path: Path, fps: float | None
) -> None:
  arrays = _reference_arrays(np.array([-0.0, 0.02], dtype=np.float32))
  arrays["body_quat_w"][1] *= -1
  path = tmp_path / "reference.npz"
  contents = dict(arrays)
  if fps is not None:
    contents["fps"] = np.array([fps])
  np.savez(path, allow_pickle=False, **contents)
  motion = MotionLoader(str(path), torch.tensor([1]), step_dt=0.02)

  assert motion.time_step_total == 2
  for field, raw in arrays.items():
    if field.startswith("body_"):
      raw = raw[:, [1]]
    expected = torch.tensor(raw, dtype=torch.float32).view(torch.int32)
    assert torch.equal(getattr(motion, field).view(torch.int32), expected)


@pytest.mark.parametrize("fps", [0, -25, np.nan, np.inf, [25, 50], "50"])
def test_motion_rejects_invalid_fps(
  tmp_path: Path, fps: float | list[int] | str
) -> None:
  path = tmp_path / "reference.npz"
  np.savez(
    path, allow_pickle=False, fps=fps, **_reference_arrays(np.array([0.0, 0.02]))
  )
  with pytest.raises(ValueError, match="fps"):
    MotionLoader(str(path), torch.tensor([0]), step_dt=0.02)


def test_motion_still_rejects_missing_required_fields(tmp_path: Path) -> None:
  path = tmp_path / "reference.npz"
  arrays = _reference_arrays(np.array([0.0, 0.02]))
  del arrays["joint_vel"]
  np.savez(path, allow_pickle=False, **arrays)
  with pytest.raises(KeyError, match="joint_vel"):
    MotionLoader(str(path), torch.tensor([0]))
