"""Tests for MjlabViserScene ghost caching, per-instance opacity, and primitive sync."""

from __future__ import annotations

import gc
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, cast

import mujoco
import numpy as np
import pytest

from mjlab.viewer.viser.scene import MjlabViserScene

_GHOST_XML = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint name="root"/>
      <geom name="box_geom" type="box" size="0.1 0.1 0.1" rgba="1 0 0 1"/>
      <body name="child" pos="0.3 0 0">
        <joint name="hinge" type="hinge" axis="0 0 1"/>
        <geom name="sphere_geom" type="sphere" size="0.08" rgba="0 1 0 1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@dataclass
class _BatchedHandle:
  path: str
  vertices: np.ndarray
  faces: np.ndarray
  batched_wxyzs: np.ndarray
  batched_positions: np.ndarray
  batched_scales: np.ndarray | None = None
  batched_colors: np.ndarray | None = None
  batched_opacities: np.ndarray | None = None
  opacity: float | None = None
  visible: bool = True
  removed: bool = False
  mesh: Any = None
  position: np.ndarray = field(default_factory=lambda: np.zeros(3))
  wxyz: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))

  def remove(self) -> None:
    self.removed = True


class _RecordingScene:
  def __init__(self) -> None:
    self.batched_handles: list[_BatchedHandle] = []

  def __getattr__(self, name: str) -> Any:
    return lambda *args, **kwargs: _BatchedHandle(
      path=args[0] if args else "",
      vertices=np.zeros((0, 3), dtype=np.float32),
      faces=np.zeros((0, 3), dtype=np.uint32),
      batched_wxyzs=np.zeros((1, 4), dtype=np.float32),
      batched_positions=np.zeros((1, 3), dtype=np.float32),
    )

  def add_batched_meshes_simple(
    self,
    path: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    batched_wxyzs: np.ndarray,
    batched_positions: np.ndarray,
    **kwargs: Any,
  ) -> _BatchedHandle:
    # Mimic Viser's strict batch-size validation on live assignment.
    handle = _BatchedHandle(
      path=path,
      vertices=vertices.copy(),
      faces=faces.copy(),
      batched_wxyzs=batched_wxyzs.copy(),
      batched_positions=batched_positions.copy(),
      batched_scales=(
        kwargs["batched_scales"].copy()
        if kwargs.get("batched_scales") is not None
        else None
      ),
      batched_colors=(
        kwargs["batched_colors"].copy()
        if kwargs.get("batched_colors") is not None
        else None
      ),
      batched_opacities=(
        kwargs["batched_opacities"].copy()
        if kwargs.get("batched_opacities") is not None
        else None
      ),
      opacity=kwargs.get("opacity"),
    )
    self.batched_handles.append(handle)
    return handle


class _RecordingServer:
  def __init__(self) -> None:
    self.scene = _RecordingScene()

  def atomic(self) -> Any:
    return nullcontext()

  def flush(self) -> None:
    pass


def _make_scene() -> tuple[MjlabViserScene, mujoco.MjModel, _RecordingServer]:
  model = mujoco.MjModel.from_xml_string(_GHOST_XML)
  server = _RecordingServer()
  scene = MjlabViserScene(cast(Any, server), model, num_envs=2)
  scene.debug_visualization_enabled = True
  return scene, model, server


def test_ghost_cache_rebuilds_after_geom_size_mutation() -> None:
  """Mutating geom_size on a ghost MjModel invalidates the cached ghost mesh."""
  scene, model, server = _make_scene()
  qpos = np.zeros(model.nq)
  qpos[3] = 1.0  # unit quaternion

  scene.add_ghost_mesh(qpos=qpos, model=model, alpha=0.4)
  scene._sync_ghosts()
  assert len(scene._ghost_handles) == 2
  old_handle = scene._ghost_handles[(id(model), 1)]
  assert np.ptp(old_handle.vertices[:, 0]) == pytest.approx(0.2, abs=1e-5)

  # Mutate geom_size on the same MjModel instance (e.g. after DR model sync).
  model.geom_size[0] = [0.25, 0.25, 0.25]
  scene.clear()
  scene.add_ghost_mesh(qpos=qpos, model=model, alpha=0.4)
  scene._sync_ghosts()

  new_handle = scene._ghost_handles[(id(model), 1)]
  assert old_handle.removed
  assert new_handle is not old_handle
  assert np.ptp(new_handle.vertices[:, 0]) == pytest.approx(0.5, abs=1e-5)


def test_ghost_per_instance_alpha_and_live_opacity_update() -> None:
  """Multiple ghosts on one model keep distinct alphas and update opacity live."""
  scene, model, _ = _make_scene()
  qpos1 = np.zeros(model.nq)
  qpos1[3] = 1.0
  qpos2 = np.zeros(model.nq)
  qpos2[0] = 1.0
  qpos2[3] = 1.0

  scene.add_ghost_mesh(qpos=qpos1, model=model, alpha=0.25)
  scene.add_ghost_mesh(qpos=qpos2, model=model, alpha=0.85)
  scene._sync_ghosts()

  handle = scene._ghost_handles[(id(model), 1)]
  assert handle.batched_opacities is not None
  np.testing.assert_allclose(handle.batched_opacities, [0.25, 0.85], atol=1e-6)

  # Next frame: same count, updated opacities must propagate in place.
  scene.clear()
  scene.add_ghost_mesh(qpos=qpos1, model=model, alpha=0.6)
  scene.add_ghost_mesh(qpos=qpos2, model=model, alpha=0.1)
  scene._sync_ghosts()

  assert scene._ghost_handles[(id(model), 1)] is handle
  assert handle.batched_opacities is not None
  np.testing.assert_allclose(handle.batched_opacities, [0.6, 0.1], atol=1e-6)


def test_ghost_count_change_recreates_handle_cleanly() -> None:
  """Changing ghost count resizes the batched handle without error."""
  scene, model, _ = _make_scene()
  qpos = np.zeros(model.nq)
  qpos[3] = 1.0

  scene.add_ghost_mesh(qpos=qpos, model=model, alpha=0.5)
  scene._sync_ghosts()
  h1 = scene._ghost_handles[(id(model), 1)]
  assert len(h1.batched_positions) == 1

  scene.clear()
  for offset in (0.0, 0.5, 1.0):
    q = qpos.copy()
    q[0] = offset
    scene.add_ghost_mesh(qpos=q, model=model, alpha=0.3)
  scene._sync_ghosts()
  h2 = scene._ghost_handles[(id(model), 1)]
  assert h1.removed
  assert len(h2.batched_positions) == 3
  np.testing.assert_allclose(h2.batched_opacities, [0.3, 0.3, 0.3], atol=1e-6)


def test_ghost_cache_purges_dead_models_and_aba_reuse() -> None:
  """Garbage-collected models are purged from _ghost_meshes and guarded against ABA reuse."""
  scene, model1, _ = _make_scene()
  qpos = np.zeros(model1.nq)
  qpos[3] = 1.0

  scene.add_ghost_mesh(qpos=qpos, model=model1, alpha=0.5)
  scene._sync_ghosts()
  old_id = id(model1)
  assert old_id in scene._ghost_meshes

  # Simulate address reuse by pointing the stored weakref at a different live object
  # and also verify GC of a temporary model cleans up its cache entry.
  tmp_model = mujoco.MjModel.from_xml_string(_GHOST_XML)
  tmp_id = id(tmp_model)
  scene.add_ghost_mesh(qpos=qpos, model=tmp_model, alpha=0.5)
  scene._sync_ghosts()
  assert tmp_id in scene._ghost_meshes

  del tmp_model
  gc.collect()

  # Next sync prunes tmp_model (dead weakref) while keeping model1 alive.
  scene.clear()
  scene.add_ghost_mesh(qpos=qpos, model=model1, alpha=0.5)
  scene._sync_ghosts()
  assert tmp_id not in scene._ghost_meshes
  assert old_id in scene._ghost_meshes

  # Simulate ABA collision: same id now refers to a new MjModel object.
  new_model = mujoco.MjModel.from_xml_string(_GHOST_XML)
  scene._ghost_model_refs[id(new_model)] = scene._ghost_model_refs[old_id]
  scene._ghost_meshes[id(new_model)] = scene._ghost_meshes[old_id]
  scene.clear()
  scene.add_ghost_mesh(qpos=qpos, model=new_model, alpha=0.5)
  scene._sync_ghosts()
  assert scene._ghost_model_refs[id(new_model)]() is new_model


def test_batched_primitives_preserve_and_update_per_instance_opacities() -> None:
  """Debug primitives keep distinct alphas and update batched_opacities on subsequent frames."""
  scene, _, _ = _make_scene()
  eye = np.eye(3, dtype=np.float32)

  scene.add_sphere(center=np.array([0, 0, 0]), radius=0.1, color=(1.0, 0.0, 0.0, 0.2))
  scene.add_sphere(center=np.array([1, 0, 0]), radius=0.1, color=(0.0, 1.0, 0.0, 0.9))
  scene.add_arrow(
    start=np.array([0, 0, 0]),
    end=np.array([1, 0, 0]),
    color=(0.0, 0.0, 1.0, 0.4),
  )
  scene.add_box(
    center=np.array([0, 0, 0]),
    size=np.array([0.1, 0.1, 0.1]),
    mat=eye,
    color=(1, 1, 0, 0.7),
  )
  scene._sync_arrows()
  scene._sync_simple_primitives()

  assert scene._spheres.handle is not None
  assert scene._spheres.handle.batched_opacities is not None
  np.testing.assert_allclose(
    scene._spheres.handle.batched_opacities, [0.2, 0.9], atol=1e-6
  )
  assert scene._arrow_shafts.handle is not None
  assert scene._arrow_shafts.handle.batched_opacities is not None
  np.testing.assert_allclose(
    scene._arrow_shafts.handle.batched_opacities, [0.4], atol=1e-6
  )

  # Live opacity update with same instance count updates handle in place.
  spheres_handle = scene._spheres.handle
  scene.clear()
  scene.add_sphere(center=np.array([0, 0, 0]), radius=0.1, color=(1.0, 0.0, 0.0, 0.8))
  scene.add_sphere(center=np.array([1, 0, 0]), radius=0.1, color=(0.0, 1.0, 0.0, 0.3))
  scene._sync_simple_primitives()

  assert scene._spheres.handle is spheres_handle
  assert spheres_handle.batched_opacities is not None
  np.testing.assert_allclose(spheres_handle.batched_opacities, [0.8, 0.3], atol=1e-6)
