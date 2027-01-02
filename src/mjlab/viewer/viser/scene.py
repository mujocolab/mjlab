"""Bridge between mjviser's ViserMujocoScene and mjlab's DebugVisualizer."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple, cast

import mujoco
import numpy as np
import torch
import trimesh
import viser
import viser.transforms as vtf
from mjviser import ViserMujocoScene
from mjviser.conversions import (
  create_primitive_mesh,
  get_body_name,
  group_geoms_by_visual_compat,
  is_fixed_body,
  merge_geoms,
  mujoco_mesh_to_trimesh,
)
from mujoco import mjtGeom
from typing_extensions import override

from mjlab.utils.lab_api.math import matrix_from_quat
from mjlab.viewer.debug_visualizer import DebugVisualizer
from mjlab.viewer.model_sync import (
  VIEWER_MODEL_FIELDS,
  disable_model_sameframe_shortcuts,
  sync_model_fields,
)

_Z_AXIS = np.array([0.0, 0.0, 1.0])
_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0])
_VISER_GEOMETRY_HANDLE_FIELDS = frozenset(
  {
    "geom_dataid",
    "geom_size",
    "geom_pos",
    "geom_quat",
  }
)
_VISER_APPEARANCE_HANDLE_FIELDS = frozenset(
  {
    "geom_rgba",
    "mat_rgba",
  }
)
_VISER_BAKED_HANDLE_FIELDS = (
  _VISER_GEOMETRY_HANDLE_FIELDS | _VISER_APPEARANCE_HANDLE_FIELDS
)
# Fields the per-world convex hulls are built from.
_VISER_HULL_FIELDS = frozenset({"geom_dataid", "geom_pos", "geom_quat"})


def _rotation_quat(from_vec: np.ndarray, to_vec: np.ndarray) -> np.ndarray:
  """Quaternion (wxyz) that rotates ``from_vec`` to ``to_vec``."""
  from_vec = from_vec / np.linalg.norm(from_vec)
  to_vec = to_vec / np.linalg.norm(to_vec)
  if np.allclose(from_vec, to_vec):
    return _IDENTITY_QUAT.copy()
  if np.allclose(from_vec, -to_vec):
    perp = np.array([1.0, 0.0, 0.0])
    if abs(from_vec[0]) > 0.9:
      perp = np.array([0.0, 1.0, 0.0])
    axis = np.cross(from_vec, perp)
    axis = axis / np.linalg.norm(axis)
    return np.array([0.0, axis[0], axis[1], axis[2]])
  cross = np.cross(from_vec, to_vec)
  dot = np.dot(from_vec, to_vec)
  quat = np.array([1.0 + dot, cross[0], cross[1], cross[2]])
  return quat / np.linalg.norm(quat)


def _to_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
  if isinstance(x, torch.Tensor):
    return x.cpu().numpy()
  return x


def _color_uint8(rgba: tuple[float, float, float, float]) -> np.ndarray:
  return (np.array(rgba[:3]) * 255).astype(np.uint8)


# Batched primitive handle.


@dataclass
class _BatchedPrimitive:
  """Manages a single batched mesh handle with lazy mesh creation."""

  name: str
  mesh_factory: Callable[[], trimesh.Trimesh]
  mesh: trimesh.Trimesh | None = field(default=None, repr=False)
  handle: viser.BatchedMeshHandle | None = field(default=None, repr=False)

  def remove(self) -> None:
    if self.handle is not None:
      self.handle.remove()
      self.handle = None

  def sync(
    self,
    server: viser.ViserServer,
    env_idx: int,
    positions: np.ndarray,
    wxyzs: np.ndarray,
    scales: np.ndarray,
    colors: np.ndarray,
    opacity: float = 1.0,
    opacities: np.ndarray | None = None,
  ) -> None:
    """Create or update the batched mesh handle."""
    if self.mesh is None:
      self.mesh = self.mesh_factory()

    batched_opacities = (
      np.asarray(opacities, dtype=np.float32)
      if opacities is not None
      else np.full(len(positions), opacity, dtype=np.float32)
    )
    needs_recreation = self.handle is None or len(positions) != len(
      self.handle.batched_positions
    )
    if needs_recreation:
      self.remove()
      self.handle = server.scene.add_batched_meshes_simple(
        f"/debug/env_{env_idx}/{self.name}",
        self.mesh.vertices,
        self.mesh.faces,
        batched_wxyzs=wxyzs,
        batched_positions=positions,
        batched_scales=scales,
        batched_colors=colors,
        batched_opacities=batched_opacities,
        cast_shadow=False,
        receive_shadow=False,
      )
    else:
      assert self.handle is not None
      self.handle.batched_positions = positions
      self.handle.batched_wxyzs = wxyzs
      self.handle.batched_scales = scales
      self.handle.batched_colors = colors
      self.handle.batched_opacities = batched_opacities


class _VariantKey(NamedTuple):
  """Identifies one baked mesh: every instance with this key looks the same."""

  fingerprint: tuple[object, ...]
  group_id: int
  sub_idx: int


@dataclass
class _PerWorldMeshGroup:
  handle: viser.BatchedGlbHandle
  body_ids: np.ndarray
  group_id: int
  mocap_ids: np.ndarray | None
  env_ids: np.ndarray
  key: _VariantKey


@dataclass
class _VariantMeshGroup:
  key: _VariantKey
  mesh: trimesh.Trimesh
  body_name: str
  is_mocap: bool
  env_ids: list[int] = field(default_factory=list)
  body_ids: list[int] = field(default_factory=list)
  mocap_ids: list[int] = field(default_factory=list)

  def add(self, env_idx: int, body_id: int, mocap_id: int) -> None:
    self.env_ids.append(env_idx)
    self.body_ids.append(body_id)
    if self.is_mocap:
      self.mocap_ids.append(int(mocap_id))


@dataclass
class _PerWorldHullGroup:
  """One convex-hull handle covering the envs that share a hull variant."""

  handle: viser.BatchedMeshHandle
  body_id: int
  env_ids: np.ndarray


@dataclass
class _HullVariant:
  body_id: int
  vertices: np.ndarray
  faces: np.ndarray
  env_ids: list[int] = field(default_factory=list)


def _compute_body_hull(
  mj_model: mujoco.MjModel, geom_ids: list[int]
) -> trimesh.Trimesh | None:
  """Compute a merged convex hull for a body's mesh geoms.

  Bypasses ``mjviser.merge_geoms_hull`` (which reads ``mesh_polynum`` and
  returns ``None`` for any mesh that MuJoCo didn't compile polygon data for --
  a situation that arises for later per-world-mesh variants). Uses the raw
  ``mesh_vert`` / ``mesh_face`` arrays and trimesh's convex hull instead.
  """
  pieces: list[trimesh.Trimesh] = []
  for geom_id in geom_ids:
    if int(mj_model.geom_type[geom_id]) != int(mjtGeom.mjGEOM_MESH):
      continue
    mesh_id = int(mj_model.geom_dataid[geom_id])
    if mesh_id < 0:
      continue
    vert_start = int(mj_model.mesh_vertadr[mesh_id])
    vert_count = int(mj_model.mesh_vertnum[mesh_id])
    if vert_count < 4:
      continue
    vertices = mj_model.mesh_vert[vert_start : vert_start + vert_count].copy()
    try:
      piece = trimesh.PointCloud(vertices).convex_hull
    except Exception:
      continue
    transform = np.eye(4)
    transform[:3, :3] = vtf.SO3(mj_model.geom_quat[geom_id]).as_matrix()
    transform[:3, 3] = mj_model.geom_pos[geom_id]
    piece.apply_transform(transform)
    pieces.append(piece)
  if not pieces:
    return None
  merged = pieces[0] if len(pieces) == 1 else trimesh.util.concatenate(pieces)
  try:
    return merged.convex_hull
  except Exception:
    return merged


class MjlabViserScene(ViserMujocoScene, DebugVisualizer):
  """ViserMujocoScene with debug visualization and warp tensor conversion.

  Adds debug primitives (arrows, ghosts, spheres, cylinders, ellipsoids,
  coordinate frames) on top of the base scene from mjviser.
  """

  def __init__(
    self,
    server: viser.ViserServer,
    mj_model: mujoco.MjModel,
    num_envs: int,
    sim_model: Any | None = None,
    expanded_fields: set[str] | None = None,
  ) -> None:
    self._sim_model = sim_model
    self._expanded_fields = expanded_fields or set()
    self._baked_snapshot: dict[str, torch.Tensor] = {}
    self._variant_count = 0  # Keeps scene paths of per-world groups unique.
    self._use_per_world_mesh_groups = bool(
      self._expanded_fields & _VISER_BAKED_HANDLE_FIELDS
    )
    # Populated by _build_hull_handles when per-world variants are active.
    # Initialized here because ViserMujocoScene.__init__ calls our overrides
    # of _compute_hull_body_meshes / _build_hull_handles during super().__init__.
    self._hull_per_world_groups: list[_PerWorldHullGroup] = []
    if self._sim_model is not None:
      sync_model_fields(
        mj_model,
        self._sim_model,
        self._expanded_fields & VIEWER_MODEL_FIELDS,
        0,
      )
      disable_model_sameframe_shortcuts(mj_model)
    super().__init__(server, mj_model, num_envs)
    self._baked_snapshot = self._snapshot_baked_fields()

    self.debug_visualization_enabled = False
    self.show_all_envs = False

    # Queued debug primitives (populated each frame, consumed by sync).
    self._queued_arrows: list = []
    self._queued_ghosts: list = []
    self._queued_spheres: list = []
    self._queued_cylinders: list = []
    self._queued_ellipsoids: list = []
    self._queued_boxes: list = []

    # Batched mesh handles for simple primitives.
    def _shaft_mesh() -> trimesh.Trimesh:
      m = trimesh.creation.cylinder(radius=1.0, height=1.0)
      m.apply_translation(np.array([0, 0, 0.5]))
      return m

    self._arrow_shafts = _BatchedPrimitive("arrow_shafts", _shaft_mesh)
    self._arrow_heads = _BatchedPrimitive(
      "arrow_heads",
      lambda: trimesh.creation.cone(radius=2.0, height=1.0),
    )
    self._spheres = _BatchedPrimitive(
      "spheres",
      lambda: trimesh.creation.icosphere(subdivisions=2, radius=1.0),
    )
    self._cylinders = _BatchedPrimitive(
      "cylinders",
      lambda: trimesh.creation.cylinder(radius=1.0, height=1.0),
    )
    self._ellipsoids = _BatchedPrimitive(
      "ellipsoids",
      lambda: trimesh.creation.icosphere(subdivisions=2, radius=1.0),
    )
    # Unit half-extents so that scaling by the box size yields the requested
    # half-extents (extents=2 spans -1 to 1 along each axis).
    self._boxes = _BatchedPrimitive(
      "boxes",
      lambda: trimesh.creation.box(extents=(2.0, 2.0, 2.0)),
    )
    self._all_primitives = [
      self._arrow_shafts,
      self._arrow_heads,
      self._spheres,
      self._cylinders,
      self._ellipsoids,
      self._boxes,
    ]

    # Ghost mesh state.
    self._ghost_handles: dict[tuple[int, int], viser.BatchedMeshHandle] = {}
    self._ghost_meshes: dict[
      int, dict[int, tuple[tuple[object, ...], trimesh.Trimesh]]
    ] = {}
    self._ghost_model_refs: dict[int, weakref.ref[mujoco.MjModel]] = {}

    # MjData used for ghost forward kinematics.
    self._viz_data = mujoco.MjData(mj_model)

  # Properties.

  @property
  @override
  def meansize(self) -> float:
    return self.meansize_override or self.mj_model.stat.meansize

  # Update entry points.

  def update(self, wp_data, env_idx: int | None = None) -> None:
    """Update scene from batched mjwarp simulation data.

    Converts warp GPU tensors to numpy arrays and delegates to
    ``update_from_arrays``.
    """
    body_xpos = wp_data.xpos.cpu().numpy()
    body_xmat = matrix_from_quat(wp_data.xquat.cpu()).numpy()
    if self.mj_model.nmocap > 0:
      mocap_pos = wp_data.mocap_pos.cpu().numpy()
      mocap_quat = wp_data.mocap_quat.cpu().numpy()
    else:
      mocap_pos = None
      mocap_quat = None

    kwargs: dict[str, np.ndarray] = {}
    if self._any_decor_visible():
      kwargs["qpos"] = wp_data.qpos.cpu().numpy()
      kwargs["qvel"] = wp_data.qvel.cpu().numpy()
      if self.mj_model.nu > 0:
        kwargs["ctrl"] = wp_data.ctrl.cpu().numpy()

    self.update_from_arrays(
      body_xpos,
      body_xmat,
      mocap_pos,
      mocap_quat,
      env_idx,
      **kwargs,
    )

  @override
  def update_from_arrays(
    self,
    body_xpos: np.ndarray,
    body_xmat: np.ndarray,
    mocap_pos: np.ndarray | None = None,
    mocap_quat: np.ndarray | None = None,
    env_idx: int | None = None,
    qpos: np.ndarray | None = None,
    qvel: np.ndarray | None = None,
    ctrl: np.ndarray | None = None,
  ) -> None:
    """Update scene and sync debug visualizations."""
    if env_idx is None:
      env_idx = self.env_idx
    self._update_baked_handles()
    self._sync_model_fields(env_idx)
    super().update_from_arrays(
      body_xpos,
      body_xmat,
      mocap_pos,
      mocap_quat,
      env_idx,
      qpos=qpos,
      qvel=qvel,
      ctrl=ctrl,
    )
    self._sync_debug_visualizations(self._scene_offset)

  @override
  def update_from_mjdata(self, mj_data: mujoco.MjData) -> None:
    """Update scene and sync debug visualizations."""
    self._update_baked_handles()
    self._sync_model_fields(self.env_idx)
    super().update_from_mjdata(mj_data)
    self._sync_debug_visualizations(self._scene_offset)

  def _sync_model_fields(self, env_idx: int) -> None:
    """Sync visually relevant per-world model fields into the host MjModel."""
    if self._sim_model is None:
      return
    fields = self._expanded_fields & VIEWER_MODEL_FIELDS
    sync_model_fields(self.mj_model, self._sim_model, fields, env_idx)

  def _snapshot_baked_fields(self) -> dict[str, torch.Tensor]:
    """Copy the per-world fields baked into Viser mesh handles (on device)."""
    if self._sim_model is None:
      return {}
    baked = self._expanded_fields & _VISER_BAKED_HANDLE_FIELDS
    return {name: getattr(self._sim_model, name).clone() for name in baked}

  def _update_baked_handles(self) -> None:
    """Re-bake the meshes of geoms whose baked fields changed.

    Domain randomization can change geometry (e.g. dr.geom_size on reset) or
    appearance after the handles were built. Only the changed (env, body)
    instances move to a new mesh variant, so a reset doesn't rebuild the scene.
    """
    if self._sim_model is None:
      return
    diffs: dict[str, np.ndarray] = {}  # Field -> (env, element) changed mask.
    for name, baked in self._baked_snapshot.items():
      current = getattr(self._sim_model, name)
      if not torch.equal(current, baked):
        diff = (current != baked).reshape(self.num_envs, current.shape[1], -1)
        diffs[name] = diff.any(-1).cpu().numpy()
    if not diffs:
      return

    changed = np.zeros((self.num_envs, self.mj_model.ngeom), dtype=bool)
    for name, diff in diffs.items():
      if name == "mat_rgba":
        # A material change affects every geom that uses the material.
        matid = self._sim_model.geom_matid.cpu().numpy()
        rows = np.arange(self.num_envs)[:, None]
        diff = diff[rows, np.maximum(matid, 0)] & (matid >= 0)
      changed |= diff
    envs, geoms = np.nonzero(changed)
    bodies = self.mj_model.geom_bodyid[geoms]

    # Fixed bodies are baked from one env, and mesh geoms' convex hulls are
    # keyed on the hull fields, so those changes take the full rebuild.
    is_mesh = self.mj_model.geom_type == int(mjtGeom.mjGEOM_MESH)
    hulls_changed = any(
      diffs[name][:, is_mesh].any() for name in diffs.keys() & _VISER_HULL_FIELDS
    )
    with self._update_lock:
      if hulls_changed or any(is_fixed_body(self.mj_model, int(b)) for b in bodies):
        self.rebuild_visual_handles()
      else:
        self._move_instances(set(zip(envs.tolist(), bodies.tolist(), strict=True)))
    # Only after the handles match, so a failure is retried next frame.
    self._baked_snapshot = self._snapshot_baked_fields()

  @staticmethod
  def _geom_subgroup_visual_fingerprint(
    mj_model: mujoco.MjModel, geom_ids: list[int], is_mocap: bool
  ) -> tuple[object, ...]:
    parts: list[tuple[object, ...]] = []
    for geom_id in geom_ids:
      mat_id = int(mj_model.geom_matid[geom_id])
      mat_rgba = (
        tuple(mj_model.mat_rgba[mat_id].round(4).tolist()) if mat_id >= 0 else None
      )
      parts.append(
        (
          int(mj_model.geom_type[geom_id]),
          int(mj_model.geom_dataid[geom_id]),
          mat_id,
          mat_rgba,
          tuple(mj_model.geom_size[geom_id].round(6).tolist()),
          tuple(mj_model.geom_rgba[geom_id].round(4).tolist()),
          tuple(mj_model.geom_pos[geom_id].round(6).tolist()),
          tuple(mj_model.geom_quat[geom_id].round(6).tolist()),
        )
      )
    return (is_mocap, tuple(sorted(parts)))

  def _body_variants(
    self, env_idx: int, bodies: set[int] | None = None
  ) -> list[tuple[_VariantKey, int, list[int]]]:
    """Return (variant key, body, geoms) for each body mesh in one env.

    Syncs the env into mj_model. If bodies is given, only those are visited.
    """
    self._sync_model_fields(env_idx)
    body_group_geoms: dict[tuple[int, int], list[int]] = {}
    for geom_id in range(self.mj_model.ngeom):
      body_id = int(self.mj_model.geom_bodyid[geom_id])
      if bodies is not None and body_id not in bodies:
        continue
      if is_fixed_body(self.mj_model, body_id):
        continue
      if self.mj_model.geom_rgba[geom_id, 3] == 0:
        continue
      if (
        int(self.mj_model.geom_type[geom_id]) == int(mjtGeom.mjGEOM_MESH)
        and int(self.mj_model.geom_dataid[geom_id]) < 0
      ):
        continue
      group_id = int(self.mj_model.geom_group[geom_id])
      body_group_geoms.setdefault((body_id, group_id), []).append(geom_id)

    out = []
    for (body_id, group_id), geom_ids in body_group_geoms.items():
      subgroups = group_geoms_by_visual_compat(self.mj_model, geom_ids)
      is_mocap = bool(self.mj_model.body_mocapid[body_id] >= 0)
      for sub_idx, sub_geom_ids in enumerate(subgroups):
        fp = self._geom_subgroup_visual_fingerprint(
          self.mj_model, sub_geom_ids, is_mocap
        )
        out.append((_VariantKey(fp, group_id, sub_idx), body_id, sub_geom_ids))
    return out

  def _new_variant(
    self, key: _VariantKey, body_id: int, geom_ids: list[int]
  ) -> _VariantMeshGroup:
    """Bake a variant's mesh from the env currently synced into mj_model."""
    return _VariantMeshGroup(
      key=key,
      mesh=merge_geoms(self.mj_model, geom_ids),
      body_name=get_body_name(self.mj_model, body_id),
      is_mocap=bool(self.mj_model.body_mocapid[body_id] >= 0),
    )

  def _add_mesh_group(self, variant: _VariantMeshGroup) -> viser.BatchedGlbHandle:
    group_id, sub_idx = variant.key.group_id, variant.key.sub_idx
    batch_count = len(variant.env_ids)
    lod_ratio = 1000.0 / variant.mesh.vertices.shape[0]
    suffix = f"/sub{sub_idx}" if sub_idx > 0 else ""
    handle = self.server.scene.add_batched_meshes_trimesh(
      f"/bodies/{variant.body_name}/group{group_id}"
      f"/variant{self._variant_count}{suffix}",
      variant.mesh,
      batched_wxyzs=np.tile([1.0, 0.0, 0.0, 0.0], (batch_count, 1)),
      batched_positions=np.zeros((batch_count, 3)),
      lod=((2.0, lod_ratio),) if lod_ratio < 0.5 else "off",
      visible=0 <= group_id < 6 and self.geom_groups_visible[group_id],
    )
    self._variant_count += 1
    cast(Any, self._mesh_groups).append(
      _PerWorldMeshGroup(
        handle=handle,
        body_ids=np.asarray(variant.body_ids, dtype=np.int32),
        group_id=group_id,
        mocap_ids=(
          np.asarray(variant.mocap_ids, dtype=np.int32) if variant.is_mocap else None
        ),
        env_ids=np.asarray(variant.env_ids, dtype=np.int32),
        key=variant.key,
      )
    )
    return handle

  @override
  def _create_mesh_handles_by_group(self) -> None:
    """Create dynamic mesh handles, respecting per-world mesh variants."""
    if not self._use_per_world_mesh_groups:
      super()._create_mesh_handles_by_group()
      return

    variants: dict[_VariantKey, _VariantMeshGroup] = {}
    for env_idx in range(self.num_envs):
      for key, body_id, geom_ids in self._body_variants(env_idx):
        if key not in variants:
          variants[key] = self._new_variant(key, body_id, geom_ids)
        variants[key].add(env_idx, body_id, self.mj_model.body_mocapid[body_id])

    self._sync_model_fields(self.env_idx)
    with self.server.atomic():
      for variant in variants.values():
        self._add_mesh_group(variant)

  def _move_instances(self, pairs: set[tuple[int, int]]) -> None:
    """Move (env, body) instances to the variant their current fields give."""
    groups = {
      mg.key: mg for mg in self._mesh_groups if isinstance(mg, _PerWorldMeshGroup)
    }
    env_bodies: dict[int, set[int]] = {}
    for env_idx, body_id in pairs:
      env_bodies.setdefault(env_idx, set()).add(body_id)

    # Bake every new mesh before touching the groups, so a failure here leaves
    # them as they were.
    joining: dict[_VariantKey, list[tuple[int, int]]] = {}
    new_variants: dict[_VariantKey, _VariantMeshGroup] = {}
    for env_idx, bodies in env_bodies.items():
      for key, body_id, geom_ids in self._body_variants(env_idx, bodies):
        if key in groups:
          joining.setdefault(key, []).append((env_idx, body_id))
          continue
        if key not in new_variants:
          new_variants[key] = self._new_variant(key, body_id, geom_ids)
        new_variants[key].add(env_idx, body_id, self.mj_model.body_mocapid[body_id])
    self._sync_model_fields(self.env_idx)

    nbody = self.mj_model.nbody
    leaving = np.array([env * nbody + body for env, body in pairs])
    with self.server.atomic():
      for key, mg in groups.items():
        keep = ~np.isin(mg.env_ids * nbody + mg.body_ids, leaving)
        joined = np.array(joining.get(key, []), dtype=np.int32).reshape(-1, 2)
        mg.env_ids = np.concatenate([mg.env_ids[keep], joined[:, 0]])
        mg.body_ids = np.concatenate([mg.body_ids[keep], joined[:, 1]])
        if mg.mocap_ids is not None:
          mg.mocap_ids = self.mj_model.body_mocapid[mg.body_ids]
      # Drop emptied groups by identity: groups hold arrays, so == raises.
      emptied = {id(mg) for mg in groups.values() if mg.env_ids.size == 0}
      for mg in self._mesh_groups:
        if id(mg) in emptied:
          mg.handle.remove()
      self._mesh_groups[:] = [mg for mg in self._mesh_groups if id(mg) not in emptied]
      for variant in new_variants.values():
        handle = self._add_mesh_group(variant)
        if self.perturbation is not None:
          self.perturbation.attach(handle)

  @override
  def _compute_hull_body_meshes(self) -> None:
    """Record hull-bearing bodies across all variants; meshes built lazily."""
    if not self._use_per_world_mesh_groups:
      super()._compute_hull_body_meshes()
      return
    # Upstream caches one merged hull per body from the current mj_model.
    # With per-world variants each env can have a different set of active
    # mesh slots, so the actual hulls are computed per-variant in
    # _build_hull_handles. Here we just record which bodies carry mesh hulls
    # in any env so mjviser's _sync_visibilities / _hull_hide_meshes logic
    # still has the right body set.
    self._hull_body_meshes = {}
    # Read the per-world geom_dataid table directly from sim_model: a body
    # is a hull body iff any world has at least one active mesh geom on it,
    # which is constant data we don't need to materialize per-env into
    # mj_model to inspect.
    assert self._sim_model is not None
    dataid = self._sim_model.geom_dataid.cpu().numpy()
    if dataid.ndim == 1:
      dataid = dataid[None, :]
    geom_active_in_any_world = (dataid >= 0).any(axis=0)
    hull_bodies: set[int] = set()
    for geom_id in range(self.mj_model.ngeom):
      if int(self.mj_model.geom_type[geom_id]) != int(mjtGeom.mjGEOM_MESH):
        continue
      if not geom_active_in_any_world[geom_id]:
        continue
      hull_bodies.add(int(self.mj_model.geom_bodyid[geom_id]))
    self._hull_mesh_bodies = hull_bodies

  @override
  def _build_hull_handles(self) -> None:
    """Build one batched hull handle per (body, variant) across envs."""
    if not self._use_per_world_mesh_groups:
      super()._build_hull_handles()
      return

    color = np.array(self._hull_color, dtype=np.uint8)
    opacity = float(self._hull_opacity)

    # Group envs by (body_id, hull fingerprint). Fingerprint captures the
    # fields that merge_geoms_hull actually reads (geom_dataid + local
    # geom_pos/quat), so any two envs with identical fingerprints share the
    # same hull mesh in body-local space.
    variants: dict[tuple[int, tuple[object, ...]], _HullVariant] = {}
    fixed_hull_bodies: dict[int, list[int]] = {}

    for env_idx in range(self.num_envs):
      self._sync_model_fields(env_idx)
      body_geoms: dict[int, list[int]] = {}
      for geom_id in range(self.mj_model.ngeom):
        if int(self.mj_model.geom_type[geom_id]) != int(mjtGeom.mjGEOM_MESH):
          continue
        if int(self.mj_model.geom_dataid[geom_id]) < 0:
          continue
        body_id = int(self.mj_model.geom_bodyid[geom_id])
        body_geoms.setdefault(body_id, []).append(geom_id)

      for body_id, geom_ids in body_geoms.items():
        if is_fixed_body(self.mj_model, body_id):
          # Fixed bodies don't need per-env batching; defer to upstream
          # single-hull path using env_idx 0 (already the default).
          if env_idx == 0:
            fixed_hull_bodies[body_id] = geom_ids
          continue
        fingerprint = tuple(
          (
            int(self.mj_model.geom_dataid[gid]),
            tuple(float(x) for x in self.mj_model.geom_pos[gid].round(6)),
            tuple(float(x) for x in self.mj_model.geom_quat[gid].round(6)),
          )
          for gid in geom_ids
        )
        key = (body_id, fingerprint)
        v = variants.get(key)
        if v is None:
          hull = _compute_body_hull(self.mj_model, geom_ids)
          if hull is None:
            continue
          v = _HullVariant(
            body_id=body_id,
            vertices=hull.vertices.astype(np.float32),
            faces=hull.faces.astype(np.int32),
          )
          variants[key] = v
        v.env_ids.append(env_idx)

    # Fixed bodies: build one hull handle each (same body-local mesh for all
    # envs since the body is welded). Uses env 0's synced state which is the
    # default after the loop below.
    self._sync_model_fields(self.env_idx)
    for body_id, geom_ids in fixed_hull_bodies.items():
      hull = _compute_body_hull(self.mj_model, geom_ids)
      if hull is None:
        continue
      body = self.mj_model.body(body_id)
      fixed_opacities = (
        None if opacity >= 1.0 else np.array([opacity], dtype=np.float32)
      )
      handle = self.server.scene.add_batched_meshes_simple(
        f"/fixed_bodies/hull/{body_id}",
        hull.vertices.astype(np.float32),
        hull.faces.astype(np.int32),
        batched_wxyzs=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        batched_positions=np.zeros((1, 3), dtype=np.float32),
        batched_colors=color[None],
        batched_opacities=fixed_opacities,
        position=body.pos,
        wxyz=body.quat,
        visible=self._show_convex_hull,
        cast_shadow=False,
        receive_shadow=False,
        lod="off",
      )
      self._hull_fixed_handles[body_id] = handle

    self._hull_dynamic_handles = []
    self._hull_per_world_groups = []
    for variant_idx, ((body_id, _fp), v) in enumerate(variants.items()):
      env_ids = np.asarray(v.env_ids, dtype=np.int32)
      batch_count = int(env_ids.size)
      dynamic_opacities = (
        None if opacity >= 1.0 else np.full(batch_count, opacity, dtype=np.float32)
      )
      handle = self.server.scene.add_batched_meshes_simple(
        f"/hull/{body_id}/variant{variant_idx}",
        v.vertices,
        v.faces,
        batched_wxyzs=np.tile([1.0, 0.0, 0.0, 0.0], (batch_count, 1)).astype(
          np.float32
        ),
        batched_positions=np.zeros((batch_count, 3), dtype=np.float32),
        batched_colors=np.tile(color, (batch_count, 1)),
        batched_opacities=dynamic_opacities,
        visible=self._show_convex_hull,
        cast_shadow=False,
        receive_shadow=False,
        lod="off",
      )
      self._hull_per_world_groups.append(
        _PerWorldHullGroup(handle=handle, body_id=body_id, env_ids=env_ids)
      )
      # Also register in the upstream list so show_convex_hull.setter and
      # any other base-class consumer still see every dynamic hull handle.
      self._hull_dynamic_handles.append((handle, body_id))

  @override
  def _clear_hull_handles(self) -> None:
    super()._clear_hull_handles()
    self._hull_per_world_groups = []

  @override
  def _update_visualization_locked(
    self,
    body_xpos: np.ndarray,
    body_xmat: np.ndarray,
    mocap_pos: np.ndarray,
    mocap_quat: np.ndarray,
    env_idx: int,
    scene_offset: np.ndarray,
    mj_data: mujoco.MjData | None = None,
  ) -> None:
    if not self._use_per_world_mesh_groups:
      super()._update_visualization_locked(
        body_xpos, body_xmat, mocap_pos, mocap_quat, env_idx, scene_offset, mj_data
      )
      return

    self._last_body_xpos = body_xpos
    self._last_body_xmat = body_xmat
    self._last_mocap_pos = mocap_pos
    self._last_mocap_quat = mocap_quat
    self._last_env_idx = env_idx
    self._scene_offset = scene_offset
    if mj_data is not None:
      self._last_mj_data = mj_data

    self.fixed_bodies_frame.position = scene_offset
    slice_single = self.show_only_selected and self.num_envs > 1
    hidden_bodies: set[int] = set()
    if self._show_convex_hull and self._hull_hide_meshes:
      hidden_bodies = self._hull_mesh_bodies
    if (
      self._mjv_option.flags[mujoco.mjtVisFlag.mjVIS_AUTOCONNECT]
      and self._autoconnect_hide_meshes
    ):
      hidden_bodies |= set(range(self.mj_model.nbody))

    with self.server.atomic():
      body_xquat = vtf.SO3.from_matrix(body_xmat).wxyz
      for mg in self._mesh_groups:
        if isinstance(mg, _PerWorldMeshGroup):
          visible = 0 <= mg.group_id < 6 and self.geom_groups_visible[mg.group_id]
          if visible and any(body_id in hidden_bodies for body_id in mg.body_ids):
            visible = False
          if not visible:
            mg.handle.visible = False
            continue

          env_ids = mg.env_ids
          body_ids = mg.body_ids
          mocap_ids = mg.mocap_ids
          if slice_single:
            mask = env_ids == env_idx
            if not np.any(mask):
              mg.handle.visible = False
              continue
            env_ids = env_ids[mask]
            body_ids = body_ids[mask]
            if mocap_ids is not None:
              mocap_ids = mocap_ids[mask]
          if mocap_ids is not None:
            pos = mocap_pos[env_ids, mocap_ids] + scene_offset
            quat = mocap_quat[env_ids, mocap_ids]
          else:
            pos = body_xpos[env_ids, body_ids] + scene_offset
            quat = body_xquat[env_ids, body_ids]
          mg.handle.batched_positions = pos
          mg.handle.batched_wxyzs = quat
          mg.handle.visible = True
          continue

        if not mg.handle.visible:
          continue
        if mg.mocap_ids is not None:
          pos, quat = self._batched_transform_group(
            mocap_pos, mocap_quat, mg.mocap_ids, env_idx, scene_offset, slice_single
          )
        else:
          pos, quat = self._batched_transform_group(
            body_xpos, body_xquat, mg.body_ids, env_idx, scene_offset, slice_single
          )
        mg.handle.batched_positions = pos
        mg.handle.batched_wxyzs = quat

      for (body_id, _), handle in self.site_handles_by_group.items():
        if not handle.visible:
          continue
        pos, quat = self._batched_transform(
          body_xpos, body_xquat, body_id, env_idx, scene_offset, slice_single
        )
        handle.batched_positions = pos
        handle.batched_wxyzs = quat

      if self._show_convex_hull:
        for hg in self._hull_per_world_groups:
          env_ids = hg.env_ids
          body_id = hg.body_id
          if slice_single:
            mask = env_ids == env_idx
            if not np.any(mask):
              hg.handle.visible = False
              continue
            env_ids = env_ids[mask]
          pos = body_xpos[env_ids, body_id] + scene_offset
          quat = body_xquat[env_ids, body_id]
          hg.handle.batched_positions = pos
          hg.handle.batched_wxyzs = quat
          hg.handle.visible = True

      if self._any_decor_visible() and mj_data is not None:
        self._update_decor_from_mjvscene(mj_data, scene_offset)
      elif not self._any_decor_visible():
        self._clear_decor_handles()

      self.server.flush()

  # Refresh.

  @override
  def refresh_visualization(self) -> None:
    """Re-render, keeping needs_update set when debug viz is active."""
    super().refresh_visualization()
    self._sync_debug_visualizations(self._scene_offset)
    if self.debug_visualization_enabled:
      self.needs_update = True

  # GUI.

  @override
  def create_scene_gui(
    self,
    camera_distance: float = 3.0,
    camera_azimuth: float = 45.0,
    camera_elevation: float = 30.0,
    show_debug_viz_control: bool = True,
    debug_viz_extra_gui: Callable[[], None] | None = None,
  ) -> None:
    """Add standard GUI controls plus debug visualization section."""
    super().create_scene_gui(
      camera_distance=camera_distance,
      camera_azimuth=camera_azimuth,
      camera_elevation=camera_elevation,
    )

    if show_debug_viz_control:
      with self.server.gui.add_folder("Debug Viz"):
        cb_debug_vis = self.server.gui.add_checkbox(
          "Enabled",
          initial_value=self.debug_visualization_enabled,
          hint="Show debug arrows and ghost meshes.",
        )

        @cb_debug_vis.on_update
        def _(_) -> None:
          self.debug_visualization_enabled = cb_debug_vis.value
          if not self.debug_visualization_enabled:
            self.clear_debug_all()
          self.request_update()

        cb_show_all_envs = self.server.gui.add_checkbox(
          "All envs",
          initial_value=self.show_all_envs,
          hint="Show debug visualization for all environments.",
        )

        @cb_show_all_envs.on_update
        def _(_) -> None:
          self.show_all_envs = cb_show_all_envs.value
          if not self.show_all_envs:
            self.clear_debug_all()
          self.request_update()

        if debug_viz_extra_gui is not None:
          debug_viz_extra_gui()

  # DebugVisualizer ABC implementation.

  @override
  def add_arrow(
    self,
    start: np.ndarray | torch.Tensor,
    end: np.ndarray | torch.Tensor,
    color: tuple[float, float, float, float],
    width: float = 0.015,
    label: str | None = None,
  ) -> None:
    if not self.debug_visualization_enabled:
      return
    del label
    start, end = _to_numpy(start), _to_numpy(end)
    if np.linalg.norm(end - start) < 1e-6:
      return
    self._queued_arrows.append((start, end, color, width))

  @override
  def add_ghost_mesh(
    self,
    qpos: np.ndarray | torch.Tensor,
    model: mujoco.MjModel,
    mocap_pos: np.ndarray | torch.Tensor | None = None,
    mocap_quat: np.ndarray | torch.Tensor | None = None,
    alpha: float = 0.5,
    label: str | None = None,
  ) -> None:
    if not self.debug_visualization_enabled:
      return
    qpos = _to_numpy(qpos)
    mocap_pos = _to_numpy(mocap_pos) if mocap_pos is not None else None
    mocap_quat = _to_numpy(mocap_quat) if mocap_quat is not None else None
    self._queued_ghosts.append(
      (
        qpos.copy(),
        model,
        np.asarray(mocap_pos).copy() if mocap_pos is not None else None,
        np.asarray(mocap_quat).copy() if mocap_quat is not None else None,
        alpha,
        label or f"env_{self.env_idx}",
      )
    )

  @override
  def add_frame(
    self,
    position: np.ndarray | torch.Tensor,
    rotation_matrix: np.ndarray | torch.Tensor,
    scale: float = 0.3,
    label: str | None = None,
    axis_radius: float = 0.01,
    alpha: float = 1.0,
    axis_colors: (tuple[tuple[float, float, float], ...] | None) = None,
  ) -> None:
    if not self.debug_visualization_enabled:
      return
    del label
    position = _to_numpy(position)
    rotation_matrix = _to_numpy(rotation_matrix)
    colors = axis_colors or [(0.9, 0, 0), (0, 0.9, 0), (0, 0, 0.9)]
    for axis_idx in range(3):
      end = position + rotation_matrix[:, axis_idx] * scale
      rgb = colors[axis_idx]
      self.add_arrow(
        start=position,
        end=end,
        color=(rgb[0], rgb[1], rgb[2], alpha),
        width=axis_radius,
      )

  @override
  def add_sphere(
    self,
    center: np.ndarray | torch.Tensor,
    radius: float,
    color: tuple[float, float, float, float],
    label: str | None = None,
  ) -> None:
    if not self.debug_visualization_enabled:
      return
    del label
    self._queued_spheres.append((_to_numpy(center).copy(), radius, color))

  @override
  def add_cylinder(
    self,
    start: np.ndarray | torch.Tensor,
    end: np.ndarray | torch.Tensor,
    radius: float,
    color: tuple[float, float, float, float],
    label: str | None = None,
  ) -> None:
    if not self.debug_visualization_enabled:
      return
    del label
    start, end = _to_numpy(start), _to_numpy(end)
    self._queued_cylinders.append((start.copy(), end.copy(), radius, color))

  @override
  def add_ellipsoid(
    self,
    center: np.ndarray | torch.Tensor,
    size: np.ndarray | torch.Tensor,
    mat: np.ndarray | torch.Tensor,
    color: tuple[float, float, float, float],
    label: str | None = None,
  ) -> None:
    if not self.debug_visualization_enabled:
      return
    del label
    self._queued_ellipsoids.append(
      (
        np.asarray(_to_numpy(center), dtype=np.float32).copy(),
        np.asarray(_to_numpy(size), dtype=np.float32).copy(),
        np.asarray(_to_numpy(mat), dtype=np.float32).reshape(3, 3).copy(),
        color,
      )
    )

  @override
  def add_box(
    self,
    center: np.ndarray | torch.Tensor,
    size: np.ndarray | torch.Tensor,
    mat: np.ndarray | torch.Tensor,
    color: tuple[float, float, float, float],
    label: str | None = None,
  ) -> None:
    if not self.debug_visualization_enabled:
      return
    del label
    self._queued_boxes.append(
      (
        np.asarray(_to_numpy(center), dtype=np.float32).copy(),
        np.asarray(_to_numpy(size), dtype=np.float32).copy(),
        np.asarray(_to_numpy(mat), dtype=np.float32).reshape(3, 3).copy(),
        color,
      )
    )

  @override
  def clear(self) -> None:
    """Clear all debug visualization queues."""
    self._queued_arrows.clear()
    self._queued_spheres.clear()
    self._queued_cylinders.clear()
    self._queued_ellipsoids.clear()
    self._queued_boxes.clear()
    self._queued_ghosts.clear()

  def clear_debug_all(self) -> None:
    """Clear all debug visualizations including handles."""
    self.clear()
    for prim in self._all_primitives:
      prim.remove()
    for handle in self._ghost_handles.values():
      handle.visible = False

  # Debug sync.

  def _sync_debug_visualizations(self, scene_offset: np.ndarray) -> None:
    if not self.debug_visualization_enabled:
      return
    self._scene_offset = scene_offset
    self._sync_arrows()
    self._sync_simple_primitives()
    self._sync_ghosts()

  def _sync_arrows(self) -> None:
    if not self._queued_arrows:
      self._arrow_shafts.remove()
      self._arrow_heads.remove()
      return

    n = len(self._queued_arrows)
    shaft_pos = np.zeros((n, 3), dtype=np.float32)
    shaft_wxyz = np.zeros((n, 4), dtype=np.float32)
    shaft_scale = np.zeros((n, 3), dtype=np.float32)
    shaft_col = np.zeros((n, 3), dtype=np.uint8)
    head_pos = np.zeros((n, 3), dtype=np.float32)
    head_wxyz = np.zeros((n, 4), dtype=np.float32)
    head_scale = np.zeros((n, 3), dtype=np.float32)
    head_col = np.zeros((n, 3), dtype=np.uint8)
    opacities = np.empty(n, dtype=np.float32)

    for i, (start, end, color, width) in enumerate(self._queued_arrows):
      s = start + self._scene_offset
      e = end + self._scene_offset
      d = e - s
      length = np.linalg.norm(d)
      d = d / length
      q = _rotation_quat(_Z_AXIS, d)
      c = _color_uint8(color)

      shaft_len = 0.8 * length
      shaft_pos[i] = s
      shaft_wxyz[i] = q
      shaft_scale[i] = [width, width, shaft_len]
      shaft_col[i] = c

      head_pos[i] = s + d * shaft_len
      head_wxyz[i] = q
      head_scale[i] = [width, width, 0.2 * length]
      head_col[i] = c
      opacities[i] = color[3]

    self._arrow_shafts.sync(
      self.server,
      self.env_idx,
      shaft_pos,
      shaft_wxyz,
      shaft_scale,
      shaft_col,
      opacities=opacities,
    )
    self._arrow_heads.sync(
      self.server,
      self.env_idx,
      head_pos,
      head_wxyz,
      head_scale,
      head_col,
      opacities=opacities,
    )

  def _sync_simple_primitives(self) -> None:
    self._sync_spheres()
    self._sync_cylinders()
    self._sync_ellipsoids()
    self._sync_boxes()

  def _sync_spheres(self) -> None:
    if not self._queued_spheres:
      self._spheres.remove()
      return
    n = len(self._queued_spheres)
    positions = np.zeros((n, 3), dtype=np.float32)
    wxyzs = np.tile(_IDENTITY_QUAT, (n, 1)).astype(np.float32)
    scales = np.zeros((n, 3), dtype=np.float32)
    colors = np.zeros((n, 3), dtype=np.uint8)
    opacities = np.empty(n, dtype=np.float32)
    for i, (center, radius, color) in enumerate(self._queued_spheres):
      positions[i] = center + self._scene_offset
      scales[i] = radius
      colors[i] = _color_uint8(color)
      opacities[i] = color[3]
    self._spheres.sync(
      self.server,
      self.env_idx,
      positions,
      wxyzs,
      scales,
      colors,
      opacities=opacities,
    )

  def _sync_cylinders(self) -> None:
    if not self._queued_cylinders:
      self._cylinders.remove()
      return
    n = len(self._queued_cylinders)
    positions = np.zeros((n, 3), dtype=np.float32)
    wxyzs = np.zeros((n, 4), dtype=np.float32)
    scales = np.zeros((n, 3), dtype=np.float32)
    colors = np.zeros((n, 3), dtype=np.uint8)
    opacities = np.empty(n, dtype=np.float32)
    for i, (start, end, radius, color) in enumerate(self._queued_cylinders):
      s = start + self._scene_offset
      e = end + self._scene_offset
      d = e - s
      length = np.linalg.norm(d)
      if length < 1e-6:
        positions[i] = s
        wxyzs[i] = _IDENTITY_QUAT
      else:
        positions[i] = (s + e) / 2
        wxyzs[i] = _rotation_quat(_Z_AXIS, d / length)
        scales[i] = [radius, radius, length]
      colors[i] = _color_uint8(color)
      opacities[i] = color[3]
    self._cylinders.sync(
      self.server,
      self.env_idx,
      positions,
      wxyzs,
      scales,
      colors,
      opacities=opacities,
    )

  def _sync_ellipsoids(self) -> None:
    if not self._queued_ellipsoids:
      self._ellipsoids.remove()
      return
    n = len(self._queued_ellipsoids)
    positions = np.zeros((n, 3), dtype=np.float32)
    wxyzs = np.zeros((n, 4), dtype=np.float32)
    scales = np.zeros((n, 3), dtype=np.float32)
    colors = np.zeros((n, 3), dtype=np.uint8)
    opacities = np.empty(n, dtype=np.float32)
    for i, (center, size, mat, color) in enumerate(self._queued_ellipsoids):
      positions[i] = center + self._scene_offset
      wxyzs[i] = vtf.SO3.from_matrix(mat).wxyz
      scales[i] = size
      colors[i] = _color_uint8(color)
      opacities[i] = color[3]
    self._ellipsoids.sync(
      self.server,
      self.env_idx,
      positions,
      wxyzs,
      scales,
      colors,
      opacities=opacities,
    )

  def _sync_boxes(self) -> None:
    if not self._queued_boxes:
      self._boxes.remove()
      return
    n = len(self._queued_boxes)
    positions = np.zeros((n, 3), dtype=np.float32)
    wxyzs = np.zeros((n, 4), dtype=np.float32)
    scales = np.zeros((n, 3), dtype=np.float32)
    colors = np.zeros((n, 3), dtype=np.uint8)
    opacities = np.empty(n, dtype=np.float32)
    for i, (center, size, mat, color) in enumerate(self._queued_boxes):
      positions[i] = center + self._scene_offset
      wxyzs[i] = vtf.SO3.from_matrix(mat).wxyz
      scales[i] = size
      colors[i] = _color_uint8(color)
      opacities[i] = color[3]
    self._boxes.sync(
      self.server,
      self.env_idx,
      positions,
      wxyzs,
      scales,
      colors,
      opacities=opacities,
    )

  def _sync_ghosts(self) -> None:
    """Render queued ghosts as one batched handle per (model, body)."""
    if not self._queued_ghosts:
      for handle in self._ghost_handles.values():
        handle.visible = False
      return

    # Prune cached meshes for models that have been garbage-collected.
    dead_model_ids = [
      mid for mid, ref in self._ghost_model_refs.items() if ref() is None
    ]
    for mid in dead_model_ids:
      self._ghost_model_refs.pop(mid, None)
      self._ghost_meshes.pop(mid, None)

    body_data: dict[
      tuple[int, int],
      list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    ] = {}
    rebuilt_keys: set[tuple[int, int]] = set()
    seen_models: set[int] = set()

    for qpos, model, mocap_pos, mocap_quat, alpha, _label in self._queued_ghosts:
      model_id = id(model)
      if model_id not in seen_models:
        seen_models.add(model_id)
        prev_ref = self._ghost_model_refs.get(model_id)
        if prev_ref is not None and prev_ref() is not model:
          # Address was reused after GC of an earlier MjModel: drop stale state.
          self._ghost_meshes.pop(model_id, None)
          for stale_key in [k for k in self._ghost_handles if k[0] == model_id]:
            self._ghost_handles.pop(stale_key).remove()
        self._ghost_model_refs[model_id] = weakref.ref(model)

      # Forward kinematics on the visualization-only MjData.
      self._viz_data.qpos[:] = qpos
      if mocap_pos is not None and model.nmocap > 0:
        if mocap_pos.ndim == 1:
          self._viz_data.mocap_pos[0] = mocap_pos
        else:
          self._viz_data.mocap_pos[:] = mocap_pos
      if mocap_quat is not None and model.nmocap > 0:
        if mocap_quat.ndim == 1:
          self._viz_data.mocap_quat[0] = mocap_quat
        else:
          self._viz_data.mocap_quat[:] = mocap_quat
      mujoco.mj_forward(model, self._viz_data)

      # Group visible ghost geoms by body.
      body_geoms: dict[int, list[int]] = {}
      for gi in range(model.ngeom):
        if model.geom_rgba[gi, 3] == 0:
          continue
        bid = model.geom_bodyid[gi]
        if model.body_dofnum[bid] == 0 and model.body_parentid[bid] == 0:
          continue
        body_geoms.setdefault(bid, []).append(gi)

      for bid, bid_geom_ids in body_geoms.items():
        key = (model_id, bid)
        body_data.setdefault(key, []).append(
          (
            (self._viz_data.xpos[bid] + self._scene_offset).astype(np.float32),
            self._viz_data.xquat[bid].astype(np.float32),
            (model.geom_rgba[bid_geom_ids[0]][:3] * 255).astype(np.uint8),
            float(alpha),
          )
        )

        # Cache combined mesh per (model, body), invalidating if geometry changed.
        fp = _ghost_body_geom_fingerprint(model, bid_geom_ids)
        by_model = self._ghost_meshes.setdefault(model_id, {})
        cached = by_model.get(bid)
        if cached is None or cached[0] != fp:
          meshes = []
          for gid in bid_geom_ids:
            mesh = _create_geom_mesh(model, gid)
            if mesh is not None:
              T = np.eye(4)
              T[:3, :3] = vtf.SO3(model.geom_quat[gid]).as_matrix()
              T[:3, 3] = model.geom_pos[gid]
              mesh.apply_transform(T)
              meshes.append(mesh)
          if meshes:
            by_model[bid] = (
              fp,
              meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes),
            )
            rebuilt_keys.add(key)
          else:
            by_model.pop(bid, None)

    # Remove stale handles.
    for key in set(self._ghost_handles) - set(body_data):
      self._ghost_handles.pop(key).remove()

    # Create or update handles.
    for key, transforms in body_data.items():
      model_id, bid = key
      cached = self._ghost_meshes.get(model_id, {}).get(bid)
      if cached is None:
        continue
      mesh = cached[1]

      positions = np.array([t[0] for t in transforms], dtype=np.float32)
      wxyzs = np.array([t[1] for t in transforms], dtype=np.float32)
      colors = np.array([t[2] for t in transforms], dtype=np.uint8)
      opacities = np.array([t[3] for t in transforms], dtype=np.float32)

      existing = self._ghost_handles.get(key)
      needs_recreation = (
        existing is None
        or key in rebuilt_keys
        or len(positions) != len(existing.batched_positions)
      )
      if needs_recreation:
        if existing is not None:
          existing.remove()
        self._ghost_handles[key] = self.server.scene.add_batched_meshes_simple(
          f"/debug/ghosts/body_{bid}_{model_id}",
          mesh.vertices,
          mesh.faces,
          batched_wxyzs=wxyzs,
          batched_positions=positions,
          batched_colors=colors,
          batched_opacities=opacities,
          cast_shadow=False,
          receive_shadow=False,
        )
      else:
        assert existing is not None
        existing.batched_positions = positions
        existing.batched_wxyzs = wxyzs
        existing.batched_colors = colors
        existing.batched_opacities = opacities
        existing.visible = True


def _ghost_body_geom_fingerprint(
  model: mujoco.MjModel, geom_ids: list[int]
) -> tuple[object, ...]:
  return tuple(
    (
      int(model.geom_type[gid]),
      int(model.geom_dataid[gid]),
      model.geom_size[gid].tobytes(),
      model.geom_pos[gid].tobytes(),
      model.geom_quat[gid].tobytes(),
    )
    for gid in geom_ids
  )


# Helpers.


def _create_geom_mesh(mj_model: mujoco.MjModel, geom_id: int) -> trimesh.Trimesh | None:
  if mj_model.geom_type[geom_id] == mjtGeom.mjGEOM_MESH:
    return mujoco_mesh_to_trimesh(mj_model, geom_id)
  return create_primitive_mesh(mj_model, geom_id)
