"""Shared private engine for domain randomization."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity, EntityIndexing
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sim.sim_data import TorchArray
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from ._types import (
  Distribution,
  Operation,
  resolve_distribution,
  resolve_operation,
)
from ._types import (
  abs as abs_op,
)
from ._types import (
  add as add_op,
)
from ._types import (
  gaussian as gaussian_dist,
)
from ._types import (
  log_uniform as log_uniform_dist,
)
from ._types import (
  scale as scale_op,
)
from ._types import (
  uniform as uniform_dist,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

Ranges = (
  tuple[float, float] | dict[int, tuple[float, float]] | dict[str, tuple[float, float]]
)

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# Mapping from entity_type to (names_attr, ids_attr) on Entity / SceneEntityCfg.
_ENTITY_CFG_ATTRS: dict[str, tuple[str, str]] = {
  "dof": ("joint_names", "joint_ids"),
  "joint": ("joint_names", "joint_ids"),
  "body": ("body_names", "body_ids"),
  "geom": ("geom_names", "geom_ids"),
  "site": ("site_names", "site_ids"),
  "actuator": ("actuator_names", "actuator_ids"),
  "tendon": ("tendon_names", "tendon_ids"),
  "camera": ("camera_names", "camera_ids"),
  "light": ("light_names", "light_ids"),
  "material": ("material_names", "material_ids"),
  "texture": ("texture_names", "texture_ids"),
  "pair": ("pair_names", "pair_ids"),
}

_ENTITY_NAMES_ATTR: dict[str, str] = {
  k: names_attr for k, (names_attr, _) in _ENTITY_CFG_ATTRS.items()
}

# Private engine.


def _normalize_env_ids(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None
) -> torch.Tensor | None:
  """Keep ``env_ids=None`` as a sentinel for all envs to avoid arange/meshgrid."""
  if env_ids is None:
    return None
  return env_ids.to(env.device, dtype=torch.int)


def _indexing_table(
  indexing: EntityIndexing, entity_type: str, use_address: bool
) -> torch.Tensor:
  match entity_type:
    case "dof":
      return indexing.joint_v_adr
    case "joint" if use_address:
      return indexing.joint_q_adr
    case "joint":
      return indexing.joint_ids
    case "body":
      return indexing.body_ids
    case "geom":
      return indexing.geom_ids
    case "site":
      return indexing.site_ids
    case "actuator":
      assert indexing.ctrl_ids is not None
      return indexing.ctrl_ids
    case "tendon":
      return indexing.tendon_ids
    case "camera":
      return indexing.cam_ids
    case "light":
      return indexing.light_ids
    case "material":
      return indexing.mat_ids
    case "texture":
      return indexing.tex_ids
    case "pair":
      return indexing.pair_ids
    case _:
      raise ValueError(f"Unknown entity type: {entity_type}")


def _resolve_entity_selector(
  indexing: EntityIndexing,
  asset_cfg: SceneEntityCfg,
  entity_type: str,
  use_address: bool,
) -> tuple[slice | torch.Tensor, torch.Tensor]:
  """Return ``(selector, written_indices)`` in model-field index space."""
  table = _indexing_table(indexing, entity_type, use_address)
  raw_ids = getattr(asset_cfg, _ENTITY_CFG_ATTRS[entity_type][1])
  if isinstance(raw_ids, slice):
    if raw_ids == slice(None):
      return slice(None), table
    written = table[raw_ids]
  elif isinstance(raw_ids, torch.Tensor):
    if raw_ids.numel() == 0:
      return slice(0, 0), table[:0]
    written = table.index_select(0, raw_ids.to(device=table.device, dtype=torch.long))
  else:
    idx_list = [int(i) for i in raw_ids]
    if not idx_list:
      return slice(0, 0), table[:0]
    written = table[idx_list]
  return written.to(torch.long), written


def _get_entity_indices(
  indexing: EntityIndexing,
  asset_cfg: SceneEntityCfg,
  entity_type: str,
  use_address: bool,
) -> torch.Tensor:
  return _resolve_entity_selector(indexing, asset_cfg, entity_type, use_address)[1]


def _selector_num_entities(selector: slice | torch.Tensor, total_entities: int) -> int:
  if isinstance(selector, slice):
    return len(range(*selector.indices(total_entities)))
  return int(selector.numel())


def _slice_field(
  tensor: torch.Tensor,
  env_ids: torch.Tensor | None,
  selector: slice | torch.Tensor,
) -> torch.Tensor:
  """Read ``(env_ids, selector)`` slice without allocating a 2-D meshgrid."""
  result: object
  if env_ids is None:
    if isinstance(selector, slice):
      result = tensor if selector == slice(None) else tensor[:, selector]
    else:
      result = tensor.index_select(1, selector)
  elif isinstance(selector, slice):
    result = tensor[env_ids] if selector == slice(None) else tensor[env_ids, selector]
  else:
    result = tensor.index_select(0, env_ids).index_select(1, selector)
  return (
    result._tensor if isinstance(result, TorchArray) else cast(torch.Tensor, result)
  )


def _write_field(
  model_field: torch.Tensor,
  env_ids: torch.Tensor | None,
  selector: slice | torch.Tensor,
  value: torch.Tensor,
  axis: int | None = None,
) -> None:
  """Write ``(env_ids, selector)`` slice without allocating a 2-D meshgrid."""
  if env_ids is None:
    if axis is None:
      model_field[:, selector] = value
    else:
      model_field[:, selector, axis] = value
    return
  if isinstance(selector, slice):
    if axis is None:
      model_field[env_ids, selector] = value
    else:
      model_field[env_ids, selector, axis] = value
    return
  env_col = env_ids[:, None]
  ent_row = selector[None, :]
  if axis is None:
    model_field[env_col, ent_row] = value
  else:
    model_field[env_col, ent_row, axis] = value


def _sample_axis(
  distribution: Distribution,
  bounds: tuple[float, float],
  shape: tuple[int, ...],
  device: str,
  dtype: torch.dtype,
) -> torch.Tensor:
  """Sample a single axis without per-call H2D bound tensors for built-in dists."""
  lower, upper = bounds
  if distribution is uniform_dist:
    return torch.empty(shape, device=device, dtype=dtype).uniform_(lower, upper)
  if distribution is log_uniform_dist:
    return (
      torch.empty(shape, device=device, dtype=dtype)
      .uniform_(math.log(lower), math.log(upper))
      .exp_()
    )
  if distribution is gaussian_dist:
    return torch.randn(shape, device=device, dtype=dtype).mul_(upper).add_(lower)
  lower_bound = torch.tensor([lower], device=device)
  upper_bound = torch.tensor([upper], device=device)
  return distribution.sample(lower_bound, upper_bound, shape, device)


def _randomize_model_field_indices(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  model_field: torch.Tensor,
  field: str,
  *,
  selector: slice | torch.Tensor,
  narrowed_ranges: tuple[float, float] | dict[int, tuple[float, float]],
  distribution: Distribution,
  operation: Operation,
  axes: list[int] | None,
  shared_random: bool,
  default_axes: list[int] | None,
  valid_axes: list[int] | None,
) -> None:
  target_axes = _determine_target_axes(
    model_field, axes, narrowed_ranges, default_axes, valid_axes
  )
  axis_ranges = _prepare_axis_ranges(narrowed_ranges, target_axes, field)

  n_envs = model_field.shape[0] if env_ids is None else int(env_ids.numel())
  n_entities = _selector_num_entities(selector, model_field.shape[1])
  is_multi_axis = model_field.ndim > 2
  device = model_field.device.type if env.device == "cuda" else env.device
  dtype = model_field.dtype

  # Fast path for built-in operations: only read/write targeted axes and skip
  # allocating full-field identity tensors or gathering unread fields for ``abs``.
  if operation is abs_op or operation is scale_op or operation is add_op:
    base_values = (
      None
      if operation is abs_op
      else _select_default_values(env, field, env_ids, selector)
    )
    sample_shape = (n_envs, 1) if shared_random else (n_envs, n_entities)
    for axis in target_axes:
      rand_vals = _sample_axis(
        distribution, axis_ranges[axis], sample_shape, device, dtype
      )
      if operation is abs_op:
        val = rand_vals
      else:
        assert base_values is not None
        base_axis = base_values[..., axis] if is_multi_axis else base_values
        val = base_axis * rand_vals if operation is scale_op else base_axis + rand_vals
      _write_field(model_field, env_ids, selector, val, axis if is_multi_axis else None)
    return

  # Generic path for user-defined custom Operation instances.
  indexed_data = _slice_field(model_field, env_ids, selector)
  if operation.uses_defaults:
    base_values = _select_default_values(env, field, env_ids, selector)
  else:
    base_values = indexed_data

  if shared_random:
    single_entity_values = base_values[:, :1]
    random_values = _generate_random_values(
      distribution,
      axis_ranges,
      single_entity_values,
      target_axes,
      device,
      operation,
    )
    random_values = random_values.expand_as(base_values)
  else:
    random_values = _generate_random_values(
      distribution,
      axis_ranges,
      base_values,
      target_axes,
      device,
      operation,
    )

  combined = operation.combine(base_values, random_values)

  if is_multi_axis:
    for axis in target_axes:
      _write_field(model_field, env_ids, selector, combined[..., axis], axis)
  else:
    _write_field(model_field, env_ids, selector, combined)


def _randomize_model_field(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  field: str,
  *,
  entity_type: str,
  ranges: Ranges,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  axes: list[int] | None = None,
  shared_random: bool = False,
  default_axes: list[int] | None = None,
  valid_axes: list[int] | None = None,
  use_address: bool = False,
) -> torch.Tensor:
  """Core randomization engine for model fields. Returns the written entity indices."""
  resolved_op = resolve_operation(operation)
  resolved_dist = resolve_distribution(distribution)

  # Handle string-keyed ranges: resolve each pattern within asset_cfg's selection.
  if isinstance(ranges, dict) and ranges and isinstance(next(iter(ranges)), str):
    return _randomize_with_string_ranges(
      env,
      env_ids,
      field,
      entity_type=entity_type,
      ranges=ranges,  # ty: ignore[invalid-argument-type]
      distribution=resolved_dist,
      operation=resolved_op,
      asset_cfg=asset_cfg,
      axes=axes,
      shared_random=shared_random,
      default_axes=default_axes,
      valid_axes=valid_axes,
      use_address=use_address,
    )

  narrowed_ranges = cast(tuple[float, float] | dict[int, tuple[float, float]], ranges)
  asset = env.scene[asset_cfg.name]
  env_ids_dev = _normalize_env_ids(env, env_ids)
  selector, entity_indices = _resolve_entity_selector(
    asset.indexing, asset_cfg, entity_type, use_address
  )
  model_field = getattr(env.sim.model, field)

  _randomize_model_field_indices(
    env,
    env_ids_dev,
    model_field,
    field,
    selector=selector,
    narrowed_ranges=narrowed_ranges,
    distribution=resolved_dist,
    operation=resolved_op,
    axes=axes,
    shared_random=shared_random,
    default_axes=default_axes,
    valid_axes=valid_axes,
  )
  return entity_indices


def _randomize_with_string_ranges(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  field: str,
  *,
  entity_type: str,
  ranges: dict[str, tuple[float, float]],
  distribution: Distribution | str,
  operation: Operation | str,
  asset_cfg: SceneEntityCfg,
  axes: list[int] | None,
  shared_random: bool,
  default_axes: list[int] | None,
  valid_axes: list[int] | None,
  use_address: bool,
) -> torch.Tensor:
  """Resolve string-keyed ranges within ``asset_cfg``'s selected subset."""
  asset: Entity = env.scene[asset_cfg.name]
  names_attr, ids_attr = _ENTITY_CFG_ATTRS[entity_type]
  all_names = list(getattr(asset, names_attr))

  # Restrict candidate names to the subset selected by ``asset_cfg``.
  raw_ids = getattr(asset_cfg, ids_attr)
  if isinstance(raw_ids, slice):
    candidate_ids = list(range(len(all_names)))[raw_ids]
  else:
    candidate_ids = [int(i) for i in raw_ids]
  candidate_names = [all_names[i] for i in candidate_ids]

  resolved_op = resolve_operation(operation)
  resolved_dist = resolve_distribution(distribution)
  env_ids_dev = _normalize_env_ids(env, env_ids)
  model_field = getattr(env.sim.model, field)
  table = _indexing_table(asset.indexing, entity_type, use_address)

  written: list[torch.Tensor] = []
  for pattern, range_val in ranges.items():
    matched_ids = [i for i in candidate_ids if re.fullmatch(pattern, all_names[i])]
    if not matched_ids:
      raise ValueError(
        f"Pattern '{pattern}' matched no {entity_type} names in "
        f"entity '{asset_cfg.name}'. Available: {candidate_names}"
      )
    written_indices = table[matched_ids]
    selector: slice | torch.Tensor = written_indices.to(torch.long)
    _randomize_model_field_indices(
      env,
      env_ids_dev,
      model_field,
      field,
      selector=selector,
      narrowed_ranges=range_val,
      distribution=resolved_dist,
      operation=resolved_op,
      axes=axes,
      shared_random=shared_random,
      default_axes=default_axes,
      valid_axes=valid_axes,
    )
    written.append(written_indices)
  return written[0] if len(written) == 1 else torch.cat(written)


def _determine_target_axes(
  model_field: torch.Tensor,
  axes: list[int] | None,
  ranges: Ranges,
  default_axes: list[int] | None,
  valid_axes: list[int] | None,
) -> list[int]:
  """Determine which axes to randomize."""
  field_ndim = len(model_field.shape) - 1

  if axes is not None:
    target_axes = axes
  elif isinstance(ranges, dict) and ranges and isinstance(next(iter(ranges)), int):
    target_axes = [k for k in ranges if isinstance(k, int)]
  elif default_axes is not None:
    target_axes = default_axes
  else:
    if field_ndim > 1:
      target_axes = list(range(model_field.shape[-1]))
    else:
      target_axes = [0]

  if valid_axes is not None:
    invalid_axes = set(target_axes) - set(valid_axes)
    if invalid_axes:
      raise ValueError(
        f"Invalid axes {invalid_axes} for field. Valid axes: {valid_axes}"
      )

  return target_axes


def _prepare_axis_ranges(
  ranges: tuple[float, float] | dict[int, tuple[float, float]],
  target_axes: list[int],
  field: str,
) -> dict[int, tuple[float, float]]:
  """Convert ranges to a consistent dictionary format."""
  if isinstance(ranges, tuple):
    return {axis: ranges for axis in target_axes}
  missing_axes = set(target_axes) - set(ranges.keys())
  if missing_axes:
    raise ValueError(
      f"Missing ranges for axes {missing_axes} in field '{field}'. "
      f"Required axes: {target_axes}"
    )
  return {axis: ranges[axis] for axis in target_axes}


def _generate_random_values(
  distribution: Distribution,
  axis_ranges: dict[int, tuple[float, float]],
  indexed_data: torch.Tensor,
  target_axes: list[int],
  device: str,
  operation: Operation,
) -> torch.Tensor:
  """Generate random values for the specified axes."""
  result = operation.initialize(indexed_data)
  is_multi_axis = indexed_data.ndim > 2
  dtype = indexed_data.dtype

  for axis in target_axes:
    shape = (*indexed_data.shape[:-1], 1) if is_multi_axis else indexed_data.shape
    random_vals = _sample_axis(distribution, axis_ranges[axis], shape, device, dtype)

    if is_multi_axis:
      result[..., axis] = random_vals.squeeze(-1)
    else:
      result = random_vals

  return result


# Categorical engine.


def _randomize_categorical_field(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  field: str,
  *,
  entity_type: str,
  pool: torch.Tensor,
  asset_cfg: SceneEntityCfg,
  shared_random: bool = False,
  axis: int | None = None,
) -> None:
  """Core engine for categorical fields: assign each entry a value from ``pool``."""
  asset = env.scene[asset_cfg.name]
  env_ids_dev = _normalize_env_ids(env, env_ids)
  selector, _ = _resolve_entity_selector(asset.indexing, asset_cfg, entity_type, False)

  model_field = getattr(env.sim.model, field)
  n_envs = model_field.shape[0] if env_ids_dev is None else int(env_ids_dev.numel())
  n_entities = _selector_num_entities(selector, model_field.shape[1])
  sample_shape = (n_envs, 1) if shared_random else (n_envs, n_entities)
  pick = torch.randint(0, int(pool.numel()), sample_shape, device=env.device)
  _write_field(model_field, env_ids_dev, selector, pool[pick], axis=axis)


# Quaternion helpers.


def _sample_angle(
  distribution: Distribution | str,
  range_: tuple[float, float],
  shape: tuple[int, ...],
  device: str,
) -> torch.Tensor:
  dist = resolve_distribution(distribution)
  return _sample_axis(dist, range_, shape, device, torch.float32)


def _randomize_quat_field(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  field: str,
  *,
  entity_type: str,
  roll_range: tuple[float, float],
  pitch_range: tuple[float, float],
  yaw_range: tuple[float, float],
  distribution: Distribution | str,
  asset_cfg: SceneEntityCfg,
) -> None:
  """Core implementation for quaternion randomization via RPY composition.

  Composes a sampled RPY perturbation with the default quaternion to
  produce a valid unit quaternion. Axes with range ``(0.0, 0.0)`` sample
  zero and leave that rotation component unchanged.
  """
  asset = env.scene[asset_cfg.name]
  env_ids_dev = _normalize_env_ids(env, env_ids)
  selector, _ = _resolve_entity_selector(asset.indexing, asset_cfg, entity_type, False)

  model_field = getattr(env.sim.model, field)
  n_envs = model_field.shape[0] if env_ids_dev is None else int(env_ids_dev.numel())
  n_entities = _selector_num_entities(selector, model_field.shape[1])
  shape = (n_envs, n_entities)
  device = model_field.device.type if env.device == "cuda" else env.device

  roll = _sample_angle(distribution, roll_range, shape, device)
  pitch = _sample_angle(distribution, pitch_range, shape, device)
  yaw = _sample_angle(distribution, yaw_range, shape, device)

  q_perturb = quat_from_euler_xyz(roll, pitch, yaw)
  q_default_exp = _select_default_values(env, field, env_ids_dev, selector)
  q_new = quat_mul(q_perturb, q_default_exp)  # (n_envs, n_entities, 4)
  _write_field(model_field, env_ids_dev, selector, q_new)


def _select_default_values(
  env,
  field: str,
  env_ids: torch.Tensor | None,
  entity_indices: slice | torch.Tensor,
) -> torch.Tensor:
  """Return default model values indexed as ``(env, entity, ...)``.

  Standard model defaults are stored as ``(nentity, ...)`` and are shared by
  every env. Per-world mesh compilation snapshots variant-dependent defaults as
  ``(nworld, nentity, ...)`` so downstream DR must preserve each world's variant
  baseline instead of indexing the first dimension as entities.
  """
  default_field = env.sim.get_default_field(field)
  if field in env.sim.per_world_default_fields:
    assert default_field.shape[0] == env.num_envs, (
      f"Field '{field}' is registered as per-world but its default has "
      f"shape {tuple(default_field.shape)}; expected leading dim "
      f"{env.num_envs}."
    )
    return _slice_field(default_field, env_ids, entity_indices)

  if isinstance(entity_indices, slice):
    values = (
      default_field.unsqueeze(0)
      if entity_indices == slice(None)
      else default_field[entity_indices].unsqueeze(0)
    )
  else:
    values = default_field.index_select(0, entity_indices).unsqueeze(0)
  n_envs = env.num_envs if env_ids is None else int(env_ids.numel())
  return values.expand((n_envs,) + values.shape[1:])
