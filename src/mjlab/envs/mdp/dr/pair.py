"""Domain randomization functions for geom pair fields."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ._core import _DEFAULT_ASSET_CFG, Ranges, _randomize_model_field
from ._types import Distribution, Operation

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _effective_axes(
  axes: list[int] | None,
  ranges: Ranges,
  default_axes: list[int],
) -> set[int]:
  """Determine which friction axes are randomized by ``pair_friction``."""
  if axes is not None:
    return set(axes)
  if isinstance(ranges, dict) and ranges:
    if isinstance(next(iter(ranges)), int):
      return {k for k in ranges if isinstance(k, int)}
    result: set[int] = set()
    for val in ranges.values():
      if isinstance(val, dict) and val:
        result.update(k for k in val if isinstance(k, int))
      else:
        result.update(default_axes)
    return result
  return set(default_axes)


@requires_model_fields("pair_friction")
def pair_friction(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
  isotropic: bool = False,
) -> None:
  """Randomize geom-pair friction overrides.

  Pair friction has 5 components: ``[tangent1, tangent2, spin, roll1, roll2]``.
  Default axis is 0 (tangent1 only). Axis 0 requires ``condim >= 3``
  (the default); axes 1 and 2 require ``condim >= 4``; axes 3 and 4
  require ``condim = 6``.

  When ``isotropic=True``, tangent directions are mirrored after sampling
  (axis 1 is set equal to axis 0, or axis 0 to axis 1 if only axis 1 is
  targeted). If roll axes 3 or 4 are targeted, roll directions are likewise
  mirrored (axis 4 is set equal to axis 3, or axis 3 to axis 4 if only axis 4
  is targeted). This matches MuJoCo's standard geom friction convention where
  both tangent directions and both roll directions share one coefficient.

  Args:
    env: The environment instance.
    env_ids: Environment indices to randomize. ``None`` means all.
    ranges: Value range(s) for sampling.
    asset_cfg: Entity and pair selection.
    distribution: Sampling distribution.
    operation: How to combine sampled values with the base.
    axes: Which friction components to randomize. Defaults to ``[0]`` (tangent1).
    shared_random: If ``True``, all selected pairs receive the same sampled value per
      environment.
    isotropic: If ``True``, mirror tangent and roll axes after sampling whenever
      a tangent (0 or 1) or roll (3 or 4) axis is targeted. Use this to maintain
      isotropic friction, matching MuJoCo's geom friction convention.
  """
  pair_indices = _randomize_model_field(
    env,
    env_ids,
    "pair_friction",
    entity_type="pair",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    default_axes=[0],
    valid_axes=[0, 1, 2, 3, 4],
  )

  if isotropic:
    _env_ids = (
      torch.arange(env.num_envs, device=env.device, dtype=torch.int)
      if env_ids is None
      else env_ids.to(env.device, dtype=torch.int)
    )
    env_grid, pair_grid = torch.meshgrid(_env_ids, pair_indices, indexing="ij")
    pf = env.sim.model.pair_friction
    effective_axes = _effective_axes(axes, ranges, default_axes=[0])
    if 0 in effective_axes:
      pf[env_grid, pair_grid, 1] = pf[env_grid, pair_grid, 0]
    elif 1 in effective_axes:
      pf[env_grid, pair_grid, 0] = pf[env_grid, pair_grid, 1]
    if 3 in effective_axes:
      pf[env_grid, pair_grid, 4] = pf[env_grid, pair_grid, 3]
    elif 4 in effective_axes:
      pf[env_grid, pair_grid, 3] = pf[env_grid, pair_grid, 4]
