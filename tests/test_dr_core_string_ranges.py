"""Tests for dr._core subset filtering, string-keyed ranges, and empty partial resets."""

from __future__ import annotations

import mujoco
import pytest
import torch
from conftest import get_test_device

from mjlab.entity import EntityCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.dr._types import Distribution, Operation
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim.sim import Simulation, SimulationCfg

pytestmark = pytest.mark.filterwarnings(
  "ignore:Use of index_put_ on expanded tensors is deprecated:UserWarning"
)

DR_XML = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint name="free_joint"/>
      <geom name="base_geom" type="box" size="0.1 0.1 0.1" mass="1.0"
        friction="0.5 0.01 0.005"/>
      <body name="leg_a" pos="0.2 0 0">
        <joint name="alpha_joint" type="hinge" axis="0 0 1" range="0 1.57"/>
        <geom name="alpha_geom" type="box" size="0.05 0.05 0.05" mass="0.1"
          friction="0.5 0.01 0.005"/>
      </body>
      <body name="leg_b" pos="-0.2 0 0">
        <joint name="beta_joint" type="hinge" axis="0 0 1" range="0 1.57"/>
        <geom name="beta_geom" type="box" size="0.05 0.05 0.05" mass="0.1"
          friction="0.5 0.01 0.005"/>
      </body>
      <body name="leg_c" pos="0 0.2 0">
        <joint name="alpha_hinge" type="hinge" axis="1 0 0" range="-1.57 1.57"/>
        <geom name="gamma_geom" type="sphere" size="0.04" mass="0.1"
          friction="0.5 0.01 0.005"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class _Env:
  def __init__(self, scene: Scene, sim: Simulation, device: str) -> None:
    self.scene = scene
    self.sim = sim
    self.num_envs = scene.num_envs
    self.device = device


def _make_env(device: str, num_envs: int = 4) -> _Env:
  entity_cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(DR_XML),
  )
  scene_cfg = SceneCfg(num_envs=num_envs, entities={"robot": entity_cfg})
  scene = Scene(scene_cfg, device)
  model = scene.compile()
  sim = Simulation(num_envs=num_envs, cfg=SimulationCfg(), model=model, device=device)
  scene.initialize(model, sim.model, sim.data)
  sim.expand_model_fields(
    ("dof_damping", "dof_armature", "geom_friction", "geom_size", "body_mass")
  )
  return _Env(scene, sim, device)


@pytest.fixture(scope="module")
def device() -> str:
  return get_test_device()


def test_string_ranges_respects_asset_cfg_joint_subset(device: str) -> None:
  """String-keyed ranges only randomize joints already selected by asset_cfg."""
  env = _make_env(device)
  robot = env.scene["robot"]
  # Select only beta_joint (index 1) and alpha_hinge (index 2), excluding alpha_joint (0).
  cfg = SceneEntityCfg("robot", joint_ids=[1, 2])
  before = env.sim.model.dof_damping.clone()

  dr.joint_damping(
    env,
    env_ids=None,
    ranges={"alpha_.*": (2.5, 2.5)},
    operation="abs",
    asset_cfg=cfg,
  )

  v_adr = robot.indexing.joint_v_adr
  alpha_j_adr = int(v_adr[0])
  alpha_h_adr = int(v_adr[2])
  assert torch.allclose(
    env.sim.model.dof_damping[:, alpha_h_adr],
    torch.full((env.num_envs,), 2.5, device=device),
  )
  # alpha_joint matches the regex but was excluded by asset_cfg.joint_ids.
  assert torch.equal(env.sim.model.dof_damping[:, alpha_j_adr], before[:, alpha_j_adr])


def test_string_ranges_rejects_match_outside_asset_cfg_subset(device: str) -> None:
  """Patterns matching only entities outside asset_cfg raise ValueError."""
  env = _make_env(device)
  cfg = SceneEntityCfg("robot", joint_ids=[1])

  with pytest.raises(ValueError, match="matched no dof names"):
    dr.joint_damping(
      env,
      env_ids=None,
      ranges={"alpha_joint": (1.0, 1.0)},
      operation="abs",
      asset_cfg=cfg,
    )


def test_string_ranges_empty_subset_raises(device: str) -> None:
  """An empty asset_cfg subset raises ValueError rather than matching all entities."""
  env = _make_env(device)
  cfg = SceneEntityCfg("robot", geom_ids=[])

  with pytest.raises(ValueError, match="matched no geom names"):
    dr.geom_friction(
      env,
      env_ids=None,
      ranges={".*_geom": (0.3, 1.0)},
      operation="abs",
      asset_cfg=cfg,
    )


def test_string_ranges_with_scale_on_geom_subset(device: str) -> None:
  """Subset filtering works with scale and partial env_ids."""
  env = _make_env(device)
  robot = env.scene["robot"]
  before = env.sim.model.geom_friction.clone()
  cfg = SceneEntityCfg("robot", geom_ids=[1, 3])
  env_ids = torch.tensor([1, 3], device=device, dtype=torch.int)

  dr.geom_friction(
    env,
    env_ids=env_ids,
    ranges={"(alpha|gamma)_geom": (2.0, 2.0)},
    operation="scale",
    asset_cfg=cfg,
  )

  model_gids = robot.indexing.geom_ids
  for e in range(env.num_envs):
    for local_idx in range(len(robot.geom_names)):
      gid = int(model_gids[local_idx])
      if e in (1, 3) and local_idx in (1, 3):
        assert torch.allclose(
          env.sim.model.geom_friction[e, gid, 0],
          before[e, gid, 0] * 2.0,
        )
        assert torch.equal(env.sim.model.geom_friction[e, gid, 1:], before[e, gid, 1:])
      else:
        assert torch.equal(env.sim.model.geom_friction[e, gid], before[e, gid])


def test_empty_env_ids_noop(device: str) -> None:
  """Empty env_ids leaves all model fields untouched."""
  env = _make_env(device)
  before_damping = env.sim.model.dof_damping.clone()
  before_friction = env.sim.model.geom_friction.clone()
  empty = torch.empty(0, device=device, dtype=torch.int)

  dr.joint_damping(env, env_ids=empty, ranges=(1.0, 2.0), operation="abs")
  dr.geom_friction(
    env, env_ids=empty, ranges=(1.5, 1.5), operation="scale", axes=[0, 1, 2]
  )
  dr.joint_damping(
    env,
    env_ids=empty,
    ranges={"alpha_joint": (3.0, 3.0)},
    operation="abs",
  )

  assert torch.equal(env.sim.model.dof_damping, before_damping)
  assert torch.equal(env.sim.model.geom_friction, before_friction)


def test_custom_operation_and_distribution_with_subset(device: str) -> None:
  """Custom Operation and Distribution instances still work on partial selections."""
  env = _make_env(device)
  robot = env.scene["robot"]
  const_dist = Distribution(
    name="const",
    sample=lambda lo, hi, shape, _dev: torch.full(shape, 0.75, device=device),
  )
  double_op = Operation(
    name="double",
    initialize=torch.zeros_like,
    combine=lambda base, rand: base + rand * 2.0,
    uses_defaults=True,
  )

  cfg = SceneEntityCfg("robot", geom_ids=[0, 2])
  env_ids = torch.tensor([0, 2], device=device, dtype=torch.int)
  dr.geom_friction(
    env,
    env_ids=env_ids,
    ranges=(0.1, 0.9),
    distribution=const_dist,
    operation=double_op,
    asset_cfg=cfg,
    axes=[0],
  )

  gids = robot.indexing.geom_ids
  assert torch.allclose(
    env.sim.model.geom_friction[env_ids][:, gids[[0, 2]], 0],
    torch.full((2, 2), 2.0, device=device),
  )
