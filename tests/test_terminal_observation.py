"""Tests for capture_terminal_observations (true terminal obs under auto-reset).

See ManagerBasedRlEnvCfg.capture_terminal_observations. The feature stores the
real terminal observation (s_{t+1} before reset) for done environments in
extras["terminal"] while keeping auto-reset enabled.
"""

import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.cartpole.cartpole_env_cfg import cartpole_balance_env_cfg
from mjlab.tasks.velocity.config.go1.env_cfgs import unitree_go1_flat_env_cfg
from mjlab.utils.noise import UniformNoiseCfg


@pytest.fixture(scope="module")
def device():
  return get_test_device()


def _t(value) -> torch.Tensor:
  """Narrow an obs-group value to a Tensor (cartpole groups are concatenated)."""
  assert isinstance(value, torch.Tensor)
  return value


def _staggered_timeout(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Time out env i one step earlier than env i+1, producing partial resets.

  Depends only on episode_length_buf, the env index, and max_episode_length, so
  it is valid at the init-time shape-validation call (where the counter is 0 and
  this returns all-False).
  """
  idx = torch.arange(env.num_envs, device=env.device)
  return env.episode_length_buf + idx >= env.max_episode_length


def _make_cfg(
  *,
  auto_reset: bool = True,
  capture: bool = False,
  num_envs: int = 4,
  corruption: bool = False,
  history: int = 0,
  staggered: bool = False,
):
  cfg = cartpole_balance_env_cfg()
  cfg.episode_length_s = 0.5  # 10 steps at dt=0.05.
  cfg.scene.num_envs = num_envs
  cfg.auto_reset = auto_reset
  cfg.capture_terminal_observations = capture
  if corruption:
    cfg.observations["actor"].enable_corruption = True
    for term in cfg.observations["actor"].terms.values():
      term.noise = UniformNoiseCfg(n_min=-0.1, n_max=0.1)
  if history > 0:
    for group in cfg.observations.values():
      group.history_length = history
  if staggered:
    cfg.terminations = {
      "staggered": TerminationTermCfg(func=_staggered_timeout, time_out=True)
    }
  return cfg


def _step_until_done(env):
  action = torch.zeros((env.num_envs, 1), device=env.device)
  for _ in range(env.max_episode_length + 5):
    obs, _, terminated, truncated, extras = env.step(action)
    done_ids = (terminated | truncated).nonzero().squeeze(-1)
    if len(done_ids) > 0:
      return obs, done_ids, extras
    assert "terminal" not in extras
  pytest.fail("No env terminated within max_episode_length steps")


def test_terminal_obs_mirrors_non_concatenated_group(device):
  """A non-concatenated group yields a dict of per-term rows."""
  cfg = _make_cfg(capture=True, history=3, staggered=True)
  cfg.observations["critic"].concatenate_terms = False
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  env.reset()
  obs, done_ids, extras = _step_until_done(env)

  terminal = extras["terminal"]["observations"]["critic"]
  returned = obs["critic"]
  assert isinstance(terminal, dict) and isinstance(returned, dict)
  assert terminal.keys() == returned.keys()
  for name, term in terminal.items():
    assert term.shape == (len(done_ids), *returned[name].shape[1:])
  env.close()


@pytest.mark.parametrize("history", [0, 2])
def test_terminal_matches_auto_reset_false(device, history):
  """The captured rows equal what auto_reset=False returns at the first reset.

  With corruption off, no RNG is drawn between the initial reset and the first
  episode boundary, so the two runs match exactly.
  """

  def run(auto_reset: bool):
    cfg = _make_cfg(
      auto_reset=auto_reset, capture=True, history=history, staggered=True
    )
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    env.reset(seed=123)
    result = _step_until_done(env)
    env.close()
    return result

  _, done_ids, extras = run(auto_reset=True)
  expected, expected_ids, expected_extras = run(auto_reset=False)

  # The flag has no effect without auto-reset.
  assert "terminal" not in expected_extras
  assert torch.equal(done_ids, expected_ids)
  assert torch.equal(extras["terminal"]["env_ids"], done_ids)
  terminal = extras["terminal"]["observations"]
  assert terminal.keys() == expected.keys()
  for group, value in expected.items():
    torch.testing.assert_close(terminal[group], _t(value)[done_ids])


def test_capture_does_not_perturb_trajectory(device):
  """Returned obs and rewards are identical with the flag on vs off.

  Covers observation noise (global RNG), history buffers and partial resets.
  """
  steps = 30
  seed = 7

  def run(capture: bool):
    env = ManagerBasedRlEnv(
      cfg=_make_cfg(
        capture=capture,
        num_envs=4,
        corruption=True,
        history=3,
        staggered=True,
      ),
      device=device,
    )
    env.reset(seed=seed)
    action = torch.zeros((env.num_envs, 1), device=env.device)
    obs_log, rew_log = [], []
    for _ in range(steps):
      obs, rew, terminated, truncated, extras = env.step(action)
      done = (terminated | truncated).any().item()
      assert ("terminal" in extras) == (capture and done)
      obs_log.append({g: _t(v).clone() for g, v in obs.items()})
      rew_log.append(rew.clone())
    env.close()
    return obs_log, rew_log

  obs_off, rew_off = run(capture=False)
  obs_on, rew_on = run(capture=True)

  for t in range(steps):
    assert torch.equal(rew_off[t], rew_on[t]), f"reward diverged at step {t}"
    for group in obs_off[t]:
      assert torch.equal(obs_off[t][group], obs_on[t][group]), (
        f"obs group '{group}' diverged at step {t}"
      )


@pytest.mark.slow
def test_forward_is_a_fixed_point_under_contact():
  """Capturing runs an extra forward(), which must not change the next one.

  Pinned to CPU: warp's parallel contact kernels use nondeterministic reductions
  on GPU, so bit-identity of two forwards only holds on CPU (and on GPU the
  feature's effect is already within the sim's inherent nondeterminism).
  """
  device = "cpu"
  cfg = unitree_go1_flat_env_cfg()
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  env.reset(seed=1)
  gen = torch.Generator(device=device)
  gen.manual_seed(0)
  dim = env.action_manager.total_action_dim
  for _ in range(15):
    # Strong random actions drive dynamic, high-force ground contacts.
    action = (torch.rand((env.num_envs, dim), generator=gen, device=device) * 2 - 1) * 3
    env.step(action)

    env.sim.forward()
    env.sim.sense()
    sensordata = env.sim.data.sensordata.clone()
    qacc = env.sim.data.qacc.clone()

    env.sim.forward()
    env.sim.sense()
    assert torch.equal(sensordata, env.sim.data.sensordata), (
      "forward() moved sensordata"
    )
    assert torch.equal(qacc, env.sim.data.qacc), "forward() moved qacc"
  env.close()
