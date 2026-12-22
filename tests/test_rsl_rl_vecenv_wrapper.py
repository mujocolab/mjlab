"""Integration tests for the RSL-RL environment adapter."""

import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from mjlab.tasks.cartpole.cartpole_env_cfg import cartpole_balance_env_cfg


def _every_other_env(env: ManagerBasedRlEnv) -> torch.Tensor:
  return torch.arange(env.num_envs, device=env.device) % 2 == 0


def _last_two_envs(env: ManagerBasedRlEnv) -> torch.Tensor:
  return torch.arange(env.num_envs, device=env.device) >= 2


@pytest.mark.parametrize("is_finite_horizon", [False, True])
def test_timeouts_do_not_bootstrap_terminated_episodes(is_finite_horizon: bool):
  cfg = cartpole_balance_env_cfg()
  cfg.scene.num_envs = 4
  cfg.is_finite_horizon = is_finite_horizon
  # The same batch contains termination only, neither, both, and timeout only.
  cfg.terminations = {
    "failure": TerminationTermCfg(func=_every_other_env),
    "limit": TerminationTermCfg(func=_last_two_envs, time_out=True),
  }
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    wrapper = RslRlVecEnvWrapper(env)
    actions = torch.zeros((4, wrapper.num_actions), device=env.device)
    _, _, dones, extras = wrapper.step(actions)

    assert dones.tolist() == [1, 0, 1, 1]
    assert env.termination_manager.time_outs.tolist() == [False, False, True, True]
    if is_finite_horizon:
      assert "time_outs" not in extras
    else:
      assert extras["time_outs"].tolist() == [False, False, False, True]
  finally:
    env.close()
