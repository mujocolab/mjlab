"""Task registry system for managing environment registration and creation."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlBaseRunnerCfg

EnvCfgOrFactory = ManagerBasedRlEnvCfg | Callable[..., ManagerBasedRlEnvCfg]


@dataclass
class _TaskCfg:
  env_cfg: EnvCfgOrFactory
  play_env_cfg: EnvCfgOrFactory
  rl_cfg: RslRlBaseRunnerCfg
  runner_cls: type | None
  env_cfg_kwargs: dict[str, Any] = field(default_factory=dict)
  play_env_cfg_kwargs: dict[str, Any] = field(default_factory=dict)


# Private module-level registry: task_id -> task config.
_REGISTRY: dict[str, _TaskCfg] = {}


def register_mjlab_task(
  task_id: str,
  env_cfg: EnvCfgOrFactory,
  play_env_cfg: EnvCfgOrFactory,
  rl_cfg: RslRlBaseRunnerCfg,
  runner_cls: type | None = None,
  env_cfg_kwargs: dict[str, Any] | None = None,
  play_env_cfg_kwargs: dict[str, Any] | None = None,
) -> None:
  """Register an environment task.

  Args:
    task_id: Unique task identifier (e.g., "Mjlab-Velocity-Rough-Unitree-Go1").
    env_cfg: Environment configuration or factory callable used for training.
    play_env_cfg: Environment configuration or factory callable in "play" mode.
    rl_cfg: RL runner configuration.
    runner_cls: Optional custom runner class. If None, uses OnPolicyRunner.
    env_cfg_kwargs: Optional default keyword arguments applied when loading
      ``env_cfg``.
    play_env_cfg_kwargs: Optional default keyword arguments applied when loading
      ``play_env_cfg``.
  """
  if task_id in _REGISTRY:
    raise ValueError(f"Task '{task_id}' is already registered")
  _REGISTRY[task_id] = _TaskCfg(
    env_cfg=env_cfg,
    play_env_cfg=play_env_cfg,
    rl_cfg=rl_cfg,
    runner_cls=runner_cls,
    env_cfg_kwargs=deepcopy(env_cfg_kwargs) if env_cfg_kwargs is not None else {},
    play_env_cfg_kwargs=(
      deepcopy(play_env_cfg_kwargs) if play_env_cfg_kwargs is not None else {}
    ),
  )


def list_tasks() -> list[str]:
  """List all registered task IDs."""
  return sorted(_REGISTRY.keys())


def load_env_cfg(
  task_name: str, play: bool = False, **override_kwargs: Any
) -> ManagerBasedRlEnvCfg:
  """Load environment configuration for a task.

  Calls the registered factory with merged keyword arguments when a callable was
  registered, or returns a deep copy of the registered config with any keyword
  arguments applied as attribute overrides.
  """
  task_cfg = _REGISTRY[task_name]
  cfg_or_fn = task_cfg.play_env_cfg if play else task_cfg.env_cfg
  base_kwargs = deepcopy(
    task_cfg.play_env_cfg_kwargs if play else task_cfg.env_cfg_kwargs
  )
  merged_kwargs = {**base_kwargs, **override_kwargs}

  if isinstance(cfg_or_fn, ManagerBasedRlEnvCfg):
    cfg = deepcopy(cfg_or_fn)
    for key, value in merged_kwargs.items():
      if not hasattr(cfg, key):
        raise AttributeError(f"{type(cfg).__name__} has no attribute '{key}'")
      setattr(cfg, key, value)
    return cfg

  return cfg_or_fn(**merged_kwargs)


def load_rl_cfg(task_name: str) -> RslRlBaseRunnerCfg:
  """Load RL configuration for a task.

  Returns a deep copy to prevent mutation of the registered config.
  """
  return deepcopy(_REGISTRY[task_name].rl_cfg)


def load_runner_cls(task_name: str) -> type | None:
  """Load the runner class for a task.

  If None, the default OnPolicyRunner will be used.
  """
  return _REGISTRY[task_name].runner_cls
