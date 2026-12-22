"""Tests for task registry factory callables and kwargs overrides."""

from collections.abc import Iterator
from typing import Any, cast

import pytest

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlBaseRunnerCfg
from mjlab.tasks import registry


class _DummyEnvCfg(ManagerBasedRlEnvCfg):
  def __init__(
    self,
    decimation: int = 4,
    episode_length_s: float = 20.0,
    play: bool = False,
    tags: list[str] | None = None,
  ) -> None:
    self.decimation = decimation
    self.episode_length_s = episode_length_s
    self.play = play
    self.tags = tags


@pytest.fixture
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
  monkeypatch.setattr(registry, "_REGISTRY", {})
  yield


def _dummy_rl_cfg() -> RslRlBaseRunnerCfg:
  return cast(RslRlBaseRunnerCfg, object())


def test_register_and_load_factory_with_default_and_override_kwargs(
  isolated_registry: None,
) -> None:
  calls: list[dict[str, Any]] = []

  def factory(
    play: bool = False, decimation: int = 4, tags: list[str] | None = None
  ) -> ManagerBasedRlEnvCfg:
    calls.append({"play": play, "decimation": decimation, "tags": tags})
    return _DummyEnvCfg(decimation=decimation, play=play, tags=tags)

  registry.register_mjlab_task(
    task_id="Mjlab-Factory-Test",
    env_cfg=factory,
    play_env_cfg=factory,
    rl_cfg=_dummy_rl_cfg(),
    env_cfg_kwargs={"play": False, "decimation": 8, "tags": ["train"]},
    play_env_cfg_kwargs={"play": True, "decimation": 2, "tags": ["play"]},
  )

  # Factory must not be eagerly evaluated at registration time.
  assert calls == []

  train_cfg = registry.load_env_cfg("Mjlab-Factory-Test")
  assert isinstance(train_cfg, _DummyEnvCfg)
  assert train_cfg.play is False
  assert train_cfg.decimation == 8
  assert train_cfg.tags == ["train"]

  # Mutating returned mutable kwargs must not affect subsequent loads.
  train_cfg.tags.append("mutated")
  train_cfg_again = registry.load_env_cfg("Mjlab-Factory-Test")
  assert isinstance(train_cfg_again, _DummyEnvCfg)
  assert train_cfg_again.tags == ["train"]

  play_cfg = registry.load_env_cfg("Mjlab-Factory-Test", play=True)
  assert isinstance(play_cfg, _DummyEnvCfg)
  assert play_cfg.play is True
  assert play_cfg.decimation == 2

  override_cfg = registry.load_env_cfg("Mjlab-Factory-Test", play=True, decimation=16)
  assert isinstance(override_cfg, _DummyEnvCfg)
  assert override_cfg.play is True
  assert override_cfg.decimation == 16


def test_register_instance_with_kwargs_and_overrides(
  isolated_registry: None,
) -> None:
  base_train = _DummyEnvCfg(play=False, decimation=4)
  base_play = _DummyEnvCfg(play=True, decimation=4)

  registry.register_mjlab_task(
    task_id="Mjlab-Instance-Test",
    env_cfg=base_train,
    play_env_cfg=base_play,
    rl_cfg=_dummy_rl_cfg(),
    env_cfg_kwargs={"decimation": 10},
    play_env_cfg_kwargs={"episode_length_s": 1e9},
  )

  train_cfg = registry.load_env_cfg("Mjlab-Instance-Test")
  assert train_cfg.decimation == 10
  assert base_train.decimation == 4

  play_cfg = registry.load_env_cfg("Mjlab-Instance-Test", play=True, decimation=12)
  assert play_cfg.episode_length_s == 1e9
  assert play_cfg.decimation == 12
  assert base_play.decimation == 4


def test_instance_override_rejects_unknown_attribute(
  isolated_registry: None,
) -> None:
  registry.register_mjlab_task(
    task_id="Mjlab-Unknown-Attr-Test",
    env_cfg=_DummyEnvCfg(),
    play_env_cfg=_DummyEnvCfg(play=True),
    rl_cfg=_dummy_rl_cfg(),
  )

  with pytest.raises(AttributeError, match="has no attribute 'nonexistent_field'"):
    registry.load_env_cfg("Mjlab-Unknown-Attr-Test", nonexistent_field=123)
