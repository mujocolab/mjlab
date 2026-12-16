"""Tests for the push script."""

from dataclasses import asdict, replace
from pathlib import Path

import huggingface_hub
import onnx
import pytest
import torch
from conftest import get_test_device

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scripts.push import (
  PushConfig,
  build_model_card,
  check_no_overwrite,
  run_push,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Mjlab-Cartpole-Balance"


def test_model_card_lists_only_pushed_files():
  card = build_model_card(
    TASK, "org/cartpole", "model_10.pt", 10, ["model_10.pt", "policy.onnx"]
  )
  assert card.startswith("---\nlibrary_name: mjlab\n")
  assert "--checkpoint-file hf://org/cartpole/model_10.pt" in card
  assert "| `policy.onnx` |" in card
  assert "replay.mp4" not in card
  assert "params/env.yaml" not in card


def test_check_no_overwrite():
  check_no_overwrite({"README.md"}, ["model_10.pt"], force=False)
  check_no_overwrite({"model_10.pt"}, ["model_10.pt"], force=True)
  with pytest.raises(FileExistsError, match="model_10.pt"):
    check_no_overwrite({"model_10.pt"}, ["model_10.pt"], force=False)


class FakeHfApi:
  uploads: list[tuple[str, set[str]]] = []

  def create_repo(self, repo_id, private, exist_ok):
    assert private and exist_ok

  def list_repo_files(self, repo_id):
    return [".gitattributes"]

  def upload_folder(self, folder_path, repo_id, commit_message):
    files = {
      p.relative_to(folder_path).as_posix() for p in Path(folder_path).rglob("*")
    }
    FakeHfApi.uploads.append((repo_id, files))


def test_push_cartpole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  device = get_test_device()
  env_cfg = load_env_cfg(TASK, play=True)
  env_cfg.scene.num_envs = 1
  agent_cfg = load_rl_cfg(TASK)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=device)
  checkpoint = tmp_path / "run" / "model_7.pt"
  checkpoint.parent.mkdir()
  torch.save({**runner.alg.save(), "iter": 7, "infos": None}, checkpoint)
  env.close()

  monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
  cfg = PushConfig(
    checkpoint_file=str(checkpoint),
    repo_id="org/cartpole",
    video=False,
    video_length=5,
    device=device,
  )
  staging = run_push(TASK, cfg)

  assert FakeHfApi.uploads == [
    ("org/cartpole", {"model_7.pt", "policy.onnx", "README.md"})
  ]
  assert not staging.exists()

  staging = run_push(TASK, replace(cfg, dry_run=True))
  onnx.checker.check_model(str(staging / "policy.onnx"))
  card = (staging / "README.md").read_text()
  assert "(iteration\n7)" in card
  # Cartpole has no "robot" entity, so the ONNX carries no metadata.
  assert "| `policy.onnx` | Exported actor |" in card
