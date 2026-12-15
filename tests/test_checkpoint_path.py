from pathlib import Path

import huggingface_hub
import pytest

from mjlab.utils.os import (
  HfPath,
  get_checkpoint_path,
  get_hf_checkpoint_path,
  parse_hf_path,
)


def test_latest_checkpoint_selection(tmp_path: Path):
  for path in (
    "2026-11-09_12-00-00/model_5000.pt",
    "2026-11-10_12-00-00/model_900.pt",
    "2026-11-10_12-00-00/model_1000.pt",
    "wandb_checkpoints/model_9000.pt",
    "hf_checkpoints/model_9000.pt",
  ):
    (tmp_path / path).parent.mkdir(exist_ok=True)
    (tmp_path / path).touch()

  path = get_checkpoint_path(tmp_path, ".*", "model_.*.pt")
  assert path == tmp_path / "2026-11-10_12-00-00" / "model_1000.pt"


@pytest.mark.parametrize(
  ("spec", "expected"),
  [
    ("hf://org/policy/model_1000.pt", HfPath("org/policy", "model_1000.pt")),
    ("hf://org/policy@v1/run/model.pt", HfPath("org/policy", "run/model.pt", "v1")),
    ("hf://org/policy@refs%2Fpr%2F1/m.pt", HfPath("org/policy", "m.pt", "refs/pr/1")),
    ("logs/rsl_rl/model_1000.pt", None),
  ],
)
def test_parse_hf_path(spec: str, expected: HfPath | None):
  assert parse_hf_path(spec) == expected


@pytest.mark.parametrize(
  "spec", ["hf://org/policy", "hf://org/policy/", "hf:///p/m.pt"]
)
def test_parse_hf_path_rejects_missing_parts(spec: str):
  with pytest.raises(ValueError, match="hf://<owner>/<repo>"):
    parse_hf_path(spec)


def test_hf_checkpoint_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  calls = []

  def fake_download(repo_id, filename, revision, local_dir):
    calls.append((repo_id, filename, revision))
    path = Path(local_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return str(path)

  monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

  path = get_hf_checkpoint_path(tmp_path, "hf://org/policy/run/model_1000.pt")
  assert calls == [("org/policy", "run/model_1000.pt", None)]
  assert path == tmp_path / "hf_checkpoints/org/policy/main/run/model_1000.pt"

  path = get_hf_checkpoint_path(tmp_path, "hf://org/policy@refs%2Fpr%2F1/m.pt")
  assert calls[-1] == ("org/policy", "m.pt", "refs/pr/1")
  assert path == tmp_path / "hf_checkpoints/org/policy/refs--pr--1/m.pt"
