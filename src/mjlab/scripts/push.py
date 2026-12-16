"""Script to push a trained RSL-RL policy to the Hugging Face Hub."""

import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import onnx
import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.scripts._cli import maybe_print_top_level_help
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder

ONNX_FILENAME = "policy.onnx"
VIDEO_FILENAME = "replay.mp4"


@dataclass(frozen=True)
class PushConfig:
  checkpoint_file: str
  """Local RSL-RL checkpoint to push, e.g. logs/rsl_rl/<exp>/<run>/model_1000.pt."""
  repo_id: str
  """Hub repo to push to, as <owner>/<name>. Created if it does not exist."""
  private: bool = True
  """Create the repo as private. Has no effect on a repo that already exists."""
  video: bool = True
  """Record a replay video of the policy and add it to the repo."""
  video_length: int = 300
  """Number of steps to roll out, for the video and the sanity check."""
  motion_file: str | None = None
  """Motion file for tracking tasks."""
  device: str | None = None
  force: bool = False
  """Overwrite files that already exist in the repo."""
  dry_run: bool = False
  """Prepare the files locally and print where they are, without uploading."""
  commit_message: str | None = None


def build_model_card(
  task_id: str,
  repo_id: str,
  checkpoint_name: str,
  iteration: int,
  files: list[str],
  onnx_metadata: bool = True,
) -> str:
  """Return the README.md model card for a pushed policy."""
  onnx_description = "Exported actor"
  if onnx_metadata:
    onnx_description += (
      ", with mjlab's metadata (joint names, gains, default pose, "
      "observation terms, action scale)"
    )
  descriptions = {
    checkpoint_name: "RSL-RL checkpoint (actor, critic, optimizer state)",
    ONNX_FILENAME: onnx_description,
    "params/env.yaml": "Environment config used for training",
    "params/agent.yaml": "Runner config used for training",
    VIDEO_FILENAME: "Replay of the policy",
  }
  rows = "\n".join(
    f"| `{name}` | {descriptions[name]} |" for name in descriptions if name in files
  )
  video = ""
  if VIDEO_FILENAME in files:
    video = (
      f'<video src="https://huggingface.co/{repo_id}/resolve/main/{VIDEO_FILENAME}" '
      "controls autoplay loop muted></video>\n\n"
    )
  return f"""---
library_name: mjlab
pipeline_tag: reinforcement-learning
tags:
- mjlab
- robotics
- reinforcement-learning
- rsl-rl
- {task_id}
---

# {task_id}

A policy for the [mjlab](https://github.com/mujocolab/mjlab) task `{task_id}`,
trained with PPO (RSL-RL), from checkpoint `{checkpoint_name}` (iteration
{iteration}).

{video}## Usage

```bash
uv run play {task_id} --checkpoint-file hf://{repo_id}/{checkpoint_name}
```

Loading from the Hub needs `pip install 'mjlab[hub]'`.

## Files

| File | Content |
| --- | --- |
{rows}
"""


def check_no_overwrite(existing: set[str], files: list[str], force: bool) -> None:
  """Refuse to overwrite files already in the repo unless ``force`` is set."""
  clashes = sorted(existing & set(files))
  if clashes and not force:
    raise FileExistsError(
      f"These files already exist in the repo: {', '.join(clashes)}. "
      "Pass --force True to overwrite them."
    )


def run_push(task_id: str, cfg: PushConfig) -> Path:
  """Export, check and upload a policy. Returns the local folder that was pushed."""
  checkpoint = Path(cfg.checkpoint_file)
  if not checkpoint.is_file():
    raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")
  if cfg.repo_id.count("/") != 1:
    raise ValueError(f"`repo_id` must be <owner>/<name>, got {cfg.repo_id!r}")

  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  env_cfg.scene.num_envs = 1

  motion_cmd = env_cfg.commands.get("motion")
  if isinstance(motion_cmd, MotionCommandCfg):
    if cfg.motion_file is None:
      raise ValueError("Tracking tasks require `--motion-file`.")
    motion_cmd.motion_file = cfg.motion_file

  staging = Path(tempfile.mkdtemp(prefix="mjlab-push-"))
  video_dir = staging / "_video"

  env = ManagerBasedRlEnv(
    cfg=env_cfg, device=device, render_mode="rgb_array" if cfg.video else None
  )
  if cfg.video:
    env = VideoRecorder(
      env,
      video_folder=video_dir,
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(
    str(checkpoint),
    load_cfg={"actor": True, "iteration": True},
    strict=True,
    map_location=device,
  )

  runner.export_policy_to_onnx(str(staging), ONNX_FILENAME)
  onnx_path = staging / ONNX_FILENAME
  onnx_metadata = True
  try:
    attach_metadata_to_onnx(str(onnx_path), runner.get_export_metadata(cfg.repo_id))
  except Exception as e:
    onnx_metadata = False
    print(f"[WARN] Exported ONNX without metadata: {e}")
  onnx.checker.check_model(str(onnx_path))

  # Roll the policy out, both to record the video and to catch a broken policy.
  policy = runner.get_inference_policy(device=device)
  obs = env.get_observations()
  with torch.inference_mode():
    for _ in range(cfg.video_length + 1):
      actions = policy(obs)
      if not torch.isfinite(actions).all():
        raise RuntimeError("The policy produced non-finite actions.")
      obs, *_ = env.step(actions)
  env.close()

  if cfg.video:
    videos = sorted(video_dir.glob("*.mp4"))
    if videos:
      videos[-1].rename(staging / VIDEO_FILENAME)
    else:
      print("[WARN] No replay video was recorded.")
    shutil.rmtree(video_dir, ignore_errors=True)

  shutil.copy2(checkpoint, staging / checkpoint.name)
  params_dir = checkpoint.parent / "params"
  for name in ("env.yaml", "agent.yaml"):
    if (params_dir / name).is_file():
      (staging / "params").mkdir(exist_ok=True)
      shutil.copy2(params_dir / name, staging / "params" / name)

  files = sorted(p.relative_to(staging).as_posix() for p in staging.rglob("*"))
  files = [f for f in files if (staging / f).is_file()] + ["README.md"]
  (staging / "README.md").write_text(
    build_model_card(
      task_id,
      cfg.repo_id,
      checkpoint.name,
      runner.current_learning_iteration,
      files,
      onnx_metadata,
    )
  )

  if cfg.dry_run:
    print(f"[INFO] Dry run: files to push to {cfg.repo_id} are in {staging}")
    for f in files:
      print(f"  {f}")
    return staging

  try:
    from huggingface_hub import HfApi
  except ImportError as e:
    raise ImportError(
      "Pushing to the Hugging Face Hub requires huggingface_hub. "
      "Install it with: pip install 'mjlab[hub]'"
    ) from e

  api = HfApi()
  api.create_repo(cfg.repo_id, private=cfg.private, exist_ok=True)
  check_no_overwrite(set(api.list_repo_files(cfg.repo_id)), files, cfg.force)
  api.upload_folder(
    folder_path=staging,
    repo_id=cfg.repo_id,
    commit_message=cfg.commit_message
    or f"Upload {task_id} policy from {checkpoint.name}",
  )
  shutil.rmtree(staging, ignore_errors=True)
  print(f"[INFO] Pushed to https://huggingface.co/{cfg.repo_id}")
  return staging


def main():
  maybe_print_top_level_help("push")

  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401

  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(list_tasks()),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    PushConfig,
    args=remaining_args,
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  run_push(chosen_task, args)


if __name__ == "__main__":
  main()
