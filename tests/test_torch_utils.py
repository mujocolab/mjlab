"""Tests for torch utilities and backend configuration."""

from dataclasses import dataclass
from unittest.mock import Mock

import pytest
import torch
from torch.overrides import TorchFunctionMode

from mjlab.managers.action_manager import ActionManager
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventManager, EventTermCfg
from mjlab.managers.metrics_manager import MetricsManager, MetricsTermCfg
from mjlab.managers.reward_manager import RewardManager, RewardTermCfg
from mjlab.utils.buffers import CircularBuffer, DelayBuffer
from mjlab.utils.torch import configure_torch_backends, fill_indexed


class _OpRecorder(TorchFunctionMode):
  """Record PyTorch tensor operations invoked inside a context."""

  def __init__(self) -> None:
    self.calls: list[tuple[object, tuple[object, ...]]] = []

  def __torch_function__(self, func, types, args=(), kwargs=None):
    self.calls.append((func, args))
    return func(*args, **(kwargs or {}))

  def count(self, target: object) -> int:
    return sum(1 for func, _ in self.calls if func is target)

  def has_scalar_setitem(self) -> bool:
    return any(
      func is torch.Tensor.__setitem__
      and len(args) >= 3
      and isinstance(args[2], (int, float, bool))
      for func, args in self.calls
    )


@pytest.fixture(autouse=True)
def restore_torch_backends():
  yield
  configure_torch_backends()


@pytest.mark.parametrize(
  ("allow_tf32", "expected"), [(True, "high"), (False, "highest")]
)
def test_float32_matmul_precision_stays_readable(allow_tf32: bool, expected: str):
  """torch.compile's max-autotune modes read the generic matmul precision.

  With only the per-backend ``fp32_precision`` API set, this getter raises, which
  fails max-autotune compilation of any graph containing a matmul.
  """
  configure_torch_backends(allow_tf32=allow_tf32)
  assert torch.get_float32_matmul_precision() == expected
  assert torch.backends.cuda.matmul.allow_tf32 is allow_tf32
  assert torch.backends.cudnn.allow_tf32 is allow_tf32


@pytest.mark.parametrize(
  ("dtype", "initial", "fill_value"),
  [
    (torch.float32, 3.5, 0.0),
    (torch.float32, 3.5, float("-inf")),
    (torch.int64, 7, 0),
    (torch.int32, 9, 42),
    (torch.bool, False, True),
    (torch.bool, True, False),
  ],
)
def test_fill_indexed_uses_index_fill_for_long_tensor_ids(dtype, initial, fill_value):
  """1-D same-device long tensor indices dispatch to index_fill_ without scalar __setitem__."""
  tensor = torch.full((4, 2), initial, dtype=dtype)
  ids = torch.tensor([0, 2], dtype=torch.long)

  with _OpRecorder() as rec:
    fill_indexed(tensor, 0, ids, fill_value)

  assert rec.count(torch.Tensor.index_fill_) == 1
  assert not rec.has_scalar_setitem()
  expected = torch.full((4, 2), initial, dtype=dtype)
  expected[ids] = fill_value
  assert torch.equal(tensor, expected)

  # Empty 1-D long tensor also uses index_fill_ as a safe no-op.
  empty_ids = torch.tensor([], dtype=torch.long)
  before = tensor.clone()
  with _OpRecorder() as rec_empty:
    fill_indexed(tensor, 0, empty_ids, initial)
  assert rec_empty.count(torch.Tensor.index_fill_) == 1
  assert torch.equal(tensor, before)


def test_fill_indexed_supports_non_zero_dims_and_fallback_index_types():
  """fill_indexed handles dim=1, dim=2, full slices, lists, bool masks, and int32 ids."""
  # dim=1 with 1-D long tensor.
  buf = torch.ones((3, 4, 2), dtype=torch.float32)
  ids = torch.tensor([1, 3], dtype=torch.long)
  with _OpRecorder() as rec:
    fill_indexed(buf, 1, ids, 0.0)
  assert rec.count(torch.Tensor.index_fill_) == 1
  assert not rec.has_scalar_setitem()
  assert torch.all(buf[:, [1, 3]] == 0.0)
  assert torch.all(buf[:, [0, 2]] == 1.0)

  # Full slice and None dispatch to fill_.
  for full_ids in (None, slice(None)):
    t = torch.ones((4,), dtype=torch.float32)
    with _OpRecorder() as rec_full:
      fill_indexed(t, 0, full_ids, 2.0)
    assert rec_full.count(torch.Tensor.fill_) == 1
    assert rec_full.count(torch.Tensor.index_fill_) == 0
    assert not rec_full.has_scalar_setitem()
    assert torch.all(t == 2.0)

  # Fallback index forms preserve standard PyTorch indexing semantics.
  for fallback_ids, expected_zero in [
    ([0, 2], [0, 2]),
    (slice(1, 3), [1, 2]),
    (torch.tensor([True, False, True, False]), [0, 2]),
    (torch.tensor([1, 3], dtype=torch.int32), [1, 3]),
  ]:
    t = torch.ones((4, 2), dtype=torch.float32)
    fill_indexed(t, 0, fallback_ids, 0.0)
    for idx in range(4):
      expected_val = 0.0 if idx in expected_zero else 1.0
      assert torch.all(t[idx] == expected_val)

  # dim=2 fallback with list indices.
  t3 = torch.ones((2, 2, 4), dtype=torch.float32)
  fill_indexed(t3, 2, [0, 3], 0.0)
  assert torch.all(t3[:, :, [0, 3]] == 0.0)
  assert torch.all(t3[:, :, [1, 2]] == 1.0)


def test_buffers_and_managers_use_index_fill_on_long_tensor_reset():
  """Buffer and manager resets route long-tensor scalar writes through index_fill_."""
  ids = torch.tensor([0, 2], dtype=torch.long)

  # CircularBuffer reset & backfill.
  cb = CircularBuffer(max_len=3, batch_size=4, device="cpu")
  cb.append(torch.ones((4, 2)))
  with _OpRecorder() as rec:
    cb.reset(batch_ids=ids)
  assert rec.count(torch.Tensor.index_fill_) == 2
  assert not rec.has_scalar_setitem()
  assert cb.current_length.tolist() == [0, 1, 0, 1]

  with _OpRecorder() as rec:
    cb.backfill(torch.full((4, 2), 5.0), ids)
  assert rec.count(torch.Tensor.index_fill_) == 1
  assert not rec.has_scalar_setitem()
  assert cb.current_length.tolist() == [1, 1, 1, 1]

  # DelayBuffer reset & set_lags.
  db = DelayBuffer(min_lag=0, max_lag=2, batch_size=4, device="cpu")
  db.append(torch.ones((4, 2)))
  db.compute()
  with _OpRecorder() as rec:
    db.reset(batch_ids=ids)
  assert rec.count(torch.Tensor.index_fill_) == 5
  assert not rec.has_scalar_setitem()

  with _OpRecorder() as rec:
    db.set_lags(torch.tensor([1, 2], dtype=torch.long), batch_ids=ids)
  assert rec.count(torch.Tensor.index_fill_) == 1
  assert not rec.has_scalar_setitem()

  # ActionManager reset.
  env = Mock()
  env.num_envs = 4
  env.device = "cpu"
  env.max_episode_length_s = 10.0
  env.scene = {"robot": Mock()}

  action_term = Mock()
  action_term.action_dim = 2
  action_term.reset = Mock()
  action_cfg = Mock()
  action_cfg.build = Mock(return_value=action_term)
  action_mgr = ActionManager({"a": action_cfg}, env)
  action_mgr.process_action(torch.ones((4, 2)))
  with _OpRecorder() as rec:
    action_mgr.reset(env_ids=ids)
  assert rec.count(torch.Tensor.index_fill_) == 3
  assert not rec.has_scalar_setitem()
  assert torch.all(action_mgr.action[ids] == 0.0)
  assert torch.all(action_mgr.action[[1, 3]] == 1.0)

  # RewardManager reset.
  reward_mgr = RewardManager(
    {"r": RewardTermCfg(func=lambda e: torch.ones(e.num_envs), weight=1.0, params={})},
    env,
  )
  reward_mgr.compute(dt=0.5)
  with _OpRecorder() as rec:
    reward_mgr.reset(env_ids=ids)
  assert rec.count(torch.Tensor.index_fill_) == 1
  assert not rec.has_scalar_setitem()
  assert reward_mgr._episode_sums["r"].tolist() == [0.0, 0.5, 0.0, 0.5]

  # MetricsManager reset (mean + max + substep accumulator).
  metrics_mgr = MetricsManager(
    {
      "avg": MetricsTermCfg(func=lambda e: torch.ones(e.num_envs), params={}),
      "peak": MetricsTermCfg(
        func=lambda e: torch.full((e.num_envs,), 3.0),
        reduce="max",
        per_substep=True,
        params={},
      ),
    },
    env,
  )
  metrics_mgr.compute_substep()
  metrics_mgr.compute()
  with _OpRecorder() as rec:
    metrics_mgr.reset(env_ids=ids)
  # 2 episode_sums + 1 episode_max + 1 step_count + 1 substep_accum = 5 index_fill_ calls.
  assert rec.count(torch.Tensor.index_fill_) == 5
  assert not rec.has_scalar_setitem()
  assert torch.all(torch.isneginf(metrics_mgr._episode_max["peak"][ids]))
  assert metrics_mgr._step_count.tolist() == [0, 1, 0, 1]

  # CommandTerm reset.
  class _DummyCommand(CommandTerm):
    def __init__(self, cfg, env):
      super().__init__(cfg, env)
      self.metrics["err"] = torch.full((self.num_envs,), 2.0)

    @property
    def command(self) -> torch.Tensor:
      return torch.zeros((self.num_envs, 1))

    def _resample_command(self, env_ids: torch.Tensor) -> None:
      pass

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
      pass

  @dataclass(kw_only=True)
  class _DummyCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (1.0, 1.0)

    def build(self, env) -> _DummyCommand:
      return _DummyCommand(self, env)

  cmd = _DummyCommandCfg().build(env)
  cmd.command_counter.fill_(5)
  with _OpRecorder() as rec:
    cmd.reset(env_ids=ids)
  assert rec.count(torch.Tensor.index_fill_) == 2
  assert not rec.has_scalar_setitem()
  assert cmd.metrics["err"].tolist() == [0.0, 2.0, 0.0, 2.0]
  assert cmd.command_counter.tolist() == [1, 5, 1, 5]

  # EventManager reset (both min_step_count == 0 and min_step_count > 0).
  event_mgr = EventManager(
    {
      "every_reset": EventTermCfg(
        mode="reset",
        func=lambda e, env_ids: None,
        min_step_count_between_reset=0,
      ),
      "throttled_reset": EventTermCfg(
        mode="reset",
        func=lambda e, env_ids: None,
        min_step_count_between_reset=5,
      ),
    },
    env,
  )
  with _OpRecorder() as rec:
    event_mgr.apply(mode="reset", env_ids=ids, global_env_step_count=10)
  # 2 writes for every_reset + 2 writes for throttled_reset = 4 index_fill_ calls.
  assert rec.count(torch.Tensor.index_fill_) == 4
  assert not rec.has_scalar_setitem()
  assert event_mgr._reset_term_last_triggered_step_id[0].tolist() == [10, 0, 10, 0]
  assert event_mgr._reset_term_last_triggered_once[0].tolist() == [
    True,
    False,
    True,
    False,
  ]
  assert event_mgr._reset_term_last_triggered_step_id[1].tolist() == [10, 0, 10, 0]
  assert event_mgr._reset_term_last_triggered_once[1].tolist() == [
    True,
    False,
    True,
    False,
  ]
