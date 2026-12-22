import pytest
import torch

from mjlab.rl.spatial_softmax import SpatialSoftmax


def test_low_temperature_is_invariant_to_channel_offsets():
  layer = SpatialSoftmax(height=2, width=3, temperature=0.001)
  features = torch.tensor(
    [[[[0, -1, -1], [-1, -1, -1]], [[-1, -1, -1], [-1, -1, 0]]]],
    dtype=torch.float16,
  )
  offsets = torch.tensor([128.0, -128.0], dtype=features.dtype).reshape(1, 2, 1, 1)

  expected = torch.tensor([[-1.0, -1.0, 1.0, 1.0]])
  torch.testing.assert_close(layer(features), expected)
  torch.testing.assert_close(layer(features + offsets), expected)


def test_high_temperature_preserves_large_feature_ranges():
  layer = SpatialSoftmax(height=2, width=2, temperature=60000.0)
  features = torch.tensor([[[[60000, -60000], [-60000, -60000]]]], dtype=torch.float16)

  torch.testing.assert_close(
    layer(features), layer(features.float()), atol=1e-3, rtol=0
  )


@pytest.mark.parametrize("temperature", [0.0, -0.5, float("inf"), float("nan")])
def test_temperature_must_be_positive_and_finite(temperature):
  with pytest.raises(ValueError, match="positive and finite"):
    SpatialSoftmax(height=2, width=3, temperature=temperature)
