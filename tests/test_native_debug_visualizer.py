"""Tests for MujocoNativeDebugVisualizer."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from mjlab.viewer.native.visualizer import MujocoNativeDebugVisualizer

SIMPLE_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="box" pos="0 0 0.5">
      <geom name="box_geom" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _make_visualizer(
  maxgeom: int,
) -> tuple[MujocoNativeDebugVisualizer, mujoco.MjvScene]:
  model = mujoco.MjModel.from_xml_string(SIMPLE_XML)
  scn = mujoco.MjvScene(model, maxgeom=maxgeom)
  vis = MujocoNativeDebugVisualizer(scn, model, env_idx=0)
  return vis, scn


def test_add_primitives_respect_maxgeom_capacity():
  """Adding debug primitives past maxgeom drops excess geoms without crashing."""
  vis, scn = _make_visualizer(maxgeom=2)
  color = (1.0, 0.0, 0.0, 1.0)
  origin = np.zeros(3)
  end = np.array([1.0, 0.0, 0.0])
  rot = np.eye(3)
  size = np.array([0.1, 0.1, 0.1])

  vis.add_arrow(origin, end, color=color)
  vis.add_sphere(origin, radius=0.1, color=color)
  assert scn.ngeom == 2

  # Further additions must be silently skipped instead of overflowing maxgeom.
  vis.add_cylinder(origin, end, radius=0.05, color=color)
  vis.add_ellipsoid(origin, size=size, mat=rot, color=color)
  vis.add_box(origin, size=size, mat=rot, color=color)
  vis.add_frame(origin, rot)

  assert scn.ngeom == 2


@pytest.mark.parametrize(
  "method_name",
  ["add_arrow", "add_sphere", "add_cylinder", "add_ellipsoid", "add_box"],
)
def test_each_add_primitive_guards_full_scene(method_name: str):
  """Each primitive method checks ngeom >= maxgeom before writing to geoms."""
  vis, scn = _make_visualizer(maxgeom=1)
  scn.ngeom = 1
  color = (0.0, 1.0, 0.0, 1.0)
  origin = np.zeros(3)
  end = np.array([0.0, 0.0, 1.0])
  rot = np.eye(3)
  size = np.array([0.1, 0.1, 0.1])

  calls = {
    "add_arrow": lambda: vis.add_arrow(origin, end, color=color),
    "add_sphere": lambda: vis.add_sphere(origin, radius=0.1, color=color),
    "add_cylinder": lambda: vis.add_cylinder(origin, end, radius=0.05, color=color),
    "add_ellipsoid": lambda: vis.add_ellipsoid(origin, size=size, mat=rot, color=color),
    "add_box": lambda: vis.add_box(origin, size=size, mat=rot, color=color),
  }
  calls[method_name]()

  assert scn.ngeom == 1
