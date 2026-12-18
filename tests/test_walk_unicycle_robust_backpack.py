"""Tests for the G1 robust unicycle walking backpack task and its library."""

import glob
import re

import numpy as np
import pytest

import mjlab.tasks  # noqa: F401  Populate the task registry.
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants_backpack as bp
from mjlab.tasks.gait_library.library import LIBRARY_SPECS
from mjlab.tasks.jog_unicycle.mdp.commands import UnicycleMotionCommandCfg
from mjlab.tasks.registry import load_env_cfg

_LEFT_ANKLE, _RIGHT_ANKLE = 6, 12  # body indices in the G1 tracking npz
_TASK, _LIBRARY, _VX_MAX = (
  "G1-Walk-Unicycle-Robust-Backpack",
  "walk_unicycle_robust",
  0.8,
)


def _vx(path: str) -> float:
  """A clip's vx label [m/s], from its file name."""
  m = re.search(r"_vx([+-]\d+)_", path)
  assert m is not None, path
  return int(m.group(1)) / 1000


def test_task_uses_robust_library():
  cfg = load_env_cfg(_TASK)
  assert cfg.scene.entities["robot"].spec_fn is bp.get_backpack_spec
  cmd = cfg.commands["motion"]
  assert isinstance(cmd, UnicycleMotionCommandCfg)
  assert cmd.motion_dir == str(LIBRARY_SPECS[_LIBRARY].tracking_dir)
  assert cmd.allow_ragged is False
  assert cmd.vx_fwd_range == (0.5, _VX_MAX)
  assert cmd.twist_command_range[0][1] == _VX_MAX


def test_everything_but_the_forward_arcs_is_the_walk_task():
  base = load_env_cfg("G1-Walk-Unicycle-Backpack").commands["motion"]
  cmd = load_env_cfg(_TASK).commands["motion"]
  for field in ("vx_bck_range", "arc_wz_range", "wz_range", "blend_time_s"):
    assert getattr(cmd, field) == getattr(base, field), field


def test_play_pins_a_clip_inside_the_robust_grid():
  cmd = load_env_cfg(_TASK, play=True).commands["motion"]
  assert 0.5 <= cmd.vx_fwd_range[0] == cmd.vx_fwd_range[1] <= _VX_MAX


def test_bands():
  d = LIBRARY_SPECS[_LIBRARY].tracking_dir
  bands = {"walk_fwd": (0.5, 0.8), "walk_bck": (-0.8, -0.5)}
  for fam, (lo, hi) in bands.items():
    vx = sorted({_vx(f) for f in glob.glob(str(d / f"{fam}_vx*.npz"))})
    assert vx[0] == pytest.approx(lo) and vx[-1] == pytest.approx(hi), (fam, vx)
  assert len(glob.glob(str(d / "walk_turn_*.npz"))) == 42
  assert len(glob.glob(str(d / "walk_idle.npz"))) == 1


def test_forward_arcs_are_the_robust_strides():
  """The robust strides lift both ankles well above the regular walk's 20 cm."""
  robust = LIBRARY_SPECS[_LIBRARY].tracking_dir
  walk = LIBRARY_SPECS["walk_unicycle"].tracking_dir
  for f in sorted(glob.glob(str(robust / "walk_fwd_vx*.npz"))):
    z = np.load(f)["body_pos_w"][:, [_LEFT_ANKLE, _RIGHT_ANKLE], 2].max(axis=0)
    assert np.all(z > 0.25), (f, z)
  f = "walk_bck_vx-650_vy+000_wz+000.npz"
  a, b = np.load(robust / f)["joint_pos"], np.load(walk / f)["joint_pos"]
  assert np.array_equal(a, b)


def test_robust_and_regular_walk_share_one_foot_phase():
  robust = LIBRARY_SPECS[_LIBRARY].tracking_dir
  walk = LIBRARY_SPECS["walk_unicycle"].tracking_dir
  peaks = []
  for d in (robust, walk):
    z = np.load(d / "walk_fwd_vx+750_vy+000_wz+000.npz")["body_pos_w"]
    z = z[:, [_LEFT_ANKLE, _RIGHT_ANKLE], 2]
    peaks.append(np.argmax(z, axis=0) / len(z))
  gap = np.abs((peaks[0] - peaks[1] + 0.5) % 1.0 - 0.5)
  assert np.all(gap < 0.08), peaks
