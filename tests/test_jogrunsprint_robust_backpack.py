"""Tests for the G1 jog + robust run (+ robust sprint) backpack tasks and libraries."""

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


def _vx(path: str) -> float:
  """A clip's vx label [m/s], from its file name."""
  m = re.search(r"_vx([+-]\d+)_", path)
  assert m is not None, path
  return int(m.group(1)) / 1000


@pytest.mark.parametrize(
  "task, library, vx_max",
  [
    ("G1-JogRun-Unicycle-Robust-Backpack", "jogrun_robust", 2.5),
    ("G1-JogRunSprint-Unicycle-Robust-Backpack", "jogrunsprint_robust", 2.8),
  ],
)
def test_task_uses_robust_library(task, library, vx_max):
  cfg = load_env_cfg(task)
  assert cfg.scene.entities["robot"].spec_fn is bp.get_backpack_spec
  cmd = cfg.commands["motion"]
  assert isinstance(cmd, UnicycleMotionCommandCfg)
  assert cmd.motion_dir == str(LIBRARY_SPECS[library].tracking_dir)
  assert cmd.vx_fwd_range == (0.5, vx_max)
  assert cmd.twist_command_range[0][1] == vx_max


@pytest.mark.parametrize(
  "library, bands",
  [
    ("jogrun_robust", {"jog_fwd": (0.5, 1.4), "run_fwd": (1.5, 2.5)}),
    (
      "jogrunsprint_robust",
      {"jog_fwd": (0.5, 1.4), "run_fwd": (1.5, 2.4), "sprint_fwd": (2.5, 2.8)},
    ),
  ],
)
def test_forward_bands(library, bands):
  d = LIBRARY_SPECS[library].tracking_dir
  for fam, (lo, hi) in bands.items():
    vx = sorted({_vx(f) for f in glob.glob(str(d / f"{fam}_vx*.npz"))})
    assert vx[0] == pytest.approx(lo) and vx[-1] == pytest.approx(hi), (fam, vx)


@pytest.mark.parametrize(
  "library, families",
  [
    ("jogrun_robust", ("jog_fwd", "run_fwd")),
    ("jogrunsprint_robust", ("jog_fwd", "run_fwd", "sprint_fwd")),
  ],
)
def test_families_share_one_foot_phase(library, families):
  d = LIBRARY_SPECS[library].tracking_dir
  peaks = {}
  for fam in families:
    f = sorted(glob.glob(str(d / f"{fam}_vx*_wz+000.npz")))[0]
    z = np.load(f)["body_pos_w"][:, [_LEFT_ANKLE, _RIGHT_ANKLE], 2]
    peaks[fam] = np.argmax(z, axis=0) / len(z)
  for fam, p in peaks.items():
    gap = np.abs((p - peaks["jog_fwd"] + 0.5) % 1.0 - 0.5)
    assert np.all(gap < 0.08), (fam, p, peaks["jog_fwd"])
