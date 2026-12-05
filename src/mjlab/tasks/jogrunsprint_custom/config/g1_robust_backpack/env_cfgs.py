"""G1 jog + robust run (+ robust sprint) on the backpack robot.

``G1-JogRunSprint-Unicycle-Backpack`` on robust grids.

The run and sprint clips come from the robust families of the g1-gait-library repo
(``run_fwd_robust``, ``sprint_fwd_robust``): the same periodic strides, each solved
against rough terrain, so the legs lift higher. The jog part (forward arcs below 1.5 m/s,
backward arcs, pivots, idle) is the regular jog library. Forward vx stops where the robust
grids stop: 2.5 m/s for jog + run, 2.8 m/s with the sprint. The robot carries the compute
backpack (1.5 kg, ``g1_constants_backpack``). Everything else, including flat ground, is
the parent task's.

Build: ``build_library`` run_fwd_robust, sprint_fwd_robust, then jogrun_robust and
jogrunsprint_robust (after jog_unicycle).
"""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.gait_library.library import LIBRARY_SPECS
from mjlab.tasks.jog_unicycle.mdp.commands import (
  UnicycleMotionCommandCfg,
  span_normalized_weights,
)
from mjlab.tasks.jogrunsprint_custom.config.g1.env_cfgs import VX_BCK_RANGE, WZ_RANGE
from mjlab.tasks.jogrunsprint_custom.config.g1_backpack.env_cfgs import (
  unitree_g1_jogrunsprint_backpack_env_cfg,
)

# Top forward speed of each library: the robust run grid ends at 2.5, the sprint at 2.8.
JOGRUN_VX_MAX = 2.50
JOGRUNSPRINT_VX_MAX = 2.80


def _robust_env_cfg(library: str, vx_max: float, play: bool) -> ManagerBasedRlEnvCfg:
  """The backpack JogRunSprint env on ``LIBRARY_SPECS[library]``, forward vx to vx_max."""
  cfg = unitree_g1_jogrunsprint_backpack_env_cfg(play=play)
  spec = LIBRARY_SPECS[library]
  motion_dir = str(spec.tracking_dir)
  old = cfg.commands["motion"]
  assert isinstance(old, UnicycleMotionCommandCfg)
  vx_fwd = old.vx_fwd_range if play else (old.vx_fwd_range[0], vx_max)
  cfg.commands["motion"] = replace(
    old,
    motion_dir=motion_dir,
    allow_ragged=spec.ragged,
    motion_file=motion_dir,  # unused by the loader; the tracking-task guard wants a path
    twist_command_range=(
      (VX_BCK_RANGE[0], vx_max),
      (0.0, 0.0),
      (-WZ_RANGE[1], WZ_RANGE[1]),
    ),
    twist_metric_weights=span_normalized_weights(
      (VX_BCK_RANGE[0], vx_max), (-WZ_RANGE[1], WZ_RANGE[1])
    ),
    vx_fwd_range=vx_fwd,
  )
  return cfg


def unitree_g1_jogrun_robust_backpack_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Jog library + robust run, forward vx 0.5-2.5 m/s, backpack robot."""
  return _robust_env_cfg("jogrun_robust", JOGRUN_VX_MAX, play)


def unitree_g1_jogrunsprint_robust_backpack_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Jog library + robust run + robust sprint, forward vx 0.5-2.8 m/s, backpack robot."""
  return _robust_env_cfg("jogrunsprint_robust", JOGRUNSPRINT_VX_MAX, play)
