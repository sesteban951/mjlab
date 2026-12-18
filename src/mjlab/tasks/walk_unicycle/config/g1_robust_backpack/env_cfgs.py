"""G1 unicycle walking on the robust forward walk, on the backpack robot.

``G1-Walk-Unicycle-Backpack`` on a robust grid.

The forward arcs come from the robust family of the g1-gait-library repo
(``walk_fwd_robust``): the same periodic strides, each solved against rough terrain, so
the legs lift higher. Backward arcs, pivots and idle are the regular walk library's.
Forward vx stops where the robust grid stops, 0.8 m/s (the regular walk reaches 0.9).
Everything else, including flat ground and the backpack, is the parent task's.

Build: ``build_library`` walk_fwd_robust, then walk_unicycle_robust (after jog_unicycle
and walk_unicycle).
"""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.gait_library.library import LIBRARY_SPECS
from mjlab.tasks.jog_unicycle.mdp.commands import (
  UnicycleMotionCommandCfg,
  span_normalized_weights,
)
from mjlab.tasks.walk_unicycle.config.g1.env_cfgs import VX_BCK_RANGE, WZ_RANGE
from mjlab.tasks.walk_unicycle.config.g1_backpack.env_cfgs import (
  unitree_g1_walk_unicycle_backpack_env_cfg,
)

SPEC = LIBRARY_SPECS["walk_unicycle_robust"]
# Top forward speed of the library: the robust walk grid ends at 0.8.
VX_MAX = 0.80


def unitree_g1_walk_unicycle_robust_backpack_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Walk library with the robust forward arcs, forward vx 0.5-0.8 m/s, backpack robot."""
  cfg = unitree_g1_walk_unicycle_backpack_env_cfg(play=play)
  motion_dir = str(SPEC.tracking_dir)
  old = cfg.commands["motion"]
  assert isinstance(old, UnicycleMotionCommandCfg)
  vx_fwd = old.vx_fwd_range if play else (old.vx_fwd_range[0], VX_MAX)
  cfg.commands["motion"] = replace(
    old,
    motion_dir=motion_dir,
    allow_ragged=SPEC.ragged,
    motion_file=motion_dir,  # unused by the loader; the tracking-task guard wants a path
    twist_command_range=(
      (VX_BCK_RANGE[0], VX_MAX),
      (0.0, 0.0),
      (-WZ_RANGE[1], WZ_RANGE[1]),
    ),
    twist_metric_weights=span_normalized_weights(
      (VX_BCK_RANGE[0], VX_MAX), (-WZ_RANGE[1], WZ_RANGE[1])
    ),
    vx_fwd_range=vx_fwd,
  )
  return cfg
