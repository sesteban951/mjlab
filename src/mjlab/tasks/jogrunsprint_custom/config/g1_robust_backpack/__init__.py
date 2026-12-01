from mjlab.tasks.gait_library.runner import LibraryTrackingOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import (
  unitree_g1_jogrun_robust_backpack_env_cfg,
  unitree_g1_jogrunsprint_robust_backpack_env_cfg,
)
from .rl_cfg import (
  unitree_g1_jogrun_robust_backpack_ppo_runner_cfg,
  unitree_g1_jogrunsprint_robust_backpack_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="G1-JogRun-Unicycle-Robust-Backpack",
  env_cfg=unitree_g1_jogrun_robust_backpack_env_cfg(),
  play_env_cfg=unitree_g1_jogrun_robust_backpack_env_cfg(play=True),
  rl_cfg=unitree_g1_jogrun_robust_backpack_ppo_runner_cfg(),
  runner_cls=LibraryTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-JogRunSprint-Unicycle-Robust-Backpack",
  env_cfg=unitree_g1_jogrunsprint_robust_backpack_env_cfg(),
  play_env_cfg=unitree_g1_jogrunsprint_robust_backpack_env_cfg(play=True),
  rl_cfg=unitree_g1_jogrunsprint_robust_backpack_ppo_runner_cfg(),
  runner_cls=LibraryTrackingOnPolicyRunner,
)
