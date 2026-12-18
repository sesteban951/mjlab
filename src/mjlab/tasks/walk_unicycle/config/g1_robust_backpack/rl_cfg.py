"""RL config for the G1 unicycle walking task on the robust forward walk, backpack robot."""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.walk_unicycle.config.g1_backpack.rl_cfg import (
  unitree_g1_walk_unicycle_backpack_ppo_runner_cfg,
)


def unitree_g1_walk_unicycle_robust_backpack_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The backpack walk runner cfg under its own experiment name."""
  cfg = unitree_g1_walk_unicycle_backpack_ppo_runner_cfg()
  cfg.experiment_name = "g1_walk_unicycle_robust_backpack"
  return cfg
