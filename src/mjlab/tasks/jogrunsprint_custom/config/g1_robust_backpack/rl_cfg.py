"""RL configs for the G1 jog + robust run (+ robust sprint) backpack tasks."""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.jogrunsprint_custom.config.g1_backpack.rl_cfg import (
  unitree_g1_jogrunsprint_backpack_ppo_runner_cfg,
)


def unitree_g1_jogrun_robust_backpack_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The backpack JogRunSprint runner cfg under its own experiment name."""
  cfg = unitree_g1_jogrunsprint_backpack_ppo_runner_cfg()
  cfg.experiment_name = "g1_jogrun_robust_backpack"
  return cfg


def unitree_g1_jogrunsprint_robust_backpack_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The backpack JogRunSprint runner cfg under its own experiment name."""
  cfg = unitree_g1_jogrunsprint_backpack_ppo_runner_cfg()
  cfg.experiment_name = "g1_jogrunsprint_robust_backpack"
  return cfg
