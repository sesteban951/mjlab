"""RL configs for the G1 jog + robust run (+ robust sprint) tasks."""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.jogrunsprint_custom.config.g1.rl_cfg import (
  unitree_g1_jogrunsprint_ppo_runner_cfg,
)


def unitree_g1_jogrun_robust_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The JogRunSprint runner cfg under its own experiment name."""
  cfg = unitree_g1_jogrunsprint_ppo_runner_cfg()
  cfg.experiment_name = "g1_jogrun_robust"
  return cfg


def unitree_g1_jogrunsprint_robust_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The JogRunSprint runner cfg under its own experiment name."""
  cfg = unitree_g1_jogrunsprint_ppo_runner_cfg()
  cfg.experiment_name = "g1_jogrunsprint_robust"
  return cfg
