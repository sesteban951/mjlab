import tyro

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.scene import SceneCfg
from mjlab.scripts.train import TrainConfig
from mjlab.terrains import TerrainEntityCfg


def test_tyro_defaults():
  """Regression test for #677 due to incompatibilities between declared types and
  default values of the env configs.
  """
  tyro.cli(
    TrainConfig,
    default=TrainConfig(
      env=ManagerBasedRlEnvCfg(
        decimation=5,
        scene=SceneCfg(
          terrain=TerrainEntityCfg(),
        ),
      ),
      agent=RslRlOnPolicyRunnerCfg(),
    ),
    config=(
      tyro.conf.AvoidSubcommands,
      tyro.conf.FlagConversionOff,
    ),
    args=[],
  )


def test_train_defaults_to_4096_envs_for_every_task():
  """`uv run train <task>` trains 4096 envs unless --env.scene.num-envs is given;
  the task configs themselves (what play and the tests build) are left alone."""
  import mjlab
  import mjlab.tasks  # noqa: F401  Populate the task registry.
  from mjlab.scripts.train import DEFAULT_NUM_ENVS
  from mjlab.tasks.registry import list_tasks, load_env_cfg

  assert DEFAULT_NUM_ENVS == 4096
  tasks = list_tasks()
  assert tasks
  for task in tasks:
    assert TrainConfig.from_task(task).env.scene.num_envs == 4096, task
  task = "G1-Walk-Unicycle-Robust-Backpack"
  assert load_env_cfg(task).scene.num_envs == 1
  args = tyro.cli(
    TrainConfig,
    default=TrainConfig.from_task(task),
    config=mjlab.TYRO_FLAGS,
    args=["--env.scene.num-envs", "64"],
  )
  assert args.env.scene.num_envs == 64
