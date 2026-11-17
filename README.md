# Bipedal_AMP

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The registered tasks are:
- `BipedalAmp-Locomotion-Urde-Biped-Direct`: URDE biped walking from a velocity command, styled by AMP
- `BipedalAmp-Locomotion-Urde-Biped-Direct-Play`: same, with the play-only settings of `LocomotionEnvCfg_PLAY` in
  `env_cfg.py`. The play scripts find its `--checkpoint latest/best` under the training task's runs.

## The AMP task

Adapted from Isaac Lab's `humanoid_amp`. The env reward tracks a velocity command (vx, vy, yaw rate); skrl adds the
discriminator's style reward. Reference motions are the 50 retargeted LAFAN1 walking segments in
`src/Bipedal_AMP/assets/data/motions/urde_biped_amp` (30 fps, read by the multi-file loader in
`tasks/locomotion_direct/motions`). See the docstrings of `env.py` and `env_cfg.py` for what changed from the stock
task.

In the Isaac workspace container (from `/workspace/isaac_projects/Bipedal_AMP`):

```bash
python scripts/skrl/train.py --task BipedalAmp-Locomotion-Urde-Biped-Direct
python scripts/skrl/play.py --task BipedalAmp-Locomotion-Urde-Biped-Direct-Play --checkpoint latest
```

TensorBoard (`logs/skrl/urde_biped_amp`) shows, next to skrl's own metrics:
`Discriminator / accuracy*`; `Agent Performance / *`: `track_vx`, `track_vy`, `track_wz` (velocity achieved as a
percentage of the command on each axis), `terminated` (% of episodes ending in a fall) and `episode_length` (s); and `Agent Info / *`, mean and peak |velocity| and |torque| per joint type over an episode,
averaged over both legs.

### Drive a policy from a gamepad (ROS 2)

`play_teleop.py` replaces the random command with a `geometry_msgs/msg/Twist` (linear.x forward, linear.y left,
angular.z yaw rate). The Twist is read as a fraction of the training range in `env_cfg.py` (`command_ranges`):
+1 is the axis maximum and -1 its minimum, so the gamepad config's 0.5 / turbo 1.0 means half / full training
speed. It runs one robot with no episode time-out. The container reaches the host's ROS 2 Jazzy through Isaac Sim's bundled libraries
(set up in `docker/docker-compose.yaml`), so nothing ROS-related is installed in the image.

```bash
# host: gamepad -> /cmd_vel (TWIP-ROS2's launch file; gamepad:=xbox or use_keyboard:=true also work)
ros2 launch twip joystick.launch.py

# container, from /workspace/isaac_projects/Bipedal_AMP (run `xhost +local:` on the host for the viewer)
python scripts/skrl/play_teleop.py --task BipedalAmp-Locomotion-Urde-Biped-Direct-Play --checkpoint latest \
    --visualizer kit --real-time
```

Options: `--teleop_topic` (default `/cmd_vel`), `--absolute_twist` (Twist in m/s and rad/s, e.g. for Nav2),
`--no_clip`, `--teleop_timeout` (stand still after this many seconds without a message; default 0 = off, keep it
off for `teleop_twist_keyboard`, which publishes only on key presses).

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the project environment. The default
environment uses the Newton backend and does not install Isaac Sim:

```bash
uv sync
```

This project's `pyproject.toml` uses editable relative paths to an Isaac Lab source checkout. Update
`[tool.uv.sources]` if either directory moves.

The project forwards every optional extra declared by the Isaac Lab package used to create it, including physics,
rendering, visualizer, RL, teleoperation, and development features. Inspect `pyproject.toml` for the complete list and
pass each required extra to `uv run`:

```bash
# Standalone OV PhysX
uv run --extra ovphysx isaaclab random_agent --task <TASK_NAME> physics=ovphysx

# Isaac Sim with PhysX and RTX rendering
uv run --extra isaacsim isaaclab random_agent --task <TASK_NAME> physics=isaacsim_physx

# Isaac Sim with the Rerun visualizer
uv run --extra isaacsim --extra rerun isaaclab random_agent --task <TASK_NAME> --viz rerun
```

The `all` extra forwards Isaac Lab's `all` selection. The `ov` extra installs both the `ovphysx` and `ovrtx` runtimes;
you can also select either independently. Commit `pyproject.toml` and `uv.lock` so collaborators use the same
environment.

## Run the tasks

Replace the placeholders below with a task listed above and a selected RL library.

```bash
# List this project's environments and their available presets
uv run isaaclab list_envs --show_presets

# Exercise an environment without a trained policy
uv run isaaclab zero_agent --task <TASK_NAME> --num_envs 16
uv run isaaclab random_agent --task <TASK_NAME> --num_envs 16

# Train and play
uv run isaaclab train --rl_library <RL_LIBRARY> --task <TASK_NAME>
uv run isaaclab play --rl_library <RL_LIBRARY> --task <TASK_NAME> --checkpoint latest

# Distributed training
uv run isaaclab train_multigpu --rl_library <RL_LIBRARY> --task <TASK_NAME> --num_gpus 2

# Benchmark startup, runtime, training, or play
uv run isaaclab benchmark runtime --task <TASK_NAME> --num_envs 16 --num_steps 1000
uv run isaaclab benchmark training --rl_library <RL_LIBRARY> --task <TASK_NAME> --max_iterations 10
```

Use `physics=<PRESET>` to select one of the presets shown by `isaaclab list_envs`.

## Project structure

Task families live in `src/Bipedal_AMP/tasks`. Within a manager-based family, task-wide MDP terms live in `mdp`, while
robot-specific scenes, registrations, and agent configurations live in `config/urde_biped`. Add another robot by
creating a sibling of `config/urde_biped`; add another task by creating a sibling task-family directory.

## Project assets

Keep project-owned USD files and related data under `src/Bipedal_AMP/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from Bipedal_AMP.assets import BIPEDAL_AMP_ASSETS_DIR

robot_usd_path = BIPEDAL_AMP_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `Bipedal_AMP.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

To configure VS Code or Cursor, run the `setup_python_env` task or invoke its command directly:

```bash
uv run isaaclab --editor
```

The setup command selects the active interpreter and writes a git-ignored `pyrightconfig.json`. The resulting
configuration inherits the project's checked-in Pyright settings and adds the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

When using the `isaacsim` extra, include it while generating the editor configuration so the command can discover the
Isaac Sim installation:

```bash
uv run --extra isaacsim isaaclab --editor
```

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.
