# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained Bipedal_AMP checkpoint driven by a ROS 2 Twist (e.g. a gamepad through ``teleop_twist_joy``).

Same as ``play.py`` (every ``isaaclab play`` argument works), plus:

* ``--teleop_topic`` (default ``/cmd_vel``): ``geometry_msgs/msg/Twist`` topic; linear.x forward, linear.y left,
  angular.z yaw rate.
* ``--no_clip``: don't clip the command to the training ranges.
* ``--teleop_timeout`` (default 0.5 s): stand still if no message arrives for this long (0 disables).

One robot and no episode time-out by default (``--num_envs`` overrides). Example::

    python scripts/skrl/play_teleop.py --task BipedalAmp-Locomotion-Urde-Biped-Direct-Play --checkpoint latest \\
        --visualizer kit --real-time
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

import Bipedal_AMP.tasks  # noqa: E402, F401  (registers the tasks)
from isaaclab_rl.entrypoints.backends import play_skrl  # noqa: E402

teleop_parser = argparse.ArgumentParser(add_help=False)
teleop_parser.add_argument("--teleop_topic", type=str, default="/cmd_vel")
teleop_parser.add_argument("--no_clip", action="store_true", default=False)
teleop_parser.add_argument("--teleop_timeout", type=float, default=0.5)


def _with_teleop(create_env, teleop_args):
    def wrapped(task, env_cfg, args_cli, **kwargs):
        if args_cli.num_envs is None:
            env_cfg.scene.num_envs = 1
        env_cfg.episode_length_s = 1.0e6  # drive until the robot falls, not until a time-out

        env = create_env(task, env_cfg, args_cli, **kwargs)

        # the ROS 2 bridge needs a live SimulationApp, so it's enabled here and not at import time
        from Bipedal_AMP.utils.ros_teleop import TeleopVelocityCommand, enable_ros2_bridge

        enable_ros2_bridge()

        r = env_cfg.command_ranges
        clip = not teleop_args.no_clip
        teleop = TeleopVelocityCommand(
            topic=teleop_args.teleop_topic,
            low=(r.lin_vel_x[0], r.lin_vel_y[0], r.ang_vel_z[0]) if clip else None,
            high=(r.lin_vel_x[1], r.lin_vel_y[1], r.ang_vel_z[1]) if clip else None,
            timeout_s=teleop_args.teleop_timeout,
        )
        env.unwrapped.command_source = teleop
        print(f"[INFO] Teleop bridge listening on {teleop_args.teleop_topic} (geometry_msgs/msg/Twist)")
        if clip:
            print(
                f"[INFO] Commands clipped to vx {r.lin_vel_x}, vy {r.lin_vel_y}, yaw rate {r.ang_vel_z} "
                "(the training ranges; --no_clip to disable)"
            )
        return env

    return wrapped


if __name__ == "__main__":
    teleop_args, argv = teleop_parser.parse_known_args(sys.argv[1:])
    if not any(a == "--algorithm" or a.startswith("--algorithm=") or a == "--agent" for a in argv):
        argv += ["--algorithm", "AMP"]
    play_skrl.create_isaaclab_env = _with_teleop(play_skrl.create_isaaclab_env, teleop_args)
    play_skrl.run(argv)
