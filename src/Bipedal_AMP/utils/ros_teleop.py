# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ROS 2 Twist -> velocity command bridge for the Bipedal_AMP direct environment.

Subscribes to a ``geometry_msgs/msg/Twist`` topic (e.g. ``/cmd_vel`` from ``teleop_twist_joy``) and maps
``linear.x`` -> forward speed, ``linear.y`` -> leftward speed and ``angular.z`` -> yaw rate. These are the same axes
as the env's command (the robot's heading frame: x forward, y left), so no remapping is needed, unlike the
URDE_biped manager-based task whose body frame is rotated 90 degrees.

The command is clipped to the env's training ranges by default, since the policy has never seen anything outside
them. If no message arrives for ``timeout_s`` the command drops to zero (stand still), so a dropped controller
doesn't leave the robot walking.

Must be constructed after :func:`enable_ros2_bridge` (which needs a live ``SimulationApp``): ``rclpy`` here is the
build shipped with Isaac Sim, not a system install.
"""

from __future__ import annotations

import importlib.util
import os
import time

import torch

_ROS_ENV_HELP = """Isaac Sim's ROS 2 bridge didn't start, so rclpy isn't available.
Its bundled ROS 2 libraries must be set up *before* the process starts:

    export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTDDS_BUILTIN_TRANSPORTS=UDPv4
    export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib

docker/docker-compose.yaml sets these, but only for containers started after that change: exit and start a new
one with `docker compose -f docker/docker-compose.yaml run --rm isaac`.
Currently: ROS_DISTRO={distro!r}, LD_LIBRARY_PATH={ld!r}"""


def enable_ros2_bridge() -> None:
    """Enable Isaac Sim's ROS 2 bridge extension (needs a live SimulationApp). Safe to call twice.

    Raises:
        RuntimeError: If ``rclpy`` still can't be imported afterwards, with how to fix the environment.
    """
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    if not manager.is_extension_enabled("isaacsim.ros2.bridge"):
        manager.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
    if importlib.util.find_spec("rclpy") is None:
        raise RuntimeError(
            _ROS_ENV_HELP.format(distro=os.environ.get("ROS_DISTRO"), ld=os.environ.get("LD_LIBRARY_PATH"))
        )


class TeleopVelocityCommand:
    """Latest Twist from ROS 2 as an (vx, vy, yaw rate) command, polled once per env step."""

    def __init__(
        self,
        topic: str = "/cmd_vel",
        low: tuple[float, float, float] | None = None,
        high: tuple[float, float, float] | None = None,
        timeout_s: float = 0.5,
    ):
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.node import Node

        self._low = low
        self._high = high
        self._timeout_s = timeout_s
        self._cmd = [0.0, 0.0, 0.0]
        self._stamp = 0.0
        self._warned_stale = False

        if not rclpy.ok():
            rclpy.init()

        outer = self

        class _TeleopSubscriber(Node):
            def __init__(self) -> None:
                super().__init__("bipedal_amp_teleop_bridge")
                self.create_subscription(Twist, topic, self._on_twist, 10)

            def _on_twist(self, msg: Twist) -> None:
                outer._cmd = [msg.linear.x, msg.linear.y, msg.angular.z]
                outer._stamp = time.monotonic()
                outer._warned_stale = False

        self._node = _TeleopSubscriber()
        self.topic = topic

    def __call__(self, num_envs: int, device: torch.device | str) -> torch.Tensor:
        """Process pending messages and return the command for every env, shape (num_envs, 3)."""
        import rclpy

        rclpy.spin_once(self._node, timeout_sec=0.0)
        cmd = list(self._cmd)
        if self._timeout_s > 0 and time.monotonic() - self._stamp > self._timeout_s:
            if self._stamp > 0 and not self._warned_stale:
                print(f"[WARN] No Twist on {self.topic} for {self._timeout_s} s: commanding zero velocity.")
                self._warned_stale = True
            cmd = [0.0, 0.0, 0.0]
        out = torch.tensor(cmd, dtype=torch.float32, device=device)
        if self._low is not None and self._high is not None:
            out = torch.clamp(out, torch.tensor(self._low, device=device), torch.tensor(self._high, device=device))
        return out.expand(num_envs, 3)

    def close(self) -> None:
        self._node.destroy_node()
