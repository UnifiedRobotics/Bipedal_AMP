# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AMP velocity-tracking task for the URDE biped (adapted from Isaac Lab's ``humanoid_amp``)."""

from __future__ import annotations

import os

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from Bipedal_AMP.assets import BIPEDAL_AMP_MOTIONS_DIR
from Bipedal_AMP.assets.urde_biped import URDE_BIPED_CFG

NUM_JOINTS = 10
NUM_KEY_BODIES = 2

AMP_OBS_PER_FRAME = 2 * NUM_JOINTS + 1 + 6 + 3 + 3 + 3 * NUM_KEY_BODIES
"""joint pos + joint vel + root height + root tilt (tangent, normal) + root lin vel + root ang vel + feet pos."""

POLICY_OBS = 3 + 3 + 3 + 3 + 3 * NUM_JOINTS
"""projected gravity + root lin vel + root ang vel + command + joint pos + joint vel + last action."""


@configclass
class LocomotionSceneCfg(InteractiveSceneCfg):
    """Robot on flat ground."""

    robot: ArticulationCfg = URDE_BIPED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        collision_group=-1,
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0)
        ),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )


@configclass
class CommandRangesCfg:
    """Velocity command ranges, in the robot's heading frame (x forward, y left).

    Chosen from the motion data (1st to 99th percentile: forward -0.8..1.35 m/s, lateral +-0.75 m/s, yaw rate
    +-3 rad/s) and capped at 1.2 m/s forward. Commands the data doesn't cover would make the task reward and the
    style reward pull against each other.
    """

    lin_vel_x: tuple[float, float] = (-0.8, 1.35)
    lin_vel_y: tuple[float, float] = (-0.75, 0.75)
    ang_vel_z: tuple[float, float] = (-3.0, 3.0)


@configclass
class LocomotionEnvCfg(DirectRLEnvCfg):
    """URDE biped AMP + velocity command task."""

    # -- timing: 120 Hz physics, 30 Hz policy (the motion data is 30 fps, so 2-frame AMP windows line up)
    decimation: int = 4
    episode_length_s: float = 20.0

    # -- spaces
    action_space: int = NUM_JOINTS
    observation_space: int = POLICY_OBS
    state_space: int = 0
    num_amp_observations: int = 2
    amp_observation_space: int = AMP_OBS_PER_FRAME

    # -- motion data
    motion_dir: str = os.environ.get("BIPEDAL_AMP_MOTIONS", str(BIPEDAL_AMP_MOTIONS_DIR / "urde_biped_amp"))
    """Folder of ``.npz`` motion segments. Pick one with ``--motions`` in the train/play scripts (which sets the
    ``BIPEDAL_AMP_MOTIONS`` environment variable)."""
    reference_body: str = "hips_y"
    key_body_names: tuple[str, ...] = ("left_foot", "right_foot")
    motion_augment: tuple[str, ...] = ()
    """Extra copies of the motion data (see ``MultiMotionLoader``). ``reverse`` (time-flipped) turns the forward
    walking into backward walking: the raw data has only ~6% backward and ~3% pure side-stepping, far less than the
    commands ask for. ``mirror`` (left/right) makes lateral steps and turns symmetric. ``()`` (default) = data as
    recorded. Leave it off when training on a folder that already holds exported copies
    (``scripts/export_augmented_motions.py``), or they get augmented twice."""

    # -- resets
    reset_strategy: str = "random"
    """``default`` (init pose), ``random`` (random motion frames), ``random-start`` (start of random segments)."""
    reset_height_offset: float = 0.01
    """Lift added to the motion's root height at reset, so the feet start just above the floor [m]."""
    early_termination: bool = True
    termination_height: float = 0.45
    """Episode ends if ``hips_y`` drops below this [m]. Standing height is 0.79 m; the data never goes below 0.70."""
    termination_tilt: float = 1.0
    """Episode ends if ``hips_y`` tilts more than this from upright [rad]."""

    # -- actions
    action_mapping: str = "motion"
    """How actions map to joint targets.

    * ``motion``: zero action = the joint's average position over the gait data; +1 reaches the upper joint
      limit and -1 the lower one (each side scaled separately), so the full range set in the USD stays usable.
    * ``limits`` (stock ``humanoid_amp``): centre = middle of the joint limits, scale = full limit range.

    Either way, targets are clamped to the physical (soft) joint limits.
    """

    # -- commands
    command_ranges: CommandRangesCfg = CommandRangesCfg()
    command_resample_time_s: tuple[float, float] = (4.0, 8.0)
    rel_standing_envs: float = 0.05
    """Fraction of commands that are zero (standing still)."""
    single_axis_command_prob: float = 0.0
    """Fraction of commands with only one non-zero axis (vx, vy or yaw rate, picked uniformly), so pure backward
    walking and pure side-stepping are trained on their own, not only mixed with the other axes."""
    command_from_motion_prob: float = 0.5
    """At a ``random`` reset, chance that the first command is the motion's own velocity at the sampled frame
    (clipped to the ranges), so the start state and the command agree."""

    # -- task reward (the env reward; skrl scales it by ``task_reward_scale`` and adds the style reward)
    lin_vel_reward_weight: float = 1.0
    ang_vel_reward_weight: float = 0.5
    tracking_sigma: float = 0.25
    """Width of the tracking kernel, exp(-e^2 / sigma), where e is each axis's error divided by that axis's largest
    command magnitude (from ``command_ranges``). At 0.25, missing by 25% of the range keeps 78% of the reward, by
    50% keeps 37%, and ignoring a full-range command keeps 2%, the same on every axis."""

    # -- policy observation noise (policy inputs only, never the AMP observation). Off until a policy walks.
    policy_obs_noise: bool = False
    noise_lin_vel: float = 0.1
    noise_ang_vel: float = 0.2
    noise_gravity: float = 0.05
    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 1.5

    # -- monitoring
    flight_height_margin: float = 0.03
    """A foot counts as airborne when it is this much higher than the motion data's low foot (5th percentile of the
    lower foot's height) [m]. Used only for the ``Gait/both_feet_airborne`` metric, which is ~0.016 on the motion
    data itself (threshold 0.108 m); a hopping gait reads far higher."""
    direction_threshold: float = 0.2
    """Command magnitude [m/s] above which ``Tracking/vx_error_backward`` and ``Tracking/vy_error_lateral`` count a
    step as backward or lateral."""
    nominal_torque: dict[str, float] = {"hip_y": 55.0, "knee": 8.0, "other": 8.0}
    """Continuous torque ratings [N·m]; episode RMS torque is logged against these."""

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=4,
        physics=PhysxCfg(gpu_found_lost_pairs_capacity=2**23, gpu_total_aggregate_pairs_capacity=2**23),
    )
    scene: LocomotionSceneCfg = LocomotionSceneCfg(num_envs=2048, env_spacing=2.5, replicate_physics=True)

    def __post_init__(self) -> None:
        self.sim.render_interval = self.decimation


@configclass
class LocomotionEnvCfg_PLAY(LocomotionEnvCfg):
    """Play-only settings (task ``BipedalAmp-Locomotion-Urde-Biped-Direct-Play``). Put anything that should differ
    from training here. The play scripts find this task's checkpoints under the training task's runs."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 60.0
        self.policy_obs_noise = False
