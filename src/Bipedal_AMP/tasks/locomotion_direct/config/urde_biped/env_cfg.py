# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AMP velocity-tracking task for the URDE biped (adapted from Isaac Lab's ``humanoid_amp``).

The settings are grouped like a manager-based env config (scene, actions, commands, observations, resets, rewards,
terminations), plus ``amp`` for the motion data and discriminator input and ``metrics`` for tensorboard. This is a
Direct env, so the groups only hold settings: the logic is in ``env.py``, in sections with the same names. (The
manager-based ``events`` group is called ``resets`` here: ``DirectRLEnv`` reserves ``cfg.events`` for an
``EventManager`` of ``EventTermCfg`` terms.)

Override from the command line with the group path, e.g. ``env.rewards.tracking_sigma=0.5`` or
``env.resets.strategy=default``.
"""

from __future__ import annotations

import os

from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sensors import ContactSensorCfg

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


##
# Scene
##

# The robot's links are nested in the USD (hips_y/left_hip_z/left_hip_x/left_thigh/left_shin/left_foot), and the
# contact sensor looks for its bodies as "<parent path>/<name regex>", so each foot gets its own sensor with its full
# path (as in the URDE_biped project).
ROBOT_ROOT_BODY_PATH = "{ENV_REGEX_NS}/Robot/Geometry/base_link/hips_y"
LEFT_FOOT_PATH = f"{ROBOT_ROOT_BODY_PATH}/left_hip_z/left_hip_x/left_thigh/left_shin/left_foot"
RIGHT_FOOT_PATH = f"{ROBOT_ROOT_BODY_PATH}/right_hip_z/right_hip_x/right_thigh/right_shin/right_foot"

FOOT_CONTACT_SENSOR_CFG = ContactSensorCfg(
    prim_path=LEFT_FOOT_PATH,
    history_length=4,  # one env step (decimation 4) of physics-step forces
    track_air_time=True,
)
"""Net contact force on one foot link (all its collision hulls, summed) and its air / contact timers. A foot is in
contact when the normal force is above ``force_threshold`` (default 1 N)."""


@configclass
class LocomotionSceneCfg(InteractiveSceneCfg):
    """Robot on flat ground, with a contact sensor on each foot."""

    robot: ArticulationCfg = URDE_BIPED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_left_foot: ContactSensorCfg = FOOT_CONTACT_SENSOR_CFG.replace(prim_path=LEFT_FOOT_PATH)
    contact_right_foot: ContactSensorCfg = FOOT_CONTACT_SENSOR_CFG.replace(prim_path=RIGHT_FOOT_PATH)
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


##
# AMP: motion data and discriminator input
##


@configclass
class AmpCfg:
    """Reference motion data and what the discriminator sees.

    The number of history frames (``num_amp_observations``) and the per-frame size (``amp_observation_space``) stay at
    the top level of :class:`LocomotionEnvCfg`, where skrl's AMP runner looks for them.
    """

    motion_dir: str = os.environ.get("BIPEDAL_AMP_MOTIONS", str(BIPEDAL_AMP_MOTIONS_DIR / "urde_biped_amp"))
    """Folder of ``.npz`` motion segments. Pick one with ``--motions`` in the train/play scripts (which sets the
    ``BIPEDAL_AMP_MOTIONS`` environment variable)."""
    reference_body: str = "hips_y"
    """Body whose pose and velocity are the AMP root state (link frame, like the motion data)."""
    key_body_names: tuple[str, ...] = ("left_foot", "right_foot")
    """Bodies whose positions (relative to the root, heading frame) are part of the AMP observation."""
    command_conditioning: bool = False
    """Append the velocity command (vx, vy, yaw rate) to every AMP observation frame: the motion data's
    ``command_labels`` for real frames, the policy's current command for simulated ones. The discriminator then
    judges whether the motion fits *that* command, not only whether it looks like walking. Needs a labelled dataset.
    Turn on with ``--cond_disc`` (which also sets ``commands.sampling=labels``, so commands stay inside what the
    labels cover; otherwise the command alone gives the policy away)."""


##
# MDP: actions
##


@configclass
class ActionsCfg:
    """How the policy's actions become joint position targets."""

    mapping: str = "motion"
    """* ``motion``: zero action = the joint's average position over the gait data; +1 reaches the upper joint
      limit and -1 the lower one (each side scaled separately), so the full range set in the USD stays usable.
    * ``limits`` (stock ``humanoid_amp``): centre = middle of the joint limits, scale = full limit range.

    Either way, targets are clamped to the physical (soft) joint limits.
    """


##
# MDP: commands
##


@configclass
class CommandRangesCfg:
    """Velocity command ranges, in the robot's heading frame (x forward, y left).

    Chosen from the motion data (1st to 99th percentile: forward -0.8..1.35 m/s, lateral +-0.75 m/s, yaw rate
    +-3 rad/s) and capped at 1.2 m/s forward. Commands the data doesn't cover would make the task reward and the
    style reward pull against each other.
    """

    lin_vel_x: tuple[float, float] = (-1.2, 1.2)
    lin_vel_y: tuple[float, float] = (-0.75, 0.75)
    ang_vel_z: tuple[float, float] = (-2.5, 2.5)


@configclass
class CommandsCfg:
    """Velocity command (vx, vy, yaw rate) the policy is asked to follow."""

    ranges: CommandRangesCfg = CommandRangesCfg()
    resample_time_s: tuple[float, float] = (4.0, 8.0)
    """Each env keeps a command for a random time in this range, then draws a new one."""
    sampling: str = "uniform"
    """``uniform``: each axis uniform over ``ranges``. ``labels``: the ``command_labels`` of a random motion frame
    (clipped to ``ranges``), so commands follow the dataset's own speed/turn mix. Needs a labelled dataset."""
    rel_standing_envs: float = 0.05
    """Fraction of commands that are zero (standing still)."""
    single_axis_prob: float = 0.0
    """Fraction of commands with only one non-zero axis (vx, vy or yaw rate, picked uniformly), so pure backward
    walking and pure side-stepping are trained on their own, not only mixed with the other axes."""
    from_motion_prob: float = 0.5
    """At a ``random`` reset, chance that the first command is the motion's own velocity at the sampled frame
    (clipped to the ranges), so the start state and the command agree. With a labelled dataset that is the frame's
    ``command_labels`` (1 s average), otherwise the pelvis's instantaneous velocity."""


##
# MDP: observations
##


@configclass
class PolicyNoiseCfg:
    """Half-width of the uniform noise added to each policy input."""

    lin_vel: float = 0.1
    ang_vel: float = 0.2
    gravity: float = 0.05
    joint_pos: float = 0.01
    joint_vel: float = 1.5


@configclass
class ObservationsCfg:
    """Policy observation (gravity, body velocities, command, joint state, last action). The AMP observation is
    always clean (see :class:`AmpCfg`)."""

    add_noise: bool = False
    """Noise the policy inputs. Off until a policy walks."""
    noise: PolicyNoiseCfg = PolicyNoiseCfg()


##
# MDP: resets
##


@configclass
class ResetsCfg:
    """How each episode starts."""

    strategy: str = "random"
    """``default`` (the asset's init pose), ``random`` (random motion frames, i.e. reference state
    initialisation), ``random-start`` (start of random segments)."""
    height_offset: float = 0.01
    """Lift added to the motion's root height at reset, so the feet start just above the floor [m]."""


##
# MDP: rewards
##


@configclass
class RewardsCfg:
    """Task (env) reward. skrl scales it by ``task_reward_scale`` and adds the discriminator's style reward."""

    lin_vel_weight: float = 0.2
    ang_vel_weight: float = 0.2
    tracking_sigma: float = 0.25
    """Width of the tracking kernel, exp(-e^2 / sigma), where e is each axis's error divided by that axis's largest
    command magnitude (from ``commands.ranges``). At 0.25, missing by 25% of the range keeps 78% of the reward, by
    50% keeps 37%, and ignoring a full-range command keeps 2%, the same on every axis."""
    termination_penalty: float = -50.0
    """Added once, on the step an episode ends by falling (``terminations``), not on time-outs. Falling already
    loses all future reward; this makes the fall itself cost something, which matters most early in training when
    the per-step reward is small. 0 turns it off."""


##
# MDP: terminations
##


@configclass
class TerminationsCfg:
    """Early termination (falls). Time-outs come from ``episode_length_s``."""

    enabled: bool = True
    height: float = 0.45
    """Episode ends if ``hips_y`` drops below this [m]. Standing height is 0.79 m; the data never goes below 0.70."""
    tilt: float = 1.0
    """Episode ends if ``hips_y`` tilts more than this from upright [rad]."""


##
# Metrics (tensorboard)
##


@configclass
class MetricsCfg:
    """Episode metrics logged at reset (``Agent Performance``, ``Agent Info``)."""

    tracking_min_command: float = 0.1
    """Smallest command on an axis [m/s or rad/s] that counts toward the ``Agent Performance / track_*`` metrics."""
    foot_contact_sensors: tuple[str, ...] = ("contact_left_foot", "contact_right_foot")
    """Scene sensors used for the ``Agent Info / stance_*`` metrics."""


##
# Environment
##


@configclass
class LocomotionEnvCfg(DirectRLEnvCfg):
    """URDE biped AMP + velocity command task."""

    # -- timing: 120 Hz physics, 30 Hz policy (the motion data is 30 fps, so 2-frame AMP windows line up)
    decimation: int = 4
    episode_length_s: float = 20.0
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=4,
        physics=PhysxCfg(gpu_found_lost_pairs_capacity=2**23, gpu_total_aggregate_pairs_capacity=2**23),
    )

    # -- spaces (top level: DirectRLEnv and skrl's AMP runner read them here)
    action_space: int = NUM_JOINTS
    observation_space: int = POLICY_OBS
    state_space: int = 0
    num_amp_observations: int = 2
    """AMP history frames per discriminator sample."""
    amp_observation_space: int = AMP_OBS_PER_FRAME
    """Per-frame AMP observation size without the command. The env adds 3 when ``amp.command_conditioning`` is on."""

    # -- groups
    scene: LocomotionSceneCfg = LocomotionSceneCfg(num_envs=2048, env_spacing=2.5, replicate_physics=True)
    amp: AmpCfg = AmpCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    resets: ResetsCfg = ResetsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    metrics: MetricsCfg = MetricsCfg()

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
        self.observations.add_noise = False
