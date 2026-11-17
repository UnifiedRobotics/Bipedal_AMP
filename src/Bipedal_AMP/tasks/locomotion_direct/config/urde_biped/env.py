# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AMP velocity-tracking environment for the URDE biped.

Adapted from Isaac Lab's ``humanoid_amp`` task. What changed and why:

* **Velocity command + task reward.** The stock task returns a constant reward and has no command, so it only
  imitates. Here the env reward tracks a (vx, vy, yaw rate) command, and skrl adds the discriminator's style
  reward on top (``task_reward_scale`` / ``style_reward_scale`` in the agent config). By default the
  discriminator is not conditioned on the command: it judges whether a 2-frame transition looks like *any*
  walking in the dataset, and the task reward makes the policy pick the walking that moves at the commanded speed
  (``amp.command_conditioning`` changes that).
* **Separate policy and AMP observations.** The policy sees what the hardware can (body-frame velocities,
  gravity, joint state, command, last action) and can be noised; the discriminator sees a clean,
  heading-independent description of the motion, computed the same way for simulation and data.
* **Heading-independent AMP observation.** The stock observation is in the world frame, so the discriminator
  could tell real from fake by the direction of travel. Velocities, root tilt and foot positions are expressed
  in the root's heading (yaw) frame here.
* **Multi-file motion data**, with resets sampled from it (reference state initialisation).
* **Quaternions are xyzw** (Isaac Lab 3); the motion loader converts the wxyz data.
* **Action mapping centred on the average gait pose** (``actions.mapping = "motion"``): zero action is the mean
  joint position of the motion data, and +-1 reaches the joint limits set in the USD.

Layout: the sections below follow the groups of ``env_cfg.py`` (amp, actions, commands, observations, resets,
rewards, terminations, metrics), each one reading its own ``self.cfg.<group>``. One env step in
:class:`~isaaclab.envs.DirectRLEnv` runs:

1. ``_pre_physics_step`` (store the action, update commands), then ``_apply_action`` every physics substep;
2. ``_get_dones`` (terminations), ``_get_rewards`` (rewards + metric accumulation);
3. ``_reset_idx`` for the envs that are done (metrics logged, start state, new command);
4. ``_get_observations`` (policy observation and AMP history).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np
import torch
import warp as wp

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul, yaw_quat

from ...motions import MultiMotionLoader

if TYPE_CHECKING:
    from .env_cfg import LocomotionEnvCfg


class LocomotionEnv(DirectRLEnv):
    """URDE biped walking from a velocity command, styled by AMP."""

    cfg: LocomotionEnvCfg

    def __init__(self, cfg: LocomotionEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.robot = self.scene["robot"]
        self._init_amp()
        self._init_actions()
        self._init_commands()
        self._init_metrics()

    # ================================================================================================================
    # AMP: motion data and discriminator input (cfg.amp)
    # ================================================================================================================

    def _init_amp(self):
        c = self.cfg.amp
        self._motion_loader = MultiMotionLoader(
            c.motion_dir, device=self.device, history_frames=self.cfg.num_amp_observations - 1
        )
        if not np.isclose(self._motion_loader.dt, self.step_dt):
            print(
                f"[WARN] Motion dt {self._motion_loader.dt:.4f} s != policy dt {self.step_dt:.4f} s: the AMP history "
                "frames of simulation and data are spaced differently."
            )
        needs_labels = c.command_conditioning or self.cfg.commands.sampling == "labels"
        if needs_labels and not self._motion_loader.has_command_labels:
            raise ValueError(
                f"amp.command_conditioning / commands.sampling='labels' need 'command_labels' in every file of "
                f"{c.motion_dir} (label the dataset with label_velocity.py)."
            )

        # name -> index maps (simulation order <-> motion order)
        body_names = self.robot.data.body_names
        self.ref_body_index = body_names.index(c.reference_body)
        self.key_body_indexes = [body_names.index(n) for n in c.key_body_names]
        self.motion_dof_indexes = self._motion_loader.get_dof_index(self.robot.data.joint_names)
        self.motion_ref_body_index = self._motion_loader.get_body_index([c.reference_body])[0]
        self.motion_key_body_indexes = self._motion_loader.get_body_index(list(c.key_body_names))

        # observation history (index 0 is the newest frame)
        self.amp_frame_size = self.cfg.amp_observation_space + (3 if c.command_conditioning else 0)
        self.amp_observation_size = self.cfg.num_amp_observations * self.amp_frame_size
        self.amp_observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.amp_observation_size,))
        self.amp_observation_buffer = torch.zeros(
            (self.num_envs, self.cfg.num_amp_observations, self.amp_frame_size), device=self.device
        )
        if c.command_conditioning:
            print("[INFO] AMP discriminator is conditioned on the velocity command (labels for the motion data).")

    def _root_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """World-frame pose and velocity of the reference body (``hips_y``, link frame like the motion data)."""
        d = self.robot.data
        i = self.ref_body_index
        return (
            d.body_link_pos_w.torch[:, i],
            d.body_link_quat_w.torch[:, i],
            d.body_link_lin_vel_w.torch[:, i],
            d.body_link_ang_vel_w.torch[:, i],
        )

    def _update_amp_observation(self, root_pos, root_quat, root_lin_vel, root_ang_vel):
        """Compute this step's AMP frame from the simulation and push it into the history buffer."""
        d = self.robot.data
        amp_obs = compute_amp_obs(
            d.joint_pos.torch,
            d.joint_vel.torch,
            root_pos,
            root_quat,
            root_lin_vel,
            root_ang_vel,
            d.body_link_pos_w.torch[:, self.key_body_indexes],
        )
        if self.cfg.amp.command_conditioning:
            # the command the robot was following during this step
            amp_obs = torch.cat((amp_obs, self.commands), dim=-1)
        self.amp_observation_buffer = torch.roll(self.amp_observation_buffer, shifts=1, dims=1)
        self.amp_observation_buffer[:, 0] = amp_obs
        self.extras["amp_obs"] = self.amp_observation_buffer.view(-1, self.amp_observation_size)

    def collect_reference_motions(self, num_samples: int, current_times: np.ndarray | None = None) -> torch.Tensor:
        """AMP observations of the motion data: ``num_amp_observations`` frames ending at each time.

        Called by skrl to fill the discriminator's reference memory, and at ``random`` resets to start the history.
        """
        loader = self._motion_loader
        if current_times is None:
            current_times = loader.sample_times(num_samples)
        times = (np.expand_dims(current_times, -1) - loader.dt * np.arange(self.cfg.num_amp_observations)).flatten()
        dof_pos, dof_vel, body_pos, body_rot, body_lin_vel, body_ang_vel = loader.sample(len(times), times=times)
        r = self.motion_ref_body_index
        amp_obs = compute_amp_obs(
            dof_pos[:, self.motion_dof_indexes],
            dof_vel[:, self.motion_dof_indexes],
            body_pos[:, r],
            body_rot[:, r],
            body_lin_vel[:, r],
            body_ang_vel[:, r],
            body_pos[:, self.motion_key_body_indexes],
        )
        if self.cfg.amp.command_conditioning:
            amp_obs = torch.cat((amp_obs, loader.sample_commands(times)), dim=-1)
        return amp_obs.view(-1, self.amp_observation_size)

    # ================================================================================================================
    # Actions (cfg.actions)
    # ================================================================================================================

    def _init_actions(self):
        limits = self.robot.data.soft_joint_pos_limits.torch[0]
        self.joint_lower, self.joint_upper = limits[:, 0].clone(), limits[:, 1].clone()
        # target = offset + action * (scale_up if action > 0 else scale_down)
        mapping = self.cfg.actions.mapping
        if mapping == "motion":
            # zero action = average joint position over the gait data; +-1 reaches the joint limits
            q = self._motion_loader.dof_positions[:, self.motion_dof_indexes]
            self.action_offset = torch.clamp(q.mean(dim=0), self.joint_lower, self.joint_upper)
            self.action_scale_up = self.joint_upper - self.action_offset
            self.action_scale_down = self.action_offset - self.joint_lower
        elif mapping == "limits":
            self.action_offset = 0.5 * (self.joint_upper + self.joint_lower)
            self.action_scale_up = self.joint_upper - self.joint_lower
            self.action_scale_down = self.action_scale_up.clone()
        else:
            raise ValueError(f"Unknown actions.mapping: {mapping}")
        print("[INFO] Action mapping (joint: target at -1 / 0 / +1, limits):")
        for i, name in enumerate(self.robot.data.joint_names):
            print(
                f"    {name:20s} {self.action_offset[i] - self.action_scale_down[i]:+.3f}"
                f" / {self.action_offset[i]:+.3f} / {self.action_offset[i] + self.action_scale_up[i]:+.3f}"
                f"  [{self.joint_lower[i]:+.3f}, {self.joint_upper[i]:+.3f}]"
            )
        self.actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = actions.clone()
        # episode logs are written by the resets of this step only
        self.extras.pop("log", None)
        self._update_commands()

    def _apply_action(self):
        scale = torch.where(self.actions > 0, self.action_scale_up, self.action_scale_down)
        target = self.action_offset + scale * self.actions
        target = torch.clamp(target, self.joint_lower, self.joint_upper)
        self.robot.set_joint_position_target_index(target=target)

    # ================================================================================================================
    # Commands (cfg.commands)
    # ================================================================================================================

    def _init_commands(self):
        c = self.cfg.commands
        if c.sampling not in ("uniform", "labels"):
            raise ValueError(f"Unknown commands.sampling: {c.sampling}")
        self.commands = torch.zeros(self.num_envs, 3, device=self.device)
        self.command_time_left = torch.zeros(self.num_envs, device=self.device)
        r = c.ranges
        self._cmd_low = torch.tensor([r.lin_vel_x[0], r.lin_vel_y[0], r.ang_vel_z[0]], device=self.device)
        self._cmd_high = torch.tensor([r.lin_vel_x[1], r.lin_vel_y[1], r.ang_vel_z[1]], device=self.device)
        # per-axis error scale for the tracking reward: the largest command magnitude on that axis
        self._cmd_scale = torch.clamp(torch.maximum(self._cmd_low.abs(), self._cmd_high.abs()), min=1e-3)
        self.command_source = None
        """Optional ``callable(num_envs, device) -> (num_envs, 3)`` that replaces the random command every step
        (e.g. :class:`Bipedal_AMP.utils.ros_teleop.TeleopVelocityCommand`). ``None`` = random commands (training)."""

    def _update_commands(self):
        """Resample the commands whose time is up (called once per env step)."""
        self.command_time_left -= self.step_dt
        expired = (self.command_time_left <= 0.0).nonzero(as_tuple=False).squeeze(-1)
        if len(expired) > 0:
            self._resample_commands(expired)

    def _resample_commands(self, ids: torch.Tensor):
        c = self.cfg.commands
        n = len(ids)
        if c.sampling == "labels":
            # a random frame's velocity label, so commands follow the dataset's own mix
            cmd = self._motion_loader.sample_commands(self._motion_loader.sample_times(n))
            cmd = torch.clamp(cmd, self._cmd_low, self._cmd_high)
        else:
            cmd = self._cmd_low + (self._cmd_high - self._cmd_low) * torch.rand(n, 3, device=self.device)
        # some commands keep a single axis (pure forward/backward, pure side-step or turn in place)
        single = torch.rand(n, device=self.device) < c.single_axis_prob
        keep = torch.nn.functional.one_hot(torch.randint(0, 3, (n,), device=self.device), 3).float()
        cmd = torch.where(single.unsqueeze(-1), cmd * keep, cmd)
        standing = torch.rand(n, device=self.device) < c.rel_standing_envs
        cmd[standing] = 0.0
        self.commands[ids] = cmd
        lo, hi = c.resample_time_s
        self.command_time_left[ids] = lo + (hi - lo) * torch.rand(n, device=self.device)

    # ================================================================================================================
    # Observations (cfg.observations)
    # ================================================================================================================

    def _get_observations(self) -> dict:
        if self.command_source is not None:
            # external command (e.g. ROS 2 teleop) overrides the random one; also used by the next step's reward
            self.commands[:] = self.command_source(self.num_envs, self.device)
        d = self.robot.data
        root_pos, root_quat, root_lin_vel, root_ang_vel = self._root_state()

        # policy observation (what the robot can measure), optionally noised
        gravity = d.projected_gravity_b.torch
        lin_vel_b = quat_apply_inverse(root_quat, root_lin_vel)
        ang_vel_b = quat_apply_inverse(root_quat, root_ang_vel)
        joint_pos_rel = d.joint_pos.torch - self.action_offset
        joint_vel = d.joint_vel.torch
        if self.cfg.observations.add_noise:
            n = self.cfg.observations.noise
            gravity = gravity + _uniform_noise(gravity, n.gravity)
            lin_vel_b = lin_vel_b + _uniform_noise(lin_vel_b, n.lin_vel)
            ang_vel_b = ang_vel_b + _uniform_noise(ang_vel_b, n.ang_vel)
            joint_pos_rel = joint_pos_rel + _uniform_noise(joint_pos_rel, n.joint_pos)
            joint_vel = joint_vel + _uniform_noise(joint_vel, n.joint_vel)
        policy_obs = torch.cat((gravity, lin_vel_b, ang_vel_b, self.commands, joint_pos_rel, joint_vel, self.actions), -1)

        # AMP observation (clean, heading-independent)
        self._update_amp_observation(root_pos, root_quat, root_lin_vel, root_ang_vel)
        return {"policy": policy_obs}

    # ================================================================================================================
    # Resets (cfg.resets)
    # ================================================================================================================

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = (
                wp.to_torch(self.robot._ALL_INDICES)
                if isinstance(self.robot._ALL_INDICES, wp.array)
                else self.robot._ALL_INDICES
            )
        ids = env_ids.long() if isinstance(env_ids, torch.Tensor) else torch.as_tensor(env_ids, device=self.device)
        self._log_episode(ids)

        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)

        strategy = self.cfg.resets.strategy
        motion_cmd = None
        if strategy == "default":
            root_pose, root_vel, joint_pos, joint_vel = self._reset_strategy_default(ids)
        elif strategy.startswith("random"):
            root_pose, root_vel, joint_pos, joint_vel, motion_cmd = self._reset_strategy_random(
                ids, start="start" in strategy
            )
        else:
            raise ValueError(f"Unknown resets.strategy: {strategy}")

        self.robot.write_root_link_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        # new command (sometimes the motion's own velocity, so the start state and the command agree)
        self.actions[ids] = 0.0
        self._resample_commands(ids)
        if motion_cmd is not None and self.cfg.commands.from_motion_prob > 0.0:
            use = torch.rand(len(ids), device=self.device) < self.cfg.commands.from_motion_prob
            self.commands[ids[use]] = motion_cmd[use]
        if self.cfg.amp.command_conditioning:
            # the reset history frames come from the data with its labels; the robot follows its own command now
            self.amp_observation_buffer[ids, :, -3:] = self.commands[ids].unsqueeze(1)

    def _reset_strategy_default(self, ids: torch.Tensor):
        """The asset's init pose and velocity (``URDE_BIPED_CFG.init_state``)."""
        d = self.robot.data
        root_pose = d.default_root_pose.torch[ids].clone()
        root_pose[:, :3] += self.scene.env_origins[ids]
        return root_pose, d.default_root_vel.torch[ids].clone(), d.default_joint_pos.torch[ids].clone(), (
            d.default_joint_vel.torch[ids].clone()
        )

    def _reset_strategy_random(self, ids: torch.Tensor, start: bool = False):
        """A random motion frame (or segment start): reference state initialisation."""
        n = len(ids)
        loader = self._motion_loader
        times = loader.sample_start_times(n) if start else loader.sample_times(n)
        dof_pos, dof_vel, body_pos, body_rot, body_lin_vel, body_ang_vel = loader.sample(n, times=times)

        r = self.motion_ref_body_index
        root_pose = torch.zeros(n, 7, device=self.device)
        # keep the motion's height and orientation, but put the robot on its env origin
        root_pose[:, :2] = self.scene.env_origins[ids, :2]
        root_pose[:, 2] = body_pos[:, r, 2] + self.cfg.resets.height_offset
        root_pose[:, 3:7] = body_rot[:, r]
        root_vel = torch.cat((body_lin_vel[:, r], body_ang_vel[:, r]), dim=-1)
        joint_pos = torch.clamp(dof_pos[:, self.motion_dof_indexes], self.joint_lower, self.joint_upper)
        joint_vel = dof_vel[:, self.motion_dof_indexes]

        # the motion's own velocity at this frame, as a command (its 1 s average label if the data has one)
        if loader.has_command_labels:
            motion_cmd = loader.sample_commands(times)
        else:
            lin_vel_h = quat_apply_inverse(yaw_quat(body_rot[:, r]), body_lin_vel[:, r])
            motion_cmd = torch.cat((lin_vel_h[:, :2], body_ang_vel[:, r, 2:3]), dim=-1)
        motion_cmd = torch.clamp(motion_cmd, self._cmd_low, self._cmd_high)

        # start the AMP history with the motion that leads into this state
        amp_obs = self.collect_reference_motions(n, times)
        self.amp_observation_buffer[ids] = amp_obs.view(n, self.cfg.num_amp_observations, -1)
        return root_pose, root_vel, joint_pos, joint_vel, motion_cmd

    # ================================================================================================================
    # Rewards (cfg.rewards)
    # ================================================================================================================

    def _get_rewards(self) -> torch.Tensor:
        c = self.cfg.rewards
        _, root_quat, root_lin_vel, root_ang_vel = self._root_state()
        lin_vel_h = quat_apply_inverse(yaw_quat(root_quat), root_lin_vel)[:, :2]
        vel = torch.cat((lin_vel_h, root_ang_vel[:, 2:3]), dim=-1)  # (vx, vy, yaw rate), same frame as the command
        err = self.commands - vel
        # each axis's error relative to its own command range, so missing a full lateral command costs as much as
        # missing a full forward one
        err_n = torch.square(err / self._cmd_scale)
        lin_term = torch.exp(-(err_n[:, 0] + err_n[:, 1]) / c.tracking_sigma)
        ang_term = torch.exp(-err_n[:, 2] / c.tracking_sigma)
        reward = c.lin_vel_weight * lin_term + c.ang_vel_weight * ang_term
        # falls only (time-outs are not penalised); _get_dones runs before this, so reset_terminated is this step's
        reward = reward + c.termination_penalty * self.reset_terminated.float()

        self._accumulate_metrics(vel)
        return reward

    # ================================================================================================================
    # Terminations (cfg.terminations)
    # ================================================================================================================

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg.terminations
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        if c.enabled:
            root_pos, _, _, _ = self._root_state()
            too_low = root_pos[:, 2] < c.height
            # projected gravity z is -cos(tilt)
            tilted = self.robot.data.projected_gravity_b.torch[:, 2] > -float(np.cos(c.tilt))
            died = too_low | tilted
        else:
            died = torch.zeros_like(time_out)
        return died, time_out

    # ================================================================================================================
    # Metrics: tensorboard (cfg.metrics)
    # ================================================================================================================

    def _init_metrics(self):
        joint_names = self.robot.data.joint_names
        # per axis (vx, vy, wz), over the steps with a non-zero command on that axis: sum of the velocity achieved
        # in the command's direction, and sum of |command|; their ratio is the share of the target reached
        self._ep_track_achieved = torch.zeros(self.num_envs, 3, device=self.device)
        self._ep_track_target = torch.zeros(self.num_envs, 3, device=self.device)
        # joint |velocity| and |torque|: sum (for the mean) and max (peak) over the episode, per joint
        self._ep_joint_sum = torch.zeros(self.num_envs, 2, len(joint_names), device=self.device)
        self._ep_joint_peak = torch.zeros(self.num_envs, 2, len(joint_names), device=self.device)
        # joints grouped by type, both legs together (e.g. "knee" -> [left_knee_joint, right_knee_joint])
        self._joint_types: dict[str, list[int]] = {}
        for i, name in enumerate(joint_names):
            key = name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")
            self._joint_types.setdefault(key, []).append(i)
        # foot contact: steps with no foot / one foot / both feet on the ground
        self._foot_sensors = [self.scene.sensors[name] for name in self.cfg.metrics.foot_contact_sensors]
        self._ep_stance = torch.zeros(self.num_envs, 3, device=self.device)

    def feet_in_contact(self) -> torch.Tensor:
        """(envs, feet) bool: whether each foot's contact sensor reports ground contact (normal force above its
        ``force_threshold``) at the end of the last physics step."""
        return torch.cat([s.data.current_contact_time.torch > 0.0 for s in self._foot_sensors], dim=1)

    def _accumulate_metrics(self, vel: torch.Tensor):
        """Add this step to the episode sums. ``vel`` is (vx, vy, yaw rate) in the heading frame."""
        active = (self.commands.abs() >= self.cfg.metrics.tracking_min_command).float()
        self._ep_track_achieved += active * vel * torch.sign(self.commands)
        self._ep_track_target += active * self.commands.abs()
        d = self.robot.data
        joint = torch.stack((d.joint_vel.torch.abs(), d.applied_torque.torch.abs()), dim=1)  # (envs, 2, joints)
        self._ep_joint_sum += joint
        self._ep_joint_peak = torch.maximum(self._ep_joint_peak, joint)
        num_down = self.feet_in_contact().sum(dim=1)  # 0 = flight, 1 = single support, 2 = double support
        self._ep_stance += torch.nn.functional.one_hot(num_down.clamp(max=2), 3).float()

    def _log_episode(self, ids: torch.Tensor):
        """Log per-episode metrics of the envs being reset, then clear them.

        ``Agent Performance``, over the episodes that ended:

        * ``track_vx``, ``track_vy``, ``track_wz`` [%]: velocity achieved along the commanded direction as a share of
          the command, sum over steps of ``v * sign(cmd)`` divided by the sum of ``|cmd|``. 100 = moves exactly at
          the command, below = too slow (negative = wrong way), above = overshoot. Only steps whose command on that
          axis is at least ``metrics.tracking_min_command`` count (a zero command has no target to be a percentage
          of).
        * ``terminated`` [%]: share of the ended episodes that ended by falling rather than by time-out.
        * ``episode_length`` [s]: mean length of the ended episodes.

        ``Agent Info / <joint>_{vel,torque}_{mean,peak}``: |joint velocity| [rad/s] and |applied torque| [N·m], mean
        and peak over the episode, averaged over the left and right joint and over the episodes that ended.

        ``Agent Info / stance_{flight,single,double}``: share of steps with no foot, one foot and both feet on the
        ground (from the foot contact sensors), over the episodes that ended. Walking is mostly single support with
        some double support and ~no flight; a hopping gait shows up as flight + double support with little single.
        """
        steps = self.episode_length_buf[ids].float()
        done = steps > 0
        if done.any():
            ids_done, steps_done = ids[done], steps[done]
            log = self.extras.setdefault("log", {})
            achieved = self._ep_track_achieved[ids_done].sum(dim=0)
            target = self._ep_track_target[ids_done].sum(dim=0)
            for k, name in enumerate(("track_vx", "track_vy", "track_wz")):
                if target[k] > 0:  # skipped if none of these episodes had a command on this axis
                    log[f"Agent Performance / {name}"] = achieved[k] / target[k]
            log["Agent Performance / terminated"] = self.reset_terminated[ids_done].float().mean()
            log["Agent Performance / episode_length"] = steps_done.mean() * self.step_dt
            mean = (self._ep_joint_sum[ids_done] / steps_done.view(-1, 1, 1)).mean(dim=0)  # (2, joints)
            peak = self._ep_joint_peak[ids_done].mean(dim=0)
            for joint_type, joints in self._joint_types.items():
                for k, (quantity, unit) in enumerate((("vel", "rad_s"), ("torque", "Nm"))):
                    log[f"Agent Info / {joint_type}_{quantity}_mean_{unit}"] = mean[k, joints].mean()
                    log[f"Agent Info / {joint_type}_{quantity}_peak_{unit}"] = peak[k, joints].mean()
            stance = self._ep_stance[ids_done].sum(dim=0) / steps_done.sum()
            for k, name in enumerate(("flight", "single", "double")):
                log[f"Agent Info / stance_{name}"] = stance[k]
        self._ep_track_achieved[ids] = 0.0
        self._ep_track_target[ids] = 0.0
        self._ep_joint_sum[ids] = 0.0
        self._ep_joint_peak[ids] = 0.0
        self._ep_stance[ids] = 0.0


def _uniform_noise(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (2.0 * torch.rand_like(x) - 1.0) * scale


def compute_amp_obs(
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    root_lin_vel: torch.Tensor,
    root_ang_vel: torch.Tensor,
    key_body_pos: torch.Tensor,
) -> torch.Tensor:
    """One frame of AMP observation, independent of where the robot is and which way it faces.

    Quaternions are xyzw. Returns (N, 2 * joints + 1 + 6 + 3 + 3 + 3 * key bodies).
    """
    heading_inv = quat_conjugate(yaw_quat(root_quat))
    tilt = quat_mul(heading_inv, root_quat)  # root orientation with the yaw removed
    x_axis = torch.zeros_like(root_pos)
    x_axis[:, 0] = 1.0
    z_axis = torch.zeros_like(root_pos)
    z_axis[:, 2] = 1.0
    key_rel = quat_apply(heading_inv.unsqueeze(1), key_body_pos - root_pos.unsqueeze(1))
    return torch.cat(
        (
            joint_pos,
            joint_vel,
            root_pos[:, 2:3],
            quat_apply(tilt, x_axis),
            quat_apply(tilt, z_axis),
            quat_apply(heading_inv, root_lin_vel),
            quat_apply(heading_inv, root_ang_vel),
            key_rel.reshape(key_rel.shape[0], -1),
        ),
        dim=-1,
    )
