# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AMP velocity-tracking environment for the URDE biped.

Adapted from Isaac Lab's ``humanoid_amp`` task. What changed and why:

* **Velocity command + task reward.** The stock task returns a constant reward and has no command, so it only
  imitates. Here the env reward tracks a (vx, vy, yaw rate) command, and skrl adds the discriminator's style
  reward on top (``task_reward_scale`` / ``style_reward_scale`` in the agent config). The discriminator is not
  conditioned on the command: it judges whether a 2-frame transition looks like *any* walking in the dataset,
  and the task reward makes the policy pick the walking that moves at the commanded speed.
* **Separate policy and AMP observations.** The policy sees what the hardware can (body-frame velocities,
  gravity, joint state, command, last action) and can be noised; the discriminator sees a clean,
  heading-independent description of the motion, computed the same way for simulation and data.
* **Heading-independent AMP observation.** The stock observation is in the world frame, so the discriminator
  could tell real from fake by the direction of travel. Velocities, root tilt and foot positions are expressed
  in the root's heading (yaw) frame here.
* **Multi-file motion data**, with resets sampled from it (reference state initialisation), augmented with
  time-reversed and left/right-mirrored copies (``motion_augment``) so backward walking and side-stepping have
  reference motion.
* **Quaternions are xyzw** (Isaac Lab 3); the motion loader converts the wxyz data.
* **Action mapping centred on the average gait pose** (``action_mapping = "motion"``): zero action is the mean
  joint position of the motion data, and +-1 reaches the joint limits set in the USD.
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

        # -- motion data
        self._motion_loader = MultiMotionLoader(
            self.cfg.motion_dir,
            device=self.device,
            history_frames=self.cfg.num_amp_observations - 1,
            augment=self.cfg.motion_augment,
        )
        if not np.isclose(self._motion_loader.dt, self.step_dt):
            print(
                f"[WARN] Motion dt {self._motion_loader.dt:.4f} s != policy dt {self.step_dt:.4f} s: the AMP history "
                "frames of simulation and data are spaced differently."
            )

        # -- name -> index maps (simulation order <-> motion order)
        joint_names = self.robot.data.joint_names
        body_names = self.robot.data.body_names
        self.ref_body_index = body_names.index(self.cfg.reference_body)
        self.key_body_indexes = [body_names.index(n) for n in self.cfg.key_body_names]
        self.motion_dof_indexes = self._motion_loader.get_dof_index(joint_names)
        self.motion_ref_body_index = self._motion_loader.get_body_index([self.cfg.reference_body])[0]
        self.motion_key_body_indexes = self._motion_loader.get_body_index(list(self.cfg.key_body_names))

        # -- action mapping
        limits = self.robot.data.soft_joint_pos_limits.torch[0]
        self.joint_lower, self.joint_upper = limits[:, 0].clone(), limits[:, 1].clone()
        # target = offset + action * (scale_up if action > 0 else scale_down)
        if self.cfg.action_mapping == "motion":
            # zero action = average joint position over the gait data; +-1 reaches the joint limits
            q = self._motion_loader.dof_positions[:, self.motion_dof_indexes]
            self.action_offset = torch.clamp(q.mean(dim=0), self.joint_lower, self.joint_upper)
            self.action_scale_up = self.joint_upper - self.action_offset
            self.action_scale_down = self.action_offset - self.joint_lower
        elif self.cfg.action_mapping == "limits":
            self.action_offset = 0.5 * (self.joint_upper + self.joint_lower)
            self.action_scale_up = self.joint_upper - self.joint_lower
            self.action_scale_down = self.action_scale_up.clone()
        else:
            raise ValueError(f"Unknown action_mapping: {self.cfg.action_mapping}")
        print("[INFO] Action mapping (joint: target at -1 / 0 / +1, limits):")
        for i, name in enumerate(joint_names):
            print(
                f"    {name:20s} {self.action_offset[i] - self.action_scale_down[i]:+.3f}"
                f" / {self.action_offset[i]:+.3f} / {self.action_offset[i] + self.action_scale_up[i]:+.3f}"
                f"  [{self.joint_lower[i]:+.3f}, {self.joint_upper[i]:+.3f}]"
            )

        # -- buffers
        self.actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self.commands = torch.zeros(self.num_envs, 3, device=self.device)
        self.command_time_left = torch.zeros(self.num_envs, device=self.device)
        r = self.cfg.command_ranges
        self._cmd_low = torch.tensor([r.lin_vel_x[0], r.lin_vel_y[0], r.ang_vel_z[0]], device=self.device)
        self._cmd_high = torch.tensor([r.lin_vel_x[1], r.lin_vel_y[1], r.ang_vel_z[1]], device=self.device)
        # per-axis error scale for the tracking reward: the largest command magnitude on that axis
        self._cmd_scale = torch.clamp(torch.maximum(self._cmd_low.abs(), self._cmd_high.abs()), min=1e-3)
        self.command_source = None
        """Optional ``callable(num_envs, device) -> (num_envs, 3)`` that replaces the random command every step
        (e.g. :class:`Bipedal_AMP.utils.ros_teleop.TeleopVelocityCommand`). ``None`` = random commands (training)."""

        # -- episode metrics (logged at reset, see _log_episode)
        self._ep_torque_sq = torch.zeros(self.num_envs, len(joint_names), device=self.device)
        self._ep_vel_err = torch.zeros(self.num_envs, 3, device=self.device)  # |vx|, |vy|, |yaw rate| errors
        self._ep_task_reward = torch.zeros(self.num_envs, device=self.device)
        self._ep_flight_steps = torch.zeros(self.num_envs, device=self.device)
        # [backward vx error sum, backward steps, lateral vy error sum, lateral steps]
        self._ep_dir_err = torch.zeros(self.num_envs, 4, device=self.device)
        # foot height above which a foot counts as airborne: the data's low foot plus a margin
        foot_z = self._motion_loader.body_positions[:, self.motion_key_body_indexes, 2].min(dim=1).values
        self._flight_height = torch.quantile(foot_z.cpu(), 0.05).item() + self.cfg.flight_height_margin
        self._torque_groups = {
            "hip_y": [i for i, n in enumerate(joint_names) if "hip_y" in n],
            "knee": [i for i, n in enumerate(joint_names) if "knee" in n],
            "other": [i for i, n in enumerate(joint_names) if "hip_y" not in n and "knee" not in n],
        }

        # -- AMP observation history (index 0 is the newest frame)
        self.amp_observation_size = self.cfg.num_amp_observations * self.cfg.amp_observation_space
        self.amp_observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.amp_observation_size,))
        self.amp_observation_buffer = torch.zeros(
            (self.num_envs, self.cfg.num_amp_observations, self.cfg.amp_observation_space), device=self.device
        )

    # -- stepping ------------------------------------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = actions.clone()
        # episode logs are written by the resets of this step only
        self.extras.pop("log", None)
        # resample commands whose time is up
        self.command_time_left -= self.step_dt
        expired = (self.command_time_left <= 0.0).nonzero(as_tuple=False).squeeze(-1)
        if len(expired) > 0:
            self._resample_commands(expired)

    def _apply_action(self):
        scale = torch.where(self.actions > 0, self.action_scale_up, self.action_scale_down)
        target = self.action_offset + scale * self.actions
        target = torch.clamp(target, self.joint_lower, self.joint_upper)
        self.robot.set_joint_position_target_index(target=target)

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

    def _get_observations(self) -> dict:
        if self.command_source is not None:
            # external command (e.g. ROS 2 teleop) overrides the random one; also used by the next step's reward
            self.commands[:] = self.command_source(self.num_envs, self.device)
        d = self.robot.data
        root_pos, root_quat, root_lin_vel, root_ang_vel = self._root_state()
        joint_pos = d.joint_pos.torch
        joint_vel = d.joint_vel.torch

        # -- policy observation (what the robot can measure), optionally noised
        gravity = d.projected_gravity_b.torch
        lin_vel_b = quat_apply_inverse(root_quat, root_lin_vel)
        ang_vel_b = quat_apply_inverse(root_quat, root_ang_vel)
        joint_pos_rel = joint_pos - self.action_offset
        if self.cfg.policy_obs_noise:
            c = self.cfg
            gravity = gravity + _uniform_noise(gravity, c.noise_gravity)
            lin_vel_b = lin_vel_b + _uniform_noise(lin_vel_b, c.noise_lin_vel)
            ang_vel_b = ang_vel_b + _uniform_noise(ang_vel_b, c.noise_ang_vel)
            joint_pos_rel = joint_pos_rel + _uniform_noise(joint_pos_rel, c.noise_joint_pos)
            joint_vel = joint_vel + _uniform_noise(joint_vel, c.noise_joint_vel)
        policy_obs = torch.cat((gravity, lin_vel_b, ang_vel_b, self.commands, joint_pos_rel, joint_vel, self.actions), -1)

        # -- AMP observation (clean, heading-independent), shifted into the history buffer
        amp_obs = compute_amp_obs(
            d.joint_pos.torch,
            d.joint_vel.torch,
            root_pos,
            root_quat,
            root_lin_vel,
            root_ang_vel,
            d.body_link_pos_w.torch[:, self.key_body_indexes],
        )
        self.amp_observation_buffer = torch.roll(self.amp_observation_buffer, shifts=1, dims=1)
        self.amp_observation_buffer[:, 0] = amp_obs
        self.extras["amp_obs"] = self.amp_observation_buffer.view(-1, self.amp_observation_size)

        return {"policy": policy_obs}

    def _get_rewards(self) -> torch.Tensor:
        _, root_quat, root_lin_vel, root_ang_vel = self._root_state()
        lin_vel_h = quat_apply_inverse(yaw_quat(root_quat), root_lin_vel)[:, :2]
        vel = torch.cat((lin_vel_h, root_ang_vel[:, 2:3]), dim=-1)  # (vx, vy, yaw rate), same frame as the command
        err = self.commands - vel
        # each axis's error relative to its own command range, so missing a full lateral command costs as much as
        # missing a full forward one
        err_n = torch.square(err / self._cmd_scale)
        reward = self.cfg.lin_vel_reward_weight * torch.exp(-(err_n[:, 0] + err_n[:, 1]) / self.cfg.tracking_sigma)
        reward += self.cfg.ang_vel_reward_weight * torch.exp(-err_n[:, 2] / self.cfg.tracking_sigma)

        # episode metrics
        self._ep_vel_err += err.abs()
        self._ep_task_reward += reward
        self._ep_torque_sq += torch.square(self.robot.data.applied_torque.torch)
        feet_z = self.robot.data.body_link_pos_w.torch[:, self.key_body_indexes, 2]
        self._ep_flight_steps += (feet_z.min(dim=1).values > self._flight_height).float()
        backward = (self.commands[:, 0] < -self.cfg.direction_threshold).float()
        lateral = (self.commands[:, 1].abs() > self.cfg.direction_threshold).float()
        self._ep_dir_err += torch.stack(
            (backward * err[:, 0].abs(), backward, lateral * err[:, 1].abs(), lateral), dim=-1
        )
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        if self.cfg.early_termination:
            root_pos, _, _, _ = self._root_state()
            too_low = root_pos[:, 2] < self.cfg.termination_height
            # projected gravity z is -cos(tilt)
            tilted = self.robot.data.projected_gravity_b.torch[:, 2] > -float(np.cos(self.cfg.termination_tilt))
            died = too_low | tilted
        else:
            died = torch.zeros_like(time_out)
        return died, time_out

    # -- resets --------------------------------------------------------------------------------------------------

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

        motion_cmd = None
        if self.cfg.reset_strategy == "default":
            root_pose, root_vel, joint_pos, joint_vel = self._reset_strategy_default(ids)
        elif self.cfg.reset_strategy.startswith("random"):
            start = "start" in self.cfg.reset_strategy
            root_pose, root_vel, joint_pos, joint_vel, motion_cmd = self._reset_strategy_random(ids, start)
        else:
            raise ValueError(f"Unknown reset strategy: {self.cfg.reset_strategy}")

        self.robot.write_root_link_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        self.actions[ids] = 0.0
        self._resample_commands(ids)
        if motion_cmd is not None and self.cfg.command_from_motion_prob > 0.0:
            use = torch.rand(len(ids), device=self.device) < self.cfg.command_from_motion_prob
            self.commands[ids[use]] = motion_cmd[use]

    def _reset_strategy_default(self, ids: torch.Tensor):
        d = self.robot.data
        root_pose = d.default_root_pose.torch[ids].clone()
        root_pose[:, :3] += self.scene.env_origins[ids]
        return root_pose, d.default_root_vel.torch[ids].clone(), d.default_joint_pos.torch[ids].clone(), (
            d.default_joint_vel.torch[ids].clone()
        )

    def _reset_strategy_random(self, ids: torch.Tensor, start: bool = False):
        n = len(ids)
        loader = self._motion_loader
        times = loader.sample_start_times(n) if start else loader.sample_times(n)
        dof_pos, dof_vel, body_pos, body_rot, body_lin_vel, body_ang_vel = loader.sample(n, times=times)

        r = self.motion_ref_body_index
        root_pose = torch.zeros(n, 7, device=self.device)
        # keep the motion's height and orientation, but put the robot on its env origin
        root_pose[:, :2] = self.scene.env_origins[ids, :2]
        root_pose[:, 2] = body_pos[:, r, 2] + self.cfg.reset_height_offset
        root_pose[:, 3:7] = body_rot[:, r]
        root_vel = torch.cat((body_lin_vel[:, r], body_ang_vel[:, r]), dim=-1)
        joint_pos = torch.clamp(dof_pos[:, self.motion_dof_indexes], self.joint_lower, self.joint_upper)
        joint_vel = dof_vel[:, self.motion_dof_indexes]

        # the motion's own velocity at this frame, as a command
        lin_vel_h = quat_apply_inverse(yaw_quat(body_rot[:, r]), body_lin_vel[:, r])
        motion_cmd = torch.cat((lin_vel_h[:, :2], body_ang_vel[:, r, 2:3]), dim=-1)
        motion_cmd = torch.clamp(motion_cmd, self._cmd_low, self._cmd_high)

        # start the AMP history with the motion that leads into this state
        amp_obs = self.collect_reference_motions(n, times)
        self.amp_observation_buffer[ids] = amp_obs.view(n, self.cfg.num_amp_observations, -1)
        return root_pose, root_vel, joint_pos, joint_vel, motion_cmd

    def _resample_commands(self, ids: torch.Tensor):
        n = len(ids)
        cmd = self._cmd_low + (self._cmd_high - self._cmd_low) * torch.rand(n, 3, device=self.device)
        # some commands keep a single axis (pure forward/backward, pure side-step or turn in place)
        single = torch.rand(n, device=self.device) < self.cfg.single_axis_command_prob
        keep = torch.nn.functional.one_hot(torch.randint(0, 3, (n,), device=self.device), 3).float()
        cmd = torch.where(single.unsqueeze(-1), cmd * keep, cmd)
        standing = torch.rand(n, device=self.device) < self.cfg.rel_standing_envs
        cmd[standing] = 0.0
        self.commands[ids] = cmd
        lo, hi = self.cfg.command_resample_time_s
        self.command_time_left[ids] = lo + (hi - lo) * torch.rand(n, device=self.device)

    def _log_episode(self, ids: torch.Tensor):
        """Log per-episode metrics of the envs being reset, then clear them."""
        steps = self.episode_length_buf[ids].float()
        done = steps > 0
        if done.any():
            ids_done, steps_done = ids[done], steps[done].unsqueeze(-1)
            log = self.extras.setdefault("log", {})
            rms = torch.sqrt(self._ep_torque_sq[ids_done] / steps_done)  # (n, joints)
            for group, joints in self._torque_groups.items():
                if not joints:
                    continue
                group_rms = rms[:, joints].mean()
                log[f"Torque/{group}_rms_Nm"] = group_rms
                log[f"Torque/{group}_rms_over_nominal"] = group_rms / self.cfg.nominal_torque[group]
            vel_err = (self._ep_vel_err[ids_done] / steps_done).mean(dim=0)
            log["Tracking/vx_error_m_s"] = vel_err[0]
            log["Tracking/vy_error_m_s"] = vel_err[1]
            log["Tracking/yaw_rate_error_rad_s"] = vel_err[2]
            log["Episode/task_reward_per_step"] = (self._ep_task_reward[ids_done] / steps_done.squeeze(-1)).mean()
            log["Episode/length_s"] = steps[done].mean() * self.step_dt
            log["Episode/fell"] = self.reset_terminated[ids_done].float().mean()
            log["Gait/both_feet_airborne"] = (self._ep_flight_steps[ids_done] / steps_done.squeeze(-1)).mean()
            # direction-specific errors, averaged over the steps that had such a command (skipped if none did)
            d = self._ep_dir_err[ids_done].sum(dim=0)
            if d[1] > 0:
                log["Tracking/vx_error_backward_m_s"] = d[0] / d[1]
            if d[3] > 0:
                log["Tracking/vy_error_lateral_m_s"] = d[2] / d[3]
        self._ep_torque_sq[ids] = 0.0
        self._ep_flight_steps[ids] = 0.0
        self._ep_dir_err[ids] = 0.0
        self._ep_vel_err[ids] = 0.0
        self._ep_task_reward[ids] = 0.0

    # -- AMP -----------------------------------------------------------------------------------------------------

    def collect_reference_motions(self, num_samples: int, current_times: np.ndarray | None = None) -> torch.Tensor:
        """AMP observations of the motion data: ``num_amp_observations`` frames ending at each time."""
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
        return amp_obs.view(-1, self.amp_observation_size)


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
