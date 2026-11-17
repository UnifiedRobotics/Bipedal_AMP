# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""URDE biped (v2, 10 DOF) articulation configuration.

The USD is ``data/bipedal_3dof.usd`` (payloads in ``data/robot``), converted from ``urde_biped/urdf/v2/robot.urdf`` (the URDF that
``urdf/v2/mujoco/urde_biped.xml`` is built from). Joint names, limits, masses and the foot collision hulls match
the MJCF; the soles sit 0.786 m below ``hips_y`` with straight legs, same as in MuJoCo.

Motors
  * ``*_hip_y_joint``: CubeMars AKE90-8, 55 Nm nominal, 170 Nm peak, 210 rpm no-load.
  * every other joint: SteadyWin GIM8108-8, 8 Nm nominal, 21 Nm peak, 320 rpm no-load.

The simulation clamps torque at the *peak* value (short bursts are allowed on the hardware) and joint speed at the
no-load speed. Continuous load is checked against the *nominal* value during training (see the RMS torque metrics
the environment logs), not enforced here.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from . import BIPEDAL_AMP_ASSETS_DIR

URDE_BIPED_USD_PATH = BIPEDAL_AMP_ASSETS_DIR / "bipedal_3dof.usd"
"""Wrapper stage that references ``robot/payloads`` (PhysX variant selected)."""


def _spawn_with_nested_contacts(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    from isaaclab.sim.spawners.from_files import spawn_from_usd  # noqa: PLC0415

    # spawn without spawn_from_usd's own clone wrapper (the caller below applies it)
    prim = spawn_from_usd.__wrapped__(prim_path, cfg, translation, orientation, **kwargs)
    if cfg.activate_contact_sensors:
        for child in Usd.PrimRange(prim):
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                sim_utils.activate_contact_sensors(str(child.GetPath()))
    return prim


def spawn_from_usd_nested_contacts(prim_path, cfg, *args, **kwargs):
    """``spawn_from_usd`` that enables contact reporting on every rigid body, nested ones included.

    Isaac Lab's ``activate_contact_sensors`` stops descending at the first rigid body it finds. This robot's links are
    nested (``hips_y/left_hip_z/.../left_shin/left_foot``), so only ``hips_y`` would get the contact report API and the
    foot contact sensors would find nothing. Here every rigid body of the spawned robot gets it, before ``clone``
    copies the robot to the other envs. (Same as in the URDE_biped project.)

    Isaac Lab imports are deferred to call time: ``pxr`` must not be loaded before ``SimulationApp`` starts.
    """
    from isaaclab.sim.utils import clone  # noqa: PLC0415

    return clone(_spawn_with_nested_contacts)(prim_path, cfg, *args, **kwargs)


def _rpm_to_rad_s(rpm: float) -> float:
    return rpm * 2.0 * math.pi / 60.0


AKE90_8 = {"nominal_torque": 55.0, "peak_torque": 170.0, "no_load_speed": _rpm_to_rad_s(210.0)}
"""CubeMars AKE90-8 (hip_y joints). Torques in N·m, speed in rad/s (21.99)."""

GIM8108_8 = {"nominal_torque": 8.0, "peak_torque": 21.0, "no_load_speed": _rpm_to_rad_s(320.0)}
"""SteadyWin GIM8108-8 (every other joint). Torques in N·m, speed in rad/s (33.51)."""


URDE_BIPED_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        func=spawn_from_usd_nested_contacts,
        usd_path=str(URDE_BIPED_USD_PATH),
        activate_contact_sensors=True,  # needed by the foot contact sensors (see env_cfg.LocomotionSceneCfg)
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=100.0,
            max_angular_velocity=100.0,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # hips_y (the root) sits 0.786 m above the soles with straight legs
        pos=(0.0, 0.0, 0.80),
        joint_pos={".*": 0.0},
    ),
    actuators={
        # Gains and armature are starting values, not measured: replace them with the hardware PD gains and the
        # reflected rotor inertia (rotor inertia x gear ratio^2) once known.
        "hip_y": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_y_joint"],
            effort_limit_sim=AKE90_8["peak_torque"],
            velocity_limit_sim=AKE90_8["no_load_speed"],
            stiffness=60.0,
            damping=3.0,
            armature=0.02,
        ),
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_z_joint", ".*_hip_x_joint", ".*_knee_joint"],
            effort_limit_sim=GIM8108_8["peak_torque"],
            velocity_limit_sim=GIM8108_8["no_load_speed"],
            stiffness=30.0,
            damping=1.5,
            armature=0.01,
        ),
        "ankles": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_joint"],
            effort_limit_sim=GIM8108_8["peak_torque"],
            velocity_limit_sim=GIM8108_8["no_load_speed"],
            stiffness=20.0,
            damping=1.0,
            armature=0.01,
        ),
    },
)
"""URDE biped with implicit PD actuators limited to the motors' peak torque and no-load speed."""
