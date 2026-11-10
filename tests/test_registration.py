# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import Bipedal_AMP.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "BipedalAmp-Locomotion-Urde-Biped-Direct": {
            "entry_point": "Bipedal_AMP.tasks.locomotion_direct.config.urde_biped.env:LocomotionEnv",
            "env_cfg_entry_point": "Bipedal_AMP.tasks.locomotion_direct.config.urde_biped.env_cfg:LocomotionEnvCfg",
            "default_agent": "skrl",
        },
        "BipedalAmp-Locomotion-Urde-Biped-Direct-Play": {
            "entry_point": "Bipedal_AMP.tasks.locomotion_direct.config.urde_biped.env:LocomotionEnv",
            "env_cfg_entry_point": (
                "Bipedal_AMP.tasks.locomotion_direct.config.urde_biped.env_cfg:LocomotionEnvCfg_PLAY"
            ),
            "default_agent": "skrl",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]
