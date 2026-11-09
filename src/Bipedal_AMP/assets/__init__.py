# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paths and configurations for project-owned assets."""

from pathlib import Path

BIPEDAL_AMP_ASSETS_DIR = Path(__file__).resolve().parent / "data"
"""Path to project-owned asset data."""

BIPEDAL_AMP_MOTIONS_DIR = BIPEDAL_AMP_ASSETS_DIR / "motions"
"""Path to the AMP reference motion datasets (one folder of ``.npz`` segments per dataset)."""

# The robot configuration lives in ``Bipedal_AMP.assets.urde_biped``. It is not imported here so this module stays
# importable without Isaac Lab (the motion loader tests only need the paths above).
