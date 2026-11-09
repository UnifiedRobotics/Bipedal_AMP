# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained Bipedal_AMP checkpoint with skrl (defaults to AMP).

Thin wrapper around Isaac Lab's skrl play backend (``isaaclab play --rl_library skrl``) that makes this project
importable and defaults ``--algorithm`` to AMP. Every argument of ``isaaclab play`` works, e.g.::

    python scripts/skrl/play.py --task BipedalAmp-Locomotion-Urde-Biped-Direct-Play --checkpoint latest
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

import Bipedal_AMP.tasks  # noqa: E402, F401  (registers the tasks)
from isaaclab_rl.entrypoints.backends import play_skrl  # noqa: E402

if __name__ == "__main__":
    argv = sys.argv[1:]
    if not any(a == "--algorithm" or a.startswith("--algorithm=") or a == "--agent" for a in argv):
        argv += ["--algorithm", "AMP"]
    play_skrl.run(argv)
