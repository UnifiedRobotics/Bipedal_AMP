# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained Bipedal_AMP checkpoint with skrl (defaults to AMP).

Thin wrapper around Isaac Lab's skrl play backend (``isaaclab play --rl_library skrl``) that makes this project
importable and defaults ``--algorithm`` to AMP. Every argument of ``isaaclab play`` works, e.g.::

    python scripts/skrl/play.py --task BipedalAmp-Locomotion-Urde-Biped-Direct --checkpoint latest
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

import Bipedal_AMP.tasks  # noqa: E402, F401  (registers the tasks)
from isaaclab_rl.entrypoints.backends import play_skrl  # noqa: E402


def _strip_play_suffix(argv: list[str]) -> list[str]:
    """Map an old ``<task>-Play`` id to ``<task>``: Isaac Lab 3 plays the training task (its cfg's ``play_mode``
    applies the play settings), and ``--checkpoint latest`` only finds runs trained under the same task id."""
    out = []
    for i, arg in enumerate(argv):
        is_value = i > 0 and argv[i - 1] == "--task"
        if (is_value or arg.startswith("--task=")) and arg.endswith("-Play"):
            print(f"[INFO] '{arg}' -> '{arg[: -len('-Play')]}': play the training task id (play settings apply)")
            arg = arg[: -len("-Play")]
        out.append(arg)
    return out


if __name__ == "__main__":
    argv = _strip_play_suffix(sys.argv[1:])
    if not any(a == "--algorithm" or a.startswith("--algorithm=") or a == "--agent" for a in argv):
        argv += ["--algorithm", "AMP"]
    play_skrl.run(argv)
