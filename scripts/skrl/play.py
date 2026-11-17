# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained Bipedal_AMP checkpoint with skrl (defaults to AMP).

Thin wrapper around Isaac Lab's skrl play backend (``isaaclab play --rl_library skrl``) that makes this project
importable and defaults ``--algorithm`` to AMP. Every argument of ``isaaclab play`` works, e.g.::

    python scripts/skrl/play.py --task BipedalAmp-Locomotion-Urde-Biped-Direct-Play --checkpoint latest
    python scripts/skrl/play.py --task BipedalAmp-Locomotion-Urde-Biped-Direct-Play --checkpoint latest \
        --motions urde_biped_amp_trimmed

``--motions`` must match the dataset the checkpoint was trained on (its ``params/env.yaml`` ``amp.motion_dir``): zero
action is that dataset's average joint pose. A checkpoint trained with ``--cond_disc`` must be played with
``--cond_disc`` too (its discriminator has a wider input, and loading fails with a size mismatch otherwise).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from motion_args import apply_cond_disc_arg, apply_motions_arg  # noqa: E402  (scripts/skrl, the script's folder)

# --motions must be applied before the tasks (and their env configs) are imported
sys.argv[1:] = apply_cond_disc_arg(apply_motions_arg(sys.argv[1:]))

import Bipedal_AMP.tasks  # noqa: E402, F401  (registers the tasks)
from isaaclab_rl.entrypoints.backends import play_skrl  # noqa: E402


def _find_checkpoints_under_training_task(resolve_checkpoint):
    """``--checkpoint latest/best`` only matches runs trained under the task id being played. For a ``<task>-Play``
    task, look under ``<task>``'s runs instead; the ``-Play`` env config is still the one that gets played."""

    def wrapped(args_cli, *args, **kwargs):
        task = args_cli.task
        if not task.endswith("-Play"):
            return resolve_checkpoint(args_cli, *args, **kwargs)
        args_cli.task = task[: -len("-Play")]
        try:
            return resolve_checkpoint(args_cli, *args, **kwargs)
        finally:
            args_cli.task = task

    return wrapped


if __name__ == "__main__":
    argv = sys.argv[1:]
    if not any(a == "--algorithm" or a.startswith("--algorithm=") or a == "--agent" for a in argv):
        argv += ["--algorithm", "AMP"]
    play_skrl._resolve_checkpoint = _find_checkpoints_under_training_task(play_skrl._resolve_checkpoint)
    play_skrl.run(argv)
