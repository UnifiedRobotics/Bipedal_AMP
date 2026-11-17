# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train a Bipedal_AMP task with skrl (defaults to AMP).

Thin wrapper around Isaac Lab's own skrl training backend (``isaaclab train --rl_library skrl``) that

* makes this project importable even when it is not installed,
* defaults ``--algorithm`` to AMP,
* adds discriminator accuracy and mean style reward to TensorBoard (see ``Bipedal_AMP.utils.amp_metrics``).

Every argument of ``isaaclab train`` works, e.g.::

    python scripts/skrl/train.py --task BipedalAmp-Locomotion-Urde-Biped-Direct
    python scripts/skrl/train.py --task BipedalAmp-Locomotion-Urde-Biped-Direct --num_envs 64 --max_iterations 10
    python scripts/skrl/train.py --task BipedalAmp-Locomotion-Urde-Biped-Direct --motions urde_biped_amp_trimmed

``--motions`` picks the motion dataset: a folder name under ``src/Bipedal_AMP/assets/data/motions`` or a path to a
folder of ``.npz`` segments (default ``urde_biped_amp``). It is saved in the run's ``params/env.yaml``
(``amp.motion_dir``); play the checkpoint with the same ``--motions``.

``--cond_disc`` turns on the command-conditioned discriminator and draws commands from the dataset's velocity
labels (needs a labelled dataset)::

    python scripts/skrl/train.py --task BipedalAmp-Locomotion-Urde-Biped-Direct --motions urde_biped_amp_labeled --cond_disc
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from motion_args import apply_cond_disc_arg, apply_motions_arg  # noqa: E402  (scripts/skrl, the script's folder)

# --motions must be applied before the tasks (and their env configs) are imported
sys.argv[1:] = apply_cond_disc_arg(apply_motions_arg(sys.argv[1:]))

import Bipedal_AMP.tasks  # noqa: E402, F401  (registers the tasks)
from isaaclab_rl.entrypoints.backends import train_skrl  # noqa: E402


def _with_amp_metrics(import_runner):
    def wrapped(ml_framework):
        runner_cls = import_runner(ml_framework)

        class Runner(runner_cls):
            def __init__(self, env, cfg):
                super().__init__(env, cfg)
                if type(self.agent).__name__ == "AMP":
                    from Bipedal_AMP.utils.amp_metrics import add_discriminator_metrics

                    add_discriminator_metrics(self.agent)

        return Runner

    return wrapped


if __name__ == "__main__":
    argv = sys.argv[1:]
    if not any(a == "--algorithm" or a.startswith("--algorithm=") or a == "--agent" for a in argv):
        argv += ["--algorithm", "AMP"]
    train_skrl.import_skrl_runner = _with_amp_metrics(train_skrl.import_skrl_runner)
    train_skrl.run(argv)
