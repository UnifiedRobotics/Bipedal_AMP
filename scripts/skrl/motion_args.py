# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Options shared by the train and play scripts.

* ``--motions``: which motion dataset the env loads.
* ``--cond_disc``: command-conditioned discriminator (see :func:`apply_cond_disc_arg`).

The env config reads the dataset folder from the ``BIPEDAL_AMP_MOTIONS`` environment variable when it is imported,
so :func:`apply_motions_arg` must run **before** ``import Bipedal_AMP.tasks``.

Play with the same dataset the checkpoint was trained on: zero action is the dataset's average joint pose, so a
different dataset shifts every joint target.
"""

import os
import sys
from pathlib import Path

MOTIONS_DIR = Path(__file__).resolve().parents[2] / "src" / "Bipedal_AMP" / "assets" / "data" / "motions"


def available() -> list[str]:
    return sorted(p.name for p in MOTIONS_DIR.iterdir() if p.is_dir() and any(p.glob("*.npz")))


def apply_motions_arg(argv: list[str]) -> list[str]:
    """Remove ``--motions NAME_OR_PATH`` from ``argv``, point ``BIPEDAL_AMP_MOTIONS`` at it, return the rest.

    ``NAME_OR_PATH`` is a folder name under ``assets/data/motions`` (e.g. ``urde_biped_amp_trimmed``) or a path to
    any folder of ``.npz`` segments. Without ``--motions`` the default dataset (``urde_biped_amp``) is used.
    """
    rest, value = [], None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--motions":
            if i + 1 >= len(argv):
                sys.exit(f"--motions needs a value. Datasets in {MOTIONS_DIR}: {', '.join(available())}")
            value = argv[i + 1]
            i += 2
            continue
        if a.startswith("--motions="):
            value = a.split("=", 1)[1]
        else:
            rest.append(a)
        i += 1
    if value is None:
        return rest

    path = Path(value).expanduser()
    if not path.is_dir():
        path = MOTIONS_DIR / value
    if not path.is_dir() or not any(path.glob("*.npz")):
        sys.exit(f"--motions {value}: no .npz folder there. Datasets in {MOTIONS_DIR}: {', '.join(available())}")
    os.environ["BIPEDAL_AMP_MOTIONS"] = str(path.resolve())
    print(f"[INFO] Motion dataset: {path.resolve()}")
    return rest


COND_DISC_OVERRIDES = ["env.amp.command_conditioning=true", "env.commands.sampling=labels"]


def apply_cond_disc_arg(argv: list[str]) -> list[str]:
    """Replace ``--cond_disc`` in ``argv`` by the Hydra overrides that turn on the command-conditioned discriminator.

    ``env.amp.command_conditioning=true`` gives the discriminator the velocity command (motion labels for real
    frames, the policy's command for simulated ones); ``env.commands.sampling=labels`` draws training commands from
    the labels so only commands the data covers are asked for. Needs a labelled dataset (``--motions``). Play a
    checkpoint trained with it with ``--cond_disc`` too, or its discriminator fails to load.
    """
    if "--cond_disc" not in argv:
        return argv
    print("[INFO] --cond_disc: " + " ".join(COND_DISC_OVERRIDES))
    return [a for a in argv if a != "--cond_disc"] + COND_DISC_OVERRIDES
