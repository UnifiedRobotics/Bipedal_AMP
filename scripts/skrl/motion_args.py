# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``--motions`` option shared by the train and play scripts: which motion dataset the env loads.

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
