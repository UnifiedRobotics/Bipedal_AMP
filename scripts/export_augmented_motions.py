# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write the augmented motion copies that ``MultiMotionLoader`` builds in memory to ``.npz`` files, for viewing.

Uses the loader's own ``reverse_segment`` / ``mirror_segment``, so the files are exactly what training sees. Output
keeps the input format (wxyz rotations, same keys). Each ``<clip>_<n>.npz`` becomes ``<clip>_rev_<n>.npz``,
``<clip>_mir_<n>.npz`` and ``<clip>_revmir_<n>.npz``, so ``play_amp_clip.py --clip walk1_subject1_rev`` works.

Don't write into the training motion folder: the loader loads every ``*.npz`` there and would augment these again.

Needs numpy and torch (torch only because motion_loader.py imports it), e.g. the gmr env::

    python scripts/export_augmented_motions.py --out ~/Projects/loco_extract/motions/urde_biped_amp_augmented
    python scripts/export_augmented_motions.py --out /tmp/aug --files walk1_subject1_0.npz --variants rev
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
LOADER = PROJECT / "src/Bipedal_AMP/tasks/locomotion_direct/motions/motion_loader.py"
DEFAULT_IN = PROJECT / "src/Bipedal_AMP/assets/data/motions/urde_biped_amp"


def load_loader_module():
    # import by path so Isaac Lab isn't needed
    spec = importlib.util.spec_from_file_location("motion_loader", LOADER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="output folder (not the training motion folder)")
    ap.add_argument("--dir", type=Path, default=DEFAULT_IN, help="input motion folder")
    ap.add_argument("--files", nargs="+", help="only these segment files (names in --dir)")
    ap.add_argument("--variants", nargs="+", choices=("rev", "mir", "revmir"), default=("rev", "mir", "revmir"))
    args = ap.parse_args()

    if args.out.resolve() == args.dir.resolve():
        raise SystemExit("--out must differ from --dir, or training would augment the exported copies again.")
    ml = load_loader_module()
    files = [args.dir / f for f in args.files] if args.files else sorted(args.dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"No .npz files in {args.dir}")
    args.out.mkdir(parents=True, exist_ok=True)

    for path in files:
        data = np.load(path)
        dof_names, body_names = data["dof_names"].tolist(), data["body_names"].tolist()
        seg = {k: np.asarray(data[k], dtype=np.float32) for k in ml._FRAME_KEYS}
        made = {}
        if "mir" in args.variants or "revmir" in args.variants:
            mirrored = ml.mirror_segment(seg, dof_names, body_names)
        if "rev" in args.variants:
            made["rev"] = ml.reverse_segment(seg)
        if "mir" in args.variants:
            made["mir"] = mirrored
        if "revmir" in args.variants:
            made["revmir"] = ml.reverse_segment(mirrored)

        clip, index = path.stem.rsplit("_", 1)
        for tag, out_seg in made.items():
            target = args.out / f"{clip}_{tag}_{index}.npz"
            np.savez(target, fps=data["fps"], dof_names=data["dof_names"], body_names=data["body_names"], **out_seg)
        print(f"{path.name}: {', '.join(made)}")
    print(f"Wrote {len(files) * len(args.variants)} file(s) to {args.out}")


if __name__ == "__main__":
    main()
