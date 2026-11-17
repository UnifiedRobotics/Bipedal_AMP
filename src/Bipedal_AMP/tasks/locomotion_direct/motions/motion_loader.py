# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Multi-file AMP motion loader.

Drop-in replacement for the single-file ``MotionLoader`` of Isaac Lab's ``humanoid_amp`` task: :meth:`sample` and
:meth:`sample_times` take and return the same things, so the environment code that uses them doesn't change.

The dataset is a folder of ``.npz`` segments in the ``humanoid_amp`` format (``fps``, ``dof_names``,
``body_names``, ``dof_positions``, ``dof_velocities``, ``body_positions``, ``body_rotations`` (wxyz),
``body_linear_velocities``, ``body_angular_velocities``), optionally with ``command_labels``. Each file is one
continuous piece of motion; the cuts between files are where bad frames were removed, so nothing here ever
interpolates, or builds an AMP history window, across two files.

This module only loads and samples. Any processing of the data (trimming, labelling, reversing, mirroring) is done
beforehand in the ``loco_extract`` project, which writes the processed copies as their own ``.npz`` files.

How time works with many files
  All segments are laid end to end on one *global* timeline, with a gap between them. A global time therefore
  names both a segment and a moment in it. :meth:`sample_times` picks a segment with probability proportional to
  its length (equivalent to picking a frame uniformly over the whole dataset), then a time inside it that leaves
  room for ``history_frames`` earlier frames, so ``t - k * dt`` for ``k < history_frames + 1`` stays in the same
  segment. :meth:`sample` maps a global time back to its segment and clamps it to that segment, so a time that
  does fall outside (in a gap) repeats the nearest frame of its own segment instead of reading a neighbour.

Quaternion order
  The files store wxyz. Isaac Lab 3 uses xyzw, so rotations are converted once at load time and
  :meth:`sample` returns **xyzw**, ready to be written to the simulation or passed to ``isaaclab.utils.math``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

_SHARED_KEYS = ("dof_names", "body_names")
_FRAME_KEYS = (
    "dof_positions",
    "dof_velocities",
    "body_positions",
    "body_rotations",
    "body_linear_velocities",
    "body_angular_velocities",
)
_COMMAND_KEY = "command_labels"
"""Optional per-frame velocity label (vx, vy in the heading frame [m/s], yaw rate [rad/s])"""


class MultiMotionLoader:
    """Load a folder (or list) of motion segments and sample them as one dataset."""

    SEGMENT_GAP = 1.0
    """Seconds of empty global time between consecutive segments."""

    def __init__(
        self,
        motion_files: str | os.PathLike | Sequence[str | os.PathLike],
        device: torch.device | str,
        history_frames: int = 0,
    ) -> None:
        """Load the motion segments.

        Args:
            motion_files: A folder (every ``*.npz`` in it, sorted by name), a single ``.npz`` file, or a list of
                ``.npz`` files.
            device: Device for the motion tensors.
            history_frames: Frames that must exist *before* every time returned by :meth:`sample_times`, so a
                window of ``history_frames + 1`` frames ending at that time stays inside one segment. Use
                ``num_amp_observations - 1``.
        """
        files = self._resolve_files(motion_files)
        self.device = device
        self.history_frames = int(history_frames)

        # command labels are used only if every file carries them
        self.has_command_labels = all(_COMMAND_KEY in np.load(f).files for f in files)
        keys = _FRAME_KEYS + ((_COMMAND_KEY,) if self.has_command_labels else ())
        arrays: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        fps = None
        lengths = []
        for path in files:
            data = np.load(path)
            if fps is None:
                fps = float(data["fps"])
                self._dof_names = data["dof_names"].tolist()
                self._body_names = data["body_names"].tolist()
            else:
                if not np.isclose(float(data["fps"]), fps):
                    raise ValueError(f"{path}: fps {float(data['fps'])} differs from {fps} in {files[0]}")
                for key, ref in zip(_SHARED_KEYS, (self._dof_names, self._body_names)):
                    if data[key].tolist() != ref:
                        raise ValueError(f"{path}: {key} differ from {files[0]}")
            num_frames = data["dof_positions"].shape[0]
            if num_frames < self.history_frames + 2:
                raise ValueError(f"{path}: {num_frames} frames is too short for {self.history_frames} history frames")
            for key in keys:
                if data[key].shape[0] != num_frames:
                    raise ValueError(f"{path}: {key} has {data[key].shape[0]} frames, expected {num_frames}")
                arrays[key].append(np.asarray(data[key], dtype=np.float32))
            lengths.append(num_frames)

        def cat(key: str) -> torch.Tensor:
            return torch.tensor(np.concatenate(arrays[key], axis=0), dtype=torch.float32, device=device)

        self.dof_positions = cat("dof_positions")
        self.dof_velocities = cat("dof_velocities")
        self.body_positions = cat("body_positions")
        # wxyz (file) -> xyzw (Isaac Lab 3)
        self.body_rotations = cat("body_rotations")[..., [1, 2, 3, 0]].contiguous()
        self.body_linear_velocities = cat("body_linear_velocities")
        self.body_angular_velocities = cat("body_angular_velocities")
        self.command_labels = cat(_COMMAND_KEY) if self.has_command_labels else None
        """(frames, 3) velocity labels (vx, vy, yaw rate), or ``None`` if the files have none."""

        self.files = [str(f) for f in files]
        self.fps = fps
        self.dt = 1.0 / fps
        self.segment_num_frames = np.array(lengths, dtype=np.int64)
        self.segment_start_frame = np.concatenate(([0], np.cumsum(self.segment_num_frames)[:-1]))
        self.segment_durations = self.dt * (self.segment_num_frames - 1)
        # start of each segment on the global timeline
        self.segment_start_time = np.concatenate(
            ([0.0], np.cumsum(self.segment_durations + self.SEGMENT_GAP)[:-1])
        )
        # earliest local time that leaves room for the history window
        self._min_local_time = self.history_frames * self.dt
        usable = self.segment_durations - self._min_local_time
        self._segment_weights = usable / usable.sum()

        self.num_frames = int(self.segment_num_frames.sum())
        self.duration = float(self.segment_durations.sum())
        labels = ", with command labels" if self.has_command_labels else ""
        print(
            f"Motions loaded: {len(files)} segments, {self.num_frames} frames, {self.duration / 60:.1f} min "
            f"(shortest {self.segment_durations.min():.1f} s, longest {self.segment_durations.max():.1f} s){labels}"
        )

    @staticmethod
    def _resolve_files(motion_files) -> list[Path]:
        if isinstance(motion_files, (str, os.PathLike)):
            path = Path(motion_files)
            if path.is_dir():
                files = sorted(path.glob("*.npz"))
                if not files:
                    raise FileNotFoundError(f"No .npz files in {path}")
                return files
            if not path.is_file():
                raise FileNotFoundError(f"Invalid motion path: {path}")
            return [path]
        files = [Path(f) for f in motion_files]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing motion files: {missing}")
        return files

    # -- properties (same as the stock loader) --------------------------------------------------------------------

    @property
    def dof_names(self) -> list[str]:
        """Skeleton DOF names."""
        return self._dof_names

    @property
    def body_names(self) -> list[str]:
        """Skeleton rigid body names."""
        return self._body_names

    @property
    def num_dofs(self) -> int:
        """Number of skeleton DOFs."""
        return len(self._dof_names)

    @property
    def num_bodies(self) -> int:
        """Number of skeleton rigid bodies."""
        return len(self._body_names)

    @property
    def num_segments(self) -> int:
        """Number of motion segments (files)."""
        return len(self.segment_num_frames)

    # -- sampling --------------------------------------------------------------------------------------------------

    def sample_segments(self, num_samples: int) -> np.ndarray:
        """Pick segment indices with probability proportional to their (usable) length."""
        return np.random.choice(self.num_segments, size=num_samples, p=self._segment_weights)

    def sample_times(self, num_samples: int, duration: float | None = None) -> np.ndarray:
        """Sample global motion times, uniformly over all frames of the dataset.

        Args:
            num_samples: Number of times to sample.
            duration: If given, only the first ``duration`` seconds of each segment are sampled (segments shorter
                than that are sampled whole).

        Returns:
            Global times, shape ``(num_samples,)``. Each leaves ``history_frames`` frames before it in its segment.
        """
        segments = self.sample_segments(num_samples)
        end = self.segment_durations[segments]
        if duration is not None:
            end = np.minimum(end, max(duration, self._min_local_time))
        local = self._min_local_time + (end - self._min_local_time) * np.random.uniform(size=num_samples)
        return self.segment_start_time[segments] + local

    def sample_start_times(self, num_samples: int) -> np.ndarray:
        """Global times at the start of random segments (plus the history window), for ``random-start`` resets."""
        segments = self.sample_segments(num_samples)
        return self.segment_start_time[segments] + self._min_local_time

    def segment_of(self, times: np.ndarray) -> np.ndarray:
        """Segment index that each global time belongs to."""
        segments = np.searchsorted(self.segment_start_time, np.asarray(times), side="right") - 1
        return np.clip(segments, 0, self.num_segments - 1)

    def _frame_blend(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Global frame indexes of the two frames around each time, and the blend between them.

        Unlike the stock loader (which rounds, and so can return a negative blend), this floors, so the blend is
        always in [0, 1]. Both frames always belong to the same segment.
        """
        times = np.asarray(times, dtype=np.float64)
        segments = self.segment_of(times)
        num_frames = self.segment_num_frames[segments]
        local = np.clip(times - self.segment_start_time[segments], 0.0, self.segment_durations[segments])
        frame = local / self.dt
        index_0 = np.minimum(np.floor(frame + 1e-6).astype(np.int64), num_frames - 2)
        blend = np.clip(frame - index_0, 0.0, 1.0)
        index_0 = index_0 + self.segment_start_frame[segments]
        return index_0, index_0 + 1, blend

    def sample_commands(self, times: np.ndarray) -> torch.Tensor:
        """Velocity labels (vx, vy, yaw rate) at global times, interpolated like :meth:`sample`. Shape (N, 3)."""
        if self.command_labels is None:
            raise RuntimeError(f"The motion files have no '{_COMMAND_KEY}' (label them with label_velocity.py).")
        index_0, index_1, blend = self._frame_blend(times)
        blend = torch.tensor(blend, dtype=torch.float32, device=self.device)
        return self._lerp(
            self.command_labels,
            torch.as_tensor(index_0, device=self.device),
            torch.as_tensor(index_1, device=self.device),
            blend,
        )

    def sample(
        self, num_samples: int, times: np.ndarray | None = None, duration: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample motion data at global times.

        Args:
            num_samples: Number of samples. Ignored if ``times`` is given.
            times: Global motion times (from :meth:`sample_times`, possibly shifted back by whole frames).
            duration: Passed to :meth:`sample_times` when ``times`` is not given.

        Returns:
            DOF positions (N, D), DOF velocities (N, D), body positions (N, B, 3), body rotations (N, B, 4) as
            **xyzw**, body linear velocities (N, B, 3), body angular velocities (N, B, 3). World frame.
        """
        times = self.sample_times(num_samples, duration) if times is None else times
        index_0, index_1, blend = self._frame_blend(times)
        blend = torch.tensor(blend, dtype=torch.float32, device=self.device)
        index_0 = torch.as_tensor(index_0, device=self.device)
        index_1 = torch.as_tensor(index_1, device=self.device)

        return (
            self._lerp(self.dof_positions, index_0, index_1, blend),
            self._lerp(self.dof_velocities, index_0, index_1, blend),
            self._lerp(self.body_positions, index_0, index_1, blend),
            self._slerp(self.body_rotations[index_0], self.body_rotations[index_1], blend),
            self._lerp(self.body_linear_velocities, index_0, index_1, blend),
            self._lerp(self.body_angular_velocities, index_0, index_1, blend),
        )

    @staticmethod
    def _lerp(x: torch.Tensor, index_0: torch.Tensor, index_1: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        b = blend.view(-1, *([1] * (x.ndim - 1)))
        return (1.0 - b) * x[index_0] + b * x[index_1]

    @staticmethod
    def _slerp(q0: torch.Tensor, q1: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Spherical interpolation of xyzw quaternions, shape (N, B, 4) or (N, 4)."""
        b = blend.view(-1, *([1] * (q0.ndim - 1)))
        dot = torch.sum(q0 * q1, dim=-1, keepdim=True)
        q1 = torch.where(dot < 0, -q1, q1)
        dot = dot.abs().clamp(max=1.0)
        theta = torch.acos(dot)
        sin_theta = torch.sin(theta)
        near = sin_theta < 1e-4
        safe_sin = torch.where(near, torch.ones_like(sin_theta), sin_theta)
        w0 = torch.where(near, 1.0 - b, torch.sin((1.0 - b) * theta) / safe_sin)
        w1 = torch.where(near, b, torch.sin(b * theta) / safe_sin)
        q = w0 * q0 + w1 * q1
        return q / q.norm(dim=-1, keepdim=True)

    # -- name lookups (same as the stock loader) -------------------------------------------------------------------

    def get_dof_index(self, dof_names: list[str]) -> list[int]:
        """Indexes of the given DOF names in the motion data."""
        missing = [n for n in dof_names if n not in self._dof_names]
        assert not missing, f"DOF names not in the motion data: {missing}. Available: {self._dof_names}"
        return [self._dof_names.index(n) for n in dof_names]

    def get_body_index(self, body_names: list[str]) -> list[int]:
        """Indexes of the given body names in the motion data."""
        missing = [n for n in body_names if n not in self._body_names]
        assert not missing, f"Body names not in the motion data: {missing}. Available: {self._body_names}"
        return [self._body_names.index(n) for n in body_names]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--motions", type=str, required=True, help="Motion folder or .npz file")
    args, _ = parser.parse_known_args()

    motion = MultiMotionLoader(args.motions, "cpu")
    print("- segments:", motion.num_segments)
    print("- frames:", motion.num_frames)
    print("- DOFs:", motion.num_dofs, motion.dof_names)
    print("- bodies:", motion.num_bodies, motion.body_names)
