# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the multi-file AMP motion loader (no simulator needed)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src" / "Bipedal_AMP"
DATA = SRC / "assets" / "data" / "motions" / "urde_biped_amp"


def _load_module():
    # import the file directly so the test doesn't pull in Isaac Lab through the package __init__ files
    path = SRC / "tasks" / "locomotion_direct" / "motions" / "motion_loader.py"
    spec = importlib.util.spec_from_file_location("motion_loader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MultiMotionLoader = _load_module().MultiMotionLoader
FPS = 30.0
DOFS = ["a", "b"]
BODIES = ["root", "foot"]


def _write_segment(path: Path, num_frames: int, value: float) -> None:
    """Segment whose every value is ``value + frame index``, so a sample tells which file and frame it came from."""
    ramp = value + np.arange(num_frames, dtype=np.float32)
    quat = np.zeros((num_frames, len(BODIES), 4), dtype=np.float32)
    quat[..., 0] = 1.0  # wxyz identity
    np.savez(
        path,
        fps=np.array(FPS),
        dof_names=np.array(DOFS),
        body_names=np.array(BODIES),
        dof_positions=np.repeat(ramp[:, None], len(DOFS), 1),
        dof_velocities=np.repeat(ramp[:, None], len(DOFS), 1),
        body_positions=np.repeat(np.repeat(ramp[:, None, None], len(BODIES), 1), 3, 2),
        body_rotations=quat,
        body_linear_velocities=np.zeros((num_frames, len(BODIES), 3), dtype=np.float32),
        body_angular_velocities=np.zeros((num_frames, len(BODIES), 3), dtype=np.float32),
    )


@pytest.fixture
def loader(tmp_path):
    _write_segment(tmp_path / "a.npz", 10, 0.0)
    _write_segment(tmp_path / "b.npz", 100, 1000.0)
    return MultiMotionLoader(tmp_path, "cpu", history_frames=1)


@pytest.mark.unit
@pytest.mark.kitless
def test_layout(loader):
    assert loader.num_segments == 2
    assert loader.num_frames == 110
    assert loader.dof_names == DOFS and loader.body_names == BODIES
    assert np.isclose(loader.duration, 9 / FPS + 99 / FPS)


@pytest.mark.unit
@pytest.mark.kitless
def test_quaternions_are_xyzw(loader):
    _, _, _, rot, _, _ = loader.sample(4)
    assert torch.allclose(rot, torch.tensor([0.0, 0.0, 0.0, 1.0]).expand_as(rot))


@pytest.mark.unit
@pytest.mark.kitless
def test_segments_weighted_by_length(loader):
    np.random.seed(0)
    segments = loader.segment_of(loader.sample_times(20000))
    share = np.mean(segments == 1)
    expected = (99 - 1) / ((9 - 1) + (99 - 1))  # usable duration (minus the 1-frame history) in frames
    assert abs(share - expected) < 0.01


@pytest.mark.unit
@pytest.mark.kitless
def test_history_window_stays_in_segment(loader):
    np.random.seed(1)
    times = loader.sample_times(5000)
    current = loader.sample(len(times), times=times)[0][:, 0]
    previous = loader.sample(len(times), times=times - loader.dt)[0][:, 0]
    # one frame back is exactly 1 lower and in the same file (a file switch would jump by ~1000)
    assert torch.allclose(current - previous, torch.ones_like(current), atol=1e-3)


@pytest.mark.unit
@pytest.mark.kitless
def test_interpolation_and_clamping(loader):
    start_b = loader.segment_start_time[1]
    q = loader.sample(4, times=np.array([0.5 / FPS, start_b + 2.25 / FPS, start_b - 0.5, 1e6]))[0][:, 0]
    # mid-frame blend, blend inside file b, a time in the gap clamps to the end of file a, past the end clamps to b
    assert torch.allclose(q, torch.tensor([0.5, 1002.25, 9.0, 1099.0]), atol=1e-3)


@pytest.mark.unit
@pytest.mark.kitless
def test_same_outputs_as_stock_sample(loader):
    out = loader.sample(7)
    assert len(out) == 6
    shapes = [tuple(t.shape) for t in out]
    assert shapes == [(7, 2), (7, 2), (7, 2, 3), (7, 2, 4), (7, 2, 3), (7, 2, 3)]
    assert loader.get_dof_index(["b", "a"]) == [1, 0]
    assert loader.get_body_index(["foot"]) == [1]


@pytest.mark.unit
@pytest.mark.kitless
@pytest.mark.skipif(not DATA.is_dir(), reason="motion dataset not present")
def test_real_dataset_loads():
    real = MultiMotionLoader(DATA, "cpu", history_frames=1)
    assert real.num_segments == 50
    assert np.isclose(real.dt, 1 / 30)
    for name in ["hips_y", "left_foot", "right_foot"]:
        assert name in real.body_names
    assert len(real.dof_names) == 10
    rot = real.sample(256)[3]
    assert torch.allclose(rot.norm(dim=-1), torch.ones(rot.shape[:-1]), atol=1e-4)


# -- augmentation ----------------------------------------------------------------------------------------------------

_module = _load_module()
reverse_segment, mirror_segment = _module.reverse_segment, _module.mirror_segment
SIDE_DOFS = ["left_knee", "right_knee", "waist"]
SIDE_BODIES = ["root", "left_foot", "right_foot"]


def _random_segment(num_frames: int = 12, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    quat = rng.normal(size=(num_frames, len(SIDE_BODIES), 4)).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    return {
        "dof_positions": rng.normal(size=(num_frames, len(SIDE_DOFS))).astype(np.float32),
        "dof_velocities": rng.normal(size=(num_frames, len(SIDE_DOFS))).astype(np.float32),
        "body_positions": rng.normal(size=(num_frames, len(SIDE_BODIES), 3)).astype(np.float32),
        "body_rotations": quat,
        "body_linear_velocities": rng.normal(size=(num_frames, len(SIDE_BODIES), 3)).astype(np.float32),
        "body_angular_velocities": rng.normal(size=(num_frames, len(SIDE_BODIES), 3)).astype(np.float32),
    }


@pytest.mark.unit
@pytest.mark.kitless
def test_reverse_segment():
    seg = _random_segment()
    rev = reverse_segment(seg)
    assert np.array_equal(rev["dof_positions"][0], seg["dof_positions"][-1])
    assert np.array_equal(rev["body_rotations"][0], seg["body_rotations"][-1])
    assert np.array_equal(rev["dof_velocities"][0], -seg["dof_velocities"][-1])
    assert np.array_equal(rev["body_linear_velocities"][3], -seg["body_linear_velocities"][-4])
    assert np.array_equal(rev["body_angular_velocities"][3], -seg["body_angular_velocities"][-4])
    for key, value in reverse_segment(rev).items():
        assert np.array_equal(value, seg[key])


@pytest.mark.unit
@pytest.mark.kitless
def test_mirror_segment():
    seg = _random_segment()
    mir = mirror_segment(seg, SIDE_DOFS, SIDE_BODIES)
    # left <-> right swap, joint values keep their sign, centre DOF/body unchanged
    assert np.array_equal(mir["dof_positions"][:, 0], seg["dof_positions"][:, 1])
    assert np.array_equal(mir["dof_velocities"][:, 1], seg["dof_velocities"][:, 0])
    assert np.array_equal(mir["dof_positions"][:, 2], seg["dof_positions"][:, 2])
    # world reflection across y = 0 (root body, index 0)
    p, q = seg["body_positions"][:, 0], seg["body_rotations"][:, 0]
    assert np.array_equal(mir["body_positions"][:, 0], p * np.array([1, -1, 1], dtype=np.float32))
    assert np.array_equal(mir["body_rotations"][:, 0], q * np.array([1, -1, 1, -1], dtype=np.float32))  # wxyz
    assert np.array_equal(
        mir["body_angular_velocities"][:, 0], seg["body_angular_velocities"][:, 0] * np.array([-1, 1, -1])
    )
    # the left foot of the mirror is the right foot of the original, reflected
    assert np.array_equal(mir["body_positions"][:, 1, 1], -seg["body_positions"][:, 2, 1])
    for key, value in mirror_segment(mir, SIDE_DOFS, SIDE_BODIES).items():
        assert np.array_equal(value, seg[key])


@pytest.mark.unit
@pytest.mark.kitless
def test_mirror_rotation_is_a_reflection():
    """A root yawed +a and rolled +b becomes yawed -a and rolled -b, with pitch unchanged."""
    from scipy.spatial.transform import Rotation

    euler = np.array([[0.3, 0.2, 0.7]])  # roll, pitch, yaw
    xyzw = Rotation.from_euler("xyz", euler).as_quat()
    seg = _random_segment(num_frames=1)
    seg["body_rotations"][0, 0] = xyzw[0, [3, 0, 1, 2]]
    q = mirror_segment(seg, SIDE_DOFS, SIDE_BODIES)["body_rotations"][0, 0]
    mirrored = Rotation.from_quat(q[[1, 2, 3, 0]]).as_euler("xyz")
    assert np.allclose(mirrored, [-0.3, 0.2, -0.7], atol=1e-5)


@pytest.mark.unit
@pytest.mark.kitless
def test_augmented_loader(tmp_path):
    _write_segment(tmp_path / "a.npz", 10, 0.0)
    _write_segment(tmp_path / "b.npz", 100, 1000.0)
    aug = MultiMotionLoader(tmp_path, "cpu", history_frames=1, augment=("reverse",))
    # each file gives an original and a reversed segment, in that order
    assert aug.num_segments == 4 and aug.num_frames == 220
    first = aug.sample(1, times=np.array([aug.segment_start_time[1]]))[0][0, 0]
    assert torch.isclose(first, torch.tensor(9.0))  # reversed file a starts at its last frame
    # a history window never crosses from a segment into its reversed copy: one frame back is always exactly
    # +-1 away (originals count up, reversed copies count down)
    np.random.seed(2)
    times = aug.sample_times(5000)
    current = aug.sample(len(times), times=times)[0][:, 0]
    previous = aug.sample(len(times), times=times - aug.dt)[0][:, 0]
    assert torch.allclose((current - previous).abs(), torch.ones_like(current), atol=1e-3)
    with pytest.raises(ValueError):
        MultiMotionLoader(tmp_path, "cpu", augment=("flip",))


@pytest.mark.unit
@pytest.mark.kitless
@pytest.mark.skipif(not DATA.is_dir(), reason="motion dataset not present")
def test_real_dataset_augmented():
    real = MultiMotionLoader(DATA, "cpu", history_frames=1, augment=("reverse", "mirror"))
    assert real.num_segments == 200
    # mirroring makes the left and right legs statistically identical
    left = real.get_dof_index(["left_knee_joint"])[0]
    right = real.get_dof_index(["right_knee_joint"])[0]
    assert torch.isclose(real.dof_positions[:, left].mean(), real.dof_positions[:, right].mean(), atol=1e-4)
    # reversing makes the mean root velocity (world frame) vanish
    root = real.get_body_index(["hips_y"])[0]
    assert real.body_linear_velocities[:, root, :2].mean(dim=0).abs().max() < 1e-4
