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


# -- velocity labels (label_velocity.py) -----------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.kitless
def test_loader_samples_labels(tmp_path):
    _write_segment(tmp_path / "a.npz", 10, 0.0)
    # without labels in every file, none are loaded
    assert MultiMotionLoader(tmp_path, "cpu").command_labels is None
    with np.load(tmp_path / "a.npz") as d:
        data = dict(d)
    data["command_labels"] = np.repeat(np.arange(10, dtype=np.float32)[:, None], 3, 1) * [1, 2, 3]
    np.savez(tmp_path / "a.npz", **data)
    lab = MultiMotionLoader(tmp_path, "cpu")
    assert lab.has_command_labels and lab.command_labels.shape == (10, 3)
    cmd = lab.sample_commands(np.array([2.5 / FPS]))  # between frames 2 and 3
    assert torch.allclose(cmd, torch.tensor([[2.5, 5.0, 7.5]]))


@pytest.mark.unit
@pytest.mark.kitless
@pytest.mark.skipif(not (DATA.parent / "urde_biped_amp_labeled").is_dir(), reason="labelled dataset not present")
def test_real_labels_load():
    real = MultiMotionLoader(DATA.parent / "urde_biped_amp_labeled", "cpu", history_frames=1)
    assert real.has_command_labels and real.command_labels.shape == (real.num_frames, 3)
    # sampling labels and motion at the same times lines up frame for frame
    times = real.sample_times(64)
    assert real.sample_commands(times).shape == (64, 3)
