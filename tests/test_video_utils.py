"""Unit tests for video upload validation helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from utils.exceptions import ValidationError, VideoError
from utils.video_utils import (
    is_allowed_extension,
    probe_video,
    secure_unique_name,
    validate_upload,
)


def test_allowed_extensions():
    assert is_allowed_extension("clip.mp4")
    assert is_allowed_extension("CLIP.MOV")
    assert is_allowed_extension("a.avi")
    assert is_allowed_extension("b.mkv")
    assert not is_allowed_extension("photo.jpg")
    assert not is_allowed_extension("doc.pdf")


def test_validate_upload_ok():
    validate_upload("traffic.mp4", 1024)


def test_validate_upload_rejects_empty_name():
    with pytest.raises(ValidationError):
        validate_upload("", 100)


def test_validate_upload_rejects_bad_ext():
    with pytest.raises(ValidationError):
        validate_upload("x.gif", 100)


def test_validate_upload_rejects_empty_file():
    with pytest.raises(ValidationError):
        validate_upload("x.mp4", 0)


def test_validate_upload_rejects_oversized():
    with pytest.raises(ValidationError):
        validate_upload("huge.mp4", config.MAX_VIDEO_SIZE + 1)


def test_secure_unique_name_preserves_ext():
    name = secure_unique_name("My Video (1).MP4", prefix="abc")
    assert name.lower().endswith(".mp4")
    assert "abc" in name


def test_probe_video_reads_synthetic(tmp_path: Path):
    path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 48),
    )
    for i in range(5):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :] = (i * 20, 40, 80)
        writer.write(frame)
    writer.release()

    fps, frames, w, h = probe_video(path)
    assert fps > 0
    assert w == 64 and h == 48
    assert frames >= 0  # some backends report 0


def test_probe_missing_file(tmp_path: Path):
    with pytest.raises(VideoError):
        probe_video(tmp_path / "missing.mp4")
