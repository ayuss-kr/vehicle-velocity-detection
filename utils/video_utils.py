"""
Video file validation helpers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2

import config
from utils.exceptions import ValidationError, VideoError
from utils.logger import logger


def is_allowed_extension(filename: str) -> bool:
    """Return True if the filename has an allowed video extension."""
    return Path(filename).suffix.lower() in config.ALLOWED_EXTENSIONS


def validate_upload(filename: str, file_size: int) -> None:
    """
    Validate an uploaded video before it is saved / processed.

    Args:
        filename: Original client filename.
        file_size: Size in bytes.

    Raises:
        ValidationError: If the file type or size is invalid.
    """
    if not filename or not filename.strip():
        raise ValidationError("No file selected.")

    if not is_allowed_extension(filename):
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise ValidationError(
            f"Unsupported file type. Allowed formats: {allowed}"
        )

    if file_size <= 0:
        raise ValidationError("Uploaded file is empty.")

    if file_size > config.MAX_VIDEO_SIZE:
        max_gb = config.MAX_VIDEO_SIZE / (1024 ** 3)
        raise ValidationError(
            f"File exceeds the maximum upload size of {max_gb:.0f} GB."
        )

    logger.info("Upload validated: %s (%d bytes)", filename, file_size)


def probe_video(path: Path) -> Tuple[float, int, int, int]:
    """
    Open a video and return (fps, frame_count, width, height).

    Args:
        path: Path to the video file.

    Returns:
        Tuple of FPS, total frames, width, and height.

    Raises:
        VideoError: If the video cannot be opened or has no frames.
    """
    if not path.exists():
        raise VideoError(f"Video file not found: {path}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoError(
            "Unable to open video. The file may be corrupted "
            "or use an unsupported codec."
        )

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # Attempt to read one frame to catch decode issues early.
        ok, frame = capture.read()
        if not ok or frame is None:
            raise VideoError("Video appears empty or unreadable.")

        if frame_count <= 0:
            # Some codecs report 0; fall back after a full scan is expensive,
            # so we treat unknown length as acceptable and log a warning.
            logger.warning(
                "Frame count unavailable for %s; progress may be approximate.",
                path.name,
            )
            frame_count = 0

        if fps <= 0:
            logger.warning("FPS unavailable for %s; defaulting to 30.", path.name)
            fps = 30.0

        if width <= 0 or height <= 0:
            raise VideoError("Invalid video resolution.")

        logger.info(
            "Probed video %s: fps=%.2f frames=%d size=%dx%d",
            path.name,
            fps,
            frame_count,
            width,
            height,
        )
        return fps, frame_count, width, height
    finally:
        capture.release()


def secure_unique_name(original_filename: str, prefix: str = "") -> str:
    """
    Build a filesystem-safe unique filename preserving the original extension.

    Args:
        original_filename: Client-provided filename.
        prefix: Optional prefix (e.g. job id).

    Returns:
        Sanitized unique filename string.
    """
    import uuid
    from werkzeug.utils import secure_filename

    safe = secure_filename(original_filename) or "video"
    suffix = Path(safe).suffix.lower() or ".mp4"
    stem = Path(safe).stem[:80] or "video"
    unique = uuid.uuid4().hex[:12]
    parts = [p for p in (prefix, stem, unique) if p]
    return f"{'_'.join(parts)}{suffix}"
