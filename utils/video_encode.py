"""
Browser-compatible video encoding helpers.

OpenCV's default ``mp4v`` codec is often not playable in web browsers.
This module re-encodes processed output to H.264 (yuv420p) so ``<video>``
elements can play it inline.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

from utils.logger import logger


def _resolve_ffmpeg() -> Optional[str]:
    """Return an ffmpeg executable path, or None if unavailable."""
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        logger.warning("ffmpeg not available for browser encode: %s", exc)
        return None


def encode_for_browser(source: Path) -> Path:
    """
    Re-encode ``source`` in-place to an H.264 MP4 browsers can play.

    Returns the same path on success (or the original unchanged path if
    ffmpeg is unavailable / encoding fails).
    """
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Video not found: {source}")

    ffmpeg = _resolve_ffmpeg()
    if ffmpeg is None:
        logger.warning(
            "Skipping H.264 re-encode; preview may not play in browsers."
        )
        return source

    temp_out = source.with_name(f".{source.stem}.h264tmp.mp4")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        "-an",
        str(temp_out),
    ]

    logger.info("Re-encoding for browser playback: %s", source.name)
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0 or not temp_out.exists() or temp_out.stat().st_size < 100:
            logger.error(
                "ffmpeg failed (code=%s): %s",
                result.returncode,
                (result.stderr or "")[-800:],
            )
            return source

        source.unlink(missing_ok=True)
        temp_out.replace(source)
        logger.info("Browser-ready video written: %s", source.name)
        return source
    except Exception as exc:  # noqa: BLE001
        logger.error("Browser encode error: %s", exc)
        return source
    finally:
        if temp_out.exists():
            try:
                temp_out.unlink(missing_ok=True)
            except OSError:
                pass
