"""
Helpers for creating browser-playable output videos.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2

from utils.logger import logger
from utils.video_encode import encode_for_browser


def _fourcc_name(code: int) -> str:
    try:
        return struct.pack("<I", int(code)).decode("ascii", errors="replace")
    except Exception:  # noqa: BLE001
        return str(code)


def create_video_writer(
    path: Path,
    fps: float,
    size: Tuple[int, int],
) -> Tuple[cv2.VideoWriter, str]:
    """
    Open a VideoWriter that prefers browser-compatible H.264.

    On Windows, Media Foundation + H264 usually works without extra DLLs.
    Falls back to OpenCV ``mp4v`` (may need a later ffmpeg re-encode).

    Returns:
        (writer, codec_label)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size

    candidates = []
    if sys.platform.startswith("win"):
        candidates.append(("H264", cv2.CAP_MSMF))
        candidates.append(("avc1", cv2.CAP_MSMF))
    candidates.extend(
        [
            ("avc1", cv2.CAP_FFMPEG),
            ("H264", cv2.CAP_FFMPEG),
            ("mp4v", cv2.CAP_FFMPEG),
            ("mp4v", 0),
        ]
    )

    for codec, api in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        if api:
            writer = cv2.VideoWriter(str(path), api, fourcc, fps, (width, height))
        else:
            writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        if writer.isOpened():
            logger.info(
                "VideoWriter opened with codec=%s api=%s → %s",
                codec,
                api,
                path.name,
            )
            return writer, codec
        writer.release()

    raise RuntimeError("Unable to open any VideoWriter for output video.")


def finalize_browser_video(path: Path, codec_used: str) -> Path:
    """
    Ensure the finished file is playable in modern browsers.

    If the writer already used H.264 / AVC, leave it alone. Otherwise
    attempt an ffmpeg re-encode when available.
    """
    path = Path(path)
    codec = (codec_used or "").lower()
    if codec in {"h264", "avc1", "x264"}:
        # Add faststart-like tip: browsers usually play MSMF H264 fine.
        logger.info("Output already H.264 (%s); skipping re-encode.", codec_used)
        return path

    logger.info("Output codec %s may not play in browsers; re-encoding…", codec_used)
    return encode_for_browser(path)


def probe_output_codec(path: Path) -> Optional[str]:
    """Return the FOURCC string of a written video, if readable."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    try:
        return _fourcc_name(int(cap.get(cv2.CAP_PROP_FOURCC)))
    finally:
        cap.release()
