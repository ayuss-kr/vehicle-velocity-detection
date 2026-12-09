"""
Miscellaneous helpers used across the Vehicle Speed Detection System.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator, Iterator, List, Optional, TypeVar

import torch

from utils.logger import logger

T = TypeVar("T")


def resolve_device(preferred: str = "auto") -> str:
    """
    Resolve the compute device string for PyTorch / Ultralytics.

    Args:
        preferred: ``"auto"``, ``"cuda"``, or ``"cpu"``.

    Returns:
        Device string such as ``"cuda:0"`` or ``"cpu"``.
    """
    preferred = (preferred or "auto").lower().strip()

    if preferred == "cpu":
        logger.info("Device forced to CPU.")
        return "cpu"

    if preferred.startswith("cuda"):
        if torch.cuda.is_available():
            logger.info("Using CUDA device: %s", preferred)
            return preferred if ":" in preferred else "cuda:0"
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"

    # auto
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        logger.info("Auto-selected CUDA: %s", name)
        return "cuda:0"

    logger.info("Auto-selected CPU (CUDA not available).")
    return "cpu"


def moving_average(values: List[float], window: int) -> float:
    """
    Compute a simple moving average over the last ``window`` values.

    Args:
        values: Sequence of numeric samples.
        window: Number of recent samples to average.

    Returns:
        Averaged float, or 0.0 if the list is empty.
    """
    if not values:
        return 0.0
    window = max(1, window)
    recent = values[-window:]
    return float(sum(recent) / len(recent))


@contextmanager
def timed(label: str) -> Generator[None, None, None]:
    """Context manager that logs elapsed wall-clock time for a block."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info("%s completed in %.2f s", label, elapsed)


def chunked(iterable: List[T], size: int) -> Iterator[List[T]]:
    """Yield successive chunks of ``size`` from a list."""
    for i in range(0, len(iterable), size):
        yield iterable[i : i + size]


def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into the inclusive range [low, high]."""
    return max(low, min(high, value))


def format_speed(kmh: Optional[float]) -> str:
    """Format a speed value for overlay display."""
    if kmh is None:
        return "..."
    return f"{kmh:.0f} km/h"
