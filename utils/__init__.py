"""Utility package for the Vehicle Speed Detection System."""

from utils.exceptions import (
    CalibrationError,
    ModelError,
    ProcessingError,
    ValidationError,
    VehicleSpeedError,
    VideoError,
)
from utils.logger import logger, setup_logging

__all__ = [
    "CalibrationError",
    "ModelError",
    "ProcessingError",
    "ValidationError",
    "VehicleSpeedError",
    "VideoError",
    "logger",
    "setup_logging",
]
