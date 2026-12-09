"""
Shared exceptions for the Vehicle Speed Detection System.
"""

from __future__ import annotations


class VehicleSpeedError(Exception):
    """Base exception for all application errors."""


class ValidationError(VehicleSpeedError):
    """Raised when an uploaded file fails validation."""


class VideoError(VehicleSpeedError):
    """Raised when a video cannot be opened or read."""


class ModelError(VehicleSpeedError):
    """Raised when the detection model cannot be loaded."""


class ProcessingError(VehicleSpeedError):
    """Raised when video processing fails mid-job."""


class CalibrationError(VehicleSpeedError):
    """Raised when calibration parameters are invalid."""
