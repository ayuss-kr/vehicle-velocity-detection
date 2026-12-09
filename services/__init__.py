"""
Services package – detection, tracking, speed estimation, and video I/O.
"""

from services.calibration import CalibrationManager, UniformScaleCalibration
from services.detection import Detection, DetectionResult, VehicleDetector
from services.overlay import OverlayRenderer
from services.speed_estimator import SpeedEstimator, VehicleSpeed
from services.tracking import TrackedVehicle, TrackingResult, VehicleTracker
from services.video_processor import JobStatus, ProcessingJob, VideoProcessor

__all__ = [
    "CalibrationManager",
    "UniformScaleCalibration",
    "Detection",
    "DetectionResult",
    "VehicleDetector",
    "OverlayRenderer",
    "SpeedEstimator",
    "VehicleSpeed",
    "TrackedVehicle",
    "TrackingResult",
    "VehicleTracker",
    "JobStatus",
    "ProcessingJob",
    "VideoProcessor",
]
