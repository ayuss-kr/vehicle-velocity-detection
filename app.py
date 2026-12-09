"""
Vehicle Speed Detection System – Flask application entry point.

Provides upload, asynchronous processing, progress polling, and download.
"""

from __future__ import annotations

import json
import threading
import traceback
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file,
    send_from_directory,
)
from werkzeug.exceptions import RequestEntityTooLarge

import config
from models.job_store import job_store
from services.calibration import PerspectiveCalibration, Point2D
from services.video_processor import JobStatus, ProcessingJob, VideoProcessor
from utils.exceptions import CalibrationError, ValidationError, VehicleSpeedError
from utils.logger import logger
from utils.video_utils import secure_unique_name, validate_upload

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=str(config.FRONTEND_FOLDER / "templates"),
        static_folder=str(config.FRONTEND_FOLDER / "static"),
        static_url_path="/static",
    )
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_VIDEO_SIZE
    app.config["UPLOAD_FOLDER"] = str(config.UPLOAD_FOLDER)
    app.config["OUTPUT_FOLDER"] = str(config.OUTPUT_FOLDER)

    # Shared processor – model loads once and is reused across jobs.
    processor = VideoProcessor()
    processor_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------
    @app.route("/")
    def index():
        """Render the main dashboard."""
        return render_template(
            "index.html",
            confidence=config.CONFIDENCE_THRESHOLD,
            pixels_per_meter=config.PIXELS_PER_METER,
            real_width_m=config.DEFAULT_REAL_WIDTH_M,
            real_length_m=config.DEFAULT_REAL_LENGTH_M,
            max_size_gb=config.MAX_VIDEO_SIZE / (1024 ** 3),
            allowed_extensions=", ".join(
                sorted(ext.lstrip(".") for ext in config.ALLOWED_EXTENSIONS)
            ),
        )

    # ------------------------------------------------------------------
    # API – upload
    # ------------------------------------------------------------------
    @app.route("/api/upload", methods=["POST"])
    def upload_video():
        """
        Accept a video upload and start background processing.

        Form fields:
            video: file
            confidence: float (optional)
            pixels_per_meter: float (optional)
        """
        try:
            if "video" not in request.files:
                raise ValidationError("No video file provided.")

            file = request.files["video"]
            filename = file.filename or ""

            # Seek to end to measure size without loading into memory twice.
            file.stream.seek(0, 2)
            file_size = file.stream.tell()
            file.stream.seek(0)

            validate_upload(filename, file_size)

            job_id = uuid.uuid4().hex
            safe_name = secure_unique_name(filename, prefix=job_id[:8])
            input_path = config.UPLOAD_FOLDER / safe_name
            output_name = f"{Path(safe_name).stem}_processed{config.OUTPUT_EXTENSION}"
            output_path = config.OUTPUT_FOLDER / output_name

            confidence = _parse_float(
                request.form.get("confidence"),
                config.CONFIDENCE_THRESHOLD,
                0.05,
                1.0,
            )
            pixels_per_meter = _parse_float(
                request.form.get("pixels_per_meter"),
                config.PIXELS_PER_METER,
                0.1,
                10_000.0,
            )
            calibration_mode = (
                request.form.get("calibration_mode", "uniform").strip().lower()
            )
            if calibration_mode not in {"uniform", "perspective"}:
                raise ValidationError("Invalid calibration_mode.")

            perspective_points: Optional[List[Point2D]] = None
            real_width_m = _parse_float(
                request.form.get("real_width_m"),
                config.DEFAULT_REAL_WIDTH_M,
                0.5,
                500.0,
            )
            real_length_m = _parse_float(
                request.form.get("real_length_m"),
                config.DEFAULT_REAL_LENGTH_M,
                0.5,
                2000.0,
            )

            if calibration_mode == "perspective":
                perspective_points = _parse_perspective_points(
                    request.form.get("perspective_points")
                )
                try:
                    # Validate quad geometry upfront before queuing job.
                    PerspectiveCalibration(
                        source_points=perspective_points,
                        target_width_m=real_width_m,
                        target_length_m=real_length_m,
                    )
                except CalibrationError as exc:
                    raise ValidationError(str(exc)) from exc

            file.save(str(input_path))
            logger.info("Uploaded %s → %s (%d bytes)", filename, safe_name, file_size)

            job = ProcessingJob(
                job_id=job_id,
                input_path=input_path,
                output_path=output_path,
                original_filename=filename,
                confidence=confidence,
                pixels_per_meter=pixels_per_meter,
                calibration_mode=calibration_mode,
                perspective_points=perspective_points,
                real_width_m=real_width_m,
                real_length_m=real_length_m,
            )
            job_store.add(job)

            thread = threading.Thread(
                target=_run_job,
                args=(processor, processor_lock, job),
                daemon=True,
                name=f"process-{job_id[:8]}",
            )
            thread.start()

            return jsonify({"success": True, "job_id": job_id, "job": job.to_dict()})

        except ValidationError as exc:
            logger.warning("Upload validation failed: %s", exc)
            return jsonify({"success": False, "error": str(exc)}), 400
        except VehicleSpeedError as exc:
            logger.error("Upload error: %s", exc)
            return jsonify({"success": False, "error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001
            logger.error("Unexpected upload error: %s\n%s", exc, traceback.format_exc())
            return jsonify(
                {"success": False, "error": "Unexpected server error during upload."}
            ), 500

    # ------------------------------------------------------------------
    # API – progress
    # ------------------------------------------------------------------
    @app.route("/api/status/<job_id>", methods=["GET"])
    def job_status(job_id: str):
        """Return current processing status for a job."""
        job = job_store.get(job_id)
        if job is None:
            return jsonify({"success": False, "error": "Job not found."}), 404
        return jsonify({"success": True, "job": job.to_dict()})

    # ------------------------------------------------------------------
    # API – download / preview
    # ------------------------------------------------------------------
    @app.route("/api/download/<job_id>", methods=["GET"])
    def download(job_id: str):
        """Download the processed video for a completed job."""
        job = job_store.get(job_id)
        if job is None:
            return jsonify({"success": False, "error": "Job not found."}), 404
        if job.status != JobStatus.COMPLETED or not job.output_path.exists():
            return jsonify(
                {"success": False, "error": "Processed video is not ready."}
            ), 400
        return send_from_directory(
            directory=str(job.output_path.parent),
            path=job.output_path.name,
            as_attachment=True,
            download_name=job.output_path.name,
        )

    @app.route("/api/preview/<job_id>", methods=["GET"])
    def preview_processed(job_id: str):
        """Stream processed video inline for on-page preview (supports seeking)."""
        job = job_store.get(job_id)
        if job is None:
            return jsonify({"success": False, "error": "Job not found."}), 404
        if job.status != JobStatus.COMPLETED or not job.output_path.exists():
            return jsonify(
                {"success": False, "error": "Processed video is not ready."}
            ), 400
        return send_file(
            job.output_path,
            mimetype="video/mp4",
            as_attachment=False,
            conditional=True,
            max_age=0,
            download_name=job.output_path.name,
        )

    @app.route("/api/original/<job_id>", methods=["GET"])
    def preview_original(job_id: str):
        """Stream the original uploaded video for side-by-side comparison."""
        job = job_store.get(job_id)
        if job is None:
            return jsonify({"success": False, "error": "Job not found."}), 404
        if not job.input_path.exists():
            return jsonify(
                {"success": False, "error": "Original video not found."}
            ), 404
        suffix = job.input_path.suffix.lower()
        mime = {
            ".mp4": "video/mp4",
            ".mov": "video/quicktime",
            ".avi": "video/x-msvideo",
            ".mkv": "video/x-matroska",
        }.get(suffix, "application/octet-stream")
        return send_file(
            job.input_path,
            mimetype=mime,
            as_attachment=False,
            conditional=True,
            max_age=0,
            download_name=job.original_filename or job.input_path.name,
        )

    # ------------------------------------------------------------------
    # API – settings (read current defaults)
    # ------------------------------------------------------------------
    @app.route("/api/config", methods=["GET"])
    def get_config():
        """Expose non-sensitive runtime configuration to the UI."""
        return jsonify(
            {
                "confidence_threshold": config.CONFIDENCE_THRESHOLD,
                "iou_threshold": config.IOU_THRESHOLD,
                "pixels_per_meter": config.PIXELS_PER_METER,
                "default_real_width_m": config.DEFAULT_REAL_WIDTH_M,
                "default_real_length_m": config.DEFAULT_REAL_LENGTH_M,
                "max_video_size": config.MAX_VIDEO_SIZE,
                "allowed_extensions": sorted(config.ALLOWED_EXTENSIONS),
                "device": config.DEVICE,
                "speed_smoothing_window": config.SPEED_SMOOTHING_WINDOW,
            }
        )

    # ------------------------------------------------------------------
    # Error handlers
    # ------------------------------------------------------------------
    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_exc):
        max_gb = config.MAX_VIDEO_SIZE / (1024 ** 3)
        return jsonify(
            {
                "success": False,
                "error": f"File exceeds the maximum upload size of {max_gb:.0f} GB.",
            }
        ), 413

    @app.errorhandler(404)
    def not_found(_exc):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "Not found."}), 404
        return render_template("index.html"), 404

    @app.errorhandler(500)
    def server_error(exc):
        logger.error("Unhandled 500: %s", exc)
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "Internal server error."}), 500
        return render_template("index.html"), 500

    logger.info(
        "Flask app created (upload=%s, output=%s, max=%d MB)",
        config.UPLOAD_FOLDER,
        config.OUTPUT_FOLDER,
        config.MAX_VIDEO_SIZE // (1024 ** 2),
    )
    return app


def _run_job(
    processor: VideoProcessor,
    lock: threading.Lock,
    job: ProcessingJob,
) -> None:
    """Background worker that processes a single job."""
    logger.info("Starting background job %s", job.job_id)

    def on_progress(updated: ProcessingJob) -> None:
        job_store.update(updated)

    try:
        # Serialize heavy GPU/CPU work to avoid OOM from concurrent jobs.
        with lock:
            processor.process(job, on_progress=on_progress)
    except Exception as exc:  # noqa: BLE001 – already recorded on job
        logger.error("Background job %s terminated: %s", job.job_id, exc)
        if job.status != JobStatus.FAILED:
            job.status = JobStatus.FAILED
            job.error = str(exc)
            job.message = f"Processing failed: {exc}"
            job_store.update(job)


def _parse_float(
    raw: Optional[str],
    default: float,
    low: float,
    high: float,
) -> float:
    """Parse a float form field with clamping; fall back to default on error."""
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _parse_perspective_points(raw: Optional[str]) -> List[Point2D]:
    """Parse and validate 4 [x, y] calibration points from a JSON form field."""
    if not raw:
        raise ValidationError("Perspective calibration requires 4 road corner points.")
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Invalid perspective_points JSON.") from exc

    if not isinstance(parsed, list) or len(parsed) != 4:
        raise ValidationError("Perspective calibration requires exactly 4 points.")

    points: List[Point2D] = []
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValidationError("Each perspective point must be an [x, y] pair.")
        try:
            x, y = float(item[0]), float(item[1])
        except (TypeError, ValueError) as exc:
            raise ValidationError("Perspective point coordinates must be numeric.") from exc
        points.append((x, y))
    return points


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
app = create_app()


if __name__ == "__main__":
    logger.info(
        "Starting Vehicle Speed Detection System on %s:%d",
        config.FLASK_HOST,
        config.FLASK_PORT,
    )
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
        threaded=True,
    )
