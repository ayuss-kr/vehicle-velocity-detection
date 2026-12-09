/**
 * Minimal Vehicle Speed Detection UI
 */

(() => {
  "use strict";

  const ALLOWED = new Set(["mp4", "avi", "mov", "mkv"]);

  const $ = (id) => document.getElementById(id);

  const els = {
    form: $("uploadForm"),
    dropZone: $("dropZone"),
    videoInput: $("videoInput"),
    browseBtn: $("browseBtn"),
    dropEmpty: $("dropEmpty"),
    fileInfo: $("fileInfo"),
    fileName: $("fileName"),
    fileSize: $("fileSize"),
    clearFile: $("clearFile"),
    confidence: $("confidence"),
    calibrationMode: $("calibrationMode"),
    uniformScaleField: $("uniformScaleField"),
    pixelsPerMeter: $("pixelsPerMeter"),
    perspectiveSection: $("perspectiveSection"),
    realWidthM: $("realWidthM"),
    realLengthM: $("realLengthM"),
    pointsBadge: $("pointsBadge"),
    calibrationPlaceholder: $("calibrationPlaceholder"),
    calibrationCanvasWrap: $("calibrationCanvasWrap"),
    calibrationCanvas: $("calibrationCanvas"),
    frameSeek: $("frameSeek"),
    undoPointBtn: $("undoPointBtn"),
    resetPointsBtn: $("resetPointsBtn"),
    processBtn: $("processBtn"),
    alertBox: $("alertBox"),
    uploadSection: $("uploadSection"),
    processingSection: $("processingSection"),
    resultsSection: $("resultsSection"),
    stageLabel: $("stageLabel"),
    statusMessage: $("statusMessage"),
    progressFill: $("progressFill"),
    progressPct: $("progressPct"),
    progressTrack: $("progressTrack"),
    liveVehicles: $("liveVehicles"),
    liveAvgSpeed: $("liveAvgSpeed"),
    liveMaxSpeed: $("liveMaxSpeed"),
    liveFrames: $("liveFrames"),
    liveFps: $("liveFps"),
    liveTime: $("liveTime"),
    statVehicles: $("statVehicles"),
    statAvgSpeed: $("statAvgSpeed"),
    statMaxSpeed: $("statMaxSpeed"),
    statTime: $("statTime"),
    originalVideo: $("originalVideo"),
    processedVideo: $("processedVideo"),
    videoError: $("videoError"),
    downloadBtn: $("downloadBtn"),
    resetBtn: $("resetBtn"),
  };

  let selectedFile = null;
  let objectUrl = null;
  let pollTimer = null;
  let currentJobId = null;

  // Perspective calibration state (points stored in native video pixels)
  let calibrationPoints = [];
  let draggingIndex = -1;
  let previewVideo = null;
  let hasFrameLoaded = false;

  function showAlert(msg) {
    els.alertBox.textContent = msg;
    els.alertBox.classList.remove("is-hidden");
  }

  function hideAlert() {
    els.alertBox.classList.add("is-hidden");
  }

  function showView(view) {
    els.uploadSection.classList.toggle("is-hidden", view !== "upload");
    els.processingSection.classList.toggle("is-hidden", view !== "processing");
    els.resultsSection.classList.toggle("is-hidden", view !== "results");
  }

  function formatBytes(n) {
    if (n < 1024) return `${n} B`;
    if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
    if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
    return `${(n / 1024 ** 3).toFixed(2)} GB`;
  }

  function formatDuration(sec) {
    if (sec == null) return "—";
    if (sec < 60) return `${Number(sec).toFixed(1)} s`;
    return `${Math.floor(sec / 60)}m ${Math.round(sec % 60)}s`;
  }

  function formatSpeed(v) {
    return v != null ? `${Number(v).toFixed(1)} km/h` : "—";
  }

  function ext(name) {
    const p = name.toLowerCase().split(".");
    return p.length > 1 ? p.pop() : "";
  }

  function revokeUrl() {
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
  }

  function setFile(file) {
    hideAlert();
    if (!file) {
      clearFile();
      return;
    }
    if (!ALLOWED.has(ext(file.name))) {
      showAlert("Unsupported format. Use MP4, AVI, MOV, or MKV.");
      clearFile();
      return;
    }
    selectedFile = file;
    revokeUrl();
    objectUrl = URL.createObjectURL(file);
    els.fileName.textContent = file.name;
    els.fileSize.textContent = formatBytes(file.size);
    els.fileInfo.classList.remove("is-hidden");
    els.dropEmpty.classList.add("is-hidden");
    els.processBtn.disabled = false;
    loadCalibrationPreview(objectUrl);
  }

  function clearFile() {
    selectedFile = null;
    els.videoInput.value = "";
    els.fileInfo.classList.add("is-hidden");
    els.dropEmpty.classList.remove("is-hidden");
    els.processBtn.disabled = true;
    resetCalibrationPreview();
    revokeUrl();
  }

  function pickFile(e) {
    if (e) e.stopPropagation();
    els.videoInput.click();
  }

  els.browseBtn.addEventListener("click", pickFile);

  els.dropZone.addEventListener("click", (e) => {
    if (e.target.closest("#clearFile") || e.target.closest("#browseBtn")) return;
    if (!selectedFile) pickFile();
  });

  els.dropZone.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && !selectedFile) {
      e.preventDefault();
      pickFile();
    }
  });

  els.videoInput.addEventListener("change", () => {
    setFile(els.videoInput.files?.[0] || null);
  });

  els.clearFile.addEventListener("click", (e) => {
    e.stopPropagation();
    clearFile();
  });

  ["dragenter", "dragover"].forEach((evt) => {
    els.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropZone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    els.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropZone.classList.remove("is-dragover");
    });
  });

  els.dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    try {
      const dt = new DataTransfer();
      dt.items.add(file);
      els.videoInput.files = dt.files;
    } catch (_) { }
    setFile(file);
  });

  function resetLiveStats() {
    els.liveVehicles.textContent = "0";
    els.liveAvgSpeed.textContent = "—";
    els.liveMaxSpeed.textContent = "—";
    els.liveFrames.textContent = "0";
    els.liveFps.textContent = "—";
    els.liveTime.textContent = "0 s";
  }

  function updateLiveStats(job) {
    els.liveVehicles.textContent = String(job.vehicles_seen ?? 0);
    els.liveAvgSpeed.textContent = formatSpeed(job.avg_speed_kmh);
    els.liveMaxSpeed.textContent = formatSpeed(job.max_speed_kmh);
    if (job.total_frames) {
      els.liveFrames.textContent = `${job.processed_frames || 0} / ${job.total_frames}`;
    } else {
      els.liveFrames.textContent = String(job.processed_frames || 0);
    }
    els.liveFps.textContent =
      job.processing_fps != null ? Number(job.processing_fps).toFixed(1) : "—";
    els.liveTime.textContent = formatDuration(job.processing_time_sec ?? 0);
  }

  function updateProgress(job) {
    const pct = Math.max(0, Math.min(100, job.progress || 0));
    els.progressFill.style.width = `${pct}%`;
    els.progressPct.textContent = `${pct.toFixed(0)}%`;
    els.progressTrack.setAttribute("aria-valuenow", String(Math.round(pct)));
    els.stageLabel.textContent = job.stage_label || job.message || "Processing…";
    els.statusMessage.textContent = job.message || "";
    updateLiveStats(job);
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function showResults(jobId, job) {
    els.statVehicles.textContent = String(job.vehicles_seen ?? 0);
    els.statAvgSpeed.textContent = formatSpeed(job.avg_speed_kmh);
    els.statMaxSpeed.textContent = formatSpeed(job.max_speed_kmh);
    els.statTime.textContent = formatDuration(job.processing_time_sec);

    // Cache-bust so the browser loads the freshly encoded H.264 file.
    const bust = `t=${Date.now()}`;
    els.videoError.classList.add("is-hidden");
    els.originalVideo.src = objectUrl || `/api/original/${jobId}?${bust}`;
    els.processedVideo.src = `/api/preview/${jobId}?${bust}`;
    els.processedVideo.load();
    els.downloadBtn.href = `/api/download/${jobId}`;
    showView("results");
  }

  els.processedVideo.addEventListener("error", () => {
    els.videoError.textContent =
      "Could not play this video in the browser. You can still download it.";
    els.videoError.classList.remove("is-hidden");
  });

  els.processedVideo.addEventListener("loadeddata", () => {
    els.videoError.classList.add("is-hidden");
  });

  async function pollStatus(jobId) {
    try {
      const res = await fetch(`/api/status/${jobId}`);
      const data = await res.json();
      if (!data.success) {
        showView("upload");
        showAlert(data.error || "Unable to fetch status.");
        stopPolling();
        els.processBtn.disabled = false;
        return;
      }
      const job = data.job;
      updateProgress(job);
      if (job.status === "completed") {
        stopPolling();
        els.processBtn.disabled = false;
        showResults(jobId, job);
      } else if (job.status === "failed") {
        stopPolling();
        els.processBtn.disabled = false;
        showView("upload");
        showAlert(job.error || "Processing failed.");
      }
    } catch (_) {
      stopPolling();
      els.processBtn.disabled = false;
      showView("upload");
      showAlert("Connection lost. Please try again.");
    }
  }

  function updateCalibrationModeUI() {
    const isPerspective = els.calibrationMode.value === "perspective";
    els.uniformScaleField.classList.toggle("is-hidden", isPerspective);
    els.perspectiveSection.classList.toggle("is-hidden", !isPerspective);
    if (isPerspective && hasFrameLoaded) {
      drawCalibrationCanvas();
    }
  }

  function orderQuadPoints(pts) {
    if (pts.length !== 4) return pts;
    const byY = [...pts].sort((a, b) => a[1] - b[1] || a[0] - b[0]);
    const topTwo = byY.slice(0, 2).sort((a, b) => a[0] - b[0]);
    const bottomTwo = byY.slice(2).sort((a, b) => a[0] - b[0]);
    return [topTwo[0], topTwo[1], bottomTwo[1], bottomTwo[0]];
  }

  function updatePointsBadge() {
    const count = calibrationPoints.length;
    els.pointsBadge.textContent = `${count} / 4 points`;
    els.pointsBadge.classList.toggle("is-ready", count === 4);
  }

  function resetCalibrationPreview() {
    calibrationPoints = [];
    draggingIndex = -1;
    hasFrameLoaded = false;
    if (previewVideo) {
      previewVideo.removeAttribute("src");
      previewVideo.load();
      previewVideo = null;
    }
    els.frameSeek.value = "0";
    els.calibrationCanvasWrap.classList.add("is-hidden");
    els.calibrationPlaceholder.textContent =
      "Choose a video above to preview a frame and click 4 corners on the road.";
    els.calibrationPlaceholder.classList.remove("is-hidden");
    updatePointsBadge();
  }

  function loadCalibrationPreview(url) {
    calibrationPoints = [];
    draggingIndex = -1;
    hasFrameLoaded = false;
    updatePointsBadge();

    const vid = document.createElement("video");
    vid.muted = true;
    vid.playsInline = true;
    vid.preload = "auto";
    previewVideo = vid;

    vid.addEventListener("loadeddata", () => {
      if (vid !== previewVideo || !vid.videoWidth || !vid.videoHeight) return;
      els.calibrationCanvas.width = vid.videoWidth;
      els.calibrationCanvas.height = vid.videoHeight;
      hasFrameLoaded = true;
      els.calibrationPlaceholder.classList.add("is-hidden");
      els.calibrationCanvasWrap.classList.remove("is-hidden");
      drawCalibrationCanvas();
    });

    vid.addEventListener("seeked", () => {
      if (vid !== previewVideo || !hasFrameLoaded) return;
      drawCalibrationCanvas();
    });

    vid.addEventListener("error", () => {
      if (vid !== previewVideo) return;
      els.calibrationCanvasWrap.classList.add("is-hidden");
      els.calibrationPlaceholder.textContent =
        "Browser cannot preview this codec directly — use Uniform mode or convert to H.264 MP4 for 4-point picking.";
      els.calibrationPlaceholder.classList.remove("is-hidden");
    });

    vid.src = url;
  }

  function drawCalibrationCanvas() {
    if (!previewVideo || !hasFrameLoaded) return;
    const canvas = els.calibrationCanvas;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(previewVideo, 0, 0, canvas.width, canvas.height);

    if (calibrationPoints.length === 0) return;

    const scale = Math.max(1, canvas.width / 900);

    // Polygon / polyline
    ctx.save();
    ctx.lineWidth = 2.5 * scale;
    ctx.strokeStyle = "#38bdf8";
    ctx.fillStyle = "rgba(56, 189, 248, 0.18)";
    ctx.beginPath();
    calibrationPoints.forEach(([px, py], i) => {
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    if (calibrationPoints.length === 4) {
      ctx.closePath();
      ctx.fill();
    }
    ctx.stroke();

    // Label Width (edge 1->2) and Length (edge 1->4) once all 4 corners exist
    if (calibrationPoints.length === 4) {
      const [p1, p2, , p4] = calibrationPoints;
      const wLabel = `Width (${els.realWidthM.value || "?"}m)`;
      const lLabel = `Length (${els.realLengthM.value || "?"}m)`;
      ctx.font = `600 ${Math.round(12 * scale)}px Inter, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const drawEdgeTag = (text, x, y) => {
        const padX = 6 * scale;
        const h = 18 * scale;
        const w = ctx.measureText(text).width + padX * 2;
        ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
        ctx.fillRect(x - w / 2, y - h / 2, w, h);
        ctx.fillStyle = "#e0f2fe";
        ctx.fillText(text, x, y);
      };
      drawEdgeTag(wLabel, (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2);
      drawEdgeTag(lLabel, (p1[0] + p4[0]) / 2, (p1[1] + p4[1]) / 2);
    }

    // Corner handles
    const radius = 8 * scale;
    ctx.font = `600 ${Math.round(13 * scale)}px Inter, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    calibrationPoints.forEach(([px, py], i) => {
      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fillStyle = "#2563eb";
      ctx.fill();
      ctx.lineWidth = 2 * scale;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.fillText(String(i + 1), px, py);
    });
    ctx.restore();
  }

  function canvasToVideoCoords(clientX, clientY) {
    const canvas = els.calibrationCanvas;
    const rect = canvas.getBoundingClientRect();
    const x = ((clientX - rect.left) / rect.width) * canvas.width;
    const y = ((clientY - rect.top) / rect.height) * canvas.height;
    return [
      Math.max(0, Math.min(canvas.width, Math.round(x))),
      Math.max(0, Math.min(canvas.height, Math.round(y))),
    ];
  }

  function findNearbyPoint(x, y) {
    const canvas = els.calibrationCanvas;
    const rect = canvas.getBoundingClientRect();
    const threshold = (18 / Math.max(1, rect.width)) * canvas.width;
    return calibrationPoints.findIndex(
      ([px, py]) => Math.hypot(px - x, py - y) <= threshold
    );
  }

  els.calibrationMode.addEventListener("change", updateCalibrationModeUI);

  els.frameSeek.addEventListener("input", () => {
    if (!previewVideo || !Number.isFinite(previewVideo.duration) || previewVideo.duration <= 0) {
      return;
    }
    const ratio = Number(els.frameSeek.value) / 100;
    previewVideo.currentTime = Math.min(
      previewVideo.duration - 0.05,
      Math.max(0, ratio * previewVideo.duration)
    );
  });

  els.undoPointBtn.addEventListener("click", () => {
    if (calibrationPoints.length > 0) {
      calibrationPoints.pop();
      updatePointsBadge();
      drawCalibrationCanvas();
    }
  });

  els.resetPointsBtn.addEventListener("click", () => {
    calibrationPoints = [];
    updatePointsBadge();
    drawCalibrationCanvas();
  });

  els.calibrationCanvas.addEventListener("pointerdown", (e) => {
    if (!hasFrameLoaded) return;
    const [x, y] = canvasToVideoCoords(e.clientX, e.clientY);
    const hitIdx = findNearbyPoint(x, y);
    if (hitIdx !== -1) {
      draggingIndex = hitIdx;
      els.calibrationCanvas.setPointerCapture(e.pointerId);
      return;
    }
    if (calibrationPoints.length < 4) {
      calibrationPoints.push([x, y]);
      if (calibrationPoints.length === 4) {
        calibrationPoints = orderQuadPoints(calibrationPoints);
      }
      updatePointsBadge();
      drawCalibrationCanvas();
      hideAlert();
    }
  });

  els.calibrationCanvas.addEventListener("pointermove", (e) => {
    if (draggingIndex === -1 || !hasFrameLoaded) return;
    calibrationPoints[draggingIndex] = canvasToVideoCoords(e.clientX, e.clientY);
    drawCalibrationCanvas();
  });

  const endDrag = () => {
    if (draggingIndex !== -1 && calibrationPoints.length === 4) {
      calibrationPoints = orderQuadPoints(calibrationPoints);
      drawCalibrationCanvas();
    }
    draggingIndex = -1;
  };
  els.realWidthM.addEventListener("input", () => {
    if (calibrationPoints.length === 4) drawCalibrationCanvas();
  });
  els.realLengthM.addEventListener("input", () => {
    if (calibrationPoints.length === 4) drawCalibrationCanvas();
  });
  els.calibrationCanvas.addEventListener("pointerup", endDrag);
  els.calibrationCanvas.addEventListener("pointercancel", endDrag);

  els.form.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideAlert();
    if (!selectedFile) {
      showAlert("Please select a video first.");
      return;
    }

    const mode = els.calibrationMode.value;
    if (mode === "perspective" && calibrationPoints.length !== 4) {
      showAlert("Please click 4 road corner points on the video preview before processing.");
      return;
    }

    stopPolling();
    currentJobId = null;
    resetLiveStats();
    showView("processing");
    updateProgress({
      progress: 2,
      stage_label: "Uploading",
      message: "Uploading video…",
      vehicles_seen: 0,
      processed_frames: 0,
      total_frames: 0,
    });

    const fd = new FormData();
    fd.append("video", selectedFile, selectedFile.name);
    fd.append("confidence", els.confidence.value);
    fd.append("calibration_mode", mode);
    if (mode === "perspective") {
      fd.append("perspective_points", JSON.stringify(calibrationPoints));
      fd.append("real_width_m", els.realWidthM.value);
      fd.append("real_length_m", els.realLengthM.value);
    } else {
      fd.append("pixels_per_meter", els.pixelsPerMeter.value);
    }

    els.processBtn.disabled = true;

    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok || !data.success) {
        showView("upload");
        showAlert(data.error || "Upload failed.");
        els.processBtn.disabled = false;
        return;
      }
      currentJobId = data.job_id;
      updateProgress(data.job);
      pollTimer = setInterval(() => pollStatus(currentJobId), 700);
      pollStatus(currentJobId);
    } catch (_) {
      showView("upload");
      showAlert("Network error during upload.");
      els.processBtn.disabled = false;
    }
  });

  els.resetBtn.addEventListener("click", () => {
    stopPolling();
    currentJobId = null;
    clearFile();
    hideAlert();
    resetLiveStats();
    els.originalVideo.removeAttribute("src");
    els.processedVideo.removeAttribute("src");
    els.originalVideo.load();
    els.processedVideo.load();
    showView("upload");
  });

  updateCalibrationModeUI();
  updatePointsBadge();
  showView("upload");
})();
