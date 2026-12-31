// SpeedVision AI — Interactive ROI Canvas & Traffic Analytics Dashboard
const state = {
  clips: [],
  sourceType: "clip",       // "clip" | "upload"
  sourceId: null,
  frameSize: [960, 540],
  points: [[250, 220], [650, 220], [880, 500], [80, 500]],
  defaultPoints: null,
  bgImage: null,
  draggingIdx: -1,
  hoveredIdx: -1,
  allTracks: [],
  pollTimer: null,
};

const LABELS = ["A", "B", "C", "D"];
const CLASS_COLORS = {
  motor: "#0f766e",
  car: "#1f4e79",
  bicycle: "#16a34a",
  bus: "#9333ea",
  truck: "#ea580c",
};

const canvas = document.getElementById("roi-canvas");
const ctx = canvas.getContext("2d");

// ==================== GEOMETRY & CANVAS DRAWING ====================
function isConvexQuad(pts) {
  if (!pts || pts.length !== 4) return false;
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = pts[i];
    const p1 = pts[(i + 1) % 4];
    const p2 = pts[(i + 2) % 4];
    const cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]);
    if (Math.abs(cross) < 1e-3) return false;
    const s = Math.sign(cross);
    if (sign === 0) sign = s;
    else if (s !== sign) return false;
  }
  return true;
}

function lerpPt(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

function drawCanvas() {
  const [w, h] = state.frameSize;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.clearRect(0, 0, w, h);

  if (state.bgImage) {
    ctx.drawImage(state.bgImage, 0, 0, w, h);
    document.getElementById("canvas-empty").classList.add("hidden");
  } else {
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);
  }

  const pts = state.points;
  const valid = isConvexQuad(pts);
  const strokeCol = valid ? "#f97316" : "#ef4444";
  const fillCol = valid ? "rgba(249, 115, 22, 0.16)" : "rgba(239, 68, 68, 0.22)";

  // Filled ROI polygon
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.closePath();
  ctx.fillStyle = fillCol;
  ctx.fill();

  // Perspective Grid inside ROI
  if (valid && document.getElementById("toggle-grid").checked) {
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.42)";
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 4]);
    const steps = 4;
    for (let i = 1; i < steps; i++) {
      const t = i / steps;
      // Longitudinal lines (top AB -> bottom DC)
      const pTop = lerpPt(pts[0], pts[1], t);
      const pBot = lerpPt(pts[3], pts[2], t);
      ctx.beginPath();
      ctx.moveTo(pTop[0], pTop[1]);
      ctx.lineTo(pBot[0], pBot[1]);
      ctx.stroke();

      // Transverse lines (left AD -> right BC)
      const pLeft = lerpPt(pts[0], pts[3], t);
      const pRight = lerpPt(pts[1], pts[2], t);
      ctx.beginPath();
      ctx.moveTo(pLeft[0], pLeft[1]);
      ctx.lineTo(pRight[0], pRight[1]);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Polygon border
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.closePath();
  ctx.lineWidth = 3;
  ctx.strokeStyle = strokeCol;
  ctx.stroke();

  // Draggable corner handles A, B, C, D
  const r = Math.max(10, Math.round(w / 85));
  pts.forEach((pt, idx) => {
    const active = idx === state.draggingIdx || idx === state.hoveredIdx;
    ctx.beginPath();
    ctx.arc(pt[0], pt[1], active ? r + 3 : r, 0, Math.PI * 2);
    ctx.fillStyle = active ? "#1f4e79" : strokeCol;
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();

    ctx.fillStyle = "#ffffff";
    ctx.font = `bold ${Math.max(12, Math.round(r * 1.05))}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(LABELS[idx], pt[0], pt[1] + 0.5);
  });

  // Update status & coordinate chips
  const stEl = document.getElementById("roi-status");
  if (valid) {
    stEl.className = "roi-status ok";
    stEl.textContent = "Tứ giác lồi hợp lệ · Sẵn sàng tính ma trận Homography 3×3";
  } else {
    stEl.className = "roi-status bad";
    stEl.textContent = "Cảnh báo: 4 đỉnh bị lõm hoặc cắt chéo — vui lòng kéo lại tạo tứ giác lồi!";
  }
  document.getElementById("btn-analyze").disabled = !valid;

  pts.forEach((pt, i) => {
    document.getElementById(`coord-${i}`).textContent = `(${Math.round(pt[0])}, ${Math.round(pt[1])})`;
  });
}

function getCanvasPoint(evt) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return [
    Math.max(0, Math.min(canvas.width, (evt.clientX - rect.left) * scaleX)),
    Math.max(0, Math.min(canvas.height, (evt.clientY - rect.top) * scaleY)),
  ];
}

function findHandle(mx, my) {
  const hitR = Math.max(18, canvas.width / 42);
  for (let i = 0; i < 4; i++) {
    const dx = state.points[i][0] - mx;
    const dy = state.points[i][1] - my;
    if (Math.hypot(dx, dy) <= hitR) return i;
  }
  return -1;
}

canvas.addEventListener("pointerdown", (e) => {
  const [mx, my] = getCanvasPoint(e);
  const idx = findHandle(mx, my);
  if (idx !== -1) {
    state.draggingIdx = idx;
    canvas.setPointerCapture(e.pointerId);
    drawCanvas();
  }
});

canvas.addEventListener("pointermove", (e) => {
  const [mx, my] = getCanvasPoint(e);
  if (state.draggingIdx !== -1) {
    state.points[state.draggingIdx] = [Math.round(mx), Math.round(my)];
    drawCanvas();
  } else {
    const h = findHandle(mx, my);
    if (h !== state.hoveredIdx) {
      state.hoveredIdx = h;
      canvas.style.cursor = h !== -1 ? "grab" : "crosshair";
      drawCanvas();
    }
  }
});

canvas.addEventListener("pointerup", () => {
  state.draggingIdx = -1;
  drawCanvas();
});

document.getElementById("toggle-grid").addEventListener("change", drawCanvas);
document.getElementById("btn-reset-roi").addEventListener("click", () => {
  if (state.defaultPoints) {
    state.points = state.defaultPoints.map((p) => [...p]);
    drawCanvas();
  }
});

// ==================== SOURCE & IMAGE LOADING ====================
function loadPreviewImage(url, frameSize, points, widthM, lengthM, metaText) {
  state.frameSize = [...frameSize];
  state.points = points.map((p) => [...p]);
  state.defaultPoints = points.map((p) => [...p]);
  document.getElementById("input-width").value = widthM;
  document.getElementById("input-length").value = lengthM;
  document.getElementById("frame-meta").textContent = metaText;

  const img = new Image();
  img.onload = () => {
    state.bgImage = img;
    drawCanvas();
  };
  img.src = url + `?t=${Date.now()}`;
}

function selectClip(clipId) {
  const clip = state.clips.find((c) => c.id === clipId);
  if (!clip) return;
  state.sourceType = "clip";
  state.sourceId = clip.id;
  document.getElementById("btn-instant").classList.toggle("hidden", !clip.has_precomputed);
  loadPreviewImage(
    clip.preview_url,
    clip.frame_size,
    clip.image_xy,
    clip.width_m,
    clip.length_m,
    `${clip.frame_size[0]} × ${clip.frame_size[1]} px · ${clip.group_label}`
  );
}

// Source mode toggle
document.getElementById("src-btn-clip").addEventListener("click", () => {
  document.getElementById("src-btn-clip").classList.add("active");
  document.getElementById("src-btn-upload").classList.remove("active");
  document.getElementById("panel-clip").classList.remove("hidden");
  document.getElementById("panel-upload").classList.add("hidden");
  document.getElementById("btn-instant").classList.remove("hidden");
  if (state.clips.length) selectClip(document.getElementById("clip-select").value);
});

document.getElementById("src-btn-upload").addEventListener("click", () => {
  document.getElementById("src-btn-upload").classList.add("active");
  document.getElementById("src-btn-clip").classList.remove("active");
  document.getElementById("panel-upload").classList.remove("hidden");
  document.getElementById("panel-clip").classList.add("hidden");
  document.getElementById("btn-instant").classList.add("hidden");
  document.getElementById("input-mode").value = "full_ai";
});

document.getElementById("clip-select").addEventListener("change", (e) => selectClip(e.target.value));

// Upload Drag & Drop
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", (e) => {
  if (e.target.files.length) handleFileUpload(e.target.files[0]);
});

async function handleFileUpload(file) {
  showError(null);
  const info = document.getElementById("upload-info");
  info.classList.remove("hidden");
  info.textContent = `Đang tải lên "${file.name}"…`;

  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Tải tệp thất bại.");
    state.sourceType = "upload";
    state.sourceId = data.upload_id;
    info.textContent = `Đã tải: ${data.filename} (${data.orig_size[0]}×${data.orig_size[1]}, ~${data.duration_s}s) · Sẵn sàng kéo thả ROI`;
    loadPreviewImage(
      data.preview_url,
      data.frame_size,
      data.image_xy,
      data.width_m,
      data.length_m,
      `${data.frame_size[0]} × ${data.frame_size[1]} px · Video tải lên`
    );
  } catch (err) {
    info.classList.add("hidden");
    showError(err.message);
  }
}

// ==================== ANALYSIS & POLLING ====================
function showError(msg) {
  const el = document.getElementById("error-box");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.classList.remove("hidden");
    el.textContent = msg;
  }
}

function setProgress(visible, stage = "", pct = 0) {
  const box = document.getElementById("progress-box");
  box.classList.toggle("hidden", !visible);
  document.getElementById("progress-stage").textContent = stage;
  document.getElementById("progress-pct").textContent = `${pct}%`;
  document.getElementById("progress-bar").style.width = `${pct}%`;
}

document.getElementById("btn-analyze").addEventListener("click", async () => {
  showError(null);
  if (!state.sourceId) {
    showError("Vui lòng chọn clip mẫu hoặc tải lên một tệp video trước.");
    return;
  }
  const payload = {
    source_type: state.sourceType,
    source_id: state.sourceId,
    mode: document.getElementById("input-mode").value,
    image_xy: state.points,
    width_m: parseFloat(document.getElementById("input-width").value),
    length_m: parseFloat(document.getElementById("input-length").value),
    speed_limit_kmh: parseFloat(document.getElementById("input-limit").value),
    conf: parseFloat(document.getElementById("input-conf").value),
    target_fps: 10,
  };

  document.getElementById("btn-analyze").disabled = true;
  setProgress(true, "Đang gửi yêu cầu phân tích…", 4);

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không thể khởi chạy tác vụ.");
    pollJob(data.job_id);
  } catch (err) {
    setProgress(false);
    document.getElementById("btn-analyze").disabled = false;
    showError(err.message);
  }
});

function pollJob(jobId) {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      const job = await res.json();
      setProgress(true, job.stage || "Đang xử lý…", job.progress || 0);
      if (job.status === "completed") {
        clearInterval(state.pollTimer);
        document.getElementById("btn-analyze").disabled = false;
        renderResults(
          job.video_url,
          job.csv_url,
          job.analytics,
          `Hoàn tất trong ${job.elapsed_s} giây · Chế độ: ${job.mode === "fast_roi" ? "Fast ROI Re-calibration" : "Full AI Pipeline (YOLO11n + ByteTrack)"}`
        );
      } else if (job.status === "error") {
        clearInterval(state.pollTimer);
        setProgress(false);
        document.getElementById("btn-analyze").disabled = false;
        showError(job.error || "Tác vụ gặp lỗi.");
      }
    } catch (err) {
      clearInterval(state.pollTimer);
      setProgress(false);
      document.getElementById("btn-analyze").disabled = false;
      showError("Mất kết nối khi theo dõi tiến trình.");
    }
  }, 550);
}

// Instant precomputed preview for preset clips
document.getElementById("btn-instant").addEventListener("click", async () => {
  showError(null);
  if (state.sourceType !== "clip" || !state.sourceId) return;
  const limit = parseFloat(document.getElementById("input-limit").value) || 40;
  setProgress(true, "Đang nạp kết quả dựng sẵn…", 65);
  try {
    const res = await fetch(`/api/clips/${state.sourceId}/precomputed?speed_limit=${limit}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không nạp được kết quả sẵn.");
    setProgress(false);
    renderResults(data.video_url, data.csv_url, data.analytics, `Kết quả dựng sẵn · ${data.label}`);
  } catch (err) {
    setProgress(false);
    showError(err.message);
  }
});

// ==================== DASHBOARD RENDERING ====================
function renderResults(videoUrl, csvUrl, analytics, subtitle) {
  const sec = document.getElementById("results-section");
  sec.classList.remove("hidden");
  document.getElementById("results-subtitle").textContent = subtitle;
  document.getElementById("btn-dl-video").href = videoUrl;
  document.getElementById("btn-dl-csv").href = csvUrl;

  const vid = document.getElementById("result-video");
  vid.src = videoUrl + `?t=${Date.now()}`;
  vid.load();

  const k = analytics.kpis;
  document.getElementById("kpi-tracks").textContent = k.tracks_with_speed.toLocaleString("vi-VN");
  document.getElementById("kpi-obs").textContent = `${k.speed_observations.toLocaleString("vi-VN")} quan sát có km/h`;
  document.getElementById("kpi-median").textContent = `${k.median_kmh.toFixed(1)} km/h`;
  document.getElementById("kpi-mean").textContent = `Trung bình: ${k.mean_kmh.toFixed(1)} km/h`;
  document.getElementById("kpi-max").textContent = `${k.max_kmh.toFixed(1)} km/h`;
  document.getElementById("kpi-range").textContent = `Thấp nhất: ${k.min_kmh.toFixed(1)} km/h`;
  document.getElementById("kpi-motor").textContent = `${k.motor_ratio_pct.toFixed(1)}%`;
  document.getElementById("kpi-duration").textContent = `Thời lượng clip: ${k.duration_s}s`;
  document.getElementById("kpi-over").textContent = k.overspeed_tracks.toLocaleString("vi-VN");
  document.getElementById("kpi-limit-sub").textContent = `Ngưỡng cảnh báo ≥ ${k.speed_limit_kmh} km/h`;

  // Render Speed Histogram
  const histEl = document.getElementById("chart-histogram");
  const maxBin = Math.max(1, ...analytics.histogram.map((b) => b.count));
  histEl.innerHTML = analytics.histogram.map((b) => {
    const pct = Math.round((b.count / maxBin) * 100);
    const isHot = b.lo >= k.speed_limit_kmh;
    const fillStyle = isHot ? "background: linear-gradient(90deg, #dc2626, #f97316);" : "";
    return `
      <div class="bar-row">
        <span>${b.label} km/h</span>
        <div class="bar-track"><div class="bar-fill" style="width:${pct}%;${fillStyle}"></div></div>
        <span class="bar-val">${b.count.toLocaleString("vi-VN")}</span>
      </div>`;
  }).join("");

  // Render Class Breakdown
  const clsEl = document.getElementById("chart-classes");
  const maxCls = Math.max(1, ...analytics.class_breakdown.map((c) => c.tracks_roi || c.tracks_all));
  clsEl.innerHTML = analytics.class_breakdown.map((c) => {
    const count = c.tracks_roi;
    const pct = Math.round((count / maxCls) * 100);
    const color = CLASS_COLORS[c.class] || "#1f4e79";
    const spd = c.median_kmh > 0 ? ` · ${c.median_kmh} km/h` : "";
    return `
      <div class="bar-row" style="grid-template-columns: 74px 1fr 128px;">
        <span>${c.label}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${color};"></div></div>
        <span class="bar-val">${count} xe${spd}</span>
      </div>`;
  }).join("");

  state.allTracks = analytics.tracks || [];
  renderTrackTable();
  sec.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderTrackTable() {
  const clsFilter = document.getElementById("filter-class").value;
  const q = document.getElementById("filter-search").value.trim().toLowerCase();
  const filtered = state.allTracks.filter((t) => {
    if (clsFilter !== "all" && t.class !== clsFilter) return false;
    if (q && !String(t.track_id).includes(q) && !t.class_vi.toLowerCase().includes(q)) return false;
    return true;
  });

  const tbody = document.getElementById("tracks-tbody");
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:#64748b;">Không có phương tiện phù hợp bộ lọc.</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered.slice(0, 80).map((t) => `
    <tr>
      <td><strong>#${t.track_id}</strong></td>
      <td>${t.class_vi}</td>
      <td>${t.observations}</td>
      <td><strong>${t.median_kmh.toFixed(1)}</strong></td>
      <td>${t.max_kmh.toFixed(1)}</td>
      <td>${t.first_s}s – ${t.last_s}s</td>
      <td>${t.overspeed
        ? '<span class="pill pill-warn">Vượt ngưỡng</span>'
        : '<span class="pill pill-ok">Bình thường</span>'}</td>
    </tr>`).join("");
}

document.getElementById("filter-class").addEventListener("change", renderTrackTable);
document.getElementById("filter-search").addEventListener("input", renderTrackTable);

// ==================== TABS & INIT ====================
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

async function initApp() {
  try {
    const hRes = await fetch("/health/ready");
    const hData = await hRes.json();
    const pill = document.getElementById("health-pill");
    pill.textContent = `Sẵn sàng · ${hData.device.toUpperCase()} · best.pt (${hData.model_size_mb} MB)`;
  } catch {
    document.getElementById("health-pill").textContent = "Mất kết nối API";
  }

  // Load preset clips
  try {
    const cRes = await fetch("/api/clips");
    const cData = await cRes.json();
    state.clips = cData.clips || [];
    const sel = document.getElementById("clip-select");
    if (state.clips.length) {
      sel.innerHTML = state.clips.map((c) => `<option value="${c.id}">${c.label}</option>`).join("");
      // Default to IMG_9471 if available (Cầu Nguyễn Tri Phương)
      const pref = state.clips.find((c) => c.name === "IMG_9471") || state.clips[0];
      sel.value = pref.id;
      selectClip(pref.id);
      const params = new URLSearchParams(window.location.search);
      if (params.get("demo") === "1") {
        document.getElementById("btn-instant").click();
      }
    } else {
      sel.innerHTML = `<option value="">Chưa có clip mẫu cục bộ — hãy chuyển sang Tải video mới</option>`;
      document.getElementById("src-btn-upload").click();
    }
    const initTab = new URLSearchParams(window.location.search).get("tab");
    if (initTab === "model") {
      document.querySelector('.tab-btn[data-tab="model"]')?.click();
    }
  } catch (err) {
    console.error(err);
  }

  // Load model evaluation tab
  try {
    const mRes = await fetch("/api/model-info");
    const mData = await mRes.json();
    document.getElementById("model-class-tbody").innerHTML = (mData.per_class || []).map((r) => `
      <tr style="${r.class === "all" ? "font-weight:700;background:#f8fafc;" : ""}">
        <td>${r.class}</td>
        <td>${r.instances.toLocaleString("vi-VN")}</td>
        <td>${r.precision.toFixed(1)}</td>
        <td>${r.recall.toFixed(1)}</td>
        <td>${r.ap50.toFixed(1)}</td>
        <td>${r.ap50_95.toFixed(1)}</td>
      </tr>`).join("");

    document.getElementById("model-bench-tbody").innerHTML = (mData.benchmark || []).map((b) => `
      <tr>
        <td><strong>${b.device === "0" ? "GPU GTX 1650 SUPER" : "CPU Ryzen 3 3100"}</strong></td>
        <td><strong>${b.tracking_fps.toFixed(1)}</strong></td>
        <td>${b.median_ms.toFixed(1)}</td>
        <td>${b.p95_ms.toFixed(1)}</td>
        <td>${b.wall_fps.toFixed(1)}</td>
      </tr>`).join("");

    document.getElementById("model-figures-grid").innerHTML = (mData.figures || []).map((f) => `
      <div class="card figure-card">
        <h3>${f.title}</h3>
        <img src="${f.url}" alt="${f.title}" loading="lazy" />
      </div>`).join("");
  } catch (err) {
    console.error(err);
  }
}

initApp();
