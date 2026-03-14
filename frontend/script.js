/* ── Config ───────────────────────────────────────────────────────────────── */
// In Docker Compose, nginx proxies /predict → backend:8080
// In local dev (no Docker), point directly to the backend
const API_BASE = window.location.port === "5500" || window.location.port === "3000"
  ? "http://localhost:8080"   // live-server / local dev
  : "";                       // same origin (nginx proxy in Docker / Cloud Run)

/* ── State ────────────────────────────────────────────────────────────────── */
const images = { right: null, left: null };

const SEVERITY_COLORS = ["#22c55e", "#84cc16", "#eab308", "#f97316", "#ef4444"];
const GRADE_NAMES     = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"];
const GRADE_WIDTHS    = [5, 25, 50, 75, 100]; // % fill for severity bar

/* ── File selection & drag-drop ───────────────────────────────────────────── */
function onFileSelect(event, eye) {
  const file = event.target.files[0];
  if (file) loadImage(file, eye);
}

function onDragOver(event, eye) {
  event.preventDefault();
  document.getElementById(`drop-${eye}`).classList.add("drag-over");
}

function onDragLeave(eye) {
  document.getElementById(`drop-${eye}`).classList.remove("drag-over");
}

function onDrop(event, eye) {
  event.preventDefault();
  onDragLeave(eye);
  const file = event.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) loadImage(file, eye);
}

function loadImage(file, eye) {
  const reader = new FileReader();
  reader.onload = (e) => {
    images[eye] = e.target.result;

    // Show preview
    const preview  = document.getElementById(`preview-${eye}`);
    const dropZone = document.getElementById(`drop-${eye}`);
    const idle     = document.getElementById(`idle-${eye}`);
    const removeBtn = document.getElementById(`remove-${eye}`);
    const card     = document.getElementById(`card-${eye}`);

    preview.src = e.target.result;
    preview.classList.add("visible");
    idle.style.opacity = "0";
    idle.style.pointerEvents = "none";
    dropZone.classList.add("has-image");
    card.classList.add("active");
    removeBtn.classList.add("visible");

    updateCTA();
  };
  reader.readAsDataURL(file);
}

function removeImage(eye) {
  images[eye] = null;

  const preview   = document.getElementById(`preview-${eye}`);
  const dropZone  = document.getElementById(`drop-${eye}`);
  const idle      = document.getElementById(`idle-${eye}`);
  const removeBtn = document.getElementById(`remove-${eye}`);
  const card      = document.getElementById(`card-${eye}`);
  const input     = document.getElementById(`input-${eye}`);

  preview.classList.remove("visible");
  preview.src = "";
  idle.style.opacity = "";
  idle.style.pointerEvents = "";
  dropZone.classList.remove("has-image", "drag-over");
  card.classList.remove("active");
  removeBtn.classList.remove("visible");
  input.value = "";

  updateCTA();
}

/* ── CTA state ────────────────────────────────────────────────────────────── */
function updateCTA() {
  const btn  = document.getElementById("cta-btn");
  const note = btn.nextElementSibling;
  const hasAny = images.right || images.left;
  btn.disabled = !hasAny;
  note.textContent = hasAny
    ? "Both eyes loaded — ready to analyse"
    : "Upload at least one fundus image to continue";
}

/* ── Analysis ─────────────────────────────────────────────────────────────── */
async function runAnalysis() {
  const btn   = document.getElementById("cta-btn");
  const label = document.getElementById("cta-label");

  btn.disabled = true;
  btn.classList.add("loading");
  label.textContent = "Analysing…";

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ right: images.right, left: images.left }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: "Server error" }));
      throw new Error(err.error || `HTTP ${res.status}`);
    }

    const data = await res.json();
    if (!data.success) throw new Error(data.error || "Prediction failed");

    renderResults(data.results);

  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.classList.remove("loading");
    label.textContent = "Analyse Images";
    updateCTA();
  }
}

/* ── Render results ───────────────────────────────────────────────────────── */
function renderResults(results) {
  const section = document.getElementById("results-section");
  const grid    = document.getElementById("results-grid");

  grid.innerHTML = "";

  const eyeConfig = [
    { key: "right", label: "Right Eye (OD · Oculus Dexter)" },
    { key: "left",  label: "Left Eye (OS · Oculus Sinister)" },
  ];

  eyeConfig.forEach(({ key, label }) => {
    const r = results[key];
    const card = document.createElement("div");
    card.className = "result-card";

    if (!r) {
      card.style.setProperty("--sev-color", "#475569");
      card.innerHTML = `
        <p class="rc-eye">${label}</p>
        <p style="color:var(--muted);font-size:.875rem">No image provided for this eye.</p>`;
    } else {
      const color = r.color || SEVERITY_COLORS[r.severity] || "#38bdf8";
      const width = GRADE_WIDTHS[r.severity] ?? 5;
      const probRows = (r.probabilities || []).map((p, i) => `
        <div class="prob-row">
          <span class="prob-row-label">${GRADE_NAMES[i]}</span>
          <div class="prob-bar-bg">
            <div class="prob-bar-fill" style="width:${p}%;background:${SEVERITY_COLORS[i]}"></div>
          </div>
          <span class="prob-val">${p}%</span>
        </div>`).join("");

      card.style.setProperty("--sev-color", color);
      card.innerHTML = `
        <p class="rc-eye">${label}</p>
        <p class="rc-severity">${r.label}</p>
        <p class="rc-grade">Grade ${r.severity} of 4</p>
        <div class="rc-bar-wrap">
          <div class="rc-bar" style="width:0%" data-target="${width}"></div>
        </div>
        <p class="rc-desc">${r.description}</p>
        <p class="rc-advice">💡 ${r.advice}</p>
        ${r.confidence != null ? `<p class="rc-conf"><strong>Confidence:</strong> ${r.confidence}%</p>` : ""}
        ${probRows ? `<div class="prob-section"><p class="prob-title">Class Probabilities</p>${probRows}</div>` : ""}
      `;
    }

    grid.appendChild(card);
  });

  // Show section first, then animate bars (needs DOM to be visible)
  section.style.display = "block";
  section.scrollIntoView({ behavior: "smooth", block: "start" });

  requestAnimationFrame(() => {
    document.querySelectorAll(".rc-bar[data-target]").forEach(bar => {
      const target = bar.dataset.target;
      setTimeout(() => { bar.style.width = target + "%"; }, 100);
    });
  });
}

/* ── Reset ────────────────────────────────────────────────────────────────── */
function resetAll() {
  ["right", "left"].forEach(removeImage);
  document.getElementById("results-section").style.display = "none";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ── Error toast ──────────────────────────────────────────────────────────── */
function showError(msg) {
  // Simple inline alert — can upgrade to a toast library
  const existing = document.getElementById("err-toast");
  if (existing) existing.remove();

  const toast = document.createElement("div");
  toast.id = "err-toast";
  toast.style.cssText = `
    position:fixed; bottom:2rem; left:50%; transform:translateX(-50%);
    background:#1e0d0d; border:1px solid rgba(239,68,68,.4); color:#fca5a5;
    padding:.85rem 1.5rem; border-radius:12px; font-size:.85rem; z-index:999;
    box-shadow:0 8px 32px rgba(0,0,0,.6); max-width:90vw; text-align:center;
  `;
  toast.textContent = `❌ ${msg}`;
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 5000);
}