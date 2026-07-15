/* =========================================================================
   Predictive Maintenance Dashboard — client logic
   ========================================================================= */

// ---------------------------------------------------------------- Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "tab-history") loadHistory();
  });
});

// ---------------------------------------------------------------- Sliders
document.querySelectorAll("input[type='range']").forEach(slider => {
  const out = document.querySelector(`.val[data-for="${slider.id}"]`);
  const sync = () => { if (out) out.textContent = slider.value; };
  slider.addEventListener("input", sync);
  sync();
});

// ---------------------------------------------------------------- Gauge (signature element)
// Semi-circular analog dial: 0-100% failure probability, colored risk zones,
// animated needle — echoes the physical gauges a maintenance tech reads on
// the machine itself.
function drawGauge(probability) {
  const svgNS = "http://www.w3.org/2000/svg";
  const cx = 140, cy = 140, r = 108;
  const startAngle = 180, endAngle = 0; // semicircle, left to right

  function polar(angleDeg, radius) {
    const a = (angleDeg * Math.PI) / 180;
    return [cx + radius * Math.cos(a), cy - radius * Math.sin(a)];
  }

  function arcPath(a1, a2, radius) {
    const [x1, y1] = polar(a1, radius);
    const [x2, y2] = polar(a2, radius);
    const largeArc = Math.abs(a1 - a2) > 180 ? 1 : 0;
    return `M ${x1} ${y1} A ${radius} ${radius} 0 ${largeArc} 0 ${x2} ${y2}`;
  }

  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", "0 0 280 165");
  svg.setAttribute("width", "280");
  svg.setAttribute("height", "165");

  // Zone arcs: healthy 0-30, warning 30-60, danger 60-100 (mapped onto 180->0 deg)
  const zones = [
    { from: 0, to: 30, color: "#22c55e" },
    { from: 30, to: 60, color: "#eab308" },
    { from: 60, to: 100, color: "#ef4444" },
  ];
  zones.forEach(z => {
    const a1 = 180 - (z.from / 100) * 180;
    const a2 = 180 - (z.to / 100) * 180;
    const path = document.createElementNS(svgNS, "path");
    path.setAttribute("d", arcPath(a1, a2, r));
    path.setAttribute("stroke", z.color);
    path.setAttribute("stroke-width", "14");
    path.setAttribute("fill", "none");
    path.setAttribute("stroke-linecap", "butt");
    path.setAttribute("opacity", "0.85");
    svg.appendChild(path);
  });

  // Tick labels
  [0, 25, 50, 75, 100].forEach(v => {
    const a = 180 - (v / 100) * 180;
    const [tx, ty] = polar(a, r + 22);
    const text = document.createElementNS(svgNS, "text");
    text.setAttribute("x", tx);
    text.setAttribute("y", ty + 4);
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("font-family", "JetBrains Mono, monospace");
    text.setAttribute("font-size", "10");
    text.setAttribute("fill", "#566078");
    text.textContent = v;
    svg.appendChild(text);
  });

  // Needle
  const needleAngle = 180 - (Math.min(Math.max(probability, 0), 100) / 100) * 180;
  const [nx, ny] = polar(needleAngle, r - 18);
  const needle = document.createElementNS(svgNS, "line");
  needle.setAttribute("x1", cx);
  needle.setAttribute("y1", cy);
  needle.setAttribute("x2", nx);
  needle.setAttribute("y2", ny);
  needle.setAttribute("stroke", "#e7ecf3");
  needle.setAttribute("stroke-width", "3");
  needle.setAttribute("stroke-linecap", "round");
  needle.style.transition = "all 0.6s cubic-bezier(.34,1.56,.64,1)";
  svg.appendChild(needle);

  const hub = document.createElementNS(svgNS, "circle");
  hub.setAttribute("cx", cx);
  hub.setAttribute("cy", cy);
  hub.setAttribute("r", "7");
  hub.setAttribute("fill", "#2dd4bf");
  svg.appendChild(hub);

  return svg;
}

// ---------------------------------------------------------------- Single prediction
const form = document.getElementById("predict-form");
const resultPanel = document.getElementById("result-panel");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("btn-predict");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Analyzing sensors…';

  const payload = {
    type: document.getElementById("f-type").value,
    air_temp: parseFloat(document.getElementById("f-air-temp").value),
    process_temp: parseFloat(document.getElementById("f-process-temp").value),
    rot_speed: parseFloat(document.getElementById("f-rot-speed").value),
    torque: parseFloat(document.getElementById("f-torque").value),
    tool_wear: parseFloat(document.getElementById("f-tool-wear").value),
  };

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || "Prediction failed.");
    renderResult(data.result);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.innerHTML = "Predict Failure";
  }
});

function renderResult(r) {
  const gaugeHolder = document.getElementById("gauge-holder");
  gaugeHolder.innerHTML = "";
  gaugeHolder.appendChild(drawGauge(r.failure_probability));

  resultPanel.innerHTML = `
    <div class="gauge-wrap">
      <div id="gauge-holder-inner"></div>
      <div class="gauge-readout" style="color:${r.risk_color}">${r.failure_probability}%</div>
      <div class="gauge-sub">Failure Probability</div>
      <div class="risk-badge ${r.risk_class}">${r.risk_level}</div>
    </div>
    <div class="result-details">
      <div class="detail-row"><span class="label">Prediction</span><span class="value">${r.prediction}</span></div>
      <div class="detail-row"><span class="label">Failure Type</span><span class="value">${r.failure_type}</span></div>
      <div class="detail-row"><span class="label">Model Confidence</span><span class="value">${r.confidence}%</span></div>
      <div class="detail-row"><span class="label">Model Used</span><span class="value">${r.model_name}</span></div>
      <div>
        <div class="detail-row" style="display:block;">
          <span class="label">Maintenance Recommendation</span>
        </div>
        <div class="recommendation-box">${r.recommendation}</div>
      </div>
      ${r.shap_chart ? `
      <div>
        <span class="label" style="font-family:var(--font-mono);font-size:12.5px;color:var(--text-muted);">Why the model decided this — SHAP</span>
        <img class="shap-img" src="data:image/png;base64,${r.shap_chart}" alt="SHAP explanation chart"/>
      </div>` : ""}
      <button class="btn-secondary" id="btn-download-single">⭳ Download this report (CSV)</button>
    </div>
  `;
  document.getElementById("gauge-holder-inner").replaceWith(drawGauge(r.failure_probability));

  document.getElementById("btn-download-single").addEventListener("click", () => {
    window.location.href = `/download_single/${r.history_id}`;
  });
}

// ---------------------------------------------------------------- History
async function loadHistory() {
  const container = document.getElementById("history-container");
  container.innerHTML = '<div class="history-empty">Loading…</div>';
  try {
    const res = await fetch("/history");
    const data = await res.json();
    const rows = data.history || [];
    if (rows.length === 0) {
      container.innerHTML = '<div class="history-empty">No predictions yet. Run a prediction from the "Predict" tab to see it here.</div>';
      return;
    }
    const riskClass = lvl => lvl === "Healthy" ? "healthy" : (lvl === "Warning" ? "warning" : "high-risk");
    container.innerHTML = `
      <div class="table-scroll">
        <table class="data-table">
          <thead><tr>
            <th>Time</th><th>Type</th><th>Air K</th><th>Proc K</th><th>RPM</th><th>Torque</th><th>Wear</th>
            <th>Prob %</th><th>Risk</th><th>Failure Type</th><th></th>
          </tr></thead>
          <tbody>
            ${rows.map(r => `
              <tr>
                <td>${r.timestamp}</td>
                <td>${r.type}</td>
                <td>${r.air_temp}</td>
                <td>${r.process_temp}</td>
                <td>${r.rot_speed}</td>
                <td>${r.torque}</td>
                <td>${r.tool_wear}</td>
                <td>${r.failure_probability}</td>
                <td><span class="pill ${riskClass(r.risk_level)}">${r.risk_level}</span></td>
                <td>${r.failure_type}</td>
                <td><a href="/download_single/${r.id}" class="btn-secondary" style="text-decoration:none;">⭳</a></td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
  } catch (err) {
    container.innerHTML = `<div class="history-empty">Failed to load history: ${err.message}</div>`;
  }
}

document.getElementById("btn-clear-history").addEventListener("click", async () => {
  if (!confirm("Clear all prediction history? This cannot be undone.")) return;
  await fetch("/history/clear", { method: "POST" });
  loadHistory();
});

// ---------------------------------------------------------------- Batch upload
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const batchResults = document.getElementById("batch-results");

dropzone.addEventListener("click", () => fileInput.click());
["dragover", "dragenter"].forEach(evt =>
  dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.add("dragover"); })
);
["dragleave", "drop"].forEach(evt =>
  dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.remove("dragover"); })
);
dropzone.addEventListener("drop", e => {
  if (e.dataTransfer.files.length) {
    fileInput.files = e.dataTransfer.files;
    handleBatchUpload(e.dataTransfer.files[0]);
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) handleBatchUpload(fileInput.files[0]);
});

async function handleBatchUpload(file) {
  if (!file.name.endsWith(".csv")) {
    showToast("Please upload a .csv file.", true);
    return;
  }
  batchResults.innerHTML = '<div class="history-empty">Processing batch predictions…</div>';
  const formData = new FormData();
  formData.append("csv_file", file);

  try {
    const res = await fetch("/batch_predict", { method: "POST", body: formData });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || "Batch prediction failed.");
    renderBatchResults(data.summary, data.preview);
  } catch (err) {
    batchResults.innerHTML = `<div class="history-empty">${err.message}</div>`;
  }
}

function renderBatchResults(summary, preview) {
  const riskClass = lvl => lvl === "Healthy" ? "healthy" : (lvl === "Warning" ? "warning" : "high-risk");
  batchResults.innerHTML = `
    <div class="panel-actions">
      <div class="panel-title" style="margin:0;">Batch Results (${summary.total_rows} machines)</div>
      <button class="btn-secondary" id="btn-download-batch">⭳ Download full report (CSV)</button>
    </div>
    <div class="batch-summary">
      <div class="stat-card"><div class="num">${summary.total_rows}</div><div class="lbl">Total Machines</div></div>
      <div class="stat-card"><div class="num" style="color:var(--healthy)">${summary.healthy_count}</div><div class="lbl">Healthy</div></div>
      <div class="stat-card"><div class="num" style="color:var(--warning)">${summary.warning_count}</div><div class="lbl">Warning</div></div>
      <div class="stat-card"><div class="num" style="color:var(--danger)">${summary.high_risk_count}</div><div class="lbl">High Risk</div></div>
    </div>
    <div class="table-scroll">
      <table class="data-table">
        <thead><tr>
          <th>Type</th><th>Air K</th><th>Proc K</th><th>RPM</th><th>Torque</th><th>Wear</th>
          <th>Prob %</th><th>Prediction</th><th>Risk</th><th>Failure Type</th>
        </tr></thead>
        <tbody>
          ${preview.map(r => `
            <tr>
              <td>${r["Type"]}</td>
              <td>${r["Air temperature [K]"]}</td>
              <td>${r["Process temperature [K]"]}</td>
              <td>${r["Rotational speed [rpm]"]}</td>
              <td>${r["Torque [Nm]"]}</td>
              <td>${r["Tool wear [min]"]}</td>
              <td>${r["Failure_Probability_%"]}</td>
              <td>${r["Prediction"]}</td>
              <td><span class="pill ${riskClass(r["Risk_Level"])}">${r["Risk_Level"]}</span></td>
              <td>${r["Failure_Type"]}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
    ${preview.length < summary.total_rows ? `<div style="font-size:12px;color:var(--text-faint);margin-top:8px;font-family:var(--font-mono);">Showing first ${preview.length} of ${summary.total_rows} rows — download the full CSV for all results.</div>` : ""}
  `;
  document.getElementById("btn-download-batch").addEventListener("click", () => {
    window.location.href = "/download_batch";
  });
}

// ---------------------------------------------------------------- Toast
function showToast(msg, isError = false) {
  const t = document.createElement("div");
  t.className = "toast" + (isError ? " error" : "");
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3500);
}

// Initial gauge (idle state)
document.getElementById("gauge-holder") && document.getElementById("gauge-holder").appendChild(drawGauge(0));
