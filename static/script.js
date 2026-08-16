(() => {
  // ── DOM refs ──────────────────────────────────────────────────────── //
  const stream        = document.getElementById("stream");
  const overlayMsg    = document.getElementById("overlay-msg");
  const btnStart      = document.getElementById("btn-start");
  const btnStop       = document.getElementById("btn-stop");
  const btnClear      = document.getElementById("btn-clear");
  const badge         = document.getElementById("badge");
  const sliderConf    = document.getElementById("threshold");
  const sliderConfVal = document.getElementById("threshold-val");
  const sliderMotion  = document.getElementById("motion-area");
  const sliderMotionV = document.getElementById("motion-area-val");
  const logList       = document.getElementById("log-list");
  const chart         = document.getElementById("chart");
  const motionMeter   = document.getElementById("motion-meter");
  const motionPct     = document.getElementById("motion-pct");
  const tensionNum    = document.getElementById("tension-num");
  const coachVerdict  = document.getElementById("coach-verdict");
  const coachTip      = document.getElementById("coach-tip");
  const gaugeCanvas   = document.getElementById("gauge-canvas");
  const overlayCanvas = document.getElementById("overlay-canvas");

  const EMOTIONS = ["happy", "sad", "angry", "surprise", "fear", "disgust", "neutral"];

  // Coach tips per verdict level
  const TIPS = {
    "Calm":         "Relaxed posture detected. Good baseline state.",
    "Focused":      "Steady engagement. Keep this energy.",
    "Active":       "Good movement detected. Stay controlled.",
    "Intense":      "High activity — watch your breathing and form.",
    "High Tension": "⚠ Peak tension detected. Consider a reset.",
  };

  // Verdict CSS class map
  const VERDICT_CLASS = {
    "Calm": "verdict-calm", "Focused": "verdict-focused",
    "Active": "verdict-active", "Intense": "verdict-intense",
    "High Tension": "verdict-tension",
  };

  // Gauge arc colours per level
  const GAUGE_COLORS = [
    [20,  "#86efac"],
    [40,  "#67e8f9"],
    [60,  "#60a5fa"],
    [80,  "#fb923c"],
    [101, "#f87171"],
  ];

  let pollTimer = null;
  let lastTs    = 0;
  let currentTension = 0;

  // ── Build emotion bar rows ────────────────────────────────────────── //
  EMOTIONS.forEach(em => {
    chart.insertAdjacentHTML("beforeend",
      `<div class="bar-row">
         <span class="bar-label">${em}</span>
         <div class="bar-track"><div class="bar-fill ${em}" id="bar-${em}"></div></div>
         <span class="bar-count" id="cnt-${em}">0</span>
       </div>`);
  });

  // ── Arc gauge (canvas) ────────────────────────────────────────────── //
  const gCtx = gaugeCanvas.getContext("2d");
  const GW = gaugeCanvas.width, GH = gaugeCanvas.height;
  const GCX = GW / 2, GCY = GH - 10;
  const GR  = GH - 20;

  function gaugeColor(score) {
    for (const [thresh, col] of GAUGE_COLORS) {
      if (score < thresh) return col;
    }
    return "#f87171";
  }

  function drawGauge(score) {
    gCtx.clearRect(0, 0, GW, GH);
    const startA = Math.PI;
    const endA   = 2 * Math.PI;
    const fillA  = startA + (score / 100) * Math.PI;

    // Track
    gCtx.beginPath();
    gCtx.arc(GCX, GCY, GR, startA, endA);
    gCtx.strokeStyle = "#1e2235";
    gCtx.lineWidth   = 14;
    gCtx.lineCap     = "round";
    gCtx.stroke();

    // Fill
    if (score > 0) {
      gCtx.beginPath();
      gCtx.arc(GCX, GCY, GR, startA, fillA);
      gCtx.strokeStyle = gaugeColor(score);
      gCtx.lineWidth   = 14;
      gCtx.lineCap     = "round";
      gCtx.stroke();
    }

    // Tick marks
    for (let i = 0; i <= 10; i++) {
      const a = Math.PI + (i / 10) * Math.PI;
      const inner = GR - 10, outer = GR + 2;
      gCtx.beginPath();
      gCtx.moveTo(GCX + inner * Math.cos(a), GCY + inner * Math.sin(a));
      gCtx.lineTo(GCX + outer * Math.cos(a), GCY + outer * Math.sin(a));
      gCtx.strokeStyle = "#2d3148";
      gCtx.lineWidth   = 1;
      gCtx.stroke();
    }
  }

  // Animate tension number counting up/down
  let animFrame;
  function animateTension(target) {
    cancelAnimationFrame(animFrame);
    const start = currentTension;
    const diff  = target - start;
    const dur   = 400;
    const t0    = performance.now();
    function step(now) {
      const p = Math.min((now - t0) / dur, 1);
      const v = Math.round(start + diff * p);
      currentTension = v;
      tensionNum.textContent = v;
      drawGauge(v);
      if (p < 1) animFrame = requestAnimationFrame(step);
    }
    animFrame = requestAnimationFrame(step);
  }

  drawGauge(0);

  // ── Canvas motion dot particles ───────────────────────────────────── //
  const oCtx = overlayCanvas.getContext("2d");
  let particles = [];

  function resizeCanvas() {
    const rect = overlayCanvas.parentElement.getBoundingClientRect();
    overlayCanvas.width  = rect.width;
    overlayCanvas.height = rect.height;
  }
  resizeCanvas();
  new ResizeObserver(resizeCanvas).observe(overlayCanvas.parentElement);

  // Each motion point from backend spawns a ripple particle
  function spawnParticles(pts) {
    const W = overlayCanvas.width, H = overlayCanvas.height;
    pts.forEach(p => {
      particles.push({
        x: p.x * W, y: p.y * H,
        r: 4 + p.r * 8,       // base radius
        maxR: 20 + p.r * 20,  // expand to this
        alpha: 0.8,
        color: `hsl(${180 + p.r * 40}, 90%, 65%)`,
      });
    });
    // Cap total particles
    if (particles.length > 80) particles = particles.slice(-80);
  }

  function drawParticles() {
    oCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    particles = particles.filter(p => p.alpha > 0.02);
    particles.forEach(p => {
      // Ripple ring
      oCtx.beginPath();
      oCtx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      oCtx.strokeStyle = p.color;
      oCtx.globalAlpha = p.alpha;
      oCtx.lineWidth   = 1.5;
      oCtx.stroke();

      // Centre dot
      oCtx.beginPath();
      oCtx.arc(p.x, p.y, 2, 0, Math.PI * 2);
      oCtx.fillStyle = p.color;
      oCtx.globalAlpha = p.alpha * 0.9;
      oCtx.fill();

      oCtx.globalAlpha = 1;

      // Expand and fade
      p.r     += (p.maxR - p.r) * 0.08;
      p.alpha *= 0.88;
    });
    requestAnimationFrame(drawParticles);
  }
  drawParticles();

  // ── Start ─────────────────────────────────────────────────────────── //
  btnStart.addEventListener("click", async () => {
    const res  = await fetch("/start", { method: "POST" });
    const data = await res.json();
    if (data.status !== "ok") { alert("Camera error: " + data.message); return; }

    stream.src = "/video_feed";
    stream.classList.add("active");
    overlayMsg.classList.add("hidden");
    badge.textContent = "● LIVE";
    badge.classList.add("active");
    btnStart.disabled = true;
    btnStop.disabled  = false;
    lastTs    = Date.now() / 1000;
    pollTimer = setInterval(poll, 700);
  });

  // ── Stop ──────────────────────────────────────────────────────────── //
  btnStop.addEventListener("click", async () => {
    await fetch("/stop", { method: "POST" });
    clearInterval(pollTimer);
    stream.src = "";
    stream.classList.remove("active");
    overlayMsg.classList.remove("hidden");
    badge.textContent = "● OFFLINE";
    badge.classList.remove("active");
    btnStart.disabled = false;
    btnStop.disabled  = true;
    motionMeter.style.width = "0%";
    motionPct.textContent   = "0.0%";
    animateTension(0);
    coachVerdict.textContent = "Stopped";
    coachVerdict.className   = "coach-verdict";
    coachTip.textContent     = "Session ended.";
    particles = [];
  });

  btnClear.addEventListener("click", () => { logList.innerHTML = ""; });

  // ── Sliders ───────────────────────────────────────────────────────── //
  let debConf, debMotion;
  sliderConf.addEventListener("input", () => {
    sliderConfVal.textContent = sliderConf.value + "%";
    clearTimeout(debConf);
    debConf = setTimeout(() => postSettings({ threshold: +sliderConf.value }), 300);
  });
  sliderMotion.addEventListener("input", () => {
    sliderMotionV.textContent = sliderMotion.value + " px²";
    clearTimeout(debMotion);
    debMotion = setTimeout(() => postSettings({ motion_area: +sliderMotion.value }), 300);
  });
  function postSettings(body) {
    fetch("/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  // ── Polling ───────────────────────────────────────────────────────── //
  async function poll() {
    try {
      const res  = await fetch(`/events?since=${lastTs}`);
      const data = await res.json();
      lastTs = Date.now() / 1000;

      // Motion meter
      const score = data.motion_score ?? 0;
      motionMeter.style.width = Math.min(score * 3.5, 100) + "%";
      motionPct.textContent   = score.toFixed(1) + "%";

      // Tension gauge + coach
      const t = data.tension_score ?? 0;
      animateTension(Math.round(t));
      const verdict = data.coach_label ?? "Calm";
      coachVerdict.textContent = verdict;
      coachVerdict.className   = "coach-verdict " + (VERDICT_CLASS[verdict] || "");
      coachTip.textContent     = TIPS[verdict] || "";

      // Motion dot particles on canvas
      if (data.motion_points && data.motion_points.length > 0) {
        spawnParticles(data.motion_points);
      }

      // Log entries
      data.events.forEach(ev => prependLog(ev.time, ev.type, ev.label, ev.extra));

      // Emotion chart
      updateChart(data.counts);
    } catch (_) { /* ignore */ }
  }

  // ── Log ───────────────────────────────────────────────────────────── //
  function prependLog(time, type, label, extra) {
    const cssLabel = type === "motion" ? "motion" : label;
    const li = document.createElement("li");
    li.innerHTML =
      `<span class="log-time">${time}</span>` +
      `<span class="log-label ${cssLabel}">${label}</span>` +
      `<span class="log-extra">${extra}</span>`;
    logList.prepend(li);
    while (logList.children.length > 150) logList.lastChild.remove();
  }

  // ── Emotion chart ─────────────────────────────────────────────────── //
  function updateChart(counts) {
    const max = Math.max(1, ...Object.values(counts));
    EMOTIONS.forEach(em => {
      const v = counts[em] || 0;
      document.getElementById(`bar-${em}`).style.width = (v / max * 100) + "%";
      document.getElementById(`cnt-${em}`).textContent = v;
    });
  }

})();
