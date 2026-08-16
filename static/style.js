(() => {
  const stream      = document.getElementById("stream");
  const overlayMsg  = document.getElementById("overlay-msg");
  const btnStart    = document.getElementById("btn-start");
  const btnStop     = document.getElementById("btn-stop");
  const badge       = document.getElementById("badge");
  const slider      = document.getElementById("threshold");
  const sliderVal   = document.getElementById("threshold-val");
  const logList     = document.getElementById("log-list");
  const totalEl     = document.getElementById("total");

  let pollTimer = null;
  let lastTs = 0;          // timestamp of the last event we received
  let isRunning = false;

  // ---------------------------------------------------------------- //
  //  Start / Stop                                                      //
  // ---------------------------------------------------------------- //

  btnStart.addEventListener("click", async () => {
    const res = await fetch("/start", { method: "POST" });
    const data = await res.json();
    if (data.status !== "ok") {
      alert("Camera error: " + data.message);
      return;
    }
    isRunning = true;
    // Attach the MJPEG stream URL (browser handles the multipart response)
    stream.src = "/video_feed";
    stream.classList.add("active");
    overlayMsg.classList.add("hidden");
    badge.textContent = "● LIVE";
    badge.classList.add("active");
    btnStart.disabled = true;
    btnStop.disabled  = false;
    startPolling();
  });

  btnStop.addEventListener("click", async () => {
    await fetch("/stop", { method: "POST" });
    isRunning = false;
    stream.src = "";
    stream.classList.remove("active");
    overlayMsg.classList.remove("hidden");
    badge.textContent = "● STOPPED";
    badge.classList.remove("active");
    btnStart.disabled = false;
    btnStop.disabled  = true;
    stopPolling();
  });

  // ---------------------------------------------------------------- //
  //  Sensitivity slider → send threshold to backend                   //
  // ---------------------------------------------------------------- //

  slider.addEventListener("input", () => {
    sliderVal.textContent = slider.value;
  });

  // Debounce: only POST after the user stops dragging for 300 ms
  let sliderDebounce;
  slider.addEventListener("input", () => {
    clearTimeout(sliderDebounce);
    sliderDebounce = setTimeout(() => {
      fetch("/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ threshold: parseInt(slider.value, 10) }),
      });
    }, 300);
  });

  // ---------------------------------------------------------------- //
  //  Event polling (every 1 s while running)                          //
  // ---------------------------------------------------------------- //

  function startPolling() {
    lastTs = Date.now() / 1000;
    pollTimer = setInterval(pollEvents, 1000);
  }

  function stopPolling() {
    clearInterval(pollTimer);
  }

  async function pollEvents() {
    try {
      const res  = await fetch(`/events?since=${lastTs}`);
      const data = await res.json();

      totalEl.textContent = data.total;

      data.events.forEach(ev => {
        lastTs = Math.max(lastTs, Date.now() / 1000);
        prependLog(ev.time, ev.label);
      });
    } catch (_) { /* network hiccup – ignore */ }
  }

  function prependLog(time, label) {
    const li = document.createElement("li");
    li.innerHTML =
      `<span class="log-time">${time}</span>` +
      `<span class="log-label ${label}">${label} detected</span>`;
    logList.prepend(li);
    // Keep the DOM list from growing unbounded
    while (logList.children.length > 100) logList.lastChild.remove();
  }
})();
