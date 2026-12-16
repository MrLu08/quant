(() => {
  const $ = (id) => document.getElementById(id);

  const demoMode = document.body.dataset.demo === "true";
  const wsUrl = document.body.dataset.wsUrl || "";

  let latestSnapshot = null;
  let chartPoints = [];
  let ws = null;
  let wsRetry = 0;
  let wsPingSentAt = null;
  let wsRttMs = null;
  let pollTimer = null;
  let activeFilter = "all";

  function fmtInt(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
    return Number(n).toLocaleString("en-US");
  }

  function fmtBytes(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let v = Number(n);
    let i = 0;
    while (v >= 1024 && i < units.length - 1) {
      v /= 1024;
      i += 1;
    }
    return `${v.toFixed(v >= 10 || i === 0 ? 0 : 1)} ${units[i]}`;
  }

  function setConnPill(text, cls) {
    const el = $("connection");
    el.className = `pill ${cls}`;
    el.textContent = text;
  }

  function setWSHealth(text, cls) {
    const el = $("health-ws");
    el.textContent = text;
    el.classList.remove("is-good", "is-warn", "is-bad");
    if (cls) el.classList.add(cls);
  }

  function renderSnapshot(snap) {
    if (!snap) return;
    latestSnapshot = snap;
    $("clock").textContent = (snap.timestamp || "").replace("T", " ");

    const st = snap.status || {};
    $("run-title").textContent = st.run_id || "空闲待机";
    $("run-meta").textContent = st.dataset
      ? `Dataset: ${st.dataset} · State: ${st.state || "unknown"} · Channel: ${st.channel || "primary_lake"}`
      : "等待本地元数据快照";

    const chPill = $("run-channel-pill");
    if (st.channel) {
      chPill.hidden = false;
      chPill.textContent = st.channel;
    } else {
      chPill.hidden = true;
    }

    const done = Number(st.completed_batches || 0);
    const total = Number(st.total_batches || 0);
    const pct = total > 0 ? Math.min(100, Math.round((100 * done) / total)) : 0;
    $("progress-bar").style.width = `${pct}%`;
    $("progress-text").textContent = `${fmtInt(done)} / ${fmtInt(total)} batches (${pct}%)`;
    $("landed-rows-readout").textContent = `Rows landed: ${fmtInt(st.landed_rows)}`;
    $("landed-bytes").textContent = fmtBytes(st.landed_bytes || 0);
    $("landed-detail").textContent = `${fmtInt(st.landed_rows || 0)} rows`;
    $("kpi-speed").textContent = st.rows_per_sec ? `${fmtInt(st.rows_per_sec)}/s` : "—";
    $("kpi-mbps").textContent = st.mb_per_sec ? `${st.mb_per_sec} MB/s` : "—";

    const lanesEl = $("worker-lanes");
    lanesEl.innerHTML = "";
    (st.workers || []).forEach((w) => {
      const chip = document.createElement("div");
      chip.className = "worker-chip";
      chip.innerHTML = `<strong>${w.id}</strong> ${w.partition || "—"} · ${fmtInt(w.rows_per_sec || 0)} rows/s`;
      lanesEl.appendChild(chip);
    });

    const health = snap.node_health || {};
    const nodes = health.nodes || [];
    $("probe-time").textContent = health.probed_at ? `Last probe: ${health.probed_at.slice(11, 19)}` : "待检测";
    let allOnline = nodes.length > 0;
    nodes.forEach((node, idx) => {
      if (idx > 2) return;
      const cls = node.status === "online" ? "is-good" : node.status === "standby" ? "is-warn" : "is-bad";
      if (node.status === "offline") allOnline = false;
      const lbl = $(`node-label-${idx}`);
      const val = $(`node-health-${idx}`);
      if (lbl) lbl.textContent = node.label;
      if (val) {
        val.className = `health-value ${cls}`;
        val.textContent = node.rtt_ms !== null && node.rtt_ms !== undefined
          ? `${node.status} · ${node.rtt_ms} ms`
          : node.status;
      }
      const titleEl = $(`topo-title-${idx}`);
      const metaEl = $(`topo-meta-${idx}`);
      const dotEl = $(`topo-dot-${idx}`);
      if (titleEl) titleEl.textContent = node.label;
      if (metaEl) metaEl.textContent = `${node.probe_type} · ${node.status}${node.rtt_ms !== null && node.rtt_ms !== undefined ? ` (${node.rtt_ms}ms)` : ""}`;
      if (dotEl) dotEl.className = `topo-dot ${cls}`;
    });
    const topoPill = $("topology-state");
    topoPill.className = `pill ${allOnline ? "pill-online" : "pill-warn"}`;
    topoPill.textContent = `${health.online_count || 0} / ${health.total_count || nodes.length} ONLINE`;

    const qa = snap.qa || {};
    $("qa-title").textContent = qa.title || "DuckDB L1-L5 QA";
    $("qa-config").textContent = qa.config || "—";
    $("qa-meta").textContent = qa.state ? `Audit State: ${qa.state}` : "等待校验报告";
    const qaDone = Number(qa.completed_files || 0);
    const qaTot = Number(qa.total_files || 0);
    const qaPct = qaTot > 0 ? Math.min(100, Math.round((100 * qaDone) / qaTot)) : 0;
    $("qa-progress-bar").style.width = `${qaPct}%`;
    $("qa-progress-text").textContent = `${fmtInt(qaDone)} / ${fmtInt(qaTot)} 文件`;
    $("qa-rows").textContent = fmtInt(qa.rows_verified);
    $("qa-dups").textContent = fmtInt(qa.duplicate_pks);
    $("qa-issues").textContent = fmtInt(qa.anomalies);
    $("qa-speed").textContent = qa.throughput_rps ? `${fmtInt(qa.throughput_rps)}/s · ${qa.elapsed_s || 0}s` : "—";
    const qaPill = $("qa-state");
    qaPill.textContent = String(qa.state || "IDLE").toUpperCase();
    qaPill.className = `pill ${qa.state === "passed" ? "pill-online" : "pill-idle"}`;

    const disk = snap.disk || {};
    $("disk-summary").textContent = disk.total
      ? `Free ${fmtBytes(disk.free)} / ${fmtBytes(disk.total)}`
      : "Disk telemetry unavailable";
    $("logs-box").textContent = (snap.logs && snap.logs.length) ? snap.logs.join("\n") : "暂无日志";

    renderCatalog(snap.catalog);
    drawChart(snap.metrics || []);
  }

  function renderCatalog(cat) {
    const tbody = $("catalog-tbody");
    if (!cat || !Array.isArray(cat.items)) {
      $("catalog-summary").textContent = "等待 dataset_catalog.json";
      tbody.innerHTML = '<tr><td colspan="8" class="muted">暂无目录元数据</td></tr>';
      return;
    }
    const sum = cat.summary || {};
    $("catalog-summary").textContent =
      `Datasets: ${fmtInt(sum.total_datasets)} (Raw ${fmtInt(sum.raw_datasets)} / Derived ${fmtInt(sum.derived_datasets)}) · Stale: ${fmtInt(sum.stale_count)} · Anchor: ${cat.anchor_day_k_max_date || "—"}`;

    const rows = cat.items.filter((item) => {
      if (activeFilter === "all") return true;
      if (activeFilter === "stale") return item.status === "stale";
      return item.channel === activeFilter;
    });

    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="8" class="muted">当前过滤条件下无数据集</td></tr>';
      return;
    }

    tbody.innerHTML = rows.map((r) => {
      const pillCls = r.status === "stale" ? "pill-warn" : "pill-online";
      return `
        <tr>
          <td><strong>${r.dataset}</strong></td>
          <td>${r.layer}</td>
          <td>${r.channel}</td>
          <td class="num">${fmtInt(r.files)}</td>
          <td class="num">${fmtInt(r.rows)}</td>
          <td class="num">${fmtBytes(r.bytes)}</td>
          <td>${r.min_date || "—"} ~ ${r.max_date || "—"}</td>
          <td><span class="pill ${pillCls}">${String(r.status).toUpperCase()}</span></td>
        </tr>
      `;
    }).join("");
  }

  function drawChart(metrics) {
    const canvas = $("throughput-chart");
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 560;
    const height = 190;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    if (!metrics.length) {
      $("chart-summary").textContent = "无指标点";
      chartPoints = [];
      return;
    }

    const vals = metrics.map((m) => Number(m.rows_per_sec || 0));
    const maxV = Math.max(10, ...vals) * 1.1;
    const pad = 24;
    const w = width - pad * 2;
    const h = height - pad * 2;

    chartPoints = metrics.map((m, i) => {
      const x = pad + (metrics.length === 1 ? w / 2 : (i * w) / (metrics.length - 1));
      const y = pad + h - (Number(m.rows_per_sec || 0) / maxV) * h;
      return { x, y, raw: m };
    });

    ctx.strokeStyle = "#e6e9f0";
    ctx.lineWidth = 1;
    [0.25, 0.5, 0.75].forEach((ratio) => {
      const gy = pad + h * ratio;
      ctx.beginPath();
      ctx.moveTo(pad, gy);
      ctx.lineTo(width - pad, gy);
      ctx.stroke();
    });

    ctx.strokeStyle = "#3b6ef5";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    chartPoints.forEach((pt, idx) => {
      if (idx === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.stroke();

    chartPoints.forEach((pt) => {
      ctx.fillStyle = pt.raw.worker === "W2" ? "#1f9d68" : "#3b6ef5";
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 2.8, 0, Math.PI * 2);
      ctx.fill();
    });

    const latest = metrics[metrics.length - 1];
    $("chart-summary").textContent = `Latest: ${fmtInt(latest.rows_per_sec)} rows/s (${latest.mb_per_sec} MB/s)`;
  }

  async function fetchHttpStatus() {
    try {
      const t0 = performance.now();
      const resp = await fetch("/api/status", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const snap = await resp.json();
      const rtt = Math.round(performance.now() - t0);
      renderSnapshot(snap);
      if (demoMode) {
        setConnPill("DEMO HTTP", "pill-online");
        setWSHealth("demo mode (HTTP)", "is-good");
        $("health-latency").textContent = `HTTP · ${rtt} ms`;
      } else {
        setConnPill("HTTP FALLBACK", "pill-warn");
        $("health-latency").textContent = `HTTP · ${rtt} ms`;
      }
    } catch (err) {
      setConnPill("OFFLINE", "pill-offline");
    }
  }

  function startHttpPolling() {
    if (pollTimer) return;
    fetchHttpStatus();
    pollTimer = window.setInterval(fetchHttpStatus, 2000);
  }

  function stopHttpPolling() {
    if (pollTimer) {
      window.clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function connectWS() {
    if (demoMode || !wsUrl) {
      startHttpPolling();
      return;
    }
    try {
      ws = new WebSocket(wsUrl);
    } catch (_err) {
      startHttpPolling();
      return;
    }

    ws.onopen = () => {
      wsRetry = 0;
      stopHttpPolling();
      setConnPill("WS LIVE", "pill-online");
      setWSHealth("connected", "is-good");
      wsPingSentAt = performance.now();
      ws.send("ping");
    };

    ws.onmessage = (event) => {
      if (event.data === "pong") {
        if (wsPingSentAt !== null) {
          wsRttMs = Math.round(performance.now() - wsPingSentAt);
          wsPingSentAt = null;
          $("health-latency").textContent = `WS · ${wsRttMs} ms`;
        }
        return;
      }
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "snapshot" && msg.payload) {
          renderSnapshot(msg.payload);
        } else if (msg.type === "auto_probe_state") {
          $("auto-probe-toggle").checked = Boolean(msg.enabled);
        }
      } catch (_err) {
        // Ignore malformed frame
      }
    };

    ws.onclose = () => {
      setWSHealth("disconnected (HTTP fallback)", "is-warn");
      startHttpPolling();
      const delay = Math.min(30000, 500 * Math.pow(2, Math.min(wsRetry, 6)));
      wsRetry += 1;
      window.setTimeout(connectWS, delay);
    };

    ws.onerror = () => {
      if (ws) ws.close();
    };
  }

  $("catalog-filters").addEventListener("click", (e) => {
    const btn = e.target.closest(".filter-btn");
    if (!btn) return;
    document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("is-active"));
    btn.classList.add("is-active");
    activeFilter = btn.dataset.filter || "all";
    if (latestSnapshot) renderCatalog(latestSnapshot.catalog);
  });

  $("btn-probe-now").addEventListener("click", () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "probe_now" }));
    } else {
      fetchHttpStatus();
    }
  });

  $("auto-probe-toggle").addEventListener("change", (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "set_auto_probe", enabled: e.target.checked }));
    }
  });

  $("throughput-chart").addEventListener("mousemove", (e) => {
    const tip = $("chart-tooltip");
    if (!chartPoints.length) return;
    const rect = e.target.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    let best = chartPoints[0];
    let bestDist = Math.abs(best.x - mx);
    for (const pt of chartPoints) {
      const d = Math.abs(pt.x - mx);
      if (d < bestDist) {
        best = pt;
        bestDist = d;
      }
    }
    if (bestDist > 28) {
      tip.hidden = true;
      return;
    }
    const r = best.raw;
    tip.hidden = false;
    tip.style.left = `${Math.min(rect.width - 170, Math.max(8, best.x + 10))}px`;
    tip.style.top = `${Math.max(8, best.y - 42)}px`;
    tip.textContent = `${(r.ts || "").slice(11, 19)} · ${r.worker || "—"} | ${fmtInt(r.rows_per_sec)}/s (${r.mb_per_sec} MB/s)`;
  });

  $("throughput-chart").addEventListener("mouseleave", () => {
    $("chart-tooltip").hidden = true;
  });

  window.setInterval(() => {
    if (ws && ws.readyState === WebSocket.OPEN && wsPingSentAt === null) {
      wsPingSentAt = performance.now();
      ws.send("ping");
    }
  }, 5000);

  connectWS();
})();
