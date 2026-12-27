(() => {
  "use strict";

  const PALETTE = [
    "#38bdf8", "#f97316", "#22c55e", "#e879f9",
    "#facc15", "#14b8a6", "#f43f5e", "#a78bfa",
  ];

  const state = {
    runs: [],
    selectedRunId: null,
    detail: null,
    history: null,
    boundaries: null,
    domain: 0,
    bcName: null,
    tab: "charts",
    verbose: false,
    live: true,
    timer: null,
    runsRefreshing: false,
    selectedRefreshing: false,
    selectedRequest: null,
    refreshVersion: 0,
    dirtyOutput: {},
    dirtySteering: {},
    renderedSchemaKey: null,
    plotVisibility: new Map(),
    pendingPlots: new Set(),
  };

  const $ = (id) => document.getElementById(id);
  const plotTemplates = new Map(
    Array.from(document.querySelectorAll(".plot-box"), el => [el.id, el.cloneNode(false)]),
  );

  function updateRefreshStatus() {
    let message = "";
    if (state.selectedRequest) {
      message = state.detail ? "Refreshing data… Last update shown" : "Loading case…";
    } else if (state.pendingPlots.size) {
      message = "Updating figures…";
    } else if (state.runsRefreshing) {
      message = "Refreshing run list…";
    }
    const label = $("refresh-message");
    if (label.textContent !== message) label.textContent = message;
    $("refresh-status").hidden = !message;
    $("run-workspace").setAttribute("aria-busy", String(state.selectedRefreshing || state.pendingPlots.size > 0));
  }

  function fmtNum(v, digits = 3) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const n = Number(v);
    if (n === 0) return "0";
    const a = Math.abs(n);
    if (a >= 1e4 || a < 1e-2) return n.toExponential(digits);
    return n.toPrecision(digits + 1);
  }

  function fmtWall(sec) {
    if (sec === null || sec === undefined) return "—";
    const s = Number(sec);
    if (!Number.isFinite(s)) return "—";
    if (s < 60) return `${s.toFixed(1)} s`;
    if (s < 3600) return `${Math.floor(s / 60)}m ${(s % 60).toFixed(0)}s`;
    return `${(s / 3600).toFixed(2)} h`;
  }

  function statusClass(st) {
    if (!st) return "";
    if (st === "running") return "status-running";
    if (st === "stopping") return "status-stopping";
    if (st === "steady-converged" || st === "target-reached") return "status-converged";
    return "status-graceful-stop";
  }

  function toast(msg, isError = false) {
    const el = $("toast");
    el.textContent = msg;
    el.style.borderColor = isError ? "var(--danger)" : "var(--accent)";
    el.hidden = false;
    clearTimeout(el._timer);
    el._timer = setTimeout(() => { el.hidden = true; }, 3800);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch (_) { data = { raw: text }; }
    if (!res.ok) {
      throw new Error(data.message || data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function getPointer(obj, pointer) {
    if (!obj || !pointer) return undefined;
    const parts = pointer.replace(/^\//, "").split("/");
    let cur = obj;
    for (const p of parts) {
      if (cur === null || cur === undefined) return undefined;
      cur = Array.isArray(cur) ? cur[Number(p)] : cur[p];
    }
    return cur;
  }

  function themeColors() {
    const light = document.documentElement.getAttribute("data-theme") === "light";
    return {
      paper: "rgba(0,0,0,0)",
      plot: "rgba(0,0,0,0)",
      tooltip: light ? "#ffffff" : "#17202d",
      text: light ? "#111827" : "#e6edf5",
      grid: light ? "#e2e8f0" : "#253141",
    };
  }

  // Zero-dependency Canvas fallback if Plotly is absent in a minimal Python env
  function renderCanvasFallback(container, traces, { logY = false, xTitle = "", yTitle = "" } = {}) {
    container.innerHTML = "";
    const canvas = document.createElement("canvas");
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    container.appendChild(canvas);
    const rect = container.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(260, Math.floor(rect.width));
    const h = Math.max(200, Math.floor(rect.height));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const tc = themeColors();
    const pad = { l: 58, r: 16, t: 24, b: 34 };
    const pts = [];
    traces.forEach((tr) => {
      for (let i = 0; i < tr.x.length; i++) {
        const xv = Number(tr.x[i]);
        const yv = Number(tr.y[i]);
        if (Number.isFinite(xv) && Number.isFinite(yv) && (!logY || yv > 0)) {
          pts.push([xv, logY ? Math.log10(yv) : yv]);
        }
      }
    });
    if (!pts.length) {
      ctx.fillStyle = tc.text;
      ctx.font = "13px sans-serif";
      ctx.fillText("No plottable samples yet", pad.l, h / 2);
      return;
    }
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const [x, y] of pts) {
      if (x < xmin) xmin = x;
      if (x > xmax) xmax = x;
      if (y < ymin) ymin = y;
      if (y > ymax) ymax = y;
    }
    if (xmax === xmin) { xmin -= 1; xmax += 1; }
    if (ymax === ymin) { ymin -= 1; ymax += 1; }
    const sx = (x) => pad.l + ((x - xmin) / (xmax - xmin)) * (w - pad.l - pad.r);
    const sy = (y) => h - pad.b - ((y - ymin) / (ymax - ymin)) * (h - pad.t - pad.b);

    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + (g / 4) * (h - pad.t - pad.b);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      const val = ymax - (g / 4) * (ymax - ymin);
      ctx.fillStyle = tc.text;
      ctx.font = "11px monospace";
      ctx.fillText(logY ? `1e${val.toFixed(1)}` : fmtNum(val, 2), 4, y + 4);
    }
    traces.forEach((tr, ti) => {
      ctx.strokeStyle = tr.line?.color || PALETTE[ti % PALETTE.length];
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < tr.x.length; i++) {
        const xv = Number(tr.x[i]);
        const rawY = Number(tr.y[i]);
        if (!Number.isFinite(xv) || !Number.isFinite(rawY) || (logY && rawY <= 0)) {
          started = false; continue;
        }
        const yv = logY ? Math.log10(rawY) : rawY;
        const px = sx(xv), py = sy(yv);
        if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
      }
      ctx.stroke();
    });
    ctx.fillStyle = tc.text;
    ctx.font = "11px sans-serif";
    ctx.fillText(xTitle || "x", w / 2, h - 6);
    if (yTitle) ctx.fillText(yTitle, pad.l, 14);
  }

  function renderPlot(containerId, traces, { logY = false, xTitle = "", yTitle = "", y2Title = null } = {}) {
    const el = $(containerId);
    if (!el) return;
    const tc = themeColors();
    const revision = `${state.selectedRunId}:${state.domain}:${containerId}:${state.bcName || ""}`;
    if (!state.plotVisibility.has(revision)) state.plotVisibility.set(revision, new Map());
    const visibility = state.plotVisibility.get(revision);
    el._visibilityState = visibility;
    // Stable identities preserve legend choices as fresh samples replace arrays.
    traces = traces.map((trace) => {
      // Plotly incorporates uid into CSS selectors when retiring GL traces.
      const uid = "trace_" + Array.from(`${trace.name}:${trace.yaxis || "y"}`)
        .map(c => c.codePointAt(0).toString(16)).join("_");
      return { ...trace, uid, ...(visibility.has(uid) ? { visible: visibility.get(uid) } : {}) };
    });
    const layout = {
      margin: { l: 64, r: y2Title ? 64 : 24, t: 24, b: 100 },
      uirevision: revision,
      paper_bgcolor: tc.paper,
      plot_bgcolor: tc.plot,
      font: { color: tc.text, size: 11.5 },
      hovermode: "x unified",
      hoverlabel: { bgcolor: tc.tooltip, bordercolor: tc.grid, font: { color: tc.text } },
      legend: { orientation: "h", y: -0.25, yanchor: "top", x: 0, uirevision: revision },
      xaxis: { title: xTitle, automargin: true, gridcolor: tc.grid, zerolinecolor: tc.grid },
      yaxis: {
        title: yTitle,
        automargin: true,
        type: logY ? "log" : "linear",
        gridcolor: tc.grid,
        zerolinecolor: tc.grid,
        exponentformat: "e",
      },
      autosize: true,
    };
    if (y2Title) {
      layout.yaxis2 = {
        title: y2Title,
        overlaying: "y",
        side: "right",
        showgrid: false,
      };
    }
    if (!traces.length) {
      layout.annotations = [{
        text: "Waiting for samples...",
        xref: "paper", yref: "paper", x: 0.5, y: 0.5, showarrow: false,
        font: { color: tc.text, size: 13 },
      }];
    }
    const schema = JSON.stringify(traces.map(t => [t.uid, t.type, t.yaxis || "y"]));
    // Dropdown changes and polling may otherwise mutate the same Plotly scene
    // concurrently. Recreate changed trace schemas to retire old GL selections.
    const update = (el._plotQueue || Promise.resolve()).then(async () => {
      // Let the browser show the activity indicator before drawing the figure.
      if (!document.hidden && el.isConnected) {
        await new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));
      }
      if (!el.isConnected) return;
      if (typeof window.Plotly === "undefined") {
        renderCanvasFallback(el, traces, { logY, xTitle, yTitle });
        return;
      }
      if (el._traceSchema !== undefined && el._traceSchema !== schema) {
        window.Plotly.purge(el);
        el._visibilityListener = false;
      }
      el._traceSchema = schema;
      el._visibilityState = visibility;
      await window.Plotly.react(el, traces, layout, {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ["lasso2d", "select2d"],
      });
      if (!el.isConnected || el._visibilityListener) return;
      el._visibilityListener = true;
      el.on("plotly_restyle", () => {
        for (const trace of el.data) {
          el._visibilityState.set(trace.uid, trace.visible === undefined ? true : trace.visible);
        }
      });
    }).catch(err => {
      if (el.isConnected) toast(`Plot update failed: ${err.message}`, true);
    }).finally(() => {
      state.pendingPlots.delete(update);
      updateRefreshStatus();
    });
    el._plotQueue = update;
    state.pendingPlots.add(update);
    updateRefreshStatus();
    return update;
  }

  function pickX(columns, indices) {
    const mode = $("sel-xaxis").value;
    if (mode === "index") return { x: indices, title: "Sample Index" };
    if (columns[mode] && columns[mode].some((v) => v !== null)) {
      const labels = { step: "Accepted Step", time: "Physical Time", wall: "Wall Seconds" };
      return { x: columns[mode], title: labels[mode] || mode };
    }
    return { x: indices, title: "Sample Index" };
  }

  function makeTrace(name, x, y, idx, extra = {}) {
    const type = x.length > 500 ? "scattergl" : "scatter";
    return {
      name,
      x,
      y,
      type,
      mode: x.length <= 40 ? "lines+markers" : "lines",
      marker: { size: 5 },
      line: { width: 2, color: PALETTE[idx % PALETTE.length] },
      ...extra,
    };
  }

  const byName = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
  function renderRunList() {
    const list = $("run-list");
    const query = $("run-search").value.trim().toLowerCase();
    const runs = state.runs.filter(run => !query ||
      [run.label, run.runId, run.prefix, run.state].some(value => value?.toLowerCase().includes(query)));
    const sort = $("run-sort").value;
    if (sort === "name") runs.sort((a, b) => byName.compare(a.label, b.label));
    if (sort === "step") runs.sort((a, b) => b.step - a.step);
    if (sort === "wall") runs.sort((a, b) => b.wallSeconds - a.wallSeconds);
    if (sort === "newest" || sort === "oldest") {
      runs.sort((a, b) => {
        const x = Date.parse(a.startedAt), y = Date.parse(b.startedAt);
        if (isNaN(x) || isNaN(y)) return Number(isNaN(x)) - Number(isNaN(y));
        return sort === "newest" ? y - x : x - y;
      });
    }
    $("run-count").textContent = query ? `${runs.length} / ${state.runs.length}` : String(runs.length);
    if (!state.runs.length) {
      list.innerHTML = `<div class="empty-hint">No runs discovered yet.<br>Start <code>cauchy.exe</code> or click <strong>+ Attach</strong>.</div>`;
      return;
    }
    if (!runs.length) {
      list.innerHTML = '<div class="empty-hint">No matching runs.</div>';
      return;
    }
    const items = document.createDocumentFragment();
    for (const run of runs) {
      const btn = document.createElement("button");
      btn.className = "run-item" + (run.runId === state.selectedRunId ? " active" : "");
      btn.title = [run.label, run.runId, run.prefix].filter(Boolean).join("\n");
      btn.innerHTML = `
        <div class="run-item-top">
          <span class="run-item-name"></span>
          <span class="status-badge ${statusClass(run.state)}"></span>
        </div>
        <div class="run-item-meta">
          <span>Step ${run.step ?? 0}${run.iteration >= 0 ? ` · it ${run.iteration}` : ""}</span>
          <span>${fmtWall(run.wallSeconds)}</span>
        </div>
      `;
      btn.querySelector(".run-item-name").textContent = run.label || run.runId;
      btn.querySelector(".status-badge").textContent = run.state;
      btn.addEventListener("click", () => {
        selectRun(run.runId);
        closeDrawer();
      });
      items.appendChild(btn);
    }
    list.replaceChildren(items);
  }

  function launchStep() {
    const summary = state.detail.summary;
    const start = summary.launchStep ?? state.history?.launchStep;
    return Number.isSafeInteger(start) && start >= 0 && start <= summary.step ? start : null;
  }

  function stepLimit(steps, tEnd) {
    const start = launchStep();
    if (tEnd > 0 || start === null || !Number.isSafeInteger(steps) || steps < 0) return null;
    return Number.isSafeInteger(start + steps) ? start + steps : null;
  }

  function renderHeader() {
    const d = state.detail;
    if (!d) return;
    const s = d.summary;
    $("btn-rename").disabled = false;
    $("sel-domain").disabled = false;
    $("run-title").textContent = s.label || s.runId;
    const badge = $("run-status-badge");
    badge.textContent = s.state;
    badge.className = "status-badge " + statusClass(s.state);

    const end = s.steady ? null : stepLimit(s.targetSteps, s.physicalTimeTarget);
    $("kpi-step").textContent = end === null ? String(s.step ?? 0) : `${s.step} / ${end}`;
    $("kpi-step").title = end === null ? "" : `Start ${launchStep()} + ${s.targetSteps} steps this launch`;
    $("kpi-iteration").hidden = !(s.iteration >= 0);
    $("kpi-iteration").textContent = s.iteration >= 0 ? `Iteration ${s.iteration}` : "";
    $("kpi-time").textContent = fmtNum(s.time) + (s.physicalTimeTarget > 0 ? ` / ${fmtNum(s.physicalTimeTarget)}` : "");
    $("kpi-wall").textContent = fmtWall(s.wallSeconds);

    const cols = state.history?.columns || {};
    const lastOf = (name) => {
      const arr = cols[name];
      if (!arr || !arr.length) return null;
      for (let i = arr.length - 1; i >= 0; i--) {
        if (arr[i] !== null && arr[i] !== undefined) return arr[i];
      }
      return null;
    };
    const resKey = Object.keys(cols).find((k) => k.startsWith("res_")) || "residual_l2";
    $("kpi-res").textContent = fmtNum(lastOf(resKey));
    $("kpi-ratio").textContent = fmtNum(lastOf("residual_target_ratio"));
    $("kpi-cfl").textContent = fmtNum(lastOf("pseudo_cfl"));

    $("run-path-line").textContent =
      `Run ID: ${s.runId} | Prefix: ${s.prefix || "—"} | Endpoint: ${s.url || "disk-only"} | Rev: ${s.appliedConfigRevision ?? 0}`;

    // Domain selector
    const domains = d.manifest?.domains || [];
    const sel = $("sel-domain");
    const count = Math.max(1, domains.length || s.domainCount || 1);
    if (sel.options.length !== count) {
      sel.innerHTML = "";
      for (let i = 0; i < count; i++) {
        const opt = document.createElement("option");
        opt.value = String(i);
        opt.textContent = domains[i]?.name ? `D${i}: ${domains[i].name}` : `Domain ${i}`;
        sel.appendChild(opt);
      }
    }
    sel.value = String(state.domain);
    $("tab-bc-count").textContent = String(s.boundaryCount || 0);
  }

  function renderCharts() {
    const h = state.history;
    if (!h) return;
    const cols = h.columns || {};
    const { x, title: xTitle } = pickX(cols, h.indices || []);
    const logY = $("chk-log").checked;
    const updates = [];

    const selection = h.downsampled
      ? ` · ${h.sampling === "tail" ? "latest" : "sampled"} ${h.returnedRows}`
      : "";
    $("history-meta").textContent =
      `${h.totalRows} rows (${h.source})${selection}${h.warning ? ` · ${h.warning}` : ""}`;

    // 1. Residuals
    const resKeys = (h.header || []).filter((k) => k.startsWith("res_"));
    const resTraces = [];
    resKeys.forEach((k, idx) => {
      if (cols[k]?.some((v) => v !== null)) {
        resTraces.push(makeTrace(k, x, cols[k], idx));
      }
    });
    if (!resTraces.length && cols.residual_l2?.some((v) => v !== null)) {
      resTraces.push(makeTrace("residual_l2", x, cols.residual_l2, 0));
    }
    if (cols.residual_target_ratio?.some((v) => v !== null)) {
      resTraces.push(makeTrace("target_ratio", x, cols.residual_target_ratio, resTraces.length, {
        line: { width: 1.6, dash: "dot", color: "#94a3b8" },
      }));
    }
    $("res-series-hint").textContent = resKeys.join(", ");
    updates.push(renderPlot("plot-residuals", resTraces, { logY, xTitle, yTitle: "Residual" }));

    // 2. Solver dynamics
    const dynMode = $("sel-dynamics").value;
    const dynTraces = [];
    let yTitle = "", y2Title = null;
    if (dynMode === "cfl_linear") {
      if (cols.pseudo_cfl?.some((v) => v !== null)) {
        dynTraces.push(makeTrace("pseudo_cfl", x, cols.pseudo_cfl, 0));
      }
      if (cols.linear_iterations?.some((v) => v !== null)) {
        dynTraces.push(makeTrace("linear_iterations", x, cols.linear_iterations, 1, { yaxis: "y2" }));
        y2Title = "Linear Iters";
      }
      yTitle = "Pseudo-CFL";
    } else if (dynMode === "vr") {
      if (cols.vr_sweeps?.some((v) => v !== null)) dynTraces.push(makeTrace("vr_sweeps", x, cols.vr_sweeps, 2));
      if (cols.vr_relative_update?.some((v) => v !== null)) {
        dynTraces.push(makeTrace("vr_relative_update", x, cols.vr_relative_update, 3, { yaxis: "y2" }));
        y2Title = "VR Rel Update";
      }
      yTitle = "VR Sweeps";
    } else {
      const k = cols.iteration_wall?.some((v) => v !== null) ? "iteration_wall" : "step_wall";
      if (cols[k]?.some((v) => v !== null)) dynTraces.push(makeTrace(k, x, cols[k], 4));
      yTitle = "Seconds";
    }
    updates.push(renderPlot("plot-dynamics", dynTraces, { logY: false, xTitle, yTitle, y2Title }));

    // 3. Verbose state bounds
    const minKeys = (h.header || []).filter((k) => k.startsWith("min_"));
    const selBound = $("sel-bound-comp");
    if (minKeys.length) {
      const comps = minKeys.map((k) => k.slice(4));
      if (selBound.options.length !== comps.length) {
        selBound.innerHTML = comps.map((c) => `<option value="${c}">${c}</option>`).join("");
      }
      if (state.verbose) {
        const comp = selBound.value || comps[0];
        const bTraces = [
          makeTrace(`min_${comp}`, x, cols[`min_${comp}`] || [], 0),
          makeTrace(`max_${comp}`, x, cols[`max_${comp}`] || [], 1),
        ];
        updates.push(renderPlot("plot-bounds", bTraces, { logY: false, xTitle, yTitle: comp }));
      }
    }
    return Promise.all(updates);
  }

  function renderBoundaries() {
    const b = state.boundaries;
    if (!b) return;
    const avail = b.available || [];
    const updates = [];
    $("bc-empty").hidden = avail.length > 0;
    $("bc-charts").hidden = avail.length === 0;

    const sel = $("sel-bc");
    const desired = avail.map((a) => a.canonicalName).join("|");
    if (sel.dataset.key !== desired) {
      sel.dataset.key = desired;
      sel.innerHTML = avail.map((a) =>
        `<option value="${a.canonicalName}">${a.canonicalName} (zone ${a.zone}${a.rawName ? ` · ${a.rawName}` : ""})</option>`
      ).join("");
    }
    if (b.selected) sel.value = b.selected.canonicalName;

    const series = b.series || {};
    const cols = series.columns || {};
    const { x, title: xTitle } = pickX(cols, series.indices || []);
    const areaArr = cols.area || [];
    const lastArea = areaArr.length ? areaArr[areaArr.length - 1] : null;
    $("bc-area-badge").textContent = `Area: ${fmtNum(lastArea, 4)}`;
    $("bc-meta").textContent = `${series.totalRows || 0} samples`;

    const fluxKeys = (series.header || []).filter((k) => k.startsWith("flux_"));
    const fluxTraces = fluxKeys.map((k, idx) => makeTrace(k, x, cols[k] || [], idx));
    updates.push(renderPlot("plot-bc-flux", fluxTraces, { logY: false, xTitle, yTitle: "Integrated Flux" }));

    const tanTraces = [];
    ["force_t_x", "force_t_y", "force_t_z"].forEach((k, idx) => {
      if (cols[k]?.some((v) => v !== null)) tanTraces.push(makeTrace(k, x, cols[k], idx));
    });
    if (cols.force_t_x && cols.force_t_y && cols.force_t_z) {
      const mag = cols.force_t_x.map((_, i) => {
        const fx = Number(cols.force_t_x[i] || 0);
        const fy = Number(cols.force_t_y[i] || 0);
        const fz = Number(cols.force_t_z[i] || 0);
        return Math.sqrt(fx * fx + fy * fy + fz * fz);
      });
      tanTraces.push(makeTrace("|force_t|", x, mag, 3, { line: { width: 2.2, dash: "dash", color: "#e879f9" } }));
    }
    updates.push(renderPlot("plot-bc-tangent", tanTraces, { logY: false, xTitle, yTitle: "Tangential Force" }));

    // Verbose registry table
    const tbl = $("tbl-boundaries");
    if (avail.length) {
      tbl.innerHTML = `<thead><tr><th>Zone</th><th>Canonical Name</th><th>Raw Mesh Name</th><th>CSV</th></tr></thead><tbody>` +
        avail.map((a) => `<tr><td>${a.zone}</td><td><code>${a.canonicalName}</code></td><td>${a.rawName || "—"}</td><td><code>${a.csv || "—"}</code></td></tr>`).join("") +
        `</tbody>`;
    } else {
      tbl.innerHTML = "";
    }
    return Promise.all(updates);
  }

  function updateStepPreview() {
    const hint = $("step-preview");
    if (!hint) return;
    const steps = $("steering-steps").valueAsNumber;
    const tEnd = $("steering-tEnd")?.valueAsNumber ?? state.detail.summary.physicalTimeTarget;
    const end = stepLimit(steps, tEnd);
    if (tEnd > 0) hint.textContent = "tEnd takes precedence.";
    else if (end !== null) hint.textContent = `Start ${launchStep()} + ${steps} → step ${end}`;
    else hint.textContent = "Includes steps already taken this launch.";
  }

  function renderSteering() {
    const d = state.detail;
    if (!d) return;
    const online = Boolean(d.summary?.canSteer);
    $("steering-offline-banner").hidden = online;
    $("btn-apply-output").disabled = !online;
    $("btn-trigger-snapshot").disabled = !online;
    $("btn-apply-steering").disabled = !online;
    $("btn-stop-run").disabled = !online;

    const schema = d.mutableSchema;
    const cfg = d.configuration;
    const memory = $("chk-snap-memory");
    memory.disabled = !online || !schema?.snapshotOutputs?.includes("memory") || !cfg?.output?.diagnostics?.allocations;
    if (memory.disabled) memory.checked = false;
    const schemaKey = `${d.summary.runId}:${d.summary.appliedConfigRevision}:${online}`;
    if (schema && schemaKey !== state.renderedSchemaKey) {
      state.renderedSchemaKey = schemaKey;
      state.dirtyOutput = {};
      state.dirtySteering = {};

      const buildForm = (containerId, fields, dirtyMap) => {
        const box = $(containerId);
        box.innerHTML = "";
        for (const f of fields || []) {
          const curVal = getPointer(cfg, f.pointer);
          const wrap = document.createElement("div");
          wrap.className = "field";
          const label = document.createElement("label");
          label.textContent = f.pointer.replace(/^\/(output|time)\//, "").replace(/^\/domains\/(\d+)\/settings\/implicit\//, "D$1 implicit.");
          label.title = `${f.pointer}\n${f.description || ""}`;
          const input = document.createElement("input");
          if (f.pointer === "/time/steps" || f.pointer === "/time/tEnd") {
            input.id = "steering-" + f.pointer.slice(6);
            label.htmlFor = input.id;
            input.addEventListener("input", updateStepPreview);
          }
          input.type = "number";
          input.step = f.type === "integer" ? "1" : "any";
          if (f.minimum !== undefined) input.min = String(f.minimum);
          if (f.maximum !== undefined) input.max = String(f.maximum);
          input.value = curVal !== undefined && curVal !== null ? String(curVal) : "";
          input.disabled = !online;
          input.addEventListener("input", () => {
            const raw = input.value.trim();
            if (raw === "" || Number(raw) === Number(curVal)) {
              delete dirtyMap[f.pointer];
              input.classList.remove("dirty");
            } else {
              dirtyMap[f.pointer] = f.type === "integer" ? parseInt(raw, 10) : Number(raw);
              input.classList.add("dirty");
            }
          });
          wrap.appendChild(label);
          wrap.appendChild(input);
          if (f.pointer === "/time/steps") {
            label.textContent = "Steps this launch";
            label.title = "/time/steps includes all accepted steps since this launch began";
            const hint = document.createElement("span");
            hint.id = "step-preview";
            input.setAttribute("aria-describedby", hint.id);
            wrap.appendChild(hint);
          }
          box.appendChild(wrap);
        }
      };

      buildForm("form-output-fields", schema.categories?.output || [], state.dirtyOutput);
      buildForm("form-steering-fields", schema.categories?.steering || [], state.dirtySteering);
    }
    updateStepPreview();

    // Updates table
    const updates = d.updates || [];
    $("updates-count").textContent = String(updates.length);
    const tbl = $("tbl-updates");
    if (!updates.length) {
      tbl.innerHTML = `<tbody><tr><td class="muted-xs">No live commands sent yet.</td></tr></tbody>`;
    } else {
      tbl.innerHTML = `<thead><tr><th>Rev</th><th>Kind</th><th>Category</th><th>Boundary</th><th>State</th><th>Applied At</th><th>Details</th></tr></thead><tbody>` +
        [...updates].reverse().map((u) => {
          const where = u.state === "applied" ? `S${u.appliedStep} st${u.appliedStage} it${u.appliedIteration}` : "—";
          return `<tr>
            <td>#${u.revision}</td>
            <td>${u.kind}</td>
            <td><span class="cat-badge ${u.category === "steering" ? "cat-steering" : "cat-output"}">${u.category}</span></td>
            <td>${u.applyAt}</td>
            <td><strong>${u.state}</strong></td>
            <td>${where}</td>
            <td><code>${u.patch ? JSON.stringify(u.patch) : (u.message || "")}</code></td>
          </tr>`;
        }).join("") + `</tbody>`;
    }
  }

  function renderDetails() {
    const d = state.detail;
    if (!d) return;
    $("pre-config").textContent = JSON.stringify(d.configuration || {}, null, 2);
    $("btn-copy-config").disabled = false;
    const cols = state.history?.columns || {};
    const rows = [];
    for (const key of state.history?.header || []) {
      const arr = cols[key] || [];
      let latest = null;
      for (let i = arr.length - 1; i >= 0; i--) {
        if (arr[i] !== null && arr[i] !== undefined) { latest = arr[i]; break; }
      }
      if (latest !== null) rows.push([key, fmtNum(latest, 5)]);
    }
    $("tbl-latest").innerHTML = `<thead><tr><th>Metric</th><th>Latest Value</th></tr></thead><tbody>` +
      (rows.length ? rows.map(([k, v]) => `<tr><td><code>${k}</code></td><td><code>${v}</code></td></tr>`).join("")
        : `<tr><td colspan="2" class="muted-xs">No history rows yet.</td></tr>`) + `</tbody>`;
  }

  function applyVerboseVisibility() {
    document.querySelectorAll(".verbose-only").forEach((el) => {
      el.hidden = !state.verbose;
    });
    if (state.verbose && state.tab === "charts") renderCharts();
  }

  async function refreshRuns(rescan = true) {
    if (state.runsRefreshing) return;
    state.runsRefreshing = true;
    updateRefreshStatus();
    try {
      const data = await api(`/api/runs?statusOnly=1&rescan=${rescan ? "1" : "0"}`);
      state.runs = data.runs || [];
      const online = state.runs.filter(run => run.online).length;
      $("hub-meta").textContent = `${online} live · ${state.runs.length} total · ${window.Plotly ? "Plotly" : "Canvas"}`;
      renderRunList();
      if (!state.selectedRunId && state.runs.length) {
        void selectRun(state.runs[0].runId);
      } else if (state.detail?.summary?.runId === state.selectedRunId) {
        const current = state.runs.find(run => run.runId === state.selectedRunId);
        if (current) {
          const { domainCount, boundaryCount } = state.detail.summary;
          state.detail.summary = { ...current, domainCount, boundaryCount };
          renderHeader();
        }
      }
    } catch (err) {
      toast(`Refresh failed: ${err.message}`, true);
    } finally {
      state.runsRefreshing = false;
      updateRefreshStatus();
    }
  }

  async function refreshSelected({ details = true } = {}) {
    if (!state.selectedRunId) return;
    const rid = state.selectedRunId;
    const version = ++state.refreshVersion;
    state.selectedRequest?.abort();
    const request = new AbortController();
    state.selectedRequest = request;
    state.selectedRefreshing = true;
    updateRefreshStatus();
    const tab = state.tab;
    const root = `/api/runs/${encodeURIComponent(rid)}`;
    const query = new URLSearchParams({
      domain: state.domain,
      maxPoints: $("inp-max-rows").dataset.applied,
      sampling: $("sel-sampling").value,
    });
    const historyQuery = new URLSearchParams(query);
    historyQuery.set("kind", $("sel-kind").value);
    if (state.history?.revision) historyQuery.set("revision", state.history.revision);
    if (state.bcName) query.set("bc", state.bcName);
    if (state.boundaries?.series?.revision) query.set("revision", state.boundaries.series.revision);
    const options = { signal: request.signal };
    try {
      const [detail, history, boundaries] = await Promise.all([
        details || state.detail?.summary?.runId !== rid ? api(`${root}/detail`, options) : null,
        tab === "charts" || tab === "details" || !state.history ? api(`${root}/history?${historyQuery}`, options) : null,
        tab === "boundaries" ? api(`${root}/boundaries?${query}`, options) : null,
      ]);
      if (rid !== state.selectedRunId || version !== state.refreshVersion) return;
      state.selectedRequest = null;
      if (detail) state.detail = detail;
      if (history && !history.unchanged) state.history = history;
      const boundaryChanged = boundaries && !boundaries.series.unchanged;
      if (boundaries) {
        if (boundaries.series.unchanged) boundaries.series = state.boundaries.series;
        state.boundaries = boundaries;
      }
      renderHeader();
      if (tab === "charts" && history && !history.unchanged) await renderCharts();
      if (tab === "boundaries" && boundaryChanged) await renderBoundaries();
      if (tab === "steering") renderSteering();
      if (tab === "details") renderDetails();
    } catch (err) {
      request.abort();
      if (rid === state.selectedRunId && version === state.refreshVersion) {
        toast(`Failed to load run: ${err.message}`, true);
      }
    } finally {
      if (version === state.refreshVersion) {
        state.selectedRequest = null;
        state.selectedRefreshing = false;
        updateRefreshStatus();
      }
    }
  }

  function resetRunView(runId) {
    ++state.refreshVersion;
    state.selectedRequest?.abort();
    state.selectedRequest = null;
    state.selectedRefreshing = false;
    state.selectedRunId = runId;
    state.detail = null;
    state.domain = 0;
    state.bcName = null;
    state.history = null;
    state.boundaries = null;
    state.renderedSchemaKey = null;
    state.dirtyOutput = {};
    state.dirtySteering = {};
    state.pendingPlots.clear();
    state.plotVisibility.clear();

    // In-flight Plotly work retains the old, detached node until it settles.
    for (const [id, template] of plotTemplates) {
      const plot = $(id);
      plot.replaceWith(template.cloneNode(false));
      if (plot._plotQueue) {
        void plot._plotQueue.then(() => {
          if (plot._traceSchema !== undefined) window.Plotly.purge(plot);
        });
      }
    }
    for (const id of ["sel-domain", "sel-bound-comp", "sel-bc", "tbl-boundaries",
      "tbl-updates", "tbl-latest", "form-output-fields", "form-steering-fields",
      "pre-config", "run-path-line", "res-series-hint"]) $(id).replaceChildren();
    for (const id of ["kpi-step", "kpi-time", "kpi-wall", "kpi-res", "kpi-ratio",
      "kpi-cfl", "history-meta", "bc-meta"]) $(id).textContent = "—";
    $("kpi-step").title = "";
    $("kpi-iteration").hidden = true;
    for (const id of ["sel-domain", "btn-rename", "btn-copy-config", "btn-apply-output",
      "btn-trigger-snapshot", "btn-apply-steering", "btn-stop-run"]) $(id).disabled = true;
    $("tab-bc-count").textContent = "0";
    $("updates-count").textContent = "0";
    $("bc-area-badge").textContent = "Area: —";
    $("bc-empty").hidden = true;
    $("bc-charts").hidden = true;
    $("steering-offline-banner").hidden = true;
    delete $("sel-bc").dataset.key;
    const run = state.runs.find(item => item.runId === runId);
    $("run-title").textContent = run?.label || runId || "—";
    $("run-status-badge").textContent = run?.state || "—";
    $("run-status-badge").className = "status-badge " + statusClass(run?.state);
    $("empty-state").hidden = Boolean(runId);
    $("run-workspace").hidden = !runId;
    renderRunList();
    updateRefreshStatus();
  }

  async function selectRun(runId) {
    if (runId !== state.selectedRunId) resetRunView(runId);
    await refreshSelected();
  }

  function openDrawer() {
    $("sidebar").classList.add("open");
    $("drawer-backdrop").hidden = false;
  }
  function closeDrawer() {
    $("sidebar").classList.remove("open");
    $("drawer-backdrop").hidden = true;
  }

  function setTab(name) {
    state.tab = name;
    document.querySelectorAll(".tabbar .tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    document.querySelectorAll(".tab-panel").forEach((p) => { p.hidden = p.id !== `panel-${name}`; });
    if (name === "charts") renderCharts();
    if (name === "boundaries") renderBoundaries();
    if (name === "steering") renderSteering();
    if (name === "details") renderDetails();
    void refreshSelected({ details: name === "steering" || name === "details" });
  }

  function startLoop() {
    clearInterval(state.timer);
    state.timer = setInterval(() => {
      if (!state.live || document.hidden) return;
      void refreshRuns(true);
      if (!state.selectedRefreshing) {
        void refreshSelected({ details: state.tab === "steering" || state.tab === "details" });
      }
    }, Number($("sel-refresh").value));
  }

  function initEvents() {
    const topbar = document.querySelector(".topbar");
    new ResizeObserver(() => {
      document.documentElement.style.setProperty("--topbar-height", `${topbar.offsetHeight}px`);
    }).observe(topbar);
    $("btn-menu").addEventListener("click", () => {
      if ($("sidebar").classList.contains("open")) closeDrawer(); else openDrawer();
    });
    $("drawer-backdrop").addEventListener("click", closeDrawer);
    const filterRuns = () => {
      renderRunList();
      $("run-list").scrollTop = 0;
    };
    $("run-search").addEventListener("input", filterRuns);
    $("run-sort").addEventListener("change", filterRuns);

    $("btn-theme").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("cauchy_hub_theme", next);
      renderCharts();
      renderBoundaries();
    });
    const savedTheme = localStorage.getItem("cauchy_hub_theme");
    if (savedTheme) document.documentElement.setAttribute("data-theme", savedTheme);

    // Default verbose on wide desktops, concise on narrow mobile screens
    state.verbose = window.innerWidth >= 1200;
    $("chk-verbose").checked = state.verbose;
    applyVerboseVisibility();
    $("chk-verbose").addEventListener("change", (e) => {
      state.verbose = e.target.checked;
      applyVerboseVisibility();
    });

    $("chk-live").addEventListener("change", (e) => { state.live = e.target.checked; });
    const refresh = $("sel-refresh");
    const savedRefresh = localStorage.getItem("cauchy_hub_refresh_ms");
    if ([...refresh.options].some(o => o.value === savedRefresh)) refresh.value = savedRefresh;
    refresh.addEventListener("change", () => {
      localStorage.setItem("cauchy_hub_refresh_ms", refresh.value);
      startLoop();
    });
    $("btn-rescan").addEventListener("click", () => refreshRuns(true));
    $("btn-rescan-empty").addEventListener("click", () => refreshRuns(true));
    $("btn-refresh-now").addEventListener("click", () => refreshSelected());

    $("sel-domain").addEventListener("change", (e) => {
      state.domain = Number(e.target.value);
      state.bcName = null;
      refreshSelected();
    });
    $("sel-kind").addEventListener("change", () => refreshSelected({ details: false }));
    const sampling = $("sel-sampling");
    const savedSampling = localStorage.getItem("cauchy_hub_sampling");
    if (savedSampling === "uniform" || savedSampling === "tail") sampling.value = savedSampling;
    sampling.addEventListener("change", () => {
      localStorage.setItem("cauchy_hub_sampling", sampling.value);
      refreshSelected({ details: false });
    });
    const maxRows = $("inp-max-rows");
    const savedMaxRows = Number(localStorage.getItem("cauchy_hub_max_rows"));
    if (Number.isSafeInteger(savedMaxRows) && savedMaxRows > 0) maxRows.value = String(savedMaxRows);
    maxRows.dataset.applied = maxRows.value;
    maxRows.addEventListener("change", () => {
      const limit = maxRows.valueAsNumber;
      if (!Number.isSafeInteger(limit) || limit < 1) {
        maxRows.value = maxRows.dataset.applied;
        toast("Max rows must be a positive integer.", true);
        return;
      }
      maxRows.dataset.applied = String(limit);
      localStorage.setItem("cauchy_hub_max_rows", maxRows.dataset.applied);
      refreshSelected({ details: false });
    });
    maxRows.addEventListener("keydown", (e) => {
      if (e.key === "Enter") maxRows.blur();
    });
    $("sel-xaxis").addEventListener("change", () => { renderCharts(); renderBoundaries(); });
    $("chk-log").addEventListener("change", renderCharts);
    $("sel-dynamics").addEventListener("change", renderCharts);
    $("sel-bound-comp").addEventListener("change", renderCharts);
    $("sel-bc").addEventListener("change", (e) => {
      state.bcName = e.target.value;
      refreshSelected({ details: false });
    });

    document.querySelectorAll(".tabbar .tab").forEach((btn) => {
      btn.addEventListener("click", () => setTab(btn.dataset.tab));
    });

    // Steering actions
    $("btn-apply-output").addEventListener("click", async () => {
      if (!Object.keys(state.dirtyOutput).length) {
        toast("No output fields modified"); return;
      }
      const rid = state.selectedRunId;
      try {
        const applyAt = $("sel-output-boundary").value;
        const rec = await api(`/api/runs/${encodeURIComponent(rid)}/config`, {
          method: "PATCH",
          body: JSON.stringify({ applyAt, patch: state.dirtyOutput }),
        });
        toast(`Queued output update #${rec.revision} (apply at ${rec.applyAt})`);
        if (rid !== state.selectedRunId) return;
        state.dirtyOutput = {};
        state.renderedSchemaKey = null;
        await refreshSelected();
      } catch (err) { toast(`Output update failed: ${err.message}`, true); }
    });

    $("btn-trigger-snapshot").addEventListener("click", async () => {
      try {
        const rec = await api(`/api/runs/${encodeURIComponent(state.selectedRunId)}/snapshot`, {
          method: "POST",
          body: JSON.stringify({
            checkpoint: $("chk-snap-ckpt").checked,
            visualization: $("chk-snap-vis").checked,
            memory: $("chk-snap-memory").checked,
            applyAt: $("sel-output-boundary").value,
          }),
        });
        toast(`Queued snapshot #${rec.revision} at ${rec.applyAt} boundary`);
        await refreshSelected();
      } catch (err) { toast(`Snapshot failed: ${err.message}`, true); }
    });

    $("btn-apply-steering").addEventListener("click", async () => {
      const keys = Object.keys(state.dirtySteering);
      if (!keys.length) { toast("No steering fields modified"); return; }
      const applyAt = $("sel-steering-boundary").value;
      if (!window.confirm(`Apply simulation steering patch (${keys.length} field(s)) at next ${applyAt} boundary?\n\n${JSON.stringify(state.dirtySteering, null, 2)}`)) {
        return;
      }
      const rid = state.selectedRunId;
      try {
        const rec = await api(`/api/runs/${encodeURIComponent(rid)}/config`, {
          method: "PATCH",
          body: JSON.stringify({ applyAt, patch: state.dirtySteering }),
        });
        toast(`Queued steering update #${rec.revision} (apply at ${rec.applyAt})`);
        if (rid !== state.selectedRunId) return;
        state.dirtySteering = {};
        state.renderedSchemaKey = null;
        await refreshSelected();
      } catch (err) { toast(`Steering update failed: ${err.message}`, true); }
    });

    $("btn-stop-run").addEventListener("click", async () => {
      const applyAt = $("sel-stop-boundary").value;
      if (!window.confirm(`Send graceful stop to "${state.detail?.summary?.label}" at ${applyAt} boundary?\nThe solver will write a restartable -stop checkpoint and exit.`)) {
        return;
      }
      try {
        await api(`/api/runs/${encodeURIComponent(state.selectedRunId)}/stop`, {
          method: "POST",
          body: JSON.stringify({ applyAt }),
        });
        toast(`Graceful stop queued (${applyAt})`);
        await refreshSelected();
      } catch (err) { toast(`Stop failed: ${err.message}`, true); }
    });

    const renameDialog = $("rename-dialog");
    const renameInput = $("inp-rename");
    $("btn-rename").addEventListener("click", () => {
      if (!state.selectedRunId || state.detail?.summary?.runId !== state.selectedRunId) return;
      renameDialog.dataset.runId = state.selectedRunId;
      renameInput.value = state.detail.summary.label || "";
      $("rename-error").hidden = true;
      renameDialog.showModal();
      renameInput.select();
    });
    $("btn-cancel-rename").addEventListener("click", () => renameDialog.close());
    $("form-rename").addEventListener("submit", async (e) => {
      e.preventDefault();
      const rid = renameDialog.dataset.runId;
      const save = $("btn-save-rename");
      save.disabled = true;
      try {
        const updated = await api(`/api/runs/${encodeURIComponent(rid)}`, {
          method: "PATCH",
          body: JSON.stringify({ label: renameInput.value.trim() }),
        });
        renameDialog.close();
        const run = state.runs.find((item) => item.runId === rid);
        if (run) run.label = updated.label;
        if (state.detail?.summary?.runId === rid) {
          state.detail.summary.label = updated.label;
          renderHeader();
        }
        renderRunList();
        await refreshSelected();
      } catch (err) {
        $("rename-error").textContent = err.message;
        $("rename-error").hidden = false;
      } finally {
        save.disabled = false;
      }
    });

    $("btn-detach").addEventListener("click", async () => {
      const rid = state.selectedRunId;
      if (!rid) return;
      try {
        await api(`/api/runs/${encodeURIComponent(rid)}`, { method: "DELETE" });
        if (rid === state.selectedRunId) resetRunView(null);
        await refreshRuns(false);
        toast("Run detached from hub list");
      } catch (err) { toast(err.message, true); }
    });

    $("btn-copy-config").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("pre-config").textContent);
        toast("Configuration copied");
      } catch (_) { toast("Copy failed", true); }
    });

    // Attach modal
    const openAttach = () => { $("attach-error").hidden = true; $("attach-modal").hidden = false; };
    const closeAttach = () => { $("attach-modal").hidden = true; };
    $("btn-attach").addEventListener("click", openAttach);
    $("btn-attach-empty").addEventListener("click", openAttach);
    $("btn-close-attach").addEventListener("click", closeAttach);
    $("attach-modal").addEventListener("click", (e) => { if (e.target === $("attach-modal")) closeAttach(); });

    $("form-attach-local").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await api("/api/runs/attach", {
          method: "POST",
          body: JSON.stringify({
            path: $("inp-attach-path").value.trim(),
            label: $("inp-attach-label-local").value.trim() || undefined,
          }),
        });
        closeAttach();
        await refreshRuns(false);
        await selectRun(res.runId);
        toast(`Attached ${res.label}`);
      } catch (err) {
        $("attach-error").textContent = err.message;
        $("attach-error").hidden = false;
      }
    });

    $("form-attach-remote").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await api("/api/runs/attach", {
          method: "POST",
          body: JSON.stringify({
            url: $("inp-attach-url").value.trim(),
            token: $("inp-attach-token").value.trim(),
            label: $("inp-attach-label-remote").value.trim() || undefined,
          }),
        });
        closeAttach();
        await refreshRuns(false);
        await selectRun(res.runId);
        toast(`Connected to ${res.label}`);
      } catch (err) {
        $("attach-error").textContent = err.message;
        $("attach-error").hidden = false;
      }
    });
  }

  initEvents();
  refreshRuns(true);
  startLoop();
})();
