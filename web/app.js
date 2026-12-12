const state = {
  plotDays: 90,
  startDate: null,
  endDate: null,
  futureSteps: 30,
  lastPayload: null,
};

const fmtUSD = (v) =>
  "$" + Number(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const fmtUSD0 = (v) =>
  "$" + Number(v).toLocaleString("en-US", { maximumFractionDigits: 0 });

async function fetchForecast(forceRefresh = false) {
  const params = new URLSearchParams();
  params.set("future_steps", String(state.futureSteps));
  if (state.startDate && state.endDate) {
    params.set("start_date", state.startDate);
    params.set("end_date", state.endDate);
  } else {
    params.set("plot_days", String(state.plotDays));
  }
  if (forceRefresh) {
    params.set("refresh", "1");
  }

  const banner = document.getElementById("error-banner");
  try {
    const res = await fetch(`/api/forecast?${params.toString()}`);
    const data = await res.json();
    if (!res.ok || data.error) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    banner.classList.add("hidden");
    state.lastPayload = data;
    syncDateInputs(data.bounds);
    renderAll(data);
  } catch (err) {
    banner.textContent = `Fehler beim Laden: ${err.message}`;
    banner.classList.remove("hidden");
  }
}

function syncDateInputs(bounds) {
  const startEl = document.getElementById("start-date");
  const endEl = document.getElementById("end-date");
  startEl.min = bounds.min_date;
  startEl.max = bounds.max_date;
  endEl.min = bounds.min_date;
  endEl.max = bounds.max_date;
  if (!state.startDate) startEl.value = bounds.selected_start;
  if (!state.endDate) endEl.value = bounds.selected_end;
}

function renderAll(data) {
  renderKPIs(data);
  renderTop3Cards(data);
  renderModelInfo(data.model);
  renderMainChart(data);
  renderFutureTable(data);
  renderLossChart(data.model);
  renderBacktestTable(data);
}

function renderTop3Cards(data) {
  const container = document.getElementById("top3-cards");
  const list = data.top3_scenarios || [];
  if (!list.length) {
    container.innerHTML = "";
    return;
  }
  container.innerHTML = list
    .map((s) => {
      const sign = s.change_pct >= 0 ? "+" : "";
      const cls = s.change_pct >= 0 ? "pos-text" : "neg-text";
      return `<div class="scenario-card rank-${s.rank}">
        <div class="scenario-top">
          <span class="scenario-rank">#${s.rank} • ${s.label}</span>
          <span class="prob-badge">${s.probability_pct.toFixed(1)}% Wahrsch.</span>
        </div>
        <div class="scenario-price">${fmtUSD(s.target_price)} <span class="${cls}" style="font-size:13px;">(${sign}${s.change_pct.toFixed(2)}%)</span></div>
        <div class="scenario-meta">Zielkorridor: ${fmtUSD0(s.range_low)} – ${fmtUSD0(s.range_high)}</div>
      </div>`;
    })
    .join("");
}

function renderKPIs(data) {
  const cur = data.last_price;
  const prev = data.prev_price;
  const curPct = ((cur / prev) - 1) * 100;

  document.getElementById("kpi-current").textContent = fmtUSD(cur);
  const curDelta = document.getElementById("kpi-current-delta");
  curDelta.textContent = `${curPct >= 0 ? "+" : ""}${curPct.toFixed(2)}% (letzte Kerze)`;
  curDelta.className = `kpi-delta ${curPct >= 0 ? "pos" : "neg"}`;

  const futVals = data.future.values;
  const futTs = data.future.timestamps;
  const target = futVals[futVals.length - 1];
  const targetPct = ((target / cur) - 1) * 100;

  document.getElementById("kpi-target-label").textContent =
    `Prognose (${futTs[futTs.length - 1].slice(0, 10)})`;
  document.getElementById("kpi-target").textContent = fmtUSD(target);
  const tgtDelta = document.getElementById("kpi-target-delta");
  tgtDelta.textContent = `${targetPct >= 0 ? "+" : ""}${targetPct.toFixed(2)}% vs. aktuell`;
  tgtDelta.className = `kpi-delta ${targetPct >= 0 ? "pos" : "neg"}`;

  document.getElementById("kpi-rmse").textContent = fmtUSD0(data.metrics.rmse);
  document.getElementById("kpi-mape").textContent =
    `MAPE: ${data.metrics.mape.toFixed(2)}% | MAE: ${fmtUSD0(data.metrics.mae)}`;

  document.getElementById("kpi-dir").textContent = `${data.metrics.dir_acc.toFixed(1)}%`;
  document.getElementById("kpi-seqs").textContent =
    `Train: ${data.model.n_train} | Test: ${data.model.n_test} Seq.`;
}

function renderModelInfo(m) {
  document.getElementById("model-info").innerHTML = `
    <div><strong>Architektur:</strong> ${m.rnn_type} (${m.interval})</div>
    <div><strong>Lookback:</strong> ${m.seq_len} Kerzen</div>
    <div><strong>Hidden / Layer:</strong> ${m.hidden_size} / ${m.num_layers}</div>
    <div><strong>Trainiert bis:</strong> ${m.trained_until}</div>
  `;
}

function renderMainChart(data) {
  const chartStyle = document.getElementById("chart-style").value;
  const subPanel = document.getElementById("sub-panel").value;
  const showTop3 = document.getElementById("show-top3").checked;
  const showFutureCandles = document.getElementById("show-future-candles").checked;
  const showElliott = document.getElementById("show-elliott").checked;
  const showBand = document.getElementById("show-band").checked;
  const showEmas = document.getElementById("show-emas").checked;
  const showTest = document.getElementById("show-test-region").checked;

  const h = data.historical;
  const hp = data.hist_pred;
  const fut = data.future;
  const hasSub = subPanel !== "none";

  const traces = [];

  if (chartStyle === "candlestick") {
    traces.push({
      type: "candlestick",
      x: h.timestamps,
      open: h.open,
      high: h.high,
      low: h.low,
      close: h.close,
      name: "Echter BTC/USDT (OHLC)",
      increasing: { line: { color: "#38bdf8" } },
      decreasing: { line: { color: "#ef4444" } },
      xaxis: "x",
      yaxis: "y",
    });
  } else {
    traces.push({
      type: "scatter",
      mode: "lines",
      x: h.timestamps,
      y: h.close,
      name: "Echter BTC/USDT Chart",
      line: { color: "#38bdf8", width: 2.3 },
      xaxis: "x",
      yaxis: "y",
    });
  }

  if (showEmas) {
    traces.push({
      type: "scatter",
      mode: "lines",
      x: h.timestamps,
      y: h.ema12,
      name: "EMA 12",
      line: { color: "#a855f7", width: 1.2, dash: "dot" },
      xaxis: "x",
      yaxis: "y",
    });
    traces.push({
      type: "scatter",
      mode: "lines",
      x: h.timestamps,
      y: h.ema26,
      name: "EMA 26",
      line: { color: "#ec4899", width: 1.2, dash: "dot" },
      xaxis: "x",
      yaxis: "y",
    });
  }

  if (hp.timestamps.length > 0) {
    traces.push({
      type: "scatter",
      mode: "lines",
      x: hp.timestamps,
      y: hp.values,
      name: "RNN Prediction (historisch)",
      line: { color: "#f59e0b", width: 1.9, dash: "dash" },
      xaxis: "x",
      yaxis: "y",
    });
  }

  const futX = [data.last_ts, ...fut.timestamps];
  const futY = [data.last_price, ...fut.values];
  const futLow = [data.last_price, ...fut.lower];
  const futHigh = [data.last_price, ...fut.upper];

  if (showBand) {
    traces.push({
      type: "scatter",
      x: [...futX, ...[...futX].reverse()],
      y: [...futHigh, ...[...futLow].reverse()],
      fill: "toself",
      fillcolor: "rgba(34, 197, 94, 0.16)",
      line: { color: "rgba(255,255,255,0)" },
      hoverinfo: "skip",
      name: "±1σ Prognoseband",
      xaxis: "x",
      yaxis: "y",
    });
  }

  if (showFutureCandles && fut.open && fut.open.length > 0) {
    traces.push({
      type: "candlestick",
      x: fut.timestamps,
      open: fut.open,
      high: fut.high,
      low: fut.low,
      close: fut.close,
      name: `Future Candles (+${fut.timestamps.length})`,
      increasing: { line: { color: "#22c55e" }, fillcolor: "rgba(34, 197, 94, 0.55)" },
      decreasing: { line: { color: "#f97316" }, fillcolor: "rgba(249, 115, 22, 0.55)" },
      xaxis: "x",
      yaxis: "y",
    });
  } else {
    traces.push({
      type: "scatter",
      mode: "lines+markers",
      x: futX,
      y: futY,
      name: `Predicted Zukunft (+${fut.timestamps.length})`,
      line: { color: "#22c55e", width: 2.6 },
      marker: { size: 4, color: "#22c55e" },
      xaxis: "x",
      yaxis: "y",
    });
  }

  if (showTop3 && data.top3_scenarios && data.top3_scenarios.length > 0) {
    const palette = ["#4ade80", "#38bdf8", "#fbbf24"];
    const dashes = ["solid", "dash", "dot"];
    data.top3_scenarios.forEach((s, idx) => {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: [data.last_ts, ...s.timestamps],
        y: [data.last_price, ...s.path],
        name: `#${s.rank} Szenario (${s.probability_pct.toFixed(1)}%)`,
        line: { color: palette[idx] || "#94a3b8", width: idx === 0 ? 2.2 : 1.7, dash: dashes[idx] || "dot" },
        xaxis: "x",
        yaxis: "y",
      });
    });
  }

  if (showElliott && data.elliott) {
    const el = data.elliott;
    const minHistTs = h.timestamps.length > 0 ? h.timestamps[0] : "";
    const visIdx = [];
    el.hist_timestamps.forEach((t, i) => {
      if (t >= minHistTs) visIdx.push(i);
    });
    if (visIdx.length > 1) {
      traces.push({
        type: "scatter",
        mode: "lines+markers",
        x: visIdx.map((i) => el.hist_timestamps[i]),
        y: visIdx.map((i) => el.hist_values[i]),
        name: "Elliott Pivots (historisch)",
        line: { color: "#a855f7", width: 1.5, dash: "dot" },
        marker: { size: 5, color: "#a855f7" },
        xaxis: "x",
        yaxis: "y",
      });
    }
    traces.push({
      type: "scatter",
      mode: "lines+markers+text",
      x: el.future_timestamps,
      y: el.future_values,
      text: el.future_labels,
      textposition: "top center",
      textfont: { color: "#e879f9", size: 11 },
      name: `Elliott-Wellen (${el.trend})`,
      line: { color: "#d946ef", width: 2.4 },
      marker: { size: 7, color: "#e879f9", symbol: "diamond" },
      xaxis: "x",
      yaxis: "y",
    });
  }

  if (subPanel === "volume") {
    traces.push({
      type: "bar",
      x: h.timestamps,
      y: h.volume,
      name: "Volumen (BTC)",
      marker: { color: "rgba(56, 189, 248, 0.45)" },
      xaxis: "x",
      yaxis: "y2",
    });
  } else if (subPanel === "diff") {
    const closeMap = new Map(h.timestamps.map((t, i) => [t, h.close[i]]));
    const dx = [];
    const dy = [];
    const colors = [];
    hp.timestamps.forEach((t, i) => {
      if (closeMap.has(t)) {
        const diff = hp.values[i] - closeMap.get(t);
        dx.push(t);
        dy.push(diff);
        colors.push(diff >= 0 ? "#22c55e" : "#ef4444");
      }
    });
    traces.push({
      type: "bar",
      x: dx,
      y: dy,
      name: "Abweichung (Pred - Echt)",
      marker: { color: colors },
      xaxis: "x",
      yaxis: "y2",
    });
  }

  const shapes = [
    {
      type: "line",
      x0: data.last_ts,
      x1: data.last_ts,
      y0: 0,
      y1: 1,
      xref: "x",
      yref: "paper",
      line: { color: "#e5e7eb", width: 1.3, dash: "dot" },
    },
  ];

  if (showTest && h.timestamps.length > 0) {
    const firstHist = h.timestamps[0];
    const lastHist = h.timestamps[h.timestamps.length - 1];
    if (data.model.test_start <= lastHist) {
      const shadeStart = data.model.test_start > firstHist ? data.model.test_start : firstHist;
      shapes.push({
        type: "rect",
        x0: shadeStart,
        x1: lastHist,
        y0: 0,
        y1: 1,
        xref: "x",
        yref: "paper",
        fillcolor: "rgba(59, 130, 246, 0.08)",
        line: { width: 0 },
        layer: "below",
      });
    }
  }

  const layout = {
    paper_bgcolor: "#111827",
    plot_bgcolor: "#0b1120",
    font: { color: "#e5e7eb" },
    title: `BTC/USDT ${data.model.rnn_type} Forecast (${data.model.interval})`,
    hovermode: "x unified",
    legend: { orientation: "h", y: 1.08, x: 0 },
    margin: { l: 60, r: 20, t: 65, b: 40 },
    shapes,
    xaxis: { rangeslider: { visible: false }, gridcolor: "#1f2937" },
    yaxis: {
      title: "Preis (USDT)",
      tickprefix: "$",
      tickformat: ",.0f",
      gridcolor: "#1f2937",
      domain: hasSub ? [0.28, 1.0] : [0.0, 1.0],
    },
  };

  if (hasSub) {
    layout.yaxis2 = {
      title: subPanel === "volume" ? "Volumen" : "Fehler ($)",
      tickprefix: subPanel === "diff" ? "$" : "",
      gridcolor: "#1f2937",
      domain: [0.0, 0.22],
    };
  }

  Plotly.react("main-chart", traces, layout, { responsive: true });
}

function renderFutureTable(data) {
  const tbody = document.querySelector("#future-table tbody");
  const cur = data.last_price;
  const rows = data.future.timestamps.map((ts, i) => {
    const val = data.future.values[i];
    const lo = data.future.lower[i];
    const hi = data.future.upper[i];
    const pct = ((val / cur) - 1) * 100;
    const cls = pct >= 0 ? "pos-text" : "neg-text";
    return `<tr>
      <td>${ts}</td>
      <td>${fmtUSD(val)}</td>
      <td class="${cls}">${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%</td>
      <td>${fmtUSD(lo)}</td>
      <td>${fmtUSD(hi)}</td>
    </tr>`;
  });
  tbody.innerHTML = rows.join("");
}

function renderLossChart(model) {
  const traces = [
    {
      type: "scatter",
      mode: "lines",
      y: model.train_history,
      name: "Train Loss (Huber)",
      line: { color: "#38bdf8", width: 2 },
    },
    {
      type: "scatter",
      mode: "lines",
      y: model.val_history,
      name: "Validation Loss (Huber)",
      line: { color: "#f59e0b", width: 2 },
    },
  ];
  const layout = {
    paper_bgcolor: "#111827",
    plot_bgcolor: "#0b1120",
    font: { color: "#e5e7eb" },
    title: "Trainingsverlauf des gespeicherten Modells",
    xaxis: { title: "Epoche", gridcolor: "#1f2937" },
    yaxis: { title: "Huber Loss", gridcolor: "#1f2937" },
    margin: { l: 55, r: 20, t: 45, b: 40 },
  };
  Plotly.react("loss-chart", traces, layout, { responsive: true });
}

function renderBacktestTable(data) {
  const tbody = document.querySelector("#backtest-table tbody");
  const closeMap = new Map(data.historical.timestamps.map((t, i) => [t, data.historical.close[i]]));
  const rows = [];
  for (let i = data.hist_pred.timestamps.length - 1; i >= 0 && rows.length < 120; i--) {
    const ts = data.hist_pred.timestamps[i];
    if (!closeMap.has(ts)) continue;
    const real = closeMap.get(ts);
    const pred = data.hist_pred.values[i];
    const diff = pred - real;
    const pct = (diff / real) * 100;
    const cls = diff >= 0 ? "pos-text" : "neg-text";
    rows.push(`<tr>
      <td>${ts}</td>
      <td>${fmtUSD(real)}</td>
      <td>${fmtUSD(pred)}</td>
      <td class="${cls}">${diff >= 0 ? "+" : ""}${fmtUSD(diff)}</td>
      <td class="${cls}">${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%</td>
    </tr>`);
  }
  tbody.innerHTML = rows.join("");
}

function downloadCSV() {
  if (!state.lastPayload) return;
  const f = state.lastPayload.future;
  const cur = state.lastPayload.last_price;
  const lines = ["Zeitpunkt (UTC),Prognose (USDT),Aenderung (%),Untere Grenze (-1s),Obere Grenze (+1s)"];
  f.timestamps.forEach((ts, i) => {
    const pct = ((f.values[i] / cur) - 1) * 100;
    lines.push(`${ts},${f.values[i]},${pct.toFixed(2)},${f.lower[i]},${f.upper[i]}`);
  });
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `btc_rnn_forecast_${state.futureSteps}d.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function setupControls() {
  // Past presets
  document.querySelectorAll("#past-presets button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#past-presets button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.plotDays = Number(btn.dataset.days);
      state.startDate = null;
      state.endDate = null;
      fetchForecast();
    });
  });

  // Exact dates
  document.getElementById("apply-dates-btn").addEventListener("click", () => {
    const s = document.getElementById("start-date").value;
    const e = document.getElementById("end-date").value;
    if (s && e) {
      document.querySelectorAll("#past-presets button").forEach((b) => b.classList.remove("active"));
      state.startDate = s;
      state.endDate = e;
      fetchForecast();
    }
  });

  // Future slider + presets (up to 365 days / 1 year)
  const slider = document.getElementById("future-slider");
  const label = document.getElementById("future-label");
  let debounceTimer = null;

  const updateFutureSteps = (steps, immediate = false) => {
    state.futureSteps = steps;
    slider.value = String(steps);
    label.textContent = steps === 365 ? "365 Tage (1 Jahr)" : `${steps} Tage`;
    document.querySelectorAll("#future-presets button").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.steps) === steps);
    });
    clearTimeout(debounceTimer);
    if (immediate) {
      fetchForecast();
    } else {
      debounceTimer = setTimeout(() => fetchForecast(), 180);
    }
  };

  slider.addEventListener("input", () => updateFutureSteps(Number(slider.value), false));
  document.querySelectorAll("#future-presets button").forEach((btn) => {
    btn.addEventListener("click", () => updateFutureSteps(Number(btn.dataset.steps), true));
  });

  // Chart options re-render client-side without extra API call
  [
    "chart-style",
    "sub-panel",
    "show-top3",
    "show-future-candles",
    "show-elliott",
    "show-band",
    "show-emas",
    "show-test-region",
  ].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => {
      if (state.lastPayload) renderMainChart(state.lastPayload);
    });
  });

  document.getElementById("refresh-btn").addEventListener("click", () => fetchForecast(true));
  document.getElementById("csv-btn").addEventListener("click", downloadCSV);

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "tab-loss" && state.lastPayload) {
        Plotly.Plots.resize("loss-chart");
      }
    });
  });
}

setupControls();
fetchForecast();
