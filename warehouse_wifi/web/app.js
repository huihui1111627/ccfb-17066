/* 仓库无线网络漫游仿真 —— 纯原生 JS 可视化，无外部依赖。 */
"use strict";

const $ = (id) => document.getElementById(id);
const COLORS_CH = { 1: "#ff9f43", 6: "#54a0ff", 11: "#5f27cd",
  36: "#4da3ff", 40: "#39d98a", 44: "#ffc24b", 48: "#ff6b6b",
  52: "#b18cff", 56: "#46e0d0", 60: "#f368e0", 64: "#7bed9f" };
const STATE_NAME = ["关联", "扫描", "切换"];
const STATE_COLOR = ["#39d98a", "#ffc24b", "#ff6b6b"];

const Data = {};

async function loadJSON(name) {
  const r = await fetch("data/" + name + "?_=" + Date.now());
  if (!r.ok) throw new Error(name + " " + r.status);
  return r.json();
}

/* ---------- 颜色标尺 ---------- */
function ramp(t, stops) {
  t = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [p0, c0] = stops[i], [p1, c1] = stops[i + 1];
    if (t >= p0 && t <= p1) {
      const f = (t - p0) / (p1 - p0);
      return c0.map((c, k) => Math.round(c + (c1[k] - c) * f));
    }
  }
  return stops[stops.length - 1][1];
}
const RSSI_STOPS = [[0, [120, 20, 20]], [0.35, [220, 120, 40]],
  [0.6, [230, 200, 60]], [0.8, [90, 200, 120]], [1, [40, 140, 240]]];
const SINR_STOPS = [[0, [140, 30, 30]], [0.4, [220, 150, 50]], [1, [50, 190, 120]]];
function css(c, a = 1) { return `rgba(${c[0]},${c[1]},${c[2]},${a})`; }
function rssiColor(v) { return css(ramp((v + 92) / 42, RSSI_STOPS), 0.55); }   // -92..-50
function sinrColor(v) { return css(ramp(v / 28, SINR_STOPS), 0.55); }            // 0..28

/* ---------- 轻量折线图 ---------- */
function lineChart(canvas, series, opts) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  const pad = { l: 58, r: 18, t: 30, b: 34 };
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#121a26"; ctx.fillRect(0, 0, W, H);
  const { yMin, yMax, xLabel, yLabel } = opts;
  const xMax = opts.xMax ?? (series[0]?.data.length || 1);
  const px = (i) => pad.l + i / Math.max(1, xMax - 1) * (W - pad.l - pad.r);
  const py = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);
  ctx.strokeStyle = "#2e3c52"; ctx.fillStyle = "#8595ab"; ctx.font = "11px sans-serif";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const v = yMin + (yMax - yMin) * g / 4, y = py(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(v.toFixed(opts.yDecimals ?? 0), 8, y + 4);
  }
  // x 轴时间刻度（秒）
  const ticks = 6;
  for (let g = 0; g <= ticks; g++) {
    const i = Math.round(xMax * g / ticks);
    ctx.fillText((i * (opts.dtFrame || 0.1)).toFixed(0) + "s", px(i) - 8, H - 12);
  }
  ctx.fillStyle = "#4da3ff"; ctx.fillText(yLabel, 8, 16);
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.6;
    ctx.beginPath();
    s.data.forEach((v, i) => {
      const x = px(i), y = py(v);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  }
  // 图例
  let lx = pad.l + 10;
  ctx.font = "12px sans-serif";
  for (const s of series) {
    ctx.fillStyle = s.color; ctx.fillRect(lx, 8, 14, 3);
    ctx.fillStyle = "#d7e0ec"; ctx.fillText(s.name, lx + 19, 13);
    lx += ctx.measureText(s.name).width + 44;
  }
  // 回放游标
  if (opts.cursor != null && opts.cursor >= 0) {
    const x = px(opts.cursor);
    ctx.strokeStyle = "rgba(255,255,255,.55)"; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
    ctx.setLineDash([]);
  }
}

/* ---------- 分组柱状图 ---------- */
function groupedBar(canvas, groups, series, opts) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  const pad = { l: 60, r: 18, t: 34, b: 46 };
  ctx.clearRect(0, 0, W, H); ctx.fillStyle = "#121a26"; ctx.fillRect(0, 0, W, H);
  const yMax = opts.yMax;
  const py = (v) => pad.t + (1 - v / yMax) * (H - pad.t - pad.b);
  ctx.strokeStyle = "#2e3c52"; ctx.fillStyle = "#8595ab"; ctx.font = "11px sans-serif";
  for (let g = 0; g <= 5; g++) {
    const v = yMax * g / 5, y = py(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(opts.fmt ? opts.fmt(v) : v.toFixed(0), 8, y + 4);
  }
  const gw = (W - pad.l - pad.r) / groups.length;
  const bw = Math.min(26, gw / (series.length + 1.5));
  groups.forEach((grp, gi) => {
    const cx = pad.l + gw * (gi + 0.5);
    series.forEach((s, si) => {
      const v = grp[s.key];
      const x = cx + (si - (series.length - 1) / 2) * bw;
      ctx.fillStyle = s.color;
      ctx.fillRect(x - bw / 2, py(v), bw, H - pad.b - py(v));
      if (opts.valueFmt) {
        ctx.fillStyle = "#d7e0ec"; ctx.font = "10px sans-serif";
        ctx.fillText(opts.valueFmt(v), x - 14, py(v) - 4);
        ctx.font = "11px sans-serif";
      }
    });
    ctx.fillStyle = "#8595ab"; ctx.font = "12px sans-serif";
    ctx.fillText(grp.label, cx - 22, H - 24);
    if (grp.sub) ctx.fillText(grp.sub, cx - 14, H - 9);
  });
  let lx = pad.l + 10; ctx.font = "12px sans-serif";
  for (const s of series) {
    ctx.fillStyle = s.color; ctx.fillRect(lx, 12, 14, 10);
    ctx.fillStyle = "#d7e0ec"; ctx.fillText(s.name, lx + 19, 21);
    lx += ctx.measureText(s.name).width + 40;
  }
}

/* ================= 回放页 ================= */
const Play = { frame: 0, playing: false, timer: null, selected: 0, layer: "none",
  layerCanvas: {} };

function buildLayerCanvas() {
  const L = Data.layout, g = L.grid, res = g.res;
  const c = $("map");
  const { sx, sy } = mapScale();
  for (const kind of ["rssi", "sinr", "dead"]) {
    const off = document.createElement("canvas");
    off.width = c.width; off.height = c.height;
    const ctx = off.getContext("2d");
    for (let iy = 0; iy < g.rssi.length; iy++) {
      for (let ix = 0; ix < g.rssi[0].length; ix++) {
        let fill = null;
        if (kind === "rssi") fill = rssiColor(g.rssi[iy][ix]);
        else if (kind === "sinr") fill = sinrColor(g.sinr[iy][ix]);
        else if (g.dead[iy][ix]) fill = "rgba(255,60,60,.45)";
        if (fill) {
          ctx.fillStyle = fill;
          ctx.fillRect(ix * res * sx, iy * res * sy, res * sx + 1, res * sy + 1);
        }
      }
    }
    Play.layerCanvas[kind] = off;
  }
}

function mapScale() {
  const c = $("map"), L = Data.layout;
  return { sx: c.width / L.warehouse.W, sy: c.height / L.warehouse.H };
}

function drawMap(frameIdx) {
  const c = $("map"), ctx = c.getContext("2d");
  const L = Data.layout, T = Data.trace;
  const { sx, sy } = mapScale();
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.fillStyle = "#121a26"; ctx.fillRect(0, 0, c.width, c.height);

  // 覆盖热力层（离屏 canvas 一次构建、每帧 drawImage）
  if (Play.layer !== "none" && Play.layerCanvas[Play.layer]) {
    ctx.drawImage(Play.layerCanvas[Play.layer], 0, 0);
  }

  // 货架
  ctx.fillStyle = "#2b3a52";
  for (const r of L.racks) {
    ctx.fillRect(r.x0 * sx, r.y0 * sy, (r.x1 - r.x0) * sx, (r.y1 - r.y0) * sy);
  }
  // 墙
  ctx.fillStyle = "#5a6b85";
  for (const w of L.walls) {
    ctx.fillRect(w.x0 * sx, w.y0 * sy, (w.x1 - w.x0) * sx, Math.max(3, (w.y1 - w.y0) * sy));
  }
  // AP
  for (const ap of L.aps) {
    const x = ap.x * sx, y = ap.y * sy;
    ctx.beginPath(); ctx.arc(x, y, 6.5, 0, Math.PI * 2);
    ctx.fillStyle = COLORS_CH[ap.channel] || "#888"; ctx.fill();
    ctx.strokeStyle = "#0f1419"; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = "#9fb2cc"; ctx.font = "9px sans-serif";
    ctx.fillText(ap.name.replace("AP-", ""), x + 8, y - 6);
  }

  if (!T || !T.x.length) return;
  const fi = Math.min(frameIdx, T.x.length - 1);
  const n = T.spotlight.length;

  // 关联连线
  if ($("chk-links").checked) {
    ctx.lineWidth = 1;
    for (let k = 0; k < n; k++) {
      const ap = L.aps[T.ap[fi][k]];
      ctx.strokeStyle = "rgba(120,170,255,.18)";
      ctx.beginPath();
      ctx.moveTo(T.x[fi][k] * sx, T.y[fi][k] * sy);
      ctx.lineTo(ap.x * sx, ap.y * sy); ctx.stroke();
    }
  }
  // 终端
  for (let k = 0; k < n; k++) {
    const x = T.x[fi][k] * sx, y = T.y[fi][k] * sy;
    const st = T.state[fi][k];
    const sel = k === Play.selected;
    ctx.beginPath(); ctx.arc(x, y, sel ? 8 : 5.5, 0, Math.PI * 2);
    ctx.fillStyle = STATE_COLOR[st]; ctx.fill();
    if (sel) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke(); }
    else { ctx.strokeStyle = "#0f1419"; ctx.lineWidth = 1; ctx.stroke(); }
    ctx.fillStyle = "#cfe0f5"; ctx.font = "10px sans-serif";
    ctx.fillText("#" + T.spotlight[k], x + 7, y + 3);
  }
  // 切换瞬间高亮（该帧发生切换的终端）
  if (fi > 0) {
    for (let k = 0; k < n; k++) {
      if (T.ap[fi][k] !== T.ap[fi - 1][k]) {
        const x = T.x[fi][k] * sx, y = T.y[fi][k] * sy;
        ctx.strokeStyle = "#ff6b6b"; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.arc(x, y, 13, 0, Math.PI * 2); ctx.stroke();
      }
    }
  }
}

function drawVoiceChart() {
  const T = Data.trace;
  if (!T || !T.x.length) return;
  const k = Play.selected, frames = T.x.length;
  const rssi = T.rssi.map(f => f[k]);
  const sinr = T.sinr.map(f => f[k]);
  const loss = T.loss1s.map(f => f[k] * 100);
  lineChart($("voice-chart"), [
    { name: `终端#${T.spotlight[k]} RSSI(dBm)`, data: rssi, color: "#4da3ff" },
    { name: "SINR(dB)", data: sinr, color: "#b18cff" },
    { name: "帧丢包率(%)", data: loss, color: "#ff6b6b", width: 2 },
  ], { yMin: -95, yMax: 30, yLabel: "RSSI / SINR / 丢包率%", xMax: frames,
       dtFrame: T.dt_frame, cursor: Play.frame, yDecimals: 0 });
}

function renderEventFeed() {
  const T = Data.trace;
  const cid = T.spotlight[Play.selected];
  const evs = Data.handoffs.filter(h => h.client === cid)
    .sort((a, b) => a.ts - b.ts);
  const feed = $("event-feed");
  if (!evs.length) { feed.innerHTML = '<div class="muted">该终端在基线场景中未发生切换</div>'; return; }
  feed.innerHTML = evs.map(h => {
    const cls = h.auth_mode === "full" && h.auth_ms >= 150 ? "auth-slow"
      : h.sticky_decision && h.rssi_old <= -80 ? "sticky" : "handoff-normal";
    return `<div class="ev"><span class="t">${h.ts.toFixed(1)}s</span>
      <span class="tag ${cls}">${cls === "auth-slow" ? "认证慢" : cls === "sticky" ? "粘着" : "切换"}</span>
      AP-${h.ap_old + 1} → AP-${h.ap_new + 1} ·
      RSSI ${h.rssi_old}→${h.rssi_new}dBm · 扫描${h.scan_ms}ms + 认证${h.auth_ms}ms
      ${h.pingpong ? '· <b style="color:#ffc24b">乒乓!</b>' : ""}</div>`;
  }).join("");
}

function playbackTick() {
  const T = Data.trace;
  if (!T) return;
  Play.frame++;
  if (Play.frame >= T.x.length) { stopPlay(); return; }
  syncPlayback();
}
function stopPlay() {
  Play.playing = false;
  $("btn-play").textContent = "▶ 播放";
  clearInterval(Play.timer);
}
function syncPlayback() {
  const T = Data.trace;
  $("time-slider").value = Play.frame;
  $("time-label").textContent = (Play.frame * T.dt_frame).toFixed(1) + " s";
  drawMap(Play.frame);
  drawVoiceChart();
}

function initReplay() {
  Play.selected = 0;
  const T = Data.trace;
  buildLayerCanvas();
  $("time-slider").max = T.x.length - 1;
  $("btn-play").onclick = () => {
    if (Play.playing) { stopPlay(); return; }
    Play.playing = true; $("btn-play").textContent = "⏸ 暂停";
    const speed = parseFloat($("sel-speed").value);
    const interval = 100 * T.dt_frame / speed;
    Play.timer = setInterval(playbackTick, interval);
  };
  $("sel-speed").onchange = () => {
    if (Play.playing) { stopPlay(); $("btn-play").click(); }
  };
  $("time-slider").oninput = (e) => {
    stopPlay(); Play.frame = parseInt(e.target.value, 10); syncPlayback();
  };
  $("btn-step-fwd").onclick = () => {
    Play.frame = Math.min(T.x.length - 1, Play.frame + 10); syncPlayback();
  };
  $("btn-step-back").onclick = () => {
    Play.frame = Math.max(0, Play.frame - 10); syncPlayback();
  };
  $("sel-layer").onchange = (e) => { Play.layer = e.target.value; drawMap(Play.frame); };
  $("map").onclick = (e) => {
    const rect = e.target.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * ($("map").width / rect.width);
    const my = (e.clientY - rect.top) * ($("map").height / rect.height);
    const { sx, sy } = mapScale();
    let best = -1, bd = 1e9;
    const fi = Math.min(Play.frame, T.x.length - 1);
    T.spotlight.forEach((cid, k) => {
      const dx = T.x[fi][k] * sx - mx, dy = T.y[fi][k] * sy - my;
      const d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = k; }
    });
    if (best >= 0 && bd < 400) { Play.selected = best; renderEventFeed(); syncPlayback(); }
  };
  // 图例
  $("map-legend").innerHTML =
    `<div class="row"><span class="sw" style="background:#39d98a"></span>关联中</div>
     <div class="row"><span class="sw" style="background:#ffc24b"></span>扫描(30ms失聪)</div>
     <div class="row"><span class="sw" style="background:#ff6b6b"></span>切换/认证断流</div>
     <div class="row"><span class="sw" style="background:#fff;border-radius:50%"></span>选中终端</div>`;
  renderEventFeed();
  syncPlayback();
}

/* ================= 覆盖页 ================= */
function initCoverage() {
  const L = Data.layout;
  const rows = L.path_stats;
  const totalHo = rows.reduce((a, r) => a + r.handoffs, 0);
  const totalOut = rows.reduce((a, r) => a + r.total_outage_ms, 0);
  $("coverage-stats").innerHTML = `
    <p>仓库 ${L.warehouse.W}m × ${L.warehouse.H}m，AP ${L.aps.length} 台，
    5GHz 8 信道规划（36/40/44/48/52/56/60/64），发射 17dBm。</p>
    <p>死角面积占比（最佳 SINR&lt;12dB 或最佳 RSSI&lt;-82dBm）：
       <b class="no">${(L.dead_zone_fraction * 100).toFixed(1)}%</b>
       （主要在办公区/装卸口墙后及货架端头）</p>
    <p>全部 ${rows.length} 条拣货路径共切换 <b>${totalHo}</b> 次，
       切换累计断流 <b>${(totalOut / 1000).toFixed(1)}s</b>，
       乒乓切换 <b>${rows.reduce((a, r) => a + r.pingpong, 0)}</b> 次。</p>
    <p>打开「① 平面回放」切换到 RSSI/SINR/死角图层可查看死角的具体位置。</p>`;
  $("path-table").querySelector("tbody").innerHTML = rows.map(r =>
    `<tr><td>#${r.client}</td><td>${r.length_m}</td><td>${r.handoffs}</td>
     <td>${r.total_outage_ms}</td><td>${r.avg_outage_ms}</td><td>${r.pingpong}</td></tr>`).join("");
  const gapCN = { "auth-slow": "认证慢", sticky: "粘着不走", "handoff-normal": "正常切换",
    interference: "信道干扰", "scan-deaf": "扫描失聪", congestion: "热点拥塞" };
  $("gap-table").querySelector("tbody").innerHTML =
    Object.entries(Data.gap_summary).map(([k, v]) =>
      `<tr><td>${gapCN[k] || k}</td><td>${v.count}</td><td>${v.mean_ms}</td>
       <td>${v.p50_ms}</td><td>${v.p95_ms}</td><td>${v.max_ms}</td><td>${v.total_s}</td></tr>`)
      .join("");
  $("ap-table").querySelector("tbody").innerHTML = L.aps.map(a =>
    `<tr><td>${a.name}</td><td>${a.x}</td><td>${a.y}</td>
     <td style="color:${COLORS_CH[a.channel]}">${a.channel}</td><td>${a.tx_power_dbm}</td></tr>`).join("");
}

/* ================= 认证对比页 ================= */
function initAuth() {
  const rows = Data.auth_sweep;
  const lats = [...new Set(rows.map(r => r.radius_oneway_ms))].sort((a, b) => a - b);
  const modes = ["full", "preauth", "fast"];
  const modeName = { full: "完整认证(EAP+RADIUS)", preauth: "预先认证(PMK缓存)", fast: "快速切换(802.11r)" };
  const modeColor = { full: "#ff6b6b", preauth: "#ffc24b", fast: "#39d98a" };
  const groups = lats.map(l => ({ label: l + "ms", sub: "RADIUS",
    ...Object.fromEntries(modes.map(m => [m, rows.find(r =>
      r.auth_mode === m && r.radius_oneway_ms === l).loss_rate * 100])) }));
  groupedBar($("auth-loss-chart"), groups,
    modes.map(m => ({ key: m, name: modeName[m], color: modeColor[m] })),
    { yMax: Math.max(8, ...groups.flatMap(g => modes.map(m => g[m]))) * 1.15,
      valueFmt: (v) => v.toFixed(1) + "%" });
  const gapGroups = lats.map(l => ({ label: l + "ms",
    ...Object.fromEntries(modes.map(m => [m, rows.find(r =>
      r.auth_mode === m && r.radius_oneway_ms === l).mean_gap_ms])) }));
  groupedBar($("auth-gap-chart"), gapGroups,
    modes.map(m => ({ key: m, name: modeName[m] + " 平均断续", color: modeColor[m] })),
    { yMax: Math.max(60, ...gapGroups.flatMap(g => modes.map(m => g[m]))) * 1.15,
      valueFmt: (v) => v.toFixed(0) });
  $("auth-table").querySelector("tbody").innerHTML = rows.map(r =>
    `<tr><td>${modeName[r.auth_mode]}</td><td>${r.radius_oneway_ms}</td>
     <td>${(r.loss_rate * 100).toFixed(2)}%</td><td>${r.mos}</td>
     <td>${r.handoffs}</td><td>${r.mean_gap_ms}</td><td>${r.p95_gap_ms}</td>
     <td>${r.max_gap_ms}</td><td class="${r.reconcile.match ? "ok" : "no"}">
     ${r.reconcile.match ? "✓ 对账" : "✗"}</td></tr>`).join("");
}

/* ================= 漫游调参页 ================= */
function heatCell(v, vMin, vMax, invert) {
  let t = (v - vMin) / Math.max(1e-9, vMax - vMin);
  if (invert) t = 1 - t;
  const c = ramp(t, [[0, [40, 90, 140]], [0.5, [230, 170, 60]], [1, [220, 70, 70]]]);
  return `background:rgb(${c[0]},${c[1]},${c[2]})`;
}
function buildHeatmap(containerId, rows, metric, invert, suffix) {
  const thrs = [...new Set(rows.map(r => r.rssi_roam_threshold))].sort((a, b) => a - b);
  const scs = [...new Set(rows.map(r => r.scan_interval_s))].sort((a, b) => a - b);
  const vals = rows.map(r => r[metric]);
  const vMin = Math.min(...vals), vMax = Math.max(...vals);
  let html = `<table><thead><tr><th>门限 ＼ 扫描间隔</th>${
    scs.map(s => `<th>${s}s</th>`).join("")}</tr></thead><tbody>`;
  for (const thr of thrs) {
    html += `<tr><th>${thr}dBm</th>`;
    for (const sc of scs) {
      const r = rows.find(z => z.rssi_roam_threshold === thr && z.scan_interval_s === sc);
      const v = r[metric];
      html += `<td style="${heatCell(v, vMin, vMax, invert)}">${v}${suffix}</td>`;
    }
    html += "</tr>";
  }
  $(containerId).innerHTML = html + "</tbody></table>";
}
function initRoam() {
  const normal = Data.roam_sweep.filter(r => !r.sticky);
  const sticky = Data.roam_sweep.filter(r => r.sticky);
  buildHeatmap("roam-heat-normal", normal, "pingpong_handoffs", false, "");
  // 丢包率热力：按小数上色，单元格显示百分比
  buildHeatmap("roam-heat-loss", normal, "loss_rate", false, "");
  $("roam-heat-loss").querySelectorAll("td").forEach(td => {
    const v = parseFloat(td.textContent);
    if (!Number.isNaN(v)) td.textContent = (v * 100).toFixed(1) + "%";
  });
  // 粘终端对比（扫描间隔 5s）
  const pick = (arr) => arr.filter(r => r.scan_interval_s === 5.0)
    .sort((a, b) => a.rssi_roam_threshold - b.rssi_roam_threshold);
  const pn = pick(normal), ps = pick(sticky);
  const groups = pn.map((r, i) => ({ label: r.rssi_roam_threshold + "", sub: "dBm",
    normal: r.loss_rate * 100, sticky: ps[i].loss_rate * 100 }));
  groupedBar($("sticky-chart"), groups, [
    { key: "normal", name: "普通终端 丢包率%", color: "#4da3ff" },
    { key: "sticky", name: "粘终端 丢包率%", color: "#ffc24b" },
  ], { yMax: Math.max(...groups.flatMap(g => [g.normal, g.sticky])) * 1.2,
       valueFmt: (v) => v.toFixed(1) });
  $("roam-table").querySelector("tbody").innerHTML = Data.roam_sweep.map(r =>
    `<tr><td>${r.sticky ? "是" : "否"}</td><td>${r.rssi_roam_threshold}</td>
     <td>${r.scan_interval_s}</td><td>${r.handoffs}</td><td>${r.pingpong_handoffs}</td>
     <td>${(r.loss_rate * 100).toFixed(2)}%</td><td>${r.mean_gap_ms}</td>
     <td>${r.max_gap_ms}</td><td>${r.mos}</td></tr>`).join("");
}

/* ================= 诊断页 ================= */
function initDiag() {
  const d = Data.diagnosis;
  $("diag-scenario").innerHTML = `
    <p>诊断器只能看到控制器的关联/认证日志，不知道终端实际位置与空口真值。
       为覆盖全部根因，数据由两个互补场景的日志拼接而成：</p>
    <ul>
      <li>场景 A：<b>${d.scenario.A}</b> —— 制造认证慢样本</li>
      <li>场景 B：<b>${d.scenario.B}</b> —— 制造粘着不走样本</li>
    </ul>
    <p>共 ${d.confusion.n_gaps} 条语音断续；真值分布：
       ${Object.entries(d.truth_distribution)
         .map(([k, v]) => `<span class="tag ${k}">${k} ${v}</span>`).join(" ")}</p>`;
  const m = d.confusion.matrix;
  const truthLabels = d.confusion.truth_labels;
  const logLabels = d.confusion.log_labels;
  const labelCN = { "auth-slow": "认证慢", sticky: "粘着不走", "handoff-normal": "正常切换",
    interference: "信道干扰", "scan-deaf": "扫描失聪", congestion: "热点拥塞",
    channel: "信道问题(干扰/拥塞)" };
  let html = `<table><thead><tr><th>仿真真值 ＼ 日志推断</th>${
    logLabels.map(l => `<th>${labelCN[l]}</th>`).join("")}</tr></thead><tbody>`;
  for (const t of truthLabels) {
    const rowTotal = logLabels.reduce((a, p) => a + (m[t]?.[p] || 0), 0);
    html += `<tr><th>${labelCN[t]} (${rowTotal})</th>`;
    for (const p of logLabels) {
      const v = m[t]?.[p] || 0;
      const t2 = rowTotal ? v / rowTotal : 0;
      const shade = t2 > 0 ? `background:rgba(${Math.round(80 + 140 * t2)},${
        Math.round(160 - 110 * t2)},${Math.round(120 - 90 * t2)},.85)` : "";
      html += `<td class="diag-cell" style="${shade}">${v}</td>`;
    }
    html += "</tr>";
  }
  $("confusion-matrix").innerHTML = html + "</tbody></table>";
  const recall = d.confusion.recall_by_truth;
  $("diag-accuracy").innerHTML =
    `日志侧整体准确率：<b class="ok">${(d.confusion.accuracy * 100).toFixed(1)}%</b>
     （干扰与拥塞在纯日志中物理不可区分，合并为"信道问题"）<br>分类召回：` +
    Object.entries(recall).map(([k, v]) =>
      `${labelCN[k]} <b>${(v * 100).toFixed(0)}%</b>`).join(" · ");
  $("controller-summary").textContent = JSON.stringify(d.controller_view, null, 2);
  $("log-feed").innerHTML = Data.controller_log.slice(0, 500).map(e =>
    `<div class="ev"><span class="t">${e.ts.toFixed(2)}s</span>
      终端#${e.client} ${e.event} AP-${e.ap + 1} ch${e.channel}
      rssi=${e.rssi}dBm ${e.auth_mode ? "· " + e.auth_mode : ""}
      ${e.target_ap != null ? "→ AP-" + (e.target_ap + 1) : ""}
      ${e.auth_ms ? "· auth " + e.auth_ms + "ms" : ""}</div>`).join("");
}

/* ================= KPI 与启动 ================= */
function renderKPI() {
  const s = Data.layout.baseline_summary, rc = Data.layout.reconcile;
  $("kpi-bar").innerHTML = `
    <span>AP <b>${s.n_ap}</b></span><span>终端 <b>${s.n_clients}</b></span>
    <span>切换 <b>${s.handoffs}</b> 次</span>
    <span>乒乓 <b>${s.pingpong_handoffs}</b></span>
    <span>丢包率 <b>${(s.loss_rate * 100).toFixed(1)}%</b></span>
    <span>MOS <b>${s.mos}</b></span>
    <span>P95 断续 <b>${s.p95_gap_ms}ms</b></span>
    <span>逐包对账 <b class="${rc.match ? "ok" : "no"}">${rc.match ? "✓ 闭合" : "✗"}</b></span>
    <span class="muted">事件断流 ${rc.event_handoff_outage_s}s vs 逐包 ${rc.packet_handoff_total_s}s</span>`;
}

async function main() {
  try {
    const names = ["layout.json", "trace.json", "handoffs.json", "gap_summary.json",
      "auth_sweep.json", "roam_sweep.json", "diagnosis.json", "controller_log.json"];
    const [layout, trace, handoffs, gap_summary, auth_sweep, roam_sweep, diagnosis, controller_log] =
      await Promise.all(names.map(loadJSON));
    Object.assign(Data, { layout, trace, handoffs, gap_summary, auth_sweep, roam_sweep,
      diagnosis, controller_log });
  } catch (err) {
    document.querySelector("main").innerHTML =
      `<div class="panel"><h3>数据未就绪</h3><p>请先运行 <code>python3 -I scripts/run_experiments.py</code> 生成 web/data/。</p>
       <p>${err.message}</p></div>`;
    return;
  }
  renderKPI();
  initReplay(); initCoverage(); initAuth(); initRoam(); initDiag();
  document.querySelectorAll(".tab").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "replay") drawMap(Play.frame);
    };
  });
}
main();
