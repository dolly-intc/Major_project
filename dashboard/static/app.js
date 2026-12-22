// Stage 5 live demo dashboard. Vanilla JS + SVG, no external libraries (the test machine is offline).
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const el = (tag, attrs = {}, html = "") => { const e = document.createElement(tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (html) e.innerHTML = html; return e; };
const SVGNS = "http://www.w3.org/2000/svg";
const sv = (tag, attrs = {}) => { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const POLICY_COLOR = { default: "--pol-default", service: "--pol-service", full: "--pol-full" };
const PHASE_COLOR = { "Main Compute": "--ph-main", "Bad Speculation": "--ph-bad", "Frontend-Bound": "--ph-fe", "Memory-Bound": "--ph-mem" };
const FEAT = { ipc: "IPC (instructions/cycle)", retiring: "useful work (retiring)", fe_bound: "frontend-bound", be_bound: "backend-bound",
  bad_spec: "bad speculation", mem_stall_frac: "memory stalls", dram_stall_frac: "DRAM stalls", branch_mispredict_rate: "branch mispredicts" };
const JOBNAME = { "7zip:1": "7-Zip compression", "zstd:1": "zstd compression", "zstd:8": "zstd compression", "x264:1": "x264 video encode", "sqlite:1": "SQLite queries", "io:1": "I/O-bound job" };
const tip = $("#tip");
const showTip = (ev, html) => { tip.innerHTML = html; tip.style.display = "block"; tip.style.left = (ev.clientX + 14) + "px"; tip.style.top = (ev.clientY + 14) + "px"; };
const hideTip = () => { tip.style.display = "none"; };
const pct = (x, d = 0) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const signed = (x, d = 1) => (x == null ? "–" : (x > 0 ? "+" : "") + (100 * x).toFixed(d) + "%");

// ------------------------------------------------------------------ tabs
let active = "live";
document.querySelectorAll("nav button").forEach(b => b.onclick = () => {
  document.querySelectorAll("nav button").forEach(x => x.classList.toggle("on", x === b));
  active = b.dataset.tab;
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("on", t.id === "tab-" + active));
  if (active === "replay") drawReplay();
});

// ------------------------------------------------------------------ live tab
let CFG = null;
const ACTION = {
  high: ["Full speed (P-cores)", "p"],
  eco: ["E-cores, full clock", "e"],
  none: ["Leave to Windows", "w"],
};

async function loadConfig() {
  CFG = await (await fetch("/api/config")).json();
  const ctl = $("#controls");
  for (const [k, p] of Object.entries(CFG.policies)) {
    const b = el("button", { "data-policy": k, title: p.explain, style: `--c: var(${POLICY_COLOR[k]})` }, `<span class="dot"></span>${p.label}`);
    b.onclick = () => startRun(k);
    ctl.appendChild(b);
  }
  ctl.appendChild(el("span", { class: "status", id: "status" }, "Ready."));
  const env = [];
  env.push(CFG.energy ? `Energy: measured per run with Intel SoC Watch over a fixed ${CFG.window_sec} s window.` : `<span class="badge warn">Energy off</span> (SoC Watch needs Administrator).`);
  if (CFG.fake_topology) env.push(`<span class="badge warn">Development laptop</span> core layout simulated (no hybrid CPU); the service only decides, nothing is applied.`);
  if (CFG.scale !== 1) env.push(`<span class="badge warn">Jobs scaled ×${CFG.scale}</span>`);
  $("#env").innerHTML = env.join(" ");
  const mk = (box, list, tag) => list.forEach(c => box.appendChild(el("div", { class: "core", id: "core" + c }, `<div class="fill" style="height:0"></div><span class="lbl">${tag}${c}</span><span class="pct">0%</span>`)));
  mk($("#pcores"), CFG.p_cores, "P"); mk($("#ecores"), CFG.e_cores, "E");
  ["#pn", "#pn2"].forEach(s => $(s).textContent = CFG.p_cores.length); ["#en", "#en2"].forEach(s => $(s).textContent = CFG.e_cores.length);
  $("#jobsub").innerHTML = `Model C predicts each job's speedup on a P-core; the service compares it with the energy break-even (<b>${CFG.tau.toFixed(2)}×</b>, measured on this machine). Jobs below the line gain too little and go to E-cores. A job that is almost never busy cannot be profiled; the service's <b>idle rule</b> sends it to E-cores, since a faster core cannot make waiting shorter.`;
  const tb = $("#jobs tbody");
  CFG.jobs.forEach(j => {
    const idle = j.plan && j.plan.idle_rule;
    const s = j.plan && j.plan.speedup, a = idle ? ["E-cores (idle rule)", "e"] : j.plan ? ACTION[j.plan.action] : ACTION.none;
    const w = s ? Math.max(0, Math.min(1, (s - 1) / 1.0)) * 100 : 0, tx = (CFG.tau - 1) / 1.0 * 100;
    const tr = el("tr", { id: "job-" + j.job.replace(":", "_") }, `
      <td><b>${JOBNAME[j.job] || j.process}</b><br><span class="muted small">${j.threads} thread${j.threads > 1 ? "s" : ""}${idle ? " · mostly waiting" : ""}</span></td>
      <td>${idle ? `<span class="muted small">too idle to profile<br>(busy &lt; 1% of the time)</span>` : `<div style="display:flex;align-items:center;gap:8px"><div class="sbar" title="1.0× at the left, 2.0× at the right; black line = break-even"><div class="v" style="width:${w}%"></div><div class="t" style="left:${tx}%"></div></div><b>${s ? s.toFixed(2) + "×" : "–"}</b></div>`}</td>
      <td><span class="chip ${a[1]}">${a[0]}</span></td>
      <td class="now muted small">–</td>`);
    tb.appendChild(tr);
  });
}

async function startRun(policy) {
  const r = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ policy }) });
  const j = await r.json();
  if (!j.ok) $("#status").textContent = j.message;
}

function stateText(policy, st) {
  if (policy === "default") return "Windows decides";
  if (!st) return "starting…";
  if (st.reason === "warming_up") return "measuring load (2 s)…";
  if (st.reason === "idle" && st.states.eco) return `waiting → ${st.states.eco} thread${st.states.eco > 1 ? "s" : ""} on E-cores (idle rule)`;
  const n = (k) => `${k} thread${k > 1 ? "s" : ""}`;
  const parts = [];
  if (st.states.high) parts.push(`${n(st.states.high)} at full speed`);
  if (st.states.eco) parts.push(`${n(st.states.eco)} on E-cores`);
  if (st.states.default) parts.push(`${n(st.states.default)} left to Windows`);
  return parts.join(" · ");
}

let lastDefault = null;   // latest finished Windows-default run, drawn as outlines for comparison
const placed = {};        // pid -> "p" | "e": where the service put the job (latest decision)
function drawGantt(run) {
  const svg = $("#gantt"); svg.innerHTML = "";
  if (!run || !run.jobs || !run.jobs.length) return;
  const W = svg.clientWidth || 600, rowH = 22, left = 150, top = 6;
  const now = run.elapsed || 0, ends = run.jobs.map(j => j.end || 0);
  const ref = run.policy !== "default" && lastDefault ? lastDefault.jobs : null;
  const refEnds = ref ? Object.values(ref).filter(v => v != null) : [];
  const tmax = Math.max(40, now, ...ends, ...refEnds) * 1.05;
  const x = t => left + (W - left - 50) * t / tmax;
  for (let t = 0; t <= tmax; t += 10) {
    svg.appendChild(sv("line", { x1: x(t), x2: x(t), y1: top, y2: top + rowH * run.jobs.length, stroke: css("--line") }));
    const tx = sv("text", { x: x(t), y: top + rowH * run.jobs.length + 14, "text-anchor": "middle", "font-size": 11, fill: css("--ink-2") }); tx.textContent = t + " s"; svg.appendChild(tx);
  }
  const col = (j) => run.policy === "default" ? css("--pol-default")
    : placed[j.pid] === "e" ? css("--e-core") : placed[j.pid] === "p" ? css("--p-core") : css("--ink-3");
  run.jobs.forEach((j, i) => {
    const y = top + i * rowH, end = j.end != null ? j.end : now;
    const lb = sv("text", { x: left - 8, y: y + 15, "text-anchor": "end", "font-size": 12, fill: css("--ink") });
    lb.textContent = `${JOBNAME[j.job] || j.process} (${j.job.split(":")[1]}t)`; svg.appendChild(lb);
    if (ref && ref[j.job] != null)
      svg.appendChild(sv("rect", { x: x(0), y: y + 2, width: x(ref[j.job]) - x(0), height: rowH - 4, rx: 4, fill: "none",
        stroke: css("--pol-default"), "stroke-width": 1.2, "stroke-dasharray": "3 3" }));
    svg.appendChild(sv("rect", { x: x(0), y: y + 4, width: Math.max(1, x(end) - x(0)), height: rowH - 8, rx: 4, fill: col(j), opacity: j.end != null ? 1 : 0.5 }));
    if (j.end != null) { const t = sv("text", { x: x(end) + 6, y: y + 15, "font-size": 11.5, fill: css("--ink") }); t.textContent = j.end.toFixed(1) + " s"; svg.appendChild(t); }
  });
}

function drawHistory(hist) {
  const tb = $("#history tbody"); tb.innerHTML = "";
  hist.forEach(h => {
    const base = [...hist].reverse().find(x => x.policy === "default" && x !== h);
    const dt = base && h.policy !== "default" ? h.batch_s / base.batch_s - 1 : null;
    const de = base && h.policy !== "default" && h.energy_j && base.energy_j ? h.energy_j / base.energy_j - 1 : null;
    const cls = v => v == null ? "" : (v < -0.02 ? "good" : v > 0.02 ? "bad" : "");
    tb.appendChild(el("tr", {}, `<td>${h.time}</td><td><span class="dot" style="display:inline-block;width:10px;height:10px;border-radius:50%;background:var(${POLICY_COLOR[h.policy]});margin-right:6px"></span>${h.label}</td>
      <td class="num">${h.batch_s.toFixed(1)} s</td><td class="num delta ${cls(dt)}">${dt == null ? "–" : signed(dt)}</td>
      <td class="num">${h.energy_j != null ? Math.round(h.energy_j) + " J" : "–"}${h.energy_truncated ? " *" : ""}</td><td class="num delta ${cls(de)}">${de == null ? "–" : signed(de)}</td>
      <td class="num">${pct(h.p_share)}</td><td class="num">${h.service_cpu != null ? pct(h.service_cpu, 1) + " of a core" : "–"}</td>`));
  });
}

// Core load is sampled every 0.5 s; an exponential average (time constant ~2 s) keeps the tiles
// readable. Smoothing only: the run's numbers (P share, times, energy) come from the raw counters.
const SMOOTH = 0.25, sm = {};
async function poll() {
  try {
    const S = await (await fetch("/api/state")).json();
    for (const [c, v] of Object.entries(S.cores)) {
      sm[c] = sm[c] == null ? v : sm[c] + SMOOTH * (v - sm[c]);
      const t = document.getElementById("core" + c); if (!t) continue;
      const shown = Math.round(20 * sm[c]) * 5;          // nearest 5%, so the number does not flicker
      t.querySelector(".fill").style.height = (100 * sm[c]).toFixed(0) + "%";
      t.querySelector(".pct").textContent = shown + "%";
    }
    const sum = list => list.reduce((a, c) => a + (sm[c] || 0), 0);
    const pb = sum(CFG.p_cores), eb = sum(CFG.e_cores);
    $("#pbusy").textContent = pb.toFixed(1); $("#ebusy").textContent = eb.toFixed(1);
    const run = S.run, busy = run && (run.status === "running" || run.status === "measuring_energy" || run.status === "starting");
    // Share bar: the whole current run so far (steady); the momentary share is shown as text.
    const runShare = run ? (run.status === "running" ? run.p_share_so_far : run.p_share) : null;
    const nowShare = pb + eb > 0.3 ? pb / (pb + eb) : null;
    const ps = runShare != null ? runShare : nowShare;
    $("#share-p").style.width = ps == null ? "0" : (100 * ps) + "%";
    $("#sharetxt").textContent = ps == null ? "· machine idle"
      : runShare != null ? `· ${pct(ps)} ${run.status === "running" ? "in this run so far" : `in the last run (${run.label})`}` : `· ${pct(ps)} right now`;
    $("#sharenow").textContent = run && run.status === "running" && nowShare != null ? `right now: ${pct(nowShare)} on P-cores` : "";
    document.querySelectorAll("#controls button").forEach(b => b.disabled = !!busy);
    let st = "Ready.";
    if (run) {
      if (run.status === "running") st = `<b>${run.label}</b>: running… ${run.elapsed || 0} s`;
      else if (run.status === "measuring_energy") st = `<b>${run.label}</b>: batch done in <b>${run.batch_s} s</b>; measuring energy (rest of the ${CFG.window_sec} s window)…`;
      else if (run.status === "done") st = `<b>${run.label}</b>: done in <b>${run.batch_s} s</b>${run.result && run.result.energy_j ? `, ${Math.round(run.result.energy_j)} J` : ""}.`;
      else if (run.status === "error") st = `Error: ${run.error}`;
      $("#runlbl").textContent = `· ${run.label}`;
      // job "now" column
      CFG.jobs.forEach(j => {
        const row = document.getElementById("job-" + j.job.replace(":", "_")); if (!row) return;
        const rj = (run.jobs || []).find(x => x.job === j.job);
        let txt = "–";
        if (rj) {
          const svc = run.service && run.service[String(rj.pid)];
          if (svc && svc.states && svc.reason !== "warming_up") {
            const e = svc.states.eco || 0, h = svc.states.high || 0;
            if (e || h) placed[rj.pid] = e >= h ? "e" : "p";
          }
          txt = rj.end != null ? `finished at ${rj.end.toFixed(1)} s` : stateText(run.policy, svc);
        }
        row.querySelector(".now").textContent = txt;
      });
    }
    $("#status").innerHTML = st;
    lastDefault = [...S.history].reverse().find(h => h.policy === "default") || null;
    const gl = [];
    if (run && run.policy === "default") gl.push(`<span><i style="background:var(--pol-default)"></i>Windows decides where each job runs</span>`);
    if (run && run.policy !== "default") gl.push(`<span><i style="background:var(--p-core)"></i>placed on P-cores (full speed)</span><span><i style="background:var(--e-core)"></i>placed on E-cores</span>`);
    if (run && run.policy !== "default" && lastDefault) gl.push(`<span><i style="background:none;border:1.2px dashed var(--pol-default)"></i>same job in the last Windows-default run</span>`);
    $("#ganttlegend").innerHTML = gl.join("");
    drawGantt(run);
    drawHistory(S.history);
  } catch (e) { /* server restarting */ }
  setTimeout(poll, 500);
}

// ------------------------------------------------------------------ replay tab
let R = null, rTimes = [], rIdx = 0, rThread = 0, rTimer = null;
const REASON = {
  act: "move now",
  already_applied: "already placed there",
  min_dwell: "moved < 4 s ago: wait (anti-thrashing)",
  low_confidence: "too close to break-even: leave to Windows",
  inactive: "thread idle in this window",
  out_of_distribution: "unlike the training data: leave to Windows",
  not_allowlisted: "not a managed job",
};
const PLACE = { high: "P-core (full speed)", eco: "E-core", default: "left to Windows", none: "left to Windows" };

async function loadReplayIndex() {
  const idx = await (await fetch("/api/replay")).json();
  const sel = $("#rsel");
  idx.forEach(r => sel.appendChild(el("option", { value: r.run }, `${r.title} (${r.threads} thread${r.threads > 1 ? "s" : ""})`)));
  sel.onchange = () => loadReplay(sel.value);
  if (idx.length) await loadReplay(idx[0].run);
  const lg = $("#phaselegend");
  for (const [n, v] of Object.entries(PHASE_COLOR)) lg.appendChild(el("span", {}, `<i style="background:var(${v})"></i>${n}`));
}

async function loadReplay(name) {
  stopPlay();
  R = await (await fetch("/api/replay/" + name)).json();
  $("#rnote").textContent = R.note + ` Run "${R.run}" (recorded on the ${R.core_type === "p" ? "P" : "E"}-cores).`;
  const ts = new Set(); R.threads.forEach(t => t.windows.forEach(w => ts.add(w.t)));
  rTimes = [...ts].sort((a, b) => a - b); rIdx = 0; rThread = 0;
  const s = $("#rslider"); s.max = rTimes.length - 1; s.value = 0;
  drawReplay();
}

function stopPlay() { if (rTimer) clearInterval(rTimer); rTimer = null; $("#rplay").textContent = "▶ Play"; }
$("#rplay").onclick = () => {
  if (rTimer) return stopPlay();
  if (rIdx >= rTimes.length - 1) rIdx = 0;
  $("#rplay").textContent = "❚❚ Pause";
  rTimer = setInterval(() => { rIdx++; if (rIdx >= rTimes.length - 1) { rIdx = rTimes.length - 1; stopPlay(); } $("#rslider").value = rIdx; drawReplay(); }, 180);
};
$("#rslider").oninput = (e) => { rIdx = +e.target.value; drawReplay(); };

function callOf(w) {
  if (!w.active) return "idle";
  if (w.ood || w.confidence < R.margin) return "unsure";
  return w.preference;
}

function drawReplay() {
  if (!R || active !== "replay") return;
  const tNow = rTimes[rIdx] || 0, t0 = rTimes[0] || 0, t1 = rTimes[rTimes.length - 1] || 1;
  $("#rtime").textContent = `t = ${(tNow - t0).toFixed(1)} s of ${(t1 - t0).toFixed(1)} s · 4× real time`;
  // timeline
  const svg = $("#rtimeline"); svg.innerHTML = "";
  const W = svg.clientWidth || 600, left = 70, rowH = 30, top = 4;
  svg.setAttribute("height", top + rowH * R.threads.length + 24);
  const x = t => left + (W - left - 10) * (t - t0 + 0.5) / (t1 - t0 + 0.5);
  R.threads.forEach((th, i) => {
    const y = top + i * rowH;
    const g = sv("g", { style: "cursor:pointer" }); g.onclick = () => { rThread = i; drawReplay(); };
    const lb = sv("text", { x: 4, y: y + 13, "font-size": 12, "font-weight": i === rThread ? 700 : 400, fill: css("--ink") }); lb.textContent = th.name; g.appendChild(lb);
    if (i === rThread) g.appendChild(sv("rect", { x: left - 3, y: y - 1, width: W - left - 4, height: rowH - 4, fill: "none", stroke: css("--ink"), rx: 4 }));
    th.windows.forEach(w => {
      if (w.t > tNow) return;
      const r = sv("rect", { x: x(w.t - 0.5), y: y + 2, width: Math.max(1, x(w.t) - x(w.t - 0.5) - 0.5), height: 13,
        fill: w.active ? css(PHASE_COLOR[w.phase] || "--ink-3") : "#e6e5e1" });
      r.onmousemove = (ev) => showTip(ev, `<b>${th.name}, t=${(w.t - t0).toFixed(1)} s</b><br>phase: ${w.active ? w.phase : "idle"}<br>predicted P-core speedup: ${w.speedup.toFixed(2)}×<br>call: ${callOf(w)}`);
      r.onmouseleave = hideTip;
      g.appendChild(r);
      const c = callOf(w), cx = (x(w.t - 0.5) + x(w.t)) / 2;
      if (c === "P") g.appendChild(sv("circle", { cx, cy: y + 21, r: 2.6, fill: css("--ink") }));
      else if (c === "E") g.appendChild(sv("circle", { cx, cy: y + 21, r: 2.6, fill: "none", stroke: css("--ink"), "stroke-width": 1.2 }));
      else if (c === "unsure") g.appendChild(sv("circle", { cx, cy: y + 21, r: 1.2, fill: css("--ink-3") }));
    });
    svg.appendChild(g);
  });
  svg.appendChild(sv("line", { x1: x(tNow), x2: x(tNow), y1: 0, y2: top + rowH * R.threads.length, stroke: css("--ink"), "stroke-width": 1.5 }));
  // speedup chart for the selected thread
  const th = R.threads[rThread] || R.threads[0];
  $("#rthr").textContent = `Selected: ${th.name}`;
  const sp = $("#rspeed"); sp.innerHTML = "";
  const SW = sp.clientWidth || 600, SH = 230, L = 44, B = 24, T = 8;
  const ymin = 0.9, ymax = 2.0, Y = v => T + (SH - T - B) * (1 - (Math.min(ymax, Math.max(ymin, v)) - ymin) / (ymax - ymin));
  const X = t => L + (SW - L - 10) * (t - t0 + 0.5) / (t1 - t0 + 0.5);
  th.windows.forEach(w => { if (w.t <= tNow && w.active) sp.appendChild(sv("rect", { x: X(w.t - 0.5), y: T, width: Math.max(1, X(w.t) - X(w.t - 0.5)), height: SH - T - B, fill: css(PHASE_COLOR[w.phase] || "--ink-3"), opacity: 0.13 })); });
  const lo = R.tau * Math.exp(-R.margin), hi = R.tau * Math.exp(R.margin);
  sp.appendChild(sv("rect", { x: L, y: Y(hi), width: SW - L - 10, height: Y(lo) - Y(hi), fill: "#ecebe7" }));
  sp.appendChild(sv("line", { x1: L, x2: SW - 10, y1: Y(R.tau), y2: Y(R.tau), stroke: "#9b9a96", "stroke-dasharray": "5 4", "stroke-width": 1.5 }));
  for (const v of [1.0, 1.25, 1.5, 1.75, 2.0]) { const t = sv("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end", "font-size": 11, fill: css("--ink-2") }); t.textContent = v.toFixed(2) + "×"; sp.appendChild(t); sp.appendChild(sv("line", { x1: L, x2: SW - 10, y1: Y(v), y2: Y(v), stroke: css("--line") })); }
  const pts = th.windows.filter(w => w.t <= tNow && w.active).map(w => `${X(w.t - 0.25).toFixed(1)},${Y(w.speedup).toFixed(1)}`);
  if (pts.length) sp.appendChild(sv("polyline", { points: pts.join(" "), fill: "none", stroke: css("--ink"), "stroke-width": 2 }));
  const tl = sv("text", { x: SW - 12, y: Y(R.tau) - 5, "text-anchor": "end", "font-size": 11, fill: css("--ink-2") }); tl.textContent = `break-even ${R.tau.toFixed(2)}×`; sp.appendChild(tl);
  const cur = [...th.windows].reverse().find(w => w.t <= tNow);
  if (cur && cur.active) sp.appendChild(sv("circle", { cx: X(cur.t - 0.25), cy: Y(cur.speedup), r: 5, fill: css("--ink"), stroke: "#fff", "stroke-width": 2 }));
  // panel
  const kv = $("#rkv");
  if (!cur) { kv.innerHTML = `<div>Time</div><div>thread not started yet</div>`; $("#rfeat").innerHTML = ""; return; }
  const call = callOf(cur);
  kv.innerHTML = `
    <div>Time</div><div>${(cur.t - t0).toFixed(1)} s</div>
    <div>Phase (Model A)</div><div>${cur.active ? `<span class="chip" style="border-color:var(${PHASE_COLOR[cur.phase]})">${cur.phase}</span>` : "idle"}</div>
    <div>Next phase (Model B)</div><div>${cur.next_phase || "–"} <span class="muted small">(shown only)</span></div>
    <div>P-core speedup (Model C)</div><div><b>${cur.speedup.toFixed(2)}×</b> vs break-even ${R.tau.toFixed(2)}×</div>
    <div>Model's call</div><div>${call === "P" ? "P-core is worth it" : call === "E" ? "E-core: gains too little" : call === "unsure" ? "unsure: too close to call" : "idle"}</div>
    <div>Service does</div><div>${REASON[cur.reason] || cur.reason}</div>
    <div>Thread is on</div><div>${PLACE[cur.applied] || "left to Windows"}</div>
    <div>Busy threads in job</div><div>${cur.busy_threads.toFixed(1)}</div>`;
  $("#rfeat").innerHTML = `<div class="grouplbl">Hardware counters (latest 0.5 s)</div>` + Object.entries(cur.features).map(([k, v]) => {
    const w = k === "ipc" ? Math.min(1, v / 5) : Math.min(1, v);
    return `<div class="fbar"><span>${FEAT[k] || k}</span><div class="b"><div style="width:${(100 * w).toFixed(0)}%"></div></div><span class="small">${k === "ipc" ? v.toFixed(2) : pct(v)}</span></div>`;
  }).join("");
}
window.addEventListener("resize", () => { drawReplay(); });

// ------------------------------------------------------------------ results tab
const ARM = { default: "Windows default", unthrottled: "Full speed (all threads)", act: "Service (first plan)", act_fg: "Service, foreground (first plan)", naive: "Naive: all efficient" };
async function loadResults() {
  const res = await (await fetch("/api/results")).json();
  const box = $("#camps");
  res.campaigns.forEach(c => {
    const rows = c.arms.slice().sort((a, b) => Object.keys(ARM).indexOf(a.arm) - Object.keys(ARM).indexOf(b.arm)).map(a => {
      const cls = (v) => v < -0.02 ? "good" : v > 0.02 ? "bad" : "";
      return `<tr><td>${ARM[a.arm] || a.arm}</td><td class="num">${a.batch_s.toFixed(1)} s</td><td class="num delta ${a.arm === "default" ? "" : cls(a.time_vs_default)}">${a.arm === "default" ? "–" : signed(a.time_vs_default)}</td><td class="num">${a.energy_j} J</td><td class="num delta ${a.arm === "default" ? "" : cls(a.energy_vs_default)}">${a.arm === "default" ? "–" : signed(a.energy_vs_default)}</td><td class="num">${pct(a.p_share)}</td></tr>`;
    }).join("");
    box.appendChild(el("div", {}, `<h2 style="font-size:14px">${c.label}</h2><table><thead><tr><th>Policy</th><th class="num">Batch time</th><th class="num">vs default</th><th class="num">Energy</th><th class="num">vs default</th><th class="num">Work on P-cores</th></tr></thead><tbody>${rows}</tbody></table>`));
  });
  const tb = $("#targets tbody");
  res.targets.forEach(t => tb.appendChild(el("tr", {}, `<td>${t.target}</td><td>${t.result}</td><td>${t.met}</td>`)));
  const figs = $("#figs");
  res.figures.forEach(f => figs.appendChild(el("figure", {}, `<img src="/static/${f.file}" alt="${f.caption}"><figcaption>${f.caption}</figcaption>`)));
}

loadConfig().then(poll);
loadReplayIndex();
loadResults();
