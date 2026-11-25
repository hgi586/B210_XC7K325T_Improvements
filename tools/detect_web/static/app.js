// SPDX-License-Identifier: GPL-3.0-or-later
// Page of tools/detect_web/server.py: polls /api/state once a second.
"use strict";

const LABELS = {
  o4_both: "DJI O4 en vol + au sol 10 MHz (15 et 30 kHz, défaut)",
  o4_vol: "DJI O4 en vol 10 MHz (15 kHz)", o4_vol_20: "DJI O4 en vol 20 MHz (15 kHz)",
  o4_10: "DJI O4 au sol 10 MHz (30 kHz)", o4_20: "DJI O4 au sol 20 MHz (30 kHz)", o4_40: "DJI O4 au sol 40 MHz (30 kHz)",
  lte_5: "LTE 5 MHz", lte_10: "LTE 10 MHz", lte_20: "LTE 20 MHz",
};
const TESTED = {
  "Mini 5 captures, RF loop": "testé : captures du Mini 5 et boucle RF",
  "Mini 5 captures (host model)": "testé sur les captures du Mini 5 (modèle hôte)",
  "not captured yet": "jamais capturé : numérologie supposée",
  "not tested": "pas encore testé",
  "Mini 5 in flight (park captures)": "testé : Mini 5 en vol (captures du parc)",
  "assumed: 20 MHz flight mode not captured": "supposé : le mode vol 20 MHz n'a pas été capturé",
};
const READ_RATE = 3700;            // profile entries read per second over USB
const ROLES = { "video (drone)": "vidéo (drone)", controller: "télécommande" };
const MODES = { o4_vol: "vol 15 kHz", o4_vol_20: "vol 15 kHz", o4_10: "sol 30 kHz", o4_20: "sol 30 kHz", o4_40: "sol 30 kHz" };

let presets = {}, combos = {}, bands = {}, state = null, formLoaded = false;
const $ = (id) => document.getElementById(id);
const form = $("cfg");

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function fmt(v, d = 1) { return v === null || v === undefined ? "—" : Number(v).toFixed(d); }
function mhz(hz) { return (hz / 1e6).toFixed(1); }
function clock(t) { return new Date(t * 1000).toLocaleTimeString("fr-FR"); }
function msg(text, cls = "") { const m = $("msg"); m.textContent = text; m.className = "msg " + cls; }
// a preset or a combination of presets run one after the other
function members(key) { return combos[key] ? combos[key].presets : (presets[key] ? [key] : []); }
function firstPreset(key) { return presets[members(key)[0]]; }
function modeName(name) { return MODES[name] || LABELS[name] || name; }
// SNR and signal level from the profile are valid only with short bursts (30 kHz ground form)
function ground(name) { const p = presets[name]; return p && Math.abs(p.rate / p.n - 30e3) < 1; }

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" },
                                           body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function num(v, name) {
  const x = Number(String(v).trim().replace(",", "."));
  if (String(v).trim() === "" || !isFinite(x)) throw new Error(`${name} : nombre attendu`);
  return x;
}

function formConfig() {
  const f = new FormData(form);
  return { preset: f.get("preset"), port: f.get("port"), gain: num(f.get("gain"), "gain"),
           frames: num(f.get("frames"), "trames"), ppm: num(f.get("ppm"), "correction d'horloge"),
           pfa: Number(f.get("pfa")), norm: form.elements.norm.checked, freqs: f.get("freqs") };
}

function fillForm(cfg) {
  for (const [k, v] of Object.entries(cfg)) {
    const el = form.elements[k];
    if (!el) continue;
    if (el.type === "checkbox") { el.checked = !!v; continue; }
    if (el.tagName === "SELECT" && ![...el.options].some((o) => o.value == String(v))) {
      el.add(new Option(String(v), String(v)));
    }
    el.value = k === "pfa" ? Number(v).toExponential(0).replace("e-", "e-") : v;
  }
  presetInfo();
}

function presetInfo() {
  const names = members(form.elements.preset.value);
  if (!names.length) return;
  $("preset-info").textContent = names.map((k) => {
    const p = presets[k];
    return (names.length > 1 ? `${modeName(k)} : ` : "") + `${(p.rate / 1e6).toFixed(2)} MSa/s, N ${p.n}, L ${p.l}, ` +
      `trame ${p.frame_s * 1e3} ms, ${p.symbols} symboles repliés ; ${TESTED[p.tested] || p.tested}`;
  }).join(" — ");
  // the frame count is for the first preset; the others fold for as long
  const t = Number(form.elements.frames.value) * presets[names[0]].frame_s;
  const n = countFreqs();
  const read = names.reduce((acc, k) => acc + presets[k].frame_s * presets[k].rate / presets[k].step / READ_RATE, 0);
  const per = names.length * (t + 0.1) + read;
  $("frames-info").textContent = `Durée d'intégration ${t < 1 ? (t * 1e3).toFixed(0) + " ms" : t.toFixed(2) + " s"}` +
    (names.length > 1 ? ` par mode (${names.length} modes)` : "") +
    ` + lecture ${read.toFixed(1)} s : durée totale ≈ ${per.toFixed(1)} s par fréquence` +
    (n ? ` ; balayage de ${n} fréquences ≈ ${fmtDur(n * per)}` : "");
}

function fmtDur(s) { return s < 90 ? `${s.toFixed(0)} s` : `${(s / 60).toFixed(1)} min`; }

function countFreqs() {
  let n = 0;
  for (const tok of form.elements.freqs.value.split(/[,;\n]/)) {
    const t = tok.trim();
    if (!t) continue;
    const m = t.match(/^([\d.]+)\s*-\s*([\d.]+)(?::([\d.]+))?$/);
    if (m) { const st = Number(m[3] || 5); n += Math.floor((Number(m[2]) - Number(m[1])) / st + 1e-9) + 1; }
    else if (!isNaN(Number(t))) n += 1;
  }
  return n;
}

function bandRange(band) {
  const p = firstPreset(form.elements.preset.value);
  const [lo, hi] = bands[band];
  const sp = p.spacing_mhz, occ = p.occupied_mhz;
  const first = Math.floor(lo + occ / 2) + 0.5;
  let last = first;
  while (last + sp <= hi - occ / 2 + sp / 2) last += sp;
  return `${first}-${last}:${sp}`;
}

document.querySelectorAll("[data-band]").forEach((b) => b.addEventListener("click", () => {
  const band = b.dataset.band;
  form.elements.freqs.value = band === "all" ? `${bandRange("2.4")}, ${bandRange("5.8")}` : bandRange(band);
  presetInfo();
}));
form.elements.preset.addEventListener("change", () => {
  // keep about 1 s of folding: 400 frames of 2.5 ms, 2000 slots of 0.5 ms
  const p = firstPreset(form.elements.preset.value);
  const fr = String(Math.round(1 / p.frame_s));
  const sel = form.elements.frames;
  if (![...sel.options].some((o) => o.value === fr)) sel.add(new Option(fr, fr));
  sel.value = fr;
  presetInfo();
});
form.elements.frames.addEventListener("change", presetInfo);
form.elements.freqs.addEventListener("input", presetInfo);

async function apply() { await api("/api/config", formConfig()); }

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await apply();
    msg(state && state.mode !== "idle" ? "Réglages appliqués : la mesure en cours reprend avec eux."
                                       : "Réglages appliqués (pris en compte au démarrage).", "ok");
    poll();
  } catch (err) { msg("Refusé : " + err.message, "err"); }
});
function delay() {
  const v = $("delay").value.trim();
  if (v === "") return 0;
  const d = num(v, "délai");
  if (d < 0 || d > 3600) throw new Error("délai : 0 à 3600 s");
  return d;
}

$("start").addEventListener("click", async () => {
  try {
    const d = delay();
    await apply(); await api("/api/start", { mode: "sweep", delay: d });
    msg(d ? `Balayage dans ${d} s.` : "Balayage démarré.", "ok"); poll();
  } catch (err) { msg(err.message, "err"); }
});
$("stop").addEventListener("click", async () => {
  try { msg("Arrêt…"); await api("/api/stop", {}); msg("Arrêté.", "ok"); poll(); } catch (err) { msg(err.message, "err"); }
});
$("clear").addEventListener("click", async () => { await api("/api/clear", {}); poll(); });
$("dwell").addEventListener("click", () => dwell(Number($("dwell-freq").value.replace(",", ".")) * 1e6));
$("zc-learn").addEventListener("click", async () => {
  const hz = Number($("dwell-freq").value.replace(",", ".")) * 1e6;
  if (!(hz > 0)) { msg("Indiquer la fréquence de la vidéo en MHz (drone en vol).", "err"); return; }
  try {
    msg(`Apprentissage du ZC à ${mhz(hz)} MHz…`);
    const z = await api("/api/zc_learn", { freq: hz });
    msg(`ZC appris : ${z.zc_bursts} rafales sur ${z.bursts}, séquences ${z.groups.join(", ")} ` +
        `(gardée : ${z.chosen}), cohérence ${z.coherence.toFixed(2)}. Relancer la surveillance ou le balayage.`, "ok");
    poll();
  } catch (err) { msg("Apprentissage impossible : " + err.message, "err"); }
});

async function dwell(hz) {
  if (!(hz > 0)) { msg("Indiquer une fréquence en MHz.", "err"); return; }
  try {
    const d = delay();
    await apply(); await api("/api/start", { mode: "dwell", freq: hz, delay: d });
    msg(d ? `Surveillance de ${mhz(hz)} MHz dans ${d} s.` : `Surveillance de ${mhz(hz)} MHz.`, "ok"); poll();
  } catch (err) { msg(err.message, "err"); }
}

// ---- drawing -----------------------------------------------------------------

function setupCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  // the height attribute is the CSS height; c.height below changes it
  if (!c.dataset.h) c.dataset.h = c.getAttribute("height");
  const w = c.clientWidth, h = Number(c.dataset.h);
  c.width = w * dpr; c.height = h * dpr; c.style.height = h + "px";
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.font = "11px system-ui, sans-serif";
  return [g, w, h];
}

let overviewBars = [];
function drawOverview() {
  const c = $("overview");
  const [g, w, h] = setupCanvas(c);
  // one bar per frequency: the best of its modes
  const byFreq = new Map();
  for (const r of state ? state.results : []) {
    const v = r.detections.length ? r.detections[0].over : r.rho_median / r.threshold;
    const b = byFreq.get(r.freq);
    if (!b || v > b.v) byFreq.set(r.freq, { r, v, hit: (b && b.hit) || r.detections.some((q) => q.solid) });
    else if (r.detections.some((q) => q.solid)) b.hit = true;
  }
  const res = [...byFreq.values()].map((b) => Object.assign({}, b.r, { _v: b.v, _hit: b.hit }));
  overviewBars = [];
  const L = 40, R = 8, T = 8, B = 26;
  g.strokeStyle = css("--line"); g.fillStyle = css("--muted");
  if (!res.length) { g.fillText("Aucune mesure encore.", L, h / 2); return; }
  // y: best peak / threshold, log scale 0.3 .. max
  const best = res.map((r) => r._v);
  const ymax = Math.max(3, ...best.map((v) => v || 0)) * 1.2, ymin = 0.3;
  const y = (v) => T + (h - T - B) * (1 - Math.log(Math.max(v, ymin) / ymin) / Math.log(ymax / ymin));
  for (const v of [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]) {
    if (v > ymax) break;
    g.beginPath(); g.moveTo(L, y(v)); g.lineTo(w - R, y(v));
    g.strokeStyle = v === 1 ? css("--thr") : css("--line"); g.setLineDash(v === 1 ? [4, 3] : []); g.stroke();
    g.setLineDash([]); g.fillStyle = css("--muted"); g.fillText(String(v), 4, y(v) + 4);
  }
  const bw = (w - L - R) / res.length;
  const cur = state.current ? state.current.freq : null;
  res.forEach((r, i) => {
    const x = L + i * bw, v = best[i] || ymin;
    g.fillStyle = r._hit ? css("--hit") : css("--bar");
    g.fillRect(x + bw * 0.15, y(v), Math.max(1, bw * 0.7), h - B - y(v));
    if (cur !== null && Math.abs(cur - r.freq) < 1) {
      g.strokeStyle = css("--accent"); g.lineWidth = 2; g.strokeRect(x + 1, T, bw - 2, h - T - B); g.lineWidth = 1;
    }
    overviewBars.push({ x0: x, x1: x + bw, r, v });
  });
  // frequency labels, spaced so they do not overlap
  g.fillStyle = css("--muted");
  const every = Math.max(1, Math.ceil(60 / bw));
  res.forEach((r, i) => { if (i % every === 0) g.fillText(mhz(r.freq), L + i * bw, h - 8); });
}

$("overview").addEventListener("mousemove", (e) => {
  const rect = e.target.getBoundingClientRect(), x = e.clientX - rect.left;
  const b = overviewBars.find((q) => x >= q.x0 && x < q.x1);
  const tip = $("tip");
  if (!b) { tip.style.display = "none"; return; }
  const d = b.r.detections[0];
  tip.innerHTML = `<b>${mhz(b.r.freq)} MHz</b><br>` + (d ? `${modeName(b.r.preset)} : rho ${fmt(d.rho, 3)}, ${fmt(d.over, 1)} × seuil`
    : `rien (puissance moy. ${fmt(b.r.mean_dbfs)} dBFS)`) + `<br>${clock(b.r.time)} — cliquer pour surveiller`;
  tip.style.display = "block"; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px";
});
$("overview").addEventListener("mouseleave", () => { $("tip").style.display = "none"; });
$("overview").addEventListener("click", (e) => {
  const rect = e.target.getBoundingClientRect(), x = e.clientX - rect.left;
  const b = overviewBars.find((q) => x >= q.x0 && x < q.x1);
  if (b) dwell(b.r.freq);
});

function drawProfile() {
  const c = $("profile");
  const [g, w, h] = setupCanvas(c);
  const last = state && state.last;
  const L = 40, R = 8, T = 8, B = 22;
  g.fillStyle = css("--muted");
  if (!last) { g.fillText("Aucune mesure encore.", L, h / 2); $("last-title").textContent = ""; $("last-info").textContent = ""; return; }
  const p = last.plot, thr = last.threshold;
  const pt = last.plot_thr || p.map(() => thr);
  const ymax = Math.max(thr * 1.5, ...p, ...(last.plot_thr ? pt : [])) * 1.1;
  const y = (v) => T + (h - T - B) * (1 - v / ymax);
  const x = (i) => L + (w - L - R) * i / p.length;
  g.strokeStyle = css("--line");
  for (let k = 0; k <= 5; k++) {
    const t = last.plot_us * k / 5;
    g.fillText(`${t.toFixed(0)} µs`, x(p.length * k / 5) - (k === 5 ? 40 : 0), h - 6);
  }
  g.fillText(ymax.toFixed(2), 4, T + 8); g.fillText("0", 4, h - B);
  g.beginPath(); g.strokeStyle = css("--plot");
  p.forEach((v, i) => (i ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v))));
  g.stroke();
  g.beginPath(); g.setLineDash([4, 3]); g.strokeStyle = css("--thr");
  pt.forEach((v, i) => (i ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v))));
  g.stroke(); g.setLineDash([]);
  g.fillStyle = css("--thr"); g.fillText("seuil", w - R - 30, y(thr) - 4);
  $("last-title").textContent = `${mhz(last.freq)} MHz, ${modeName(last.preset)}, ${last.port}, ${clock(last.time)}`;
  const warn = [];
  if (last.adc_peak_dbfs > -1) warn.push("ADC saturé : baisser le gain");
  if (last.saturated) warn.push("profil saturé");
  if (last.bad_entries) warn.push(`${last.bad_entries} entrées illisibles`);
  $("last-info").innerHTML = `rho (replié sur ${presets[last.preset] ? presets[last.preset].symbols : "?"} symboles) le long d'une trame ; ` +
    `${last.frames} trames, ${last.ppm} ppm, gain ${fmt(last.gain, 0)} dB${last.norm ? ", normalisation par bloc" : ""}, puissance moy. ${fmt(last.mean_dbfs)} dBFS, ` +
    `ADC crête ${fmt(last.adc_peak_dbfs)} dBFS ; intégration ${fmt(last.run_s, 2)} s, lecture ${fmt(last.read_s, 2)} s, ` +
    `durée totale ${fmt(last.run_s + last.read_s, 2)} s` +
    (warn.length ? ` — <span class="warn">${warn.join(", ")}</span>` : "");
}

// ---- tables ------------------------------------------------------------------

function cell(v) { const td = document.createElement("td"); td.textContent = v; return td; }

let tablesKey = "";
const rows = new Map();
function drawTables() {
  // rebuild only when something changed, so a click on a row's button is
  // not lost to a rebuild between press and release
  const cur = state.current ? state.current.freq : null;
  const key = JSON.stringify([cur, state.current && state.current.preset, state.results.map((r) => r.time), state.events.length,
                              state.events.length ? state.events[0].time : 0]);
  if (key === tablesKey) return;
  tablesKey = key;
  // rows are kept per frequency and updated in place (their buttons stay)
  const tb = $("results").tBodies[0];
  const keep = new Set();
  for (const r of state.results) {
    const id = `${r.freq}|${r.preset}`;
    keep.add(id);
    let tr = rows.get(id);
    if (!tr) {
      tr = document.createElement("tr");
      for (let i = 0; i < 11; i++) tr.append(cell(""));
      const td = document.createElement("td");
      const b = document.createElement("button");
      b.className = "small"; b.textContent = "Surveiller"; b.type = "button";
      b.addEventListener("click", () => dwell(r.freq));
      td.append(b); tr.append(td);
      rows.set(id, tr);
    }
    const d = r.detections[0];
    tr.className = d && d.solid ? "hit" : "";
    if (cur !== null && Math.abs(cur - r.freq) < 1) tr.classList.add("current");
    let what = d ? (r.detections.length > 1 ? `${r.detections.length} rafales` : (ROLES[d.role] || "oui")) : "—";
    if (d && !r.detections.some((q) => q.solid)) what = "douteuse";
    if (r.zc) what += ` · ZC ${r.zc.count}`;
    const gr = ground(r.preset);
    const vals = [mhz(r.freq), modeName(r.preset), what, d ? fmt(d.rho, 3) : fmt(r.rho_median, 3), d ? fmt(d.over, 1) : "—",
      d && gr ? fmt(d.snr_db) : "—", d && gr ? fmt(d.sig_dbfs) : "—", gr ? fmt(r.noise_dbfs) : fmt(r.mean_dbfs),
      fmt(r.adc_peak_dbfs), d ? fmt(d.cfo_hz / 1e3, 1) : "—", clock(r.time)];
    vals.forEach((v, i) => { tr.cells[i].textContent = v; });
    tr.cells[8].className = r.adc_peak_dbfs > -1 ? "warn" : "";
    tb.append(tr);                       // moves an existing row: keeps the frequency order
  }
  for (const [id, tr] of rows) if (!keep.has(id)) { tr.remove(); rows.delete(id); }
  const eb = $("events").tBodies[0];
  eb.replaceChildren();
  for (const e of state.events) {
    const tr = document.createElement("tr");
    const gr = ground(e.preset);
    tr.append(cell(clock(e.time)), cell(mhz(e.freq)), cell(modeName(e.preset)), cell(ROLES[e.role] || "—"), cell(fmt(e.rho, 3)),
      cell(fmt(e.over, 1)), cell(gr ? fmt(e.snr_db) : "—"), cell(gr ? fmt(e.sig_dbfs) : "—"), cell(fmt(e.start_us, 1)),
      cell(e.solid ? "solide" : "douteuse"), cell(e.port));
    eb.append(tr);
  }
}

function drawStatus() {
  const s = $("status");
  const waiting = !state.error && state.start_at && state.start_at > state.now;
  const mode = state.error ? "error" : waiting ? "wait" : state.mode;
  s.className = "pill " + mode;
  s.textContent = { idle: "arrêté", sweep: "balayage", dwell: "surveillance", error: "erreur", wait: "attente" }[mode];
  $("device").textContent = `${state.serial ? "série " + state.serial + " · " : ""}${state.fpga}`;
  let text = "—", pct = 0;
  if (state.error) text = "Erreur : " + state.error;
  else if (waiting) {
    const left = state.start_at - state.now;
    const what = state.mode === "dwell" ? `de la surveillance de ${mhz(state.dwell_freq)} MHz` : "du balayage";
    text = `Début ${what} dans ${Math.ceil(left)} s (à ${clock(state.start_at)}). « Arrêter » l'annule.`;
    pct = 0;
  } else if (state.current) {
    const c = state.current;
    const el = state.now - c.since;
    const m = c.preset ? `, ${modeName(c.preset)}` : "";
    text = state.mode === "dwell" ? `Surveillance de ${mhz(c.freq)} MHz${m} (${el.toFixed(1)} s dans cette mesure)`
      : `Balayage : ${mhz(c.freq)} MHz${m}, ${c.index + 1} / ${c.count} (tour ${state.sweeps + 1}), ${el.toFixed(1)} s dans cette mesure`;
    pct = state.mode === "dwell" ? 100 : 100 * (c.index + 0.5) / c.count;
  } else if (state.dwells) text = `Arrêté ; ${state.dwells} mesure(s) faites.`;
  $("progress").textContent = text;
  $("progress-bar").style.width = pct + "%";
}

async function poll() {
  try {
    state = await api("/api/state");
  } catch (err) {
    $("progress").textContent = "Serveur injoignable : " + err.message;
    return;
  }
  if (!formLoaded) { fillForm(state.cfg); formLoaded = true; }
  form.elements.norm.disabled = !state.has_norm;
  form.elements.norm.title = state.has_norm ? "" : "absente de cette image FPGA";
  drawStatus(); drawOverview(); drawProfile(); drawTables();
}

async function init() {
  const p = await api("/api/presets");
  presets = p.presets; combos = p.combos || {}; bands = p.bands;
  const sel = form.elements.preset;
  for (const [k, v] of Object.entries(combos)) sel.add(new Option(LABELS[k] || v.label, k));
  for (const [k, v] of Object.entries(presets)) sel.add(new Option(LABELS[k] || v.label, k));
  await poll();
  setInterval(poll, 1000);
  window.addEventListener("resize", () => { if (state) { drawOverview(); drawProfile(); } });
}
init().catch((err) => msg(err.message, "err"));
