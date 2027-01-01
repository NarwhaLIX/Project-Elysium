"use strict";
/* Quick Controls (UX-7, Tab 1 inside config.js): 5 high-frequency controls (live Precision via POST api/precision,
   plus Context, KV Cache, Concurrent Slots, GPU Selection routed through server-side api/config/check & merge). */

const QC_ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const qcEsc = s => String(s ?? "").replace(/[&<>"']/g, c => QC_ESC[c]);
const QC_CTX_PRESETS = [8192, 32768, 65536, 131072], QC_SLOTS_PRESETS = [1, 2, 4, 8], QC_DEFAULT_KV = ["fp16", "int8", "fp8", "nvfp4"];

// String-literal-aware JSONC comment stripper (handles // and /* */ outside quotes without touching URLs).
function stripJsonc(text) {
  const s = String(text ?? "");
  let out = "", i = 0, n = s.length, inStr = false;
  while (i < n) {
    const ch = s[i];
    if (inStr) {
      out += ch;
      if (ch === "\\" && i + 1 < n) { out += s[i + 1]; i += 2; continue; }
      if (ch === '"') inStr = false;
      i++; continue;
    }
    if (ch === '"') { inStr = true; out += ch; i++; continue; }
    if (ch === "/" && s[i + 1] === "/") { i += 2; while (i < n && s[i] !== "\n") i++; continue; }
    if (ch === "/" && s[i + 1] === "*") { i += 2; while (i < n && !(s[i] === "*" && s[i + 1] === "/")) i++; i += 2; continue; }
    out += ch; i++;
  }
  return out.replace(/,(\s*[}\]])/g, "$1");
}

function parseJsonc(text) {
  if (!text || !String(text).trim()) return null;
  try { const v = JSON.parse(stripJsonc(text)); return v && typeof v === "object" ? v : null; }
  catch (_) { return null; }
}

const entryBase = m => String((m && m.model) || "").replace(/[/\\]+$/, "").split(/[/\\]/).pop() || "";

function resolveQuickTarget(parsed, activeModel) {
  const models = parsed && Array.isArray(parsed.models) ? parsed.models : [];
  const want = String(activeModel || "").trim().toLowerCase();
  if (!want || !models.length) return { target: "engine", entry: null };
  for (const fn of [m => String(m.alias || ""), m => String(m.model || "").replace(/[/\\]+$/, ""), entryBase, m => entryBase(m).replace(/\.[^.]+$/, "")]) {
    const hits = models.map((m, i) => [i, fn(m)]).filter(([, s]) => s && s.toLowerCase() === want);
    if (hits.length === 1) {
      const m = models[hits[0][0]];
      return { target: String(m.alias || entryBase(m) || `models[${hits[0][0]}]`), entry: m };
    }
  }
  return { target: "engine", entry: null };
}

function parseGpuList(raw, avail) {
  if (raw === "all") return avail.slice();
  if (typeof raw === "number" && Number.isInteger(raw)) return [raw];
  if (typeof raw === "string" && raw.trim()) {
    const nums = raw.split(",").map(x => Number(x.trim())).filter(n => Number.isInteger(n) && n >= 0);
    if (nums.length) return [...new Set(nums)];
  }
  return avail.length ? [avail[0]] : [0];
}

function readQuickValues(parsed, targetInfo, state) {
  const eng = (parsed && parsed.engine && typeof parsed.engine === "object") ? parsed.engine : {};
  const ent = (targetInfo && targetInfo.entry && typeof targetInfo.entry === "object") ? targetInfo.entry : null;
  const pick = k => (ent && ent[k] !== undefined) ? ent[k] : eng[k];
  const gpusMeta = (state && state.hardware_static && Array.isArray(state.hardware_static.gpus)) ? state.hardware_static.gpus : [];
  const availGpus = gpusMeta.map((g, i) => Number.isInteger(g && g.index) ? g.index : i);
  const models = (state && Array.isArray(state.models)) ? state.models : [];
  const activeName = ((state && state.engine) || {}).model || (models.find(m => m.status && m.status.value === "loaded") || {}).id || "";
  const activeRow = models.find(m => m.id === activeName) || models[0] || null;
  const kvSupported = (activeRow && activeRow.kv && Array.isArray(activeRow.kv.supported) && activeRow.kv.supported.length)
    ? activeRow.kv.supported.slice() : QC_DEFAULT_KV.slice();
  const maxContext = Number(pick("max-context")) || ((state && state.engine) || {}).max_context || 8192;
  const kv = String(pick("kv") || ((state && state.engine) || {}).kv || (activeRow && activeRow.kv && activeRow.kv.default) || kvSupported[0] || "fp16");
  const maxRunning = Number(pick("max-running")) || (((state && state.live && state.live.slots) || {}).total) || 1;
  const gpuRaw = pick("gpu"), gpus = parseGpuList(gpuRaw, availGpus), gpuMode = pick("gpu-mode") || null;
  return {
    target: targetInfo ? targetInfo.target : "engine", maxContext, kv, kvSupported, maxRunning, gpus, gpuMode,
    gpusMeta, availGpus, rawGpu: gpuRaw,
    inheritedGpuMode: !!(ent && ent["gpu-mode"] === undefined && eng["gpu-mode"] != null),
    inheritedGpuShare: !!(ent && ent["gpu-share"] === undefined && eng["gpu-share"] != null),
    hasOwnGpu: !!(ent && ent.gpu !== undefined), hasOwnShare: !!(ent ? ent["gpu-share"] != null : eng["gpu-share"] != null),
  };
}

function buildQuickChanges(next, cur, parsed) {
  let target = cur.target || "engine", note = "";
  const changes = {};
  if (next.maxContext !== cur.maxContext) changes["max-context"] = Number(next.maxContext);
  if (next.kv !== cur.kv) changes.kv = String(next.kv);
  if (next.maxRunning !== cur.maxRunning) changes["max-running"] = Number(next.maxRunning);
  const nextGpus = [...new Set((next.gpus || []).map(Number).filter(n => Number.isInteger(n) && n >= 0))];
  const gpusChanged = nextGpus.join(",") !== (cur.gpus || []).join(","), modeChanged = (next.gpuMode || null) !== (cur.gpuMode || null);
  if (gpusChanged || (nextGpus.length >= 2 && modeChanged)) {
    changes.gpu = nextGpus.length ? nextGpus.join(",") : "0";
    if (nextGpus.length <= 1) {
      if (target !== "engine" && (cur.inheritedGpuMode || cur.inheritedGpuShare)) {
        if (!cur.hasOwnGpu) { target = "engine"; note = "gpu-mode inherited from engine; applying to engine block"; }
        else note = "gpu-mode is inherited from engine; clear it in Raw Config for 1 GPU";
      }
      if ((target === "engine" || !cur.inheritedGpuMode) && cur.gpuMode != null) changes["gpu-mode"] = null;
      if (cur.hasOwnShare || (target === "engine" && (cur.inheritedGpuShare || (parsed && parsed.engine && parsed.engine["gpu-share"] != null)))) {
        changes["gpu-share"] = null;
      }
    } else {
      changes["gpu-mode"] = next.gpuMode || cur.gpuMode || "peer";
    }
  }
  return { target, changes, note };
}

if (typeof module !== "undefined") {
  module.exports = { stripJsonc, parseJsonc, resolveQuickTarget, readQuickValues, buildQuickChanges, QC_CTX_PRESETS, QC_SLOTS_PRESETS };
}

const BTQuickConfig = (typeof document === "undefined") ? null : (function () {
  const t = (k, p) => BTI18N.t(k, p);
  let draft = null, draftSig = "", busyPrec = false, precMsg = "", precBad = false, applyBusy = false, applyMsg = "", applyBad = false, lastCtx = null;

  function precisionState(M) {
    const eng = (M && M.engine) || {}, ps = (M && M.purity_summary) || {}, live = (M && M.live) || {};
    const mdl = typeof BTBar !== "undefined" && BTBar && BTBar.model ? BTBar.model() : (eng.model || "");
    const active = live.state === "reading" || live.state === "generating" || live.state === "loading" || live.queued > 0 || (((live.slots || {}).active) || 0) > 0;
    const engKnown = typeof eng.lossy === "string" && eng.lossy.trim() !== "" && (!mdl || !eng.model || mdl === eng.model);
    const engFast = engKnown ? eng.lossy.trim().split(/[,;\s]+/).includes("--lossy-fp4-prefill") : null;
    const psKnown = !!(ps && Array.isArray(ps.active_lossy_flags) && ps.purity !== "loading" && ps.purity !== "starting" && ps.purity !== "unverified");
    const psFast = psKnown ? ps.active_lossy_flags.includes("--lossy-fp4-prefill") : null;
    const knownFast = engFast !== null && psFast !== null && engFast === psFast ? engFast : null;
    const purity = String(ps.purity || "").toLowerCase();
    const flags = Array.isArray(ps.active_lossy_flags) ? ps.active_lossy_flags : [];
    return { model: mdl, fast: engFast !== null ? engFast : Boolean(psFast), knownFast, purity, flags, supported: !!eng.precision_supported, diagW4a16: !!eng.diag_w4a16_prefill, active };
  }

  function render(el, ctx) {
    lastCtx = { el, ctx };
    const M = typeof BTBar !== "undefined" && BTBar ? BTBar.snapshot() : null;
    const file = ctx.file, none = !file || file.why === "no-file", readOnly = !!file && file.why !== "";
    const parsed = !none ? parseJsonc(ctx.draft || file.text) : null;
    const activeModel = (typeof BTBar !== "undefined" && BTBar && BTBar.model()) || ((M && M.engine) || {}).model || "";
    const cur = readQuickValues(parsed, resolveQuickTarget(parsed, activeModel), M);
    const sig = `${file ? file.revision : "none"}|${cur.target}|${cur.maxContext}|${cur.kv}|${cur.maxRunning}|${cur.gpus.join(",")}|${cur.gpuMode || ""}`;
    if (!draft || draftSig !== sig) {
      draftSig = sig;
      draft = { maxContext: cur.maxContext, kv: cur.kv, maxRunning: cur.maxRunning, gpus: cur.gpus.slice(), gpuMode: cur.gpuMode || (cur.gpus.length >= 2 ? "peer" : null) };
    }
    const pr = precisionState(M), precDisabled = !pr.model || !pr.supported || pr.diagW4a16 || pr.active || pr.purity === "lossy-kv" || busyPrec;
    const precWhy = !pr.model ? t("chat.noModel") : pr.diagW4a16 ? t("quick.precDiagBlocked") : !pr.supported ? t("quick.precUnsupported")
      : pr.active ? t("models.requestRunningOrQueued") : pr.purity === "lossy-kv" ? t("purity.lossyKvTip") : "";
    const cleanOn = !pr.fast && !pr.flags.length && (pr.purity === "certified" || (pr.purity === "unverified-upstream" && pr.supported));
    const ctxOpts = [...new Set([...QC_CTX_PRESETS, cur.maxContext])].sort((a, b) => a - b);
    const ctxLabel = n => n >= 1024 ? `${Math.round(n / 1024)}K` : String(n);
    const kvOpts = [...new Set([...cur.kvSupported, cur.kv])];
    const slotOpts = [...new Set([...QC_SLOTS_PRESETS, cur.maxRunning])].sort((a, b) => a - b);
    const dis = none || readOnly ? " disabled" : "";
    const gpuChips = cur.gpusMeta.length ? cur.gpusMeta.map((g, i) => {
      const idx = Number.isInteger(g.index) ? g.index : i, on = draft.gpus.includes(idx);
      const nm = typeof shortGpu === "function" ? shortGpu(g.name) : String(g.name || `GPU ${idx}`);
      const lockOne = cur.gpusMeta.length <= 1 && on ? ' aria-disabled="true"' : "";
      return `<button type="button" class="qc-chip${on ? " on" : ""}${lockOne ? " fixed" : ""}" data-qgpu="${idx}" aria-pressed="${on}"${dis || lockOne}>GPU ${idx} · ${qcEsc(nm)}</button>`;
    }).join("") : `<span class="qc-dim">${qcEsc(t("hardware.noGpuReadings"))}</span>`;
    const gpuModes = draft.gpus.length >= 2
      ? `<div class="qc-sub"><span class="qc-dim">gpu-mode:</span>${["peer", "split"].map(md => `<button type="button" class="qc-chip sm${(draft.gpuMode || "peer") === md ? " on" : ""}" data-qgmode="${md}" aria-pressed="${(draft.gpuMode || "peer") === md}"${dis}>${md}</button>`).join("")}</div>` : "";
    const plan = buildQuickChanges(draft, cur, parsed), hasChanges = Object.keys(plan.changes).length > 0;
    const cfgHint = none ? t("cfg.noFile") : readOnly ? t(file.why === "read-only" ? "cfg.readOnly" : "cfg.remote") : hasChanges ? t("chat.cfgRestart") : "";

    const h = `<div class="qc-list">`
      + `<div class="qc-row qc-live"><div class="qc-h"><b title="${qcEsc(t("quick.precisionDesc"))}">${qcEsc(t("quick.precision"))}</b></div>`
      + `<div class="qc-ctl"><button type="button" class="qc-chip ok${cleanOn ? " on" : ""}" data-qprec="lossless" aria-pressed="${cleanOn}"${precDisabled ? " disabled" : ""}>${qcEsc(t("purity.losslessPill"))}</button>`
      + `<button type="button" class="qc-chip warn${pr.fast ? " on" : ""}" data-qprec="fast" aria-pressed="${pr.fast}"${precDisabled ? " disabled" : ""}>${qcEsc(t("purity.fastPill"))}</button></div>`
      + `${precWhy ? `<p class="qc-note">${qcEsc(precWhy)}</p>` : ""}${precMsg ? `<p class="qc-note${precBad ? " bad" : " ok"}">${qcEsc(precMsg)}</p>` : ""}</div>`
      + `<div class="qc-row${dis ? " dim" : ""}"><div class="qc-h"><b title="${qcEsc(t("quick.contextDesc"))}">${qcEsc(t("slots.context"))}</b></div>`
      + `<div class="qc-ctl">${ctxOpts.map(n => `<button type="button" class="qc-chip${draft.maxContext === n ? " on" : ""}" data-qctx="${n}" aria-pressed="${draft.maxContext === n}"${dis}>${ctxLabel(n)}</button>`).join("")}</div></div>`
      + `<div class="qc-row${dis ? " dim" : ""}"><div class="qc-h"><b title="${qcEsc(t("quick.kvDesc"))}">${qcEsc(t("topbar.factKv"))}</b></div>`
      + `<div class="qc-ctl">${kvOpts.map(k => `<button type="button" class="qc-chip${k !== "fp16" ? " kv-lossy" : ""}${draft.kv === k ? " on" : ""}" data-qkv="${qcEsc(k)}" aria-pressed="${draft.kv === k}"${dis}>${qcEsc(k)}</button>`).join("")}</div></div>`
      + `<div class="qc-row${dis ? " dim" : ""}"><div class="qc-h"><b title="${qcEsc(t("quick.slotsDesc"))}">${qcEsc(t("tabs.slots"))}</b></div>`
      + `<div class="qc-ctl">${slotOpts.map(n => `<button type="button" class="qc-chip${draft.maxRunning === n ? " on" : ""}" data-qslots="${n}" aria-pressed="${draft.maxRunning === n}"${dis}>${n}</button>`).join("")}</div></div>`
      + `<div class="qc-row${dis ? " dim" : ""}"><div class="qc-h"><b title="${qcEsc(t("quick.gpusDesc"))}">${qcEsc(t("quick.gpus"))}</b></div>`
      + `<div class="qc-ctl">${gpuChips}</div>${gpuModes}${plan.note ? `<p class="qc-note">${qcEsc(plan.note)}</p>` : ""}</div>`
      + `</div><div class="qc-foot"><span class="qc-note${applyBad ? " bad" : ""}">${qcEsc(applyMsg || cfgHint)}</span>`
      + `${!none && !readOnly ? `<button type="button" class="btn sm" data-qapply${!hasChanges || applyBusy ? ' aria-disabled="true"' : ""}>${qcEsc(t("chat.cfgApply"))}</button>` : ""}</div>`;
    if (el._h === h) return;
    const ae = typeof document !== "undefined" ? document.activeElement : null;
    const canFocus = typeof el.contains === "function" && typeof el.querySelector === "function" && ae && el.contains(ae);
    const ds = canFocus && ae.dataset ? ae.dataset : null;
    const fk = ds ? (ds.qprec ? `[data-qprec="${ds.qprec}"]` : ds.qctx ? `[data-qctx="${ds.qctx}"]` : ds.qslots ? `[data-qslots="${ds.qslots}"]`
      : ds.qgpu != null ? `[data-qgpu="${ds.qgpu}"]` : ds.qgmode ? `[data-qgmode="${ds.qgmode}"]`
      : ds.qkv && /^[\w.-]+$/.test(ds.qkv) ? `[data-qkv="${ds.qkv}"]`
      : ae.hasAttribute && ae.hasAttribute("data-qapply") ? "[data-qapply]" : "") : "";
    el._h = h;
    el.innerHTML = h;
    if (fk) { const f = el.querySelector(fk); if (f && !f.disabled && (!f.getAttribute || f.getAttribute("aria-disabled") !== "true") && typeof f.focus === "function") f.focus({ preventScroll: true }); }
  }

  async function applyPrecision(mode, el, ctx) {
    const M = typeof BTBar !== "undefined" && BTBar ? BTBar.snapshot() : null, pr = precisionState(M);
    if (!pr.model || busyPrec || (pr.knownFast !== null && (mode === "fast") === pr.knownFast)) return;
    busyPrec = true; precMsg = t("ui.loadingEllipsis"); precBad = false; render(el, ctx);
    try {
      const hdr = { "Content-Type": "application/json", ...(typeof BTChat !== "undefined" && BTChat ? BTChat.auth() : {}) };
      const r = await fetch("api/precision", { method: "POST", headers: hdr, body: JSON.stringify({ model: pr.model, mode }) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
      precMsg = t("chat.cfgApplied"); precBad = false;
    } catch (e) { precMsg = e && e.message || String(e); precBad = true; }
    finally { busyPrec = false; render(el, ctx); }
  }

  async function applyConfig(el, ctx) {
    if (applyBusy) return;
    const M = typeof BTBar !== "undefined" && BTBar ? BTBar.snapshot() : null;
    const parsed = parseJsonc(ctx.draft || (ctx.file && ctx.file.text));
    const activeModel = (typeof BTBar !== "undefined" && BTBar && BTBar.model()) || ((M && M.engine) || {}).model || "";
    const plan = buildQuickChanges(draft, readQuickValues(parsed, resolveQuickTarget(parsed, activeModel), M), parsed);
    if (!Object.keys(plan.changes).length) return;
    applyBusy = true; applyMsg = t("ui.loadingEllipsis"); applyBad = false; render(el, ctx);
    try {
      const res = await ctx.applyQuick(plan.target, plan.changes);
      if (res && res.conflict) { applyMsg = ""; applyBad = false; return; }
      applyMsg = t("cfg.saved"); applyBad = false; draftSig = "";
    } catch (e) { applyMsg = t("cfg.notSaved", { error: e && e.message || String(e) }); applyBad = true; }
    finally { applyBusy = false; if (lastCtx && lastCtx.el === el) render(el, lastCtx.ctx); }
  }

  function bind(el, getCtx) {
    el.addEventListener("click", e => {
      const b = e.target.closest("button");
      if (!b || b.disabled || b.getAttribute("aria-disabled") === "true") return;
      const ctx = getCtx();
      if (b.dataset.qprec) return applyPrecision(b.dataset.qprec, el, ctx);
      if (b.hasAttribute("data-qapply")) return applyConfig(el, ctx);
      if (!draft) return;
      if (b.dataset.qctx) draft.maxContext = Number(b.dataset.qctx);
      else if (b.dataset.qkv) draft.kv = b.dataset.qkv;
      else if (b.dataset.qslots) draft.maxRunning = Number(b.dataset.qslots);
      else if (b.dataset.qgpu != null) {
        const idx = Number(b.dataset.qgpu), has = draft.gpus.includes(idx);
        if (has && draft.gpus.length > 1) draft.gpus = draft.gpus.filter(x => x !== idx);
        else if (!has) draft.gpus = [...draft.gpus, idx].sort((a, b2) => a - b2);
        draft.gpuMode = draft.gpus.length >= 2 ? (draft.gpuMode || "peer") : null;
      } else if (b.dataset.qgmode) draft.gpuMode = b.dataset.qgmode;
      applyMsg = ""; applyBad = false; render(el, ctx);
    });
  }

  BTI18N.onChange(() => { if (lastCtx && lastCtx.el && !lastCtx.el.hidden) render(lastCtx.el, lastCtx.ctx); });
  return { render, bind, reset: () => { draft = null; draftSig = ""; precMsg = ""; applyMsg = ""; } };
})();
