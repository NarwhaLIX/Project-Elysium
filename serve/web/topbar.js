"use strict";
/* The top bar, one copy for the Console and the Requests page: wordmark, the model control, Console / Requests with the count
   of running requests, Share (a menu: Best this session, Bench) and the "..." menu. Both menus are one popover style (.pp).
   The bar reads the state object streamed from api/state/stream: BTBar.follow opens the one stream for the whole shell. Each row of the model menu loads (POST v1/load) or unloads
   (POST v1/unload) its model and puts it to sleep or wakes it (POST sleep / wake naming it); the language list is BTI18N's switcher, and Share opens the best-since-start card or Bench (bench.js, the rig fixtures) over share.js's card. */

/* ---- helpers the console and the bench card both read ---- */
const shortGpu = s => String(s || "").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
const shortCpu = s => String(s || "").replace(/\((R|TM)\)/gi, "").replace(/\s+\d+-Core Processor$/i, "")
  .replace(/\s+CPU\s+@.*$/i, "").replace(/\s+Processor$/i, "").replace(/\s+/g, " ").trim();

/* ---- prompt reads: a request that read at least MIN_READ new tokens has a read rate worth showing; the headline, the best and
   its fallback all use that rule ---- */
const MIN_READ = 512;
const readOf = x => (x.prompt_tokens || 0) - (x.reused || 0);
const realRead = x => x.prompt_ms > 0 && readOf(x) >= MIN_READ;
const readRate = x => readOf(x) / (x.prompt_ms / 1000);
// the server's best prefill; without one, the fastest real read among the listed requests
function bestRead(best, reqs) {
  if (best.prefill) return best.prefill;
  const top = reqs.filter(realRead).sort((a, b) => readRate(b) - readRate(a))[0];
  return top ? { tok_s: readRate(top), id: top.id, read_tokens: readOf(top), time: top.time, recent: true } : null;
}

/* ---- a streamed endpoint (server-sent state or logs): one connection, retried every 2 s, key in the headers, never in the URL ---- */
function stream(path, receive, status, getKey) {
  let controller = null, retry = null, stopped = false, paused = false;
  function cancel() {
    clearTimeout(retry); retry = null;
    controller?.abort(); controller = null;
  }
  async function connect() {
    cancel();
    if (stopped || paused) return;
    const own = controller = new AbortController(), key = getKey();
    let reader;
    try {
      status("connecting");
      const r = await fetch(path(), { signal: own.signal, cache: "no-store", headers: key ? { Authorization: `Bearer ${key}` } : {} });
      if (own.signal.aborted) return;
      if (r.status === 401) { status("locked"); return; }
      if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
      reader = r.body.getReader();
      const decoder = new TextDecoder(), parse = createLogParser(data => { receive(data); status("live"); });
      while (!own.signal.aborted) {
        const { value, done } = await reader.read();
        if (done) throw new Error("Connection closed");
        if (!own.signal.aborted) parse(decoder.decode(value, { stream: true }));
      }
    } catch (e) {
      if (own.signal.aborted) return;
      status("offline"); retry = setTimeout(connect, 2000);
    } finally {
      if (reader) { try { await reader.cancel(); } catch (_) {} reader.releaseLock(); }
    }
  }
  window.addEventListener("pagehide", () => { stopped = true; cancel(); });
  window.addEventListener("pageshow", () => { if (stopped) { stopped = false; connect(); } });
  // the returned function opens the stream (again); .stop() closes it until the next call
  const open = () => { paused = false; return connect(); };
  open.stop = () => { paused = true; cancel(); };
  return open;
}

const BTBar = (function () {
  const t = (k, p) => BTI18N.t(k, p);
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
  const isNum = v => typeof v === "number" && Number.isFinite(v);
  const key = () => BTLock.key();
  const ICO = {
    copy: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M10.5 5.5V4.5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v4a2 2 0 0 0 2 2h1"/><rect x="5.5" y="5.5" width="8" height="8" rx="2"/></svg>`,
    check: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7"/></svg>`,
    sleep: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M2 8.5h4.5L2 14h4.5M8.5 5H12L8.5 9H12M13 2h2l-2 2.6h2"/></svg>`,
    power: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2v5.5"/><path d="M4.6 4.2a5 5 0 1 0 6.8 0"/></svg>`,
    eye: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="1.5"/><circle cx="8.5" cy="10" r="1.5"/><path d="m4 17 5-4 4 3 3-2.5 4 3.5"/></svg>`,   // the landing page's Images icon
    film: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="6" width="13" height="12" rx="1.5"/><path d="m16 10.5 5-3v9l-5-3z"/></svg>`,   // and its Video icon
    globe: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6"/><path d="M2 8h12"/><path d="M8 2c1.9 1.8 2.6 3.8 2.6 6S9.9 12.2 8 14c-1.9-1.8-2.6-3.8-2.6-6S6.1 3.8 8 2z"/></svg>`,
    // the bar's own row of icons, one grid of 24 and one stroke
    chat: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M20.5 11.6a8 8 0 0 1-8.2 7.9c-1.3 0-2.6-.3-3.7-.8L4 20l1.4-4.1a7.6 7.6 0 0 1-1.1-4.3 8 8 0 0 1 8.1-7.6 8 8 0 0 1 8.1 7.6z"/></svg>`,
    share: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 14.5V3.8M7.8 7.8 12 3.6l4.2 4.2M4.5 12.5v6a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-6"/></svg>`,
    cog: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M10.3 5.3L10.5 2.9L13.5 2.9L13.7 5.3L15.6 6.1L17.3 4.5L19.5 6.7L17.9 8.4L18.7 10.3L21.1 10.5L21.1 13.5L18.7 13.7L17.9 15.6L19.5 17.3L17.3 19.5L15.6 17.9L13.7 18.7L13.5 21.1L10.5 21.1L10.3 18.7L8.4 17.9L6.7 19.5L4.5 17.3L6.1 15.6L5.3 13.7L2.9 13.5L2.9 10.5L5.3 10.3L6.1 8.4L4.5 6.7L6.7 4.5L8.4 6.1z"/><circle cx="12" cy="12" r="2.9"/></svg>`,
    dots: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><g fill="currentColor" stroke="none"><circle cx="5" cy="12" r="1.7"/><circle cx="12" cy="12" r="1.7"/><circle cx="19" cy="12" r="1.7"/></g></svg>`,
    restart: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M19.6 13.4a7.8 7.8 0 1 1-1.9-6.7L20 9M20 4.2V9h-4.8"/></svg>`,
    plug: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3v5M15 3v5M6 8h12v3a6 6 0 0 1-12 0V8zM12 17v4"/></svg>`,
    down: `<svg class="ic dn" viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 6.5 8 10l3.5-3.5"/></svg>`,
  };

  let top = null, page = "chat", M = null, locked = false, seen = false, lastName = "", last = "";
  let restart = 0;       // since when the config file on disk waits for a restart; 0: it does not
  let open = null, copied = false, copiedModel = null, copiedBuild = false, copyTimer = 0, modelCopyTimer = 0, buildCopyTimer = 0;
  // a load or unload in flight: one post per click, the control says so until the models list shows it took (the model loading
  // or loaded, or no longer loaded); a failed post restores the controls and the bar says so
  let pending = null, failed = null, discovered = [], discFetched = false, discLoading = false;
  let precPending = null, precErr = "";
  const ACT = () => ({ "v1/load": [t("ui.loadingEllipsis"), t("ui.loadFailed")], "v1/unload": [t("ui.unloading"), t("ui.unloadFailed")],
                       "api/models/load-discovered": [t("ui.loadingEllipsis"), t("ui.loadFailed")],
                       "sleep": [t("ui.goingToSleep"), t("ui.sleepFailed")], "wake": [t("ui.wakingUp"), t("ui.wakeFailed")] });

  function fetchDiscovered(force = false) {
    if (typeof fetch !== "function" || discLoading) return;
    discLoading = true;
    const p = fetch(force ? "api/discovered?refresh=1" : "api/discovered", { cache: "no-store", headers: key() ? { Authorization: `Bearer ${key()}` } : {} });
    if (!p || typeof p.then !== "function") { discLoading = false; return; }
    p.then(r => r && r.ok ? r.json() : null)
      .then(j => { if (j && Array.isArray(j.models)) { discovered = j.models; discFetched = true; render(); } })
      .catch(() => {}).finally(() => { discLoading = false; });
  }
  function loadDiscovered(id) {
    if (pending || typeof fetch !== "function") return;
    const path = "api/models/load-discovered", p = pending = { path, id, model: null, ok: false };
    render();
    fetch(path, { method: "POST", headers: { "Content-Type": "application/json", ...(key() ? { Authorization: `Bearer ${key()}` } : {}) },
                  body: JSON.stringify({ id }) })
      .then(async r => {
        const j = await r.json().catch(() => null);
        if (!r.ok) throw new Error((j && j.error && j.error.message) || `HTTP ${r.status}`);
        p.model = j && typeof j.model === "string" ? j.model : null;
        p.ok = true; discFetched = false;
        if (M) settle(M.models || []);
        render();
      })
      .catch(e => { if (pending === p) pending = null; failed = { path, message: e.message, until: Date.now() + 8000 }; render(); });
  }

  function rowFor(mdl) {
    return (M && Array.isArray(M.models) && mdl) ? M.models.find(m => m.id === mdl) || null : null;
  }
  function hasRowPrec(row) {
    return !!(row && (typeof row.precision_supported === "boolean" || typeof row.purity === "string" || typeof row.lossy === "string"));
  }
  function modelPuritySummary(row) {
    if (!hasRowPrec(row)) return currentPuritySummary();
    const raw = typeof row.lossy === "string" ? row.lossy.trim() : "";
    const clean = /^(none|0|false|off)$/i.test(raw);
    const flags = raw ? raw.split(/[,;\s]+/).map(s => s.trim()).filter(s => s && !/^(none|0|false|off)$/i.test(s)) : [];
    let tier = typeof row.purity === "string" && row.purity.trim() ? row.purity.trim().toLowerCase() : (flags.length ? "lossy" : clean ? "certified" : "unverified");
    if (M && M.swap && (M.swap.to === row.id || (!M.swap.to && M.swap.from === row.id)) && tier !== "lossy") tier = "loading";
    return { purity: tier, lossless_certified: clean && flags.length === 0 && tier === "certified", active_lossy_flags: flags };
  }

  function precisionInfo(ps, mdlArg) {
    const eng = (M && M.engine) || {}, mdl = mdlArg || model(), row = rowFor(mdl);
    if (hasRowPrec(row)) {
      const rps = modelPuritySummary(row);
      const raw = typeof row.lossy === "string" ? row.lossy.trim() : "";
      const rowKnown = raw !== "" && rps.purity !== "loading" && rps.purity !== "starting" && rps.purity !== "unverified";
      const isFast = rps.active_lossy_flags.includes("--lossy-fp4-prefill");
      return { isFast, knownFast: rowKnown ? isFast : null };
    }
    const engKnown = typeof eng.lossy === "string" && eng.lossy.trim() !== "" && (!mdl || !eng.model || mdl === eng.model);
    const engFast = engKnown ? eng.lossy.trim().split(/[,;\s]+/).includes("--lossy-fp4-prefill") : null;
    const psKnown = !!(ps && Array.isArray(ps.active_lossy_flags) && ps.purity !== "loading" && ps.purity !== "starting" && ps.purity !== "unverified");
    const psFast = psKnown ? ps.active_lossy_flags.includes("--lossy-fp4-prefill") : null;
    return { isFast: engFast !== null ? engFast : Boolean(psFast), knownFast: engFast !== null && psFast !== null && engFast === psFast ? engFast : null };
  }

  function setPrecision(mode, mdlArg) {
    if (precPending || typeof fetch !== "function") return;
    const mdl = mdlArg || model();
    if (!mdl) return;
    const { knownFast } = precisionInfo(currentPuritySummary(), mdl);
    if (knownFast !== null && (mode === "fast") === knownFast) { open = null; precErr = ""; render(); return; }
    precPending = mode; precErr = ""; render();
    fetch("api/precision", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...(key() ? { Authorization: `Bearer ${key()}` } : {}) },
      body: JSON.stringify({ model: mdl, mode }),
    }).then(async r => {
      if (!r.ok) throw new Error(await r.json().then(j => (j.error || {}).message, () => null) || `HTTP ${r.status}`);
      open = null;
    }).catch(e => { precErr = e && e.message || String(e); })
      .finally(() => { precPending = null; render(); });
  }

  function currentPuritySummary() {
    if (!M) return null;
    if (M.purity_summary && typeof M.purity_summary === "object") {
      return {
        purity: String(M.purity_summary.purity || "unverified").toLowerCase(),
        lossless_certified: !!M.purity_summary.lossless_certified,
        active_lossy_flags: Array.isArray(M.purity_summary.active_lossy_flags) ? M.purity_summary.active_lossy_flags.slice() : [],
      };
    }
    if (!M.engine) return null;
    const raw = M.engine.lossy;
    const text = typeof raw === "string" ? raw.trim() : "";
    const explicitClean = /^(none|0|false|off)$/i.test(text);
    const flags = text ? text.split(/[,;\s]+/).map(s => s.trim()).filter(s => s && !/^(none|0|false|off)$/i.test(s)) : [];
    const tier = typeof M.engine.purity === "string" ? M.engine.purity.trim().toLowerCase() : "";
    const purity = flags.length ? "lossy" : !explicitClean ? "unverified" : (tier || "unverified");
    return { purity, lossless_certified: explicitClean && flags.length === 0 && tier === "certified", active_lossy_flags: flags };
  }

  function control(path, id) {
    if (pending) return;
    const p = pending = { path, id, ok: false };
    render();
    fetch(path, { method: "POST", headers: { "Content-Type": "application/json", ...(key() ? { Authorization: `Bearer ${key()}` } : {}) },
                  body: JSON.stringify({ model: id }) })   // every control names its model
      .then(async r => {
        if (!r.ok) throw new Error(await r.json().then(j => j && ((j.error || {}).message || j.reason || j.status), () => null) || `HTTP ${r.status}`);
        p.ok = true;           // the next reading of the models list settles it
      })
      .catch(e => { if (pending === p) pending = null; failed = { path, message: e.message, until: Date.now() + 8000 }; render(); });
  }
  // whether the models list shows the pending action took; a post that answered ok settles at the next reading anyway
  function settle(models) {
    if (!pending) return;
    if (pending.path === "api/models/load-discovered") {
      if (!pending.ok) return;
      if (pending.model) {
        const m = models.find(x => x.id === pending.model), v = m ? m.status?.value : null;
        if (v === "loading" || v === "loaded" || v === "failed") pending = null;
      } else if (models.length > 0) pending = null;
      return;
    }
    const m = models.find(x => x.id === pending.id), v = m ? m.status.value : null;
    const took = pending.path === "v1/unload" ? v !== "loaded" : pending.path === "sleep" ? v === "loaded" && !!m.asleep
      : pending.path === "wake" ? v === "loaded" && !m.asleep : v === "loading" || (v === "loaded" && !m.asleep);
    if (took || pending.ok) pending = null;
  }

  const ICON = {
    zzz: '<svg viewBox="0 0 16 14" aria-hidden="true"><path d="M1 6.5h4.5L1 12h4.5M7.5 3.5H11L7.5 7.5H11M12.6 1h2.4l-2.4 2.8H15"/></svg>',
    ready: "",
  };
  const WORD = () => ({ loaded: t("ui.loaded"), unloaded: t("ui.load"), loading: t("ui.loading"), failed: t("ui.failed"), starting: t("ui.checking") });
  // the build beside the wordmark, from the state's build (the engine binary's, known before any model loads): the version, and
  // in a small tip under it the commit while hovered or focused, "Copied" after a click
  const verTag = () => {
    const b = M && M.build;
    if (!b || !b.version) return "";
    const text = buildText(b), copy = t("topbar.copyBuild");
    return `<button type="button" class="ver${copiedBuild ? " ok" : ""}" data-k="ver" data-act="ver" title="${esc(copy)}" aria-label="${esc(`${text}, ${copy}`)}">`
      + `v${esc(b.version)}${copiedBuild || b.commit ? `<span class="vtip" aria-hidden="true">${esc(copiedBuild ? t("topbar.copied") : b.commit)}</span>` : ""}</button>`;
  };
  const rowWord = m => m.asleep && m.status.value === "loaded" ? t("ui.asleep") : WORD()[m.status.value] || m.status.value;
  const kt = n => n >= 1048576 ? `${+(n / 1048576).toFixed(1)}M` : n >= 1024 ? `${Math.round(n / 1024)}k` : String(n);   // a context length: 32768 reads 32k, 1048576 1M

  // whether a model has a request running or waiting: its own counts with several models loaded, else the live figures, which
  // are the one loaded model's
  function rowBusy(m, live) {
    if (typeof m.running === "number") return m.running > 0 || m.queued > 0;
    return m.id === ((M && M.engine) || {}).model && (live.state === "reading" || live.state === "generating" || live.queued > 0);
  }

  // a model row's two icon buttons, each orange (on) while its state holds, its tooltip the action a click takes: power (loaded:
  // Unload, which asks for its check first; else Load) and sleep (asleep: Wake up; else Sleep, off while not loaded). While the
  // model serves, Unload and Sleep are off with the reason; while any load or control is in flight, every icon is off
  function rowView(m, v) {
    const st = m.status.value, loaded = st === "loaded", asleep = loaded && !!m.asleep;
    const pend = pending && pending.id === m.id ? pending.path : null, held = !!v.busy, busy = loaded && rowBusy(m, v.live || {});
    const why = busy ? t("models.requestRunningOrQueued") : "";
    const word = (path, label) => pend === path ? ACT()[path][0] : label;
    const power = loaded ? { act: "unrow", on: true, off: held || busy, title: why || word("v1/unload", t("topbar.unload")) }
      : { act: "rload", on: false, off: held || !(st === "unloaded" || (st === "failed" && (m.status.retryable === true || !m.status.error))),
          title: st === "loading" ? t("ui.loading") : word("v1/load", t("ui.load")) };
    // a model parked in RAM wakes through a load, which swaps it in beside the others
    const sleep = asleep ? { act: "rwake", on: true, off: held || busy, title: why || (pend === "v1/load" || pend === "wake" ? ACT().wake[0] : t("topbar.wakeModel")) }
      : { act: "rsleep", on: false, off: held || !loaded || busy, title: loaded ? why || word("sleep", t("topbar.sleepModel")) : t("topbar.sleepModel") };
    return { power, sleep };
  }

  /* what the control shows: the model's name and a status word in the same line, in every state */
  function view() {
    if (!M) return { name: lastName, word: locked ? t("ui.locked") : seen ? t("ui.offline") : t("ui.connecting"), s: locked || seen ? "offline" : "idle", off: true, models: [] };
    const live = M.live || {}, eng = M.engine || {}, models = M.models || [];
    const ld = live.state === "loading" ? live.load || {} : null, weights = ld && ld.kind !== "wake";
    const up = M.startup && M.startup.state === "starting" ? M.startup : null;
    const none = (models.length === 0 && !up) || (models.length > 0 && !models.some(m => (m.status.value === "loaded" && m.parked_mib == null) || m.status.value === "loading"));
    const busy = models.some(m => m.status.value === "loading" || m.status.value === "starting") || !!pending;
    const name = (models.find(m => m.status.value === "loading") || {}).id || eng.model || "";
    if (failed && Date.now() > failed.until) failed = null;
    let word = "", s = "", tip = "", icon = "";
    if (failed) { const f = ACT()[failed.path][1]; word = f; s = "offline"; tip = `${f}: ${failed.message}`; }
    else if (pending && (pending.path === "v1/load" || pending.path === "api/models/load-discovered")) { word = t("ui.loading"); s = "loading"; }
    else if (up) { word = t("ui.checking"); s = "loading"; tip = t("ui.checkingModelsLine", { checked: up.checked, total: up.total }); }
    else if (weights) { word = isNum(ld.percent) ? `${ld.percent}%` : t("ui.loading"); s = "loading"; }
    else if (ld) { word = t("ui.wakingUp"); s = "loading"; }
    else if (none) { if (models.some(m => m.status.value === "failed")) { word = t("ui.loadFailed"); s = "offline"; } }
    // asleep while no loaded model is awake: with several loaded the shown one may sleep beside another that serves
    else if (live.state === "asleep" && !models.some(m => m.status.value === "loaded" && !m.asleep)) { word = t("ui.asleep"); s = "idle"; icon = "zzz"; }
    else { word = t("topbar.ready"); s = "online"; icon = "ready"; }   // ready: the outline turns green (the word stays as its label)
    const refused = (M.startup && M.startup.failed) || [];
    if (refused.length) tip = refused.map(f => `${f.model}: ${f.error}`).join("\n");
    // two or more loaded (a model parked in RAM is not): the bar counts them instead of naming one
    const n = models.filter(m => m.status.value === "loaded" && m.parked_mib == null).length;
    return { name: none ? "" : n > 1 ? t("topbar.modelsLoaded", { n }) : name, word, s, tip, icon, models, live, busy, none, off: false,
             count: ((live.slots || {}).active) || 0 };
  }

  /* what the Bench panel and card show: the loaded model, the cards, the host and the engine build */
  // the build, as the tag copies it: v0.10.0 (2b6848c5cb); for the card: v0.10.0 · 2b6848c5cb (the commit when the binary names one)
  const buildText = b => `v${b.version}${b.commit ? ` (${b.commit})` : ""}`;
  const buildOf = b => b && b.version ? [`v${b.version}`, b.commit || ""].filter(Boolean).join(" \u00b7 ") : "";
  // the Share card's figures: the state's best decode and best prefill since the server started
  function shareData() {
    if (!M || !M.live) return null;
    const best = M.best || {}, dec = best.decode, pre = bestRead(best, M.requests || []);
    if (!(dec && isNum(dec.tok_s)) && !(pre && isNum(pre.tok_s))) return null;
    const r = rig();
    return { model: (M.engine || {}).model || lastName, dec: dec && isNum(dec.tok_s) ? Math.round(dec.tok_s) : null,
             pre: pre && isNum(pre.tok_s) ? Math.round(pre.tok_s) : null, gpu: r.gpu, cpu: r.cpu, build: r.build, purity: r.purity };
  }
  // ready: a model loaded and awake to run against; busy: a request reading, generating or waiting
  function rig() {
    const st = (M && M.hardware_static) || {}, hw = (M && M.hardware) || {}, live = (M && M.live) || {};
    const gpu = (st.gpus || []).map(g => shortGpu(g.name)).filter(Boolean).join(" + ");
    const ram = isNum(hw.ram_total) && hw.ram_total > 0 ? `${Math.round(hw.ram_total / 1024 ** 3)} GB RAM` : "";
    const cpu = [shortCpu(st.cpu_name), ram].filter(Boolean).join("  /  ");
    const m = M && (M.models || []).find(x => x.status.value === "loaded" && !x.asleep);
    const busy = live.state === "reading" || live.state === "generating" || live.state === "loading" || live.queued > 0 || (((live.slots || {}).active) || 0) > 0;
    return { model: m ? m.id : "", ready: !!m && live.state !== "asleep", busy, gpu, cpu, build: buildOf(M && M.build), purity: currentPuritySummary() };
  }

  /* ---- markup ---- */
  const pp = (cls, body, label, role = "menu") => `<div class="pp${cls}" role="${role}" aria-label="${esc(label)}">${body}</div>`;
  const ib = (id, b, icon) => `<button type="button" class="ib${b.on ? " on" : ""}" data-k="${b.act}:${esc(id)}" data-act="${b.act}" data-id="${esc(id)}"`
    + `${b.off ? ' aria-disabled="true"' : ""} title="${esc(b.title)}" aria-label="${esc(b.title)}">${icon}</button>`;
  function modelPop(v) {
    if (!v.models.length && !discovered.length && open !== "model") return "";
    const rows = v.models.map(m => {
      const r = rowView(m, v), tip = m.status.error || rowWord(m);
      // the facts line, short: context, cards, then an icon for each input beyond text;
      // the KV type and slots go in the row's tooltip
      const c = m.basalt || {}, ins = [...((m.architecture || {}).input_modalities || []), ...(c.video ? ["video"] : [])], f = (val, lab) => `<span><b>${esc(val)}</b>${lab ? ` ${esc(lab)}` : ""}</span>`;
      const facts = [m.context_length ? f(kt(m.context_length), "") : "",
        c.gpus ? f(String(c.gpus), t(c.gpus > 1 ? "topbar.factGpus" : "topbar.factGpu")) : "",
        ins.includes("image") || ins.includes("video") ? `<span class="mo">${ins.includes("image") ? `<i title="${esc(t("topbar.factVision"))}">${ICO.eye}</i>` : ""}${ins.includes("video") ? `<i title="${esc(t("topbar.factVideo"))}">${ICO.film}</i>` : ""}</span>` : ""].filter(Boolean).join("");
      const more = [c.kv ? `${t("topbar.factKv")} ${c.kv}` : "", c.slots ? `${c.slots} ${t("topbar.factSlots")}` : ""].filter(Boolean).join(" · ");
      const cp = copiedModel === m.id;
      // "Copied" lies over the facts line, which keeps its place, so the row does not move
      const done = cp ? `<span class="fx cp">${esc(t("topbar.copied"))}</span>` : "";
      const line = facts ? `<span class="fxw"><span class="fx${cp ? " gone" : ""}">${facts}</span>${done}</span>` : done;
      const power = ib(m.id, r.power, ICO.power);
      return `<div class="mi md" role="group" title="${esc([m.id, tip, more].filter(Boolean).join("\n"))}" aria-label="${esc(`${m.id}, ${tip}`)}">`
        + `<button type="button" class="tx${cp ? " ok" : ""}" data-k="rcopy:${esc(m.id)}" data-act="rcopy" data-id="${esc(m.id)}" title="${esc(t("topbar.copyModelTitle"))}" aria-label="${esc(`${m.id}, ${t("topbar.copyModelTitle")}`)}">`
        + `<span class="nm"><span>${esc(m.id)}</span><i class="ci">${cp ? ICO.check : ICO.copy}</i></span>${line}</button>${power}${ib(m.id, r.sleep, ICO.sleep)}</div>`;
    }).join("");
    const cfgIds = new Set(v.models.map(m => m.id));
    const readyDisc = discovered.filter(d => d.status === "ready" && !d.configured && !cfgIds.has(d.short_name) && !cfgIds.has(d.name));
    let disc = "";
    if (readyDisc.length) {
      const dRows = readyDisc.map(d => {
        const meta = [d.size_gib ? `${d.size_gib} GiB` : "", d.fit || "", d.format || ""].filter(Boolean).join(" · ");
        return `<div class="mi disc" role="group" title="${esc([d.short_name, meta, d.arch].filter(Boolean).join("\n"))}">`
          + `<button type="button" class="tx" data-k="dload:${esc(d.id)}" data-act="dload" data-id="${esc(d.id)}"${v.busy ? ' aria-disabled="true"' : ""}>`
          + `<span class="nm"><span>${esc(d.short_name)}</span></span>${meta ? `<span class="fxw"><span class="fx"><span>${esc(meta)}</span></span></span>` : ""}</button>`
          + `${ib(d.id, { act: "dload", on: false, off: !!v.busy, title: t("ui.load") }, ICO.power)}</div>`;
      }).join("");
      disc = `${rows ? '<div class="hr"></div>' : ""}<div class="lab">Discovered on This PC</div>${dRows}`;
    } else if (!rows) {
      disc = `<div class="lab">Discovered on This PC</div><div class="mi disc"><span class="tx">${discLoading ? esc(t("ui.checking")) : "No local models found"}</span></div>`;
    }
    return pp(" mdl r", rows + disc, t("topbar.models"), "dialog");
  }
  function morePop(v) {
    const can = !v.off && !v.none && !!shareData();
    const langs = Object.keys(BTI18N.names).map(c => `<button type="button" class="mi lng" role="menuitemradio" aria-checked="${c === BTI18N.lang}" data-k="l:${c}" data-lang="${c}">`
      + `<span class="tx">${esc(BTI18N.names[c])}</span>${c === BTI18N.lang ? ICO.check : ""}</button>`).join("");
    return pp(" r", `<div class="lab">${esc(t("topbar.address"))}</div><div class="fld"><span>${esc(location.host)}</span>`
      + `<button type="button" data-k="copy" data-act="copy" class="${copied ? "ok" : ""}" aria-label="${esc(t("topbar.copyAddress"))}" title="${esc(t("topbar.copyAddress"))}">${copied ? ICO.check : ICO.copy}</button></div>`
      + `<div class="hr"></div><div class="lab">${esc(t("topbar.share"))}</div>`
      + `<button type="button" class="mi" data-k="s:best" data-act="best"${can ? "" : ` disabled title="${esc(t("topbar.shareNeeds"))}"`}><span class="tx">${esc(t("topbar.bestSession"))}</span></button>`
      + `<button type="button" class="mi" data-k="s:bench" data-act="bench"><span class="tx">${esc(t("topbar.bench"))}</span></button>`
      + `<div class="hr"></div><div class="lab">${ICO.globe}<span>${esc(t("topbar.language"))}</span></div><div style="height:6px"></div>${langs}`, t("topbar.menu"));
  }
  function sharePop(v) {
    const can = !v.off && !v.none && !!shareData();
    return pp(" r sm", `<button type="button" class="mi" data-k="s:best" data-act="best"${can ? "" : ` disabled title="${esc(t("topbar.shareNeeds"))}"`}><span class="tx">${esc(t("topbar.bestSession"))}</span></button>`
      + `<button type="button" class="mi" data-k="s:bench" data-act="bench"><span class="tx">${esc(t("topbar.bench"))}</span></button>`, t("topbar.share"));
  }
  function purityPop(v, aggPs) {
    const eng = (M && M.engine) || {}, mdl = model(), row = rowFor(mdl);
    const ps = hasRowPrec(row) ? modelPuritySummary(row) : aggPs;
    const supported = typeof row?.precision_supported === "boolean" ? row.precision_supported : !!eng.precision_supported;
    const diag = typeof row?.diag_w4a16_prefill === "boolean" ? row.diag_w4a16_prefill : !!eng.diag_w4a16_prefill;
    const flags = ps.active_lossy_flags || [], { isFast, knownFast } = precisionInfo(ps, mdl);
    const reqBusy = v.busy || (mdl && rowBusy(row || { id: mdl }, v.live || {})) || !!precPending;
    const dis = !mdl || !supported || diag || reqBusy || ps.purity === "lossy-kv";
    const why = !mdl ? t("chat.noModel") : diag ? t("quick.precDiagBlocked") : !supported ? t("quick.precUnsupported")
      : reqBusy ? t("models.requestRunningOrQueued") : ps.purity === "lossy-kv" ? t("purity.lossyKvTip")
      : flags.length && !(flags.length === 1 && flags[0] === "--lossy-fp4-prefill") ? `LOSSY: ${flags.join(", ")}`
      : ps.purity === "unverified-upstream" ? t("purity.upstreamTip")
      : ps.purity === "unverified" || knownFast === null ? t("purity.unverifiedTip") : "";
    const cleanOn = !isFast && !flags.length && (ps.purity === "certified" || (ps.purity === "unverified-upstream" && supported));
    return pp(" pur r", `<div class="pur-h">${esc(t("quick.precision"))}</div><div class="pur-grid">`
      + `<button type="button" class="pur-card${cleanOn ? " on" : ""}" data-k="prec:lossless" data-act="prec" data-id="lossless" aria-pressed="${cleanOn}" title="${esc(t("purity.losslessDesc"))}"${dis ? " disabled" : ""}><b>${esc(t("purity.losslessPill"))}</b></button>`
      + `<button type="button" class="pur-card warn${isFast ? " on" : ""}" data-k="prec:fast" data-act="prec" data-id="fast" aria-pressed="${isFast}" title="${esc(t("purity.fastDesc"))}"${dis ? " disabled" : ""}><b>${esc(t("purity.fastPill"))}</b></button>`
      + `</div>${why ? `<div class="pur-meta">${esc(why)}</div>` : ""}${precErr ? `<div class="pur-err" role="alert">${esc(precErr)}</div>` : ""}`, t("quick.precision"), "dialog");
  }
  function purityBadge(v) {
    if (v.off || v.none || !M) return "";
    const ps = currentPuritySummary();
    if (!ps) return "";
    const eng = (M && M.engine) || {}, mdl = model(), row = rowFor(mdl);
    const supported = typeof row?.precision_supported === "boolean" ? row.precision_supported : !!eng.precision_supported;
    const diag = typeof row?.diag_w4a16_prefill === "boolean" ? row.diag_w4a16_prefill : !!eng.diag_w4a16_prefill;
    const flags = ps.active_lossy_flags || [], tier = ps.purity;
    let cls = "purity-badge warn", label = "UNVERIFIED PURITY", tip = t("purity.unverifiedTip");
    if (flags.length) {
      cls = "purity-badge bad";
      label = flags.length === 1 && flags[0] === "--lossy-fp4-prefill" ? t("purity.fastPill") : `LOSSY: ${flags.join(", ")}`;
      tip = `LOSSY: ${flags.join(", ")}`;
    } else if (tier === "certified") {
      cls = "purity-badge ok"; label = t("purity.losslessPill"); tip = t("purity.certifiedTip");
    } else if (tier === "unverified-upstream") {
      cls = "purity-badge neutral"; label = t("purity.upstreamPill"); tip = t("purity.upstreamTip");
    } else if (tier === "lossy-kv") {
      cls = "purity-badge warn"; label = "LOSSY KV"; tip = t("purity.lossyKvTip");
    } else if (tier === "loading" || tier === "starting") {
      cls = "purity-badge neutral"; label = t("ui.loading"); tip = t("ui.loading");
    }
    const fp4Only = flags.length === 1 && flags[0] === "--lossy-fp4-prefill";
    const { isFast, knownFast } = precisionInfo(ps, mdl);
    const canSlide = supported && !diag && !!mdl && knownFast !== null && isFast === fp4Only
      && ((flags.length === 0 && (tier === "certified" || tier === "unverified-upstream")) || fp4Only);
    const reqBusy = v.busy || (mdl && rowBusy(row || { id: mdl }, v.live || {})) || !!precPending;
    const shortLbl = fp4Only ? (label.split(" · ")[1] || label)
      : (!flags.length && tier === "certified") ? label.split(" · ")[0]
      : (!flags.length && tier === "unverified-upstream") ? label.split(" · ")[0]
      : (!flags.length && tier === "lossy-kv") ? "Lossy KV"
      : (!flags.length && tier !== "loading" && tier !== "starting") ? "Unverified" : label;
    const btn = canSlide
      ? `<button type="button" class="${cls} pur-slider${isFast ? " fast" : ""}${precPending ? " busy" : ""}" data-k="purity" data-act="prec" data-id="${isFast ? "lossless" : "fast"}" role="switch" aria-checked="${!isFast}" aria-label="${esc(isFast ? t("purity.losslessPill") : label)}" title="${esc(`${label}: ${tip}`)}"${reqBusy ? " disabled" : ""}><span class="pur-track" aria-hidden="true"><i class="pur-thumb"></i></span><span class="pur-lbl">${esc(shortLbl)}</span></button>`
      : `<button type="button" class="${cls} pur-pill" data-k="purity" data-dd="purity" role="status" aria-haspopup="dialog" aria-expanded="${open === "purity"}" aria-label="${esc(label)}" title="${esc(tip)}"><i class="pur-dot" aria-hidden="true"></i><span>${esc(shortLbl)}</span>${ICO.down}</button>`;
    return `<div class="dd purity"${open === "purity" ? " data-open" : ""}>${btn}${open === "purity" ? purityPop(v, ps) : ""}</div>`;
  }
  function markup() {
    if (locked && !M) return `<a class="brand" href="./" data-view="chat" data-k="brand"><img src="web/mark.svg" alt=""><span class="wordmark">Project Elysium</span></a>${verTag()}<span class="locked">${esc(t("ui.locked"))}</span>`;
    const v = view();
    if (v.name) lastName = v.name;
    const nm = v.name || (v.off ? lastName : "");
    const name = nm ? `<span class="mn${v.off ? " off" : ""}">${esc(nm)}</span>` : v.off ? "" : `<span class="mn off">${esc(t("topbar.selectModel"))}</span>`;
    // the status is the outline's colour; its word stands beside the name, except that asleep reads as an icon and ready only as
    // the button's label, and a load's percentage has its word there
    const word = v.icon === "zzz" ? `<span class="stx ic" role="img" aria-label="${esc(v.word)}" title="${esc(v.word)}">${ICON.zzz}</span>`
      : v.word ? `<span class="${v.icon === "ready" ? "sr" : /%$/.test(v.word) ? "stx pct" : "stx"}">${esc(v.word)}</span>${/%$/.test(v.word) ? `<span class="sr">${esc(t("ui.loading"))}</span>` : ""}` : "";
    const modelBtn = `<button type="button" class="t" data-s="${v.s || "idle"}" data-k="model" data-dd="model" aria-haspopup="dialog" aria-expanded="${open === "model"}"${v.off ? " disabled" : ""} title="${esc(v.tip || nm)}">${name}${word}${v.off ? "" : ICO.down}</button>`;
    const n = !v.off && v.count > 0 ? `<span class="cnt">${v.count}</span>` : "";
    const cur = p => p === page ? ' aria-current="page"' : "";
    // one of the bar's icons: `attrs` say what a press does, a menu of its own (`pop`) hangs under it
    const icon = (k, label, svg, attrs, cls = "") => `<button type="button" class="tb${cls}" data-k="${k}" ${attrs} title="${esc(label)}" aria-label="${esc(label)}">${svg}</button>`;
    const menu = (k, label, svg, pop) => `<div class="dd"${open === k ? " data-open" : ""}>${icon(k, label, svg, `data-dd="${k}" aria-haspopup="menu" aria-expanded="${open === k}"`)}${open === k ? pop(v) : ""}</div>`;
    const chatOpen = typeof BTChat !== "undefined" && !!BTChat && BTChat.isOpen();
    const connOpen = typeof BTConnect !== "undefined" && !!BTConnect && BTConnect.isOpen();
    const connectBtn = `<button type="button" class="tb tb-connect${connOpen ? " on" : ""}" data-k="connect" data-act="connect" aria-haspopup="dialog" aria-expanded="${connOpen}" title="${esc(t("topbar.connect"))}" aria-label="${esc(t("topbar.connect"))}">${ICO.plug}<span class="sr">${esc(t("topbar.connect"))}</span></button>`;
    const chatBtn = page === "chat" ? "" : icon("chat", t("topbar.chat"), ICO.chat, `data-act="chat" aria-expanded="${chatOpen}" aria-controls="chat"`);
    return `<a class="brand" href="./" data-view="chat" data-k="brand"><img src="web/mark.svg" alt=""><span class="wordmark">Project Elysium</span></a>${verTag()}<span class="sep"></span>`
      + `<nav class="nav" aria-label="${esc(t("topbar.pages"))}"><a href="./" data-view="chat"${cur("chat")}>${esc(t("topbar.chat"))}</a><a href="console" data-view="console"${cur("console")}>${esc(t("topbar.console"))}</a><a href="api-monitor" data-view="requests"${cur("requests")}>${esc(t("topbar.requests"))}${n}</a></nav>`
      + `<span class="grow"></span>${purityBadge(v)}<div class="dd model"${open === "model" ? " data-open" : ""}>${modelBtn}${open === "model" ? modelPop(v) : ""}</div><span class="sep"></span>`
      + `<div class="tools">${connectBtn}${chatBtn}${menu("share", t("topbar.share"), ICO.share, sharePop)}`
      + (restart ? icon("restart", t("topbar.restart"), ICO.restart, 'data-act="config" aria-haspopup="dialog"', Date.now() - restart < 500 ? " rs in" : " rs") : "")
      + `${icon("config", t("cfg.title"), ICO.cog, 'data-act="config" aria-haspopup="dialog"')}${menu("more", t("topbar.menu"), ICO.dots, morePop)}</div>`;
  }

  function shortModel(id) {
    const base = String(id || "").replace(/[/\\]+$/, "").split(/[/\\]/).pop() || String(id || "");
    return base.replace(/\.(basalt|gguf|safetensors)$/i, "").replace(/(?:-(?:TextOnly|Instruct|Chat|it|NVFP4|FP4|FP8|F8|BF16|FP16|INT8|Q\d\w*))+$/i, "") || base;
  }
  function chatModelHtml(isOpen, activeId, isStreaming) {
    if (!M) return "";
    const v = view(), cur = activeId || model(), show = !!(isOpen && !isStreaming);
    if (!cur && !v.models.length && !discovered.length) return "";
    const lbl = cur ? shortModel(cur) : t("topbar.selectModel");
    let menu = "";
    if (show) {
      const cfgIds = new Set(v.models.map(m => m.id));
      const rows = v.models.map(m => {
        const r = rowView(m, v), loaded = m.status.value === "loaded" && m.parked_mib == null, picked = m.id === cur;
        const canLoad = !loaded && !r.power.off && r.power.act === "rload";
        const c = m.basalt || {}, meta = [m.context_length ? kt(m.context_length) : "", c.gpus ? `${c.gpus} ${t(c.gpus > 1 ? "topbar.factGpus" : "topbar.factGpu")}` : "", rowWord(m)].filter(Boolean).join(" · ");
        const pBtn = `<button type="button" class="ib${r.power.on ? " on" : ""}" data-cm-act="${r.power.act}" data-id="${esc(m.id)}"${r.power.off ? ' aria-disabled="true"' : ""} title="${esc(r.power.title)}" aria-label="${esc(r.power.title)}">${ICO.power}</button>`;
        const sBtn = `<button type="button" class="ib${r.sleep.on ? " on" : ""}" data-cm-act="${r.sleep.act}" data-id="${esc(m.id)}"${r.sleep.off ? ' aria-disabled="true"' : ""} title="${esc(r.sleep.title)}" aria-label="${esc(r.sleep.title)}">${ICO.sleep}</button>`;
        const rowAttr = canLoad ? `role="menuitem" data-cm-act="rload" data-id="${esc(m.id)}"` : `role="menuitemradio" aria-checked="${picked}" data-cm-pick="${esc(m.id)}"${!loaded ? " disabled" : ""}`;
        const rowTitle = m.status?.error ? `${m.id}\n${m.status.error}` : m.id;
        return `<div class="mi md${picked ? " on" : ""}" role="group"><button type="button" class="tx" ${rowAttr} title="${esc(rowTitle)}">`
          + `<span class="nm"><span>${esc(shortModel(m.id))}</span>${picked ? ICO.check : ""}</span>${meta ? `<small>${esc(meta)}</small>` : ""}</button>${pBtn}${sBtn}</div>`;
      }).join("");
      const readyDisc = discovered.filter(d => d.status === "ready" && !d.configured && !cfgIds.has(d.short_name) && !cfgIds.has(d.name));
      const disc = readyDisc.length ? `${rows ? '<div class="hr"></div>' : ""}<div class="lab">Local Models</div>${readyDisc.map(d => {
        const meta = [d.size_gib ? `${d.size_gib} GiB` : "", d.fit || ""].filter(Boolean).join(" · ");
        return `<button type="button" class="mi" role="menuitem" data-cm-act="dload" data-id="${esc(d.id)}"${v.busy ? " disabled" : ""} title="${esc(d.short_name || d.name)}">`
          + `<span class="tx"><b>${esc(shortModel(d.short_name || d.name))}</b>${meta ? `<small>${esc(meta)}</small>` : ""}</span><i class="ic-wrap">${ICO.power}</i></button>`;
      }).join("")}` : "";
      const errH = failed ? `<div class="prec-err" role="alert">${esc(ACT()[failed.path][1])}: ${esc(failed.message)}</div>` : "";
      menu = `<div class="pp mdl-pop" role="menu" aria-label="${esc(t("topbar.models"))}">${rows || ""}${disc || (!rows ? `<div class="prec-note">${esc(t("chat.noModel"))}</div>` : "")}${errH}</div>`;
    }
    const loadMark = v.s === "loading" ? '<i class="load-wheel sm" aria-hidden="true"></i>' : '<i class="mdot" aria-hidden="true"></i>';
    const pctTag = v.s === "loading" && /%$/.test(v.word) ? `<em class="mdl-pct">${esc(v.word)}</em>` : "";
    return `<button type="button" class="mdl-btn" data-cm-tog data-s="${v.s || "idle"}" aria-haspopup="menu" aria-expanded="${show}" title="${esc(v.tip || cur || t("topbar.selectModel"))}"${isStreaming ? " disabled" : ""}>`
      + `${loadMark}<span>${esc(lbl)}</span>${pctTag}<i class="chev" aria-hidden="true"></i></button>${menu}`;
  }
  function chatModelAct(a, id) {
    if (a === "dload") { loadDiscovered(id); return; }
    if (a === "unrow" || a === "rload" || a === "rsleep" || a === "rwake") {
      const m = M && (M.models || []).find(x => x.id === id);
      if (m) control(a === "unrow" ? "v1/unload" : a === "rload" || m.parked_mib != null ? "v1/load" : a === "rsleep" ? "sleep" : "wake", id);
    }
  }
  function precisionState(mdlArg) {
    if (!M) return null;
    const v = view(), mdl = mdlArg || model(), row = rowFor(mdl);
    const ps = hasRowPrec(row) ? modelPuritySummary(row) : currentPuritySummary();
    if (v.off || v.none || !ps) return null;
    const eng = M.engine || {}, { isFast, knownFast } = precisionInfo(ps, mdl);
    const supported = typeof row?.precision_supported === "boolean" ? row.precision_supported : !!eng.precision_supported;
    const diag = typeof row?.diag_w4a16_prefill === "boolean" ? row.diag_w4a16_prefill : !!eng.diag_w4a16_prefill;
    const reqBusy = v.busy || (mdl && rowBusy(row || { id: mdl }, v.live || {})) || !!precPending;
    return { ps, mdl, isFast, knownFast, supported, diag, reqBusy, pending: precPending, err: precErr };
  }
  function render() {
    if (!top) return;
    const h = markup();
    if (h !== last) {
      last = h;
      const was = document.activeElement && top.contains(document.activeElement) ? document.activeElement.dataset.k : null;
      top.innerHTML = h;
      if (was) { const el = top.querySelector(`[data-k="${CSS.escape(was)}"]`); if (el && !el.disabled) el.focus(); }
    }
    if (typeof BTChat !== "undefined" && BTChat && BTChat.sync) BTChat.sync();
    if (typeof BTConfig !== "undefined" && BTConfig && BTConfig.sync) BTConfig.sync();
  }
  function closeAll() { if (open) { if (open === "purity") precErr = ""; open = null; render(); } }

  function copyText(text) {
    return (async () => {
      try { if (navigator.clipboard && isSecureContext) { await navigator.clipboard.writeText(text); return true; } } catch (_) { /* below */ }
      const ta = document.createElement("textarea"); ta.value = text; ta.style.cssText = "position:fixed;opacity:0"; document.body.append(ta); ta.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
      ta.remove();
      return ok;
    })();
  }

  function onClick(e) {
    const el = e.target.closest("[data-dd],[data-lang],[data-act]");
    if (!el) { if (!e.target.closest(".pp")) closeAll(); return; }
    if (el.getAttribute("aria-disabled") === "true" || el.disabled) return;
    if (el.dataset.dd) { if (open === "purity" && el.dataset.dd === "purity") precErr = ""; open = open === el.dataset.dd ? null : el.dataset.dd; if (open === "model") fetchDiscovered(false); render(); if (open) { const f = top.querySelector(".pp [aria-checked=true]:not(:disabled), .pp button.mi:not(:disabled), .pp .ib:not([aria-disabled])"); if (f) f.focus(); } return; }
    // a language pick closes the menu like any other pick; the switch then redraws the console in place
    if (el.dataset.lang) { open = null; BTI18N.setLang(el.dataset.lang); render(); return; }
    const a = el.dataset.act, id = el.dataset.id;
    // a row's icon: the menu closes and the post goes (an unload is undone by loading again, so it does not ask)
    if (a === "unrow" || a === "rload" || a === "rsleep" || a === "rwake") {
      const m = M && (M.models || []).find(x => x.id === id);
      open = null; render();
      if (m) control(a === "unrow" ? "v1/unload" : a === "rload" || m.parked_mib != null ? "v1/load" : a === "rsleep" ? "sleep" : "wake", id);
    }
    else if (a === "dload") { open = null; render(); loadDiscovered(id); }
    else if (a === "copy") {
      copyText(location.host).then(ok => { if (!ok) return; copied = true; render(); clearTimeout(copyTimer); copyTimer = setTimeout(() => { copied = false; render(); }, 1500); });
    }
    else if (a === "rcopy") {
      copyText(id).then(ok => { if (!ok) return; copiedModel = id; render(); clearTimeout(modelCopyTimer); modelCopyTimer = setTimeout(() => { copiedModel = null; render(); }, 1500); });
    }
    else if (a === "ver") {
      const b = M && M.build;
      if (b && b.version) copyText(buildText(b)).then(ok => { if (!ok) return; copiedBuild = true; render(); clearTimeout(buildCopyTimer); buildCopyTimer = setTimeout(() => { copiedBuild = false; render(); }, 1500); });
    }
    else if (a === "connect") { open = null; render(); if (typeof BTConnect !== "undefined" && BTConnect) BTConnect.toggle(); }
    else if (a === "prec") { setPrecision(id); }
    else if (a === "chat") { open = null; render(); if (typeof BTChat !== "undefined" && BTChat) BTChat.toggle(); }
    else if (a === "config") { open = null; render(); if (typeof BTConfig !== "undefined" && BTConfig) BTConfig.open(); }
    else if (a === "best") { const d = shareData(); if (d && typeof BTShare !== "undefined" && BTShare) { open = null; render(); BTShare.open(d); } }
    else if (a === "bench") { open = null; render(); if (typeof BTBench !== "undefined" && BTBench) BTBench.open(rig); }
  }
  function onKey(e) {
    if (e.key === "Escape") { if (open) { const k = open; closeAll(); const b = top.querySelector(`[data-dd="${k}"], [data-k="${k}"]`); if (b) b.focus(); } return; }
    if ((e.key === "ArrowDown" || e.key === "ArrowUp") && open) {
      // the menu's items and the model rows' icons, in order; an icon that can't act keeps its place so its reason is read
      const items = [...top.querySelectorAll(".pp button.mi:not(:disabled), .pp .mi.md button.tx, .pp .ib, .pp.pur .pur-card:not(:disabled)")], i = items.indexOf(document.activeElement);
      if (!items.length) return;
      e.preventDefault();
      items[(i + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length].focus();
    }
  }

  function init(el, which) {
    top = el; page = which;
    el.addEventListener("click", onClick);
  // the path was taken at dispatch: a click on a row the bar then redrew still counts as inside
    document.addEventListener("click", e => { if (!e.composedPath().includes(top)) closeAll(); });
    document.addEventListener("keydown", onKey);
    render();
  }
  // the state object, as streamed; null when the server is offline or locked
  function update(state, isLocked) {
    M = state; locked = !!isLocked; seen = true;
    restart = M && M.config_restart ? restart || Date.now() : 0;
    if (M) { settle(M.models || []); if (!(M.models || []).length && !discFetched) fetchDiscovered(false); }
    render();
  }
  // the page the bar marks as current (the shell calls it on every switch)
  function setPage(which) { if (which === page) return; page = which; render(); }
  // a language switch: the bar redraws from its state (an open menu in place, the focused item keeping focus)
  BTI18N.onChange(() => { last = ""; render(); });
  // the one state stream for every view: the bar takes each state, then onState(data) hands it to the view on screen (null when
  // the server is locked or offline). Opens it; the returned function opens it again, e.g. once a key is accepted.
  function follow(onState) {
    const connect = stream(() => "api/state/stream", data => { BTLock.hide(); update(data); if (onState) onState(data); },
      s => { if (s === "locked" || s === "offline") { if (s === "locked") BTLock.show(!!key()); else BTLock.hide(); update(null, s === "locked"); if (onState) onState(null); } }, key);
    connect();
    return connect;
  }
  // the model the chat talks to: awake non-parked loaded, then asleep non-parked loaded, else engine.model if not failed
  function model() {
    if (!M) return "";
    const ms = M.models || [];
    const awake = ms.find(x => x.status?.value === "loaded" && x.parked_mib == null && !x.asleep);
    if (awake) return awake.id;
    const asleep = ms.find(x => x.status?.value === "loaded" && x.parked_mib == null);
    if (asleep) return asleep.id;
    const em = (M.engine || {}).model || "";
    if (!em) return "";
    return (ms.length === 0 || (ms.length === 1 && ms[0].id === em && ms[0].status?.value === "unloaded")) ? em : "";
  }
  return { init, update, setPage, rig, follow, control, model, setPrecision, clearPrecErr: () => { precErr = ""; }, precisionState, chatModelHtml, chatModelOpen: () => fetchDiscovered(false), chatModelAct, snapshot: () => M, copy: copyText, refresh: () => render(), settle, rowView, state: () => ({ pending, failed: failed && { ...failed, text: `${ACT()[failed.path][1]}: ${failed.message}` } }) };
})();
