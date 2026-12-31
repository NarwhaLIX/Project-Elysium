"use strict";
/* UX-4..7 web module unit tests: connect.js, share.js, bench.js, topbar.js, quick-config.js, elysium.css. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webDir = path.join(__dirname, "../web");
const web = f => fs.readFileSync(path.join(webDir, f), "utf8");

const conn = require("../web/connect.js");
const share = require("../web/share.js");
const bench = require("../web/bench.js");
const quick = require("../web/quick-config.js");

// ---- 1. connect.js: zero key leak, XSS & PowerShell 5.1 5-quote escaping, endpoints, Verify protocol ----
{
  const epRoot = conn.resolveEndpoints({ origin: "http://127.0.0.1:8080", pathname: "/" }, "");
  assert.deepEqual(epRoot, { basePath: "", apiRoot: "http://127.0.0.1:8080", fetchBase: "" });
  const epSub = conn.resolveEndpoints({ origin: "https://box.lan", pathname: "/llm/console/" }, "");
  assert.deepEqual(epSub, { basePath: "/llm", apiRoot: "https://box.lan/llm", fetchBase: "/llm" });
  const epMon = conn.resolveEndpoints({ origin: "https://box.lan", pathname: "/llm/api-monitor/" }, "");
  assert.deepEqual(epMon, { basePath: "/llm", apiRoot: "https://box.lan/llm", fetchBase: "/llm" });
  const epSplit = conn.resolveEndpoints({ origin: "http://127.0.0.1:9001", pathname: "/console/" }, "http://127.0.0.1:8080/");
  assert.deepEqual(epSplit, { basePath: "", apiRoot: "http://127.0.0.1:8080", fetchBase: "http://127.0.0.1:8080" });

  // Adversarial model name with HTML, command substitution, ASCII quotes, backticks, AND all 4 PowerShell curly quotes
  const adv = '<img onerror=1>$(id)"\'`\u2018\u2019\u201a\u201b';
  const pw = conn.quotePwsh(adv);
  assert.ok(pw.startsWith("'") && pw.endsWith("'"));
  for (const q of ["'", "\u2018", "\u2019", "\u201a", "\u201b"]) {
    assert.ok(pw.slice(1, -1).includes(q + q), `PowerShell quote ${q.codePointAt(0)} must be doubled`);
  }
  assert.ok(!conn.connEsc(adv).includes("<img"), "HTML must be escaped");
  assert.ok(conn.quoteBash("a'b").includes("'\\''"), "Bash single quote escaped");

  // Snippets: NO /v1 on ANTHROPIC_BASE_URL, CLAUDE_CODE_SIMPLE=1 iff ctx <= 40960, Codex uses OPENAI_API_KEY
  const s32 = conn.buildSnippets({ apiRoot: "http://127.0.0.1:8080", model: adv, ctx: 32768, apiKeyNeeded: true, shell: "pwsh" });
  assert.ok(s32.claude.code.includes("$env:ANTHROPIC_BASE_URL = 'http://127.0.0.1:8080'"));
  assert.ok(!s32.claude.code.includes("/v1'"), "ANTHROPIC_BASE_URL must omit /v1");
  assert.ok(s32.claude.code.includes("<YOUR_API_KEY>"));
  assert.ok(s32.claude.code.includes("CLAUDE_CODE_SIMPLE"));
  assert.ok(s32.codex.code.includes('env_key = "OPENAI_API_KEY"'));
  assert.ok(s32.codex.code.includes('wire_api = "responses"'));
  assert.ok(s32.codex.code.includes('base_url = "http://127.0.0.1:8080/v1"'));
  assert.doesNotThrow(() => JSON.parse(s32.opencode.code), "opencode.json must remain valid JSON on adversarial model");

  const s64 = conn.buildSnippets({ apiRoot: "http://127.0.0.1:8080", model: "qwen", ctx: 65536, apiKeyNeeded: false, shell: "bash" });
  assert.ok(!s64.claude.code.includes("CLAUDE_CODE_SIMPLE"), "CLAUDE_CODE_SIMPLE omitted when ctx > 40960");
  assert.ok(s64.claude.code.includes("'basalt-local'"));
  assert.equal(s64.claude.cli, "basalt connect claude --exec");
  assert.equal(s64.codex.cli, "basalt connect codex --exec");
  // P2-26: non-default port / host passes quoted --url in CLI one-liners
  const s9090 = conn.buildSnippets({ apiRoot: "http://127.0.0.1:9090", model: "qwen", ctx: 65536, apiKeyNeeded: false, shell: "bash" });
  assert.equal(s9090.claude.cli, "basalt connect claude --url 'http://127.0.0.1:9090' --exec");
  assert.equal(s9090.codex.cli, "basalt connect codex --url 'http://127.0.0.1:9090' --exec");

  // Verify requests: protocol-native headers & disabled thinking across all 3 protocols
  const vClaude = conn.buildVerifyRequest("claude", "/llm", "qwen", "sk-secret-raw");
  assert.equal(vClaude.url, "/llm/v1/messages");
  assert.equal(vClaude.headers["anthropic-version"], "2023-06-01");
  assert.equal(vClaude.headers.Authorization, "Bearer sk-secret-raw");
  assert.deepEqual(vClaude.body.thinking, { type: "disabled" });
  const vCodex = conn.buildVerifyRequest("codex", "", "qwen", "");
  assert.equal(vCodex.url, "/v1/responses");
  assert.deepEqual(vCodex.body.reasoning, { effort: "none" });
  const vOai = conn.buildVerifyRequest("openai", "", "qwen", "");
  assert.equal(vOai.url, "/v1/chat/completions");
  assert.equal(vOai.body.reasoning_effort, "none");

  // Full DOM check: BTConnect.open() NEVER interpolates raw BTLock.key() into DOM!
  const SECRET = "SUPER_SECRET_RAW_KEY_999";
  const appended = [];
  const makeElem = () => {
    const ls = {};
    return { className: "", innerHTML: "", addEventListener(k, f) { (ls[k] ||= []).push(f); },
             dispatch(k, e) { for (const f of ls[k] || []) f(e); }, querySelector: () => ({ focus() {} }), remove() {} };
  };
  const doc = { activeElement: null, body: { append(x) { appended.push(x); } }, createElement: makeElem, addEventListener() {}, removeEventListener() {}, contains: () => false };
  const enc = new TextEncoder();
  const makeSseResp = frames => {
    let i = 0;
    return { ok: true, status: 200, headers: { get: k => k.toLowerCase() === "content-type" ? "text/event-stream" : "" },
             body: { getReader: () => ({ read: async () => i < frames.length ? { value: enc.encode(frames[i++]), done: false } : { value: undefined, done: true } }) } };
  };
  let nextResp = null;
  const ctx = {
    document: doc, location: { origin: "http://127.0.0.1:8080", pathname: "/console/" },
    window: {}, navigator: { platform: "Win32" }, console, TextDecoder, AbortController,
    performance: { now: () => 100 }, setTimeout: () => 1, clearTimeout() {}, BTLock: { key: () => SECRET },
    BTBar: { snapshot: () => ({ engine: { model: adv, max_context: 32768 }, models: [{ id: adv, status: { value: "loaded" } }] }), model: () => adv, refresh() {}, copy: async () => true },
    BTI18N: { t: k => k, onChange() {} },
    fetch: async url => url.endsWith("/health") ? { ok: true, json: async () => ({ api_key: true }) } : nextResp,
  };
  vm.runInNewContext(web("connect.js") + "\nglobalThis.BTConnect = BTConnect;", ctx);
  ctx.BTConnect.open("claude");
  assert.ok(!appended[0].innerHTML.includes(SECRET) && appended[0].innerHTML.includes("&lt;YOUR_API_KEY&gt;") && !appended[0].innerHTML.includes("<img onerror"));

  // Codex SSE Verify: response.output_text.delta + response.completed MUST NOT double-extract "pongpong" -> PASS!
  assert.equal(conn.extractVerifyText("codex", { type: "response.output_text.delta", delta: "po" }, true), "po");
  assert.equal(conn.extractVerifyText("codex", { type: "response.completed", response: { output: [{ content: [{ text: "pong" }] }] } }, true), "");
  assert.equal(conn.extractVerifyText("codex", { output: [{ content: [{ text: "pong" }] }] }, false), "pong");
  assert.equal(conn.extractVerifyError({ type: "error", error: { message: "bad" } }), "bad");
  assert.equal(conn.extractVerifyError({ type: "response.failed", response: { error: { message: "boom" } } }), "boom");
  assert.equal(conn.extractVerifyError({ error: { message: "oai-err" } }), "oai-err");

  (async () => {
    ctx.BTConnect.open("codex");
    nextResp = makeSseResp([
      'data: {"type":"response.in_progress","response":{"output":[]}}\n\n',
      'data: {"type":"response.output_text.delta","delta":"po"}\n\n',
      'data: {"type":"response.output_text.delta","delta":"ng"}\n\n',
      'data: {"type":"response.completed","response":{"output":[{"content":[{"text":"pong"}]}]}}\n\n',
    ]);
    const flush = async () => { for (let i = 0; i < 6; i++) await new Promise(r => setImmediate(r)); };
    const clickVerify = () => appended.at(-1).dispatch("click", { target: { closest: () => ({ dataset: {}, getAttribute: () => null, hasAttribute: k => k === "data-verify" }) } });
    clickVerify();
    await flush();
    assert.ok(appended.at(-1).innerHTML.includes("PASS ·"), `Codex SSE verify must report PASS: ${appended.at(-1).innerHTML}`);
    nextResp = makeSseResp(['data: {"type":"response.failed","response":{"error":{"message":"engine died"}}}\n\n']);
    clickVerify();
    await flush();
    assert.ok(appended.at(-1).innerHTML.includes("FAIL · engine died"), appended.at(-1).innerHTML);

    // Quick Controls merge-conflict resolution preserves { target, changes } across "Keep theirs" click
    const posts = [];
    const mkNode = () => {
      const ls = {}, cls = new Set();
      return {
        className: "", hidden: false, innerHTML: "", value: "", selectionStart: 0, selectionEnd: 0,
        style: { setProperty() {} }, dataset: {}, scrollTop: 0, clientHeight: 100, offsetTop: 0,
        classList: { add: c => cls.add(c), remove: c => cls.delete(c), toggle: (c, f) => f ? cls.add(c) : cls.delete(c), contains: c => cls.has(c) },
        setAttribute() {}, getAttribute: () => null, focus() {}, setSelectionRange() {},
        addEventListener(k, f) { (ls[k] ||= []).push(f); }, dispatch(k, e) { for (const f of ls[k] || []) f(e); },
        querySelector(sel) { return this._sub && this._sub[sel] || null; },
      };
    };
    const pane = mkNode(), hostNode = mkNode(); hostNode.firstElementChild = pane;
    pane._sub = Object.fromEntries([".ceh", ".qcp", ".cec", ".cel", ".cem", ".cst", ".csv", "textarea"].map(k => [k, mkNode()]));
    let quickCb = null;
    const cfgCtx = {
      document: { body: { classList: { add() {}, remove() {}, contains: () => false }, append() {} }, createElement: () => hostNode, getElementById: () => null, querySelector: () => null, querySelectorAll: () => [], addEventListener() {}, activeElement: null, hidden: false },
      window: {}, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {}, innerWidth: 1400,
      setInterval: () => 1, clearInterval() {}, setTimeout: () => 1, clearTimeout() {}, console,
      BTI18N: { t: k => k, onChange() {} }, BTChat: { auth: () => ({}), isOpen: () => false, card: () => null, toggle() {}, focus() {} },
      BTQuickConfig: { bind(_el, getCtx) { quickCb = getCtx; }, render() {}, reset() {} },
      fetch: async (url, opts) => {
        const body = JSON.parse(opts.body); posts.push({ url, body });
        if (url === "api/config/read") return { ok: true, json: async () => ({ file: "b.json", text: '{\n  "engine": {"max-context": 8192}\n}', revision: "r1", why: "", keys: { server: [], engine: [], entry: [] } }) };
        if (url === "api/config/merge" && (!body.picks || !body.picks.length)) return { ok: true, json: async () => ({ revision: "r1", rows: [["-", "a"], ["+", "b"], ["?", "0"]] }) };
        if (url === "api/config/merge") return { ok: true, json: async () => ({ base: body.base, revision: "r1", text: '{\n  "engine": {"max-context": 32768}\n}' }) };
        return { ok: true, json: async () => ({}) };
      },
    };
    vm.runInNewContext(web("config.js") + "\nglobalThis.BTConfig = BTConfig;", cfgCtx);
    cfgCtx.BTConfig.open();
    await flush();
    pane._sub.textarea.value = '{\n  "engine": {"max-context": 16384}\n}';
    pane._sub.textarea.dispatch("input", { isComposing: false });
    const res = await quickCb().applyQuick("engine", { "max-context": 32768 });
    assert.equal(res && res.conflict, true);
    assert.ok(!posts.some(p => p.url === "api/config/save"), "conflict must NOT call save");
    pane.dispatch("click", { target: { closest: () => ({ dataset: { a: "theirs" }, getAttribute: () => null }) } });
    await flush();
    const merges = posts.filter(p => p.url === "api/config/merge");
    assert.equal(merges.length, 2);
    assert.deepEqual(JSON.parse(JSON.stringify([merges[1].body.picks, merges[1].body.target, merges[1].body.changes])), [["file"], "engine", { "max-context": 32768 }]);
    console.log("Web UX async tests: passed");
  })().catch(e => { console.error(e); process.exit(1); });
}

// ---- 2. share.js & bench.js: PNG purity stamp on BOTH drawBest and drawBench + fail-closed legacy ----
{
  const makeCanvas = () => {
    const texts = [];
    const ctx2d = {
      fillStyle: "", strokeStyle: "", lineWidth: 1, lineCap: "", font: "", textBaseline: "", textAlign: "",
      scale() {}, fillRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, quadraticCurveTo() {}, closePath() {},
      stroke() {}, fill() {}, save() {}, restore() {}, drawImage() {},
      measureText: s => ({ width: String(s).length * 9 }),
      fillText(s) { texts.push(String(s)); },
    };
    return { width: 0, height: 0, getContext: () => ctx2d, texts };
  };
  const cases = [
    [{ purity: "certified", lossless_certified: true, active_lossy_flags: [] }, "LOSSLESS \u00b7 OZAKI-S3"],
    [{ purity: "lossy", lossless_certified: false, active_lossy_flags: ["--lossy-fp4-prefill"] }, "LOSSY: --lossy-fp4-prefill"],
    [{ purity: "lossy-kv", lossless_certified: false, active_lossy_flags: [] }, "LOSSY KV"],
    [{ purity: "unverified-upstream", lossless_certified: false, active_lossy_flags: [] }, "EXACT DEFAULTS \u00b7 UNVERIFIED ARCH"],
    [null, "UNVERIFIED PURITY"],
    [undefined, "UNVERIFIED PURITY"],
  ];
  for (const [purity, want] of cases) {
    const c1 = makeCanvas();
    share.drawBest(c1, { model: "M", dec: 100, pre: 2000, gpu: "RTX 5090", cpu: "CPU", date: "1 Jan 2026", purity });
    assert.ok(c1.texts.includes(want), `drawBest missing ${want}: ${JSON.stringify(c1.texts)}`);
    const c2 = makeCanvas();
    share.drawBench(c2, { model: "M", gpu: "RTX 5090", date: "1 Jan 2026", purity, bench: { rows: { conv: { tps: 90 } } } });
    assert.ok(c2.texts.includes(want), `drawBench missing ${want}: ${JSON.stringify(c2.texts)}`);
  }
  // bench.js worstPurity merges start/end conservatively
  const w = bench.worstPurity(
    { purity: "certified", lossless_certified: true, active_lossy_flags: [] },
    { purity: "lossy", lossless_certified: false, active_lossy_flags: ["--lossy-fp4-prefill"] },
  );
  assert.deepEqual(w, { purity: "lossy", lossless_certified: false, active_lossy_flags: ["--lossy-fp4-prefill"] });
  assert.equal(bench.worstPurity(null, null), null);

  // P2-03: share.fitText edge cases (empty, <=0, fits, surrogate emoji truncation, tiny maxW) + LTR & long clamping
  const mockX = { measureText: s => ({ width: Array.from(String(s)).length * 10 }) };
  assert.equal(share.fitText(mockX, "", 100), "");
  assert.equal(share.fitText(mockX, "abc", 0), "");
  assert.equal(share.fitText(mockX, "abc", 5), "");
  assert.equal(share.fitText(mockX, "abc", 30), "abc");
  assert.equal(share.fitText(mockX, "🚀🔥✨🌟", 30), "🚀🔥\u2026");
  const cLong = makeCanvas();
  share.drawBest(cLong, {
    model: "M".repeat(200), dec: 100, pre: 2000, gpu: "G".repeat(200), cpu: "C".repeat(200),
    date: "1 Jan 2026", build: "B".repeat(200),
    purity: { purity: "lossy", lossless_certified: false, active_lossy_flags: ["--flag-" + "x".repeat(160)] },
  });
  assert.equal(cLong.getContext("2d").direction, "ltr");
  assert.ok(cLong.texts.some(s => s.startsWith("M") && s.endsWith("\u2026")));
  assert.ok(cLong.texts.some(s => s.startsWith("LOSSY:") && s.endsWith("\u2026")));
}

// ---- 3. topbar.js: PS5-03 co-resident purity_summary badge + .brand data-view="chat" + Connect button ----
{
  const enCtx = { window: {} };
  vm.runInNewContext(web("i18n-en.js"), enCtx);
  const en = enCtx.window.BASALT_LOCALES.en;
  const bar = { innerHTML: "", addEventListener() {}, contains: () => false };
  const ctx = {
    document: { addEventListener() {}, activeElement: null },
    window: { addEventListener() {} }, location: { host: "127.0.0.1:8080" },
    CSS: { escape: x => x }, BTLock: { key: () => "" }, console,
    BTI18N: { t: k => en.strings[k] || k, names: { en: "English" }, lang: "en", onChange() {} },
  };
  vm.runInNewContext(web("topbar.js") + "\nglobalThis.BTBar = BTBar;", ctx);
  ctx.BTBar.init(bar, "chat");
  // Locked screen brand link uses data-view="chat"
  ctx.BTBar.update(null, true);
  assert.ok(bar.innerHTML.includes('class="brand" href="./" data-view="chat"'), "locked brand uses data-view=chat");

  // PS5-03: M.engine alone is certified, but M.purity_summary reports co-resident lossy flag -> MUST show LOSSY!
  ctx.BTBar.update({
    live: { state: "idle", slots: {} },
    engine: { model: "A", lossy: "none", purity: "certified", precision_supported: true },
    models: [{ id: "A", status: { value: "loaded" } }],
    purity_summary: { purity: "lossy", lossless_certified: false, active_lossy_flags: ["--script-filter"] },
  });
  assert.ok(bar.innerHTML.includes("LOSSY: --script-filter"), bar.innerHTML);
  assert.ok(bar.innerHTML.includes('class="brand" href="./" data-view="chat"'));
  assert.ok(bar.innerHTML.includes('data-act="connect"'));
  assert.ok(!bar.innerHTML.includes('data-act="chat"'), "chat drawer button hidden on chat view");

  // Certified -> emerald Lossless · Ozaki-S3; upstream -> slate Exact Defaults · Unverified Arch
  ctx.BTBar.update({
    live: { state: "idle", slots: {} },
    engine: { model: "A", lossy: "none", purity: "certified", precision_supported: true },
    models: [{ id: "A", status: { value: "loaded" } }],
    purity_summary: { purity: "certified", lossless_certified: true, active_lossy_flags: [] },
  });
  assert.ok(bar.innerHTML.includes("purity-badge ok") && bar.innerHTML.includes("Lossless · Ozaki-S3"));
  ctx.BTBar.update({
    live: { state: "idle", slots: {} },
    engine: { model: "A", lossy: "none", purity: "unverified-upstream", precision_supported: false },
    models: [{ id: "A", status: { value: "loaded" } }],
    purity_summary: { purity: "unverified-upstream", lossless_certified: false, active_lossy_flags: [] },
  });
  assert.ok(bar.innerHTML.includes("purity-badge neutral") && bar.innerHTML.includes("Exact Defaults · Unverified Arch"));

  ctx.BTBar.setPage("console");
  assert.ok(bar.innerHTML.includes('data-act="chat"'), "chat drawer button shown on console view");

  // P2-25 & P2-27: topbar dropdown uses non-forcing api/discovered; single-model idempotent precision fires 0 POSTs;
  // co-resident split-brain delegates safely to backend without locking out!
  let clickFn = null;
  const fetches = [];
  const bar2 = { innerHTML: "", addEventListener(k, f) { if (k === "click") clickFn = f; }, contains: () => false, querySelector: () => null };
  const ctx2 = {
    document: { addEventListener() {}, activeElement: null },
    window: { addEventListener() {} }, location: { host: "127.0.0.1:8080" },
    CSS: { escape: x => x }, BTLock: { key: () => "" }, console,
    BTI18N: { t: k => en.strings[k] || k, names: { en: "English" }, lang: "en", onChange() {} },
    fetch: (url, opts) => { fetches.push({ url, method: (opts && opts.method) || "GET", body: opts && opts.body }); return Promise.resolve({ ok: true, json: async () => ({ models: [] }) }); },
  };
  vm.runInNewContext(web("topbar.js") + "\nglobalThis.BTBar = BTBar;", ctx2);
  ctx2.BTBar.init(bar2, "chat");
  ctx2.BTBar.update({
    live: { state: "idle", slots: {} },
    engine: { model: "A", lossy: "none", purity: "certified", precision_supported: true },
    models: [{ id: "A", status: { value: "loaded" } }],
    purity_summary: { purity: "certified", lossless_certified: true, active_lossy_flags: [] },
  });
  const clickEl = el => clickFn({ target: { closest: () => el } });
  const flush = async () => { for (let i = 0; i < 4; i++) await new Promise(r => setImmediate(r)); };
  (async () => {
    clickEl({ dataset: { dd: "model" }, getAttribute: () => null }); await flush();
    clickEl({ dataset: { dd: "model" }, getAttribute: () => null });
    clickEl({ dataset: { dd: "model" }, getAttribute: () => null }); await flush();
    assert.deepEqual(fetches.filter(f => f.url.startsWith("api/discovered")).map(f => f.url), ["api/discovered", "api/discovered"]);
    clickEl({ dataset: { dd: "purity" }, getAttribute: () => null });
    assert.ok(bar2.innerHTML.includes('aria-pressed="true"') && bar2.innerHTML.includes('aria-pressed="false"'));
    clickEl({ dataset: { act: "prec", id: "lossless" }, getAttribute: () => null });
    assert.equal(fetches.filter(f => f.url === "api/precision").length, 0);
    for (const [st, mode, wantN] of [
      [{ engine: { model: "A", lossy: "none", purity: "certified", precision_supported: true }, models: [{ id: "A", status: { value: "loaded" } }, { id: "B", status: { value: "loaded" } }], purity_summary: { purity: "lossy", lossless_certified: false, active_lossy_flags: ["--lossy-fp4-prefill"] } }, "lossless", 1],
      [{ engine: { model: "A", lossy: "", purity: "unverified", precision_supported: true }, models: [{ id: "A", status: { value: "loaded" } }], purity_summary: { purity: "unverified", lossless_certified: false, active_lossy_flags: [] } }, "lossless", 2],
      [{ engine: { model: "A", lossy: "--lossy-fp4-prefill", purity: "lossy", precision_supported: true }, models: [{ id: "A", asleep: true, status: { value: "loaded" } }, { id: "B", status: { value: "loaded" } }], purity_summary: { purity: "lossy", lossless_certified: false, active_lossy_flags: ["--lossy-fp4-prefill"] } }, "fast", 3],
    ]) {
      ctx2.BTBar.update({ live: { state: "idle", slots: {} }, ...st });
      clickEl({ dataset: { act: "prec", id: mode }, getAttribute: () => null }); await flush();
      assert.equal(fetches.filter(f => f.url === "api/precision").length, wantN);
    }
  })().catch(e => { console.error(e); process.exit(1); });
}

// ---- 4. quick-config.js: JSONC strip, idle hardware_static guard, target fallback, gpu-mode co-update ----
{
  const parsed = quick.parseJsonc('{\n // comment with "http://127.0.0.1:8080"\n "engine": { "gpu": "0,1", "gpu-mode": "peer", "gpu-share": "3,1" },\n "models": [{ "model": "http://example/m.basalt", "alias": "qwen" }]\n}');
  assert.equal(parsed.engine["gpu-mode"], "peer");
  assert.equal(parsed.models[0].model, "http://example/m.basalt");

  // Active model outside --config falls back to "engine"
  assert.equal(quick.resolveQuickTarget(parsed, "dynamic-other").target, "engine");
  assert.equal(quick.resolveQuickTarget(parsed, "qwen").target, "qwen");

  // Missing hardware_static in zero-arg idle frame does not throw
  const idleCur = quick.readQuickValues(parsed, { target: "engine", entry: null }, { live: { state: "unloaded" }, engine: {}, models: [] });
  assert.deepEqual(idleCur.gpusMeta, []);
  assert.deepEqual(idleCur.gpus, [0, 1]);

  // 1-GPU selection clears gpu-mode AND gpu-share (and redirects to engine when inherited)
  const qCur = quick.readQuickValues(parsed, quick.resolveQuickTarget(parsed, "qwen"), {
    hardware_static: { gpus: [{ index: 0, name: "RTX 5090" }, { index: 1, name: "RTX 5090" }] },
    models: [{ id: "qwen", status: { value: "loaded" }, kv: { supported: ["fp16", "int8"], default: "fp16" } }],
  });
  const toOne = quick.buildQuickChanges({ ...qCur, gpus: [0], gpuMode: null }, qCur, parsed);
  assert.equal(toOne.target, "engine");
  assert.deepEqual(toOne.changes, { gpu: "0", "gpu-mode": null, "gpu-share": null });

  // 2-GPU selection sets gpu-mode
  const singleCur = { ...qCur, target: "qwen", gpus: [0], gpuMode: null, inheritedGpuMode: false, inheritedGpuShare: false, hasOwnGpu: true, hasOwnShare: false };
  const toTwo = quick.buildQuickChanges({ ...singleCur, gpus: [0, 1], gpuMode: "split" }, singleCur, parsed);
  assert.equal(toTwo.target, "qwen");
  assert.deepEqual(toTwo.changes, { gpu: "0,1", "gpu-mode": "split" });
}

// ---- 5. elysium.css: lock-screen & settings-modal specificity rules present ----
{
  const css = web("elysium.css");
  assert.ok(css.includes("body.locked.chat-page #chat.docked"), "lock screen hides docked chat");
  assert.ok(css.includes("body.chat-page.cfg-on:has(#chat.docked) .cfgm"), "settings modal padding override present");
  assert.ok(css.includes("body.chat-page.cfg-on:has(#chat.docked) .price.ask"), "confirm modal position override present");
}

// ---- 6. P2-07 (app.js), P2-25 (quick-config.js), P2-29 & P3-09(2) (chat.js) ----
{
  const appSrc = web("app.js");
  assert.ok(appSrc.includes('(models.length === 0 && !(M.startup && M.startup.state === "starting"))'), "app.js handles 0-model idle");

  let qcClick = null;
  const qcPosts = [], qcEl = { innerHTML: "", hidden: false, addEventListener(k, f) { if (k === "click") qcClick = f; } };
  let curM = { live: { state: "idle", slots: { total: 1, active: 0 } }, engine: { model: "A", lossy: "none", purity: "certified", precision_supported: true },
               models: [{ id: "A", status: { value: "loaded" } }], purity_summary: { purity: "certified", lossless_certified: true, active_lossy_flags: [] } };
  const qcCtx = { document: {}, BTI18N: { t: k => k, onChange() {} }, BTChat: { auth: () => ({}) }, BTBar: { snapshot: () => curM, model: () => "A" },
                  fetch: async (url, opts) => { qcPosts.push({ url, body: opts.body }); return { ok: true, json: async () => ({}) }; } };
  vm.runInNewContext(web("quick-config.js") + "\nglobalThis.BTQuickConfig = BTQuickConfig;", qcCtx);
  const fCtx = { file: { revision: "r1", text: "{}", why: "" }, draft: "{}" };
  qcCtx.BTQuickConfig.bind(qcEl, () => fCtx); qcCtx.BTQuickConfig.render(qcEl, fCtx);
  const qcBtn = m => ({ target: { closest: () => ({ dataset: { qprec: m }, getAttribute: () => null, hasAttribute: () => false }) } });
  (async () => {
    const flush = async () => { for (let i = 0; i < 4; i++) await new Promise(r => setImmediate(r)); };
    qcClick(qcBtn("lossless")); assert.equal(qcPosts.length, 0);
    curM = { ...curM, purity_summary: { purity: "lossy", lossless_certified: false, active_lossy_flags: ["--lossy-fp4-prefill"] } };
    qcClick(qcBtn("lossless")); await flush();
    curM = { ...curM, engine: { model: "A", lossy: "", purity: "unverified", precision_supported: true }, purity_summary: { purity: "unverified", lossless_certified: false, active_lossy_flags: [] } };
    qcClick(qcBtn("lossless")); await flush();
    assert.equal(qcPosts.length, 2, "quick-config split-brain & unverified delegate to backend");
  })().catch(e => { console.error(e); process.exit(1); });

  const chatSrc = web("chat.js");
  assert.ok(chatSrc.includes('d.format === "direct-hf" || d.format === "safetensors"'), "chat.js labels direct-hf as Direct-HF");
  assert.ok(chatSrc.includes('<div class="er" role="alert">${chatEsc(discError.msg)}</div>'), "chat.js renders discError alert");
  assert.ok(chatSrc.includes("if (target()) discError = null;"), "chat.js clears discError once a model loads");
}

console.log("Web UX tests: passed");
