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
    [{ purity: "certified", lossless_certified: true, active_lossy_flags: [] }, "LOSSLESS \u00b7 EXACT"],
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

  // Certified -> emerald Lossless · Exact; upstream -> slate Exact Defaults · Unverified Arch
  ctx.BTBar.update({
    live: { state: "idle", slots: {} },
    engine: { model: "A", lossy: "none", purity: "certified", precision_supported: true },
    models: [{ id: "A", status: { value: "loaded" } }],
    purity_summary: { purity: "certified", lossless_certified: true, active_lossy_flags: [] },
  });
  assert.ok(bar.innerHTML.includes("purity-badge ok") && bar.innerHTML.includes("Lossless · Exact"));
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

// ---- 7. BUG-2, BUG-4, BUG-5, BUG-6, BUG-8, Edge 2, Edge 3 regression tests ----
{
  const enCtx = { window: {} };
  vm.runInNewContext(web("i18n-en.js"), enCtx);
  const en = enCtx.window.BASALT_LOCALES.en;

  // BUG-2 (rowView + BTBar.model) & BUG-8 (topbar purityPop unverified-upstream) & Edge 2 (BTConfig.sync)
  let cfgSyncs = 0, barClick = null, keyHandler = null;
  const bar = { innerHTML: "", addEventListener(k, f) { if (k === "click") barClick = f; }, contains: () => false, querySelector: () => null };
  let fetchHandler = async () => ({ ok: true, status: 200, json: async () => ({}) });
  const tCtx = {
    document: { addEventListener(k, f) { if (k === "keydown") keyHandler = f; }, activeElement: null },
    window: { addEventListener() {} }, location: { host: "127.0.0.1:8080" },
    CSS: { escape: x => x }, BTLock: { key: () => "" }, console,
    BTConfig: { sync() { cfgSyncs++; } },
    BTI18N: { t: k => en.strings[k] || k, names: { en: "English" }, lang: "en", onChange() {} },
    fetch: (url, opts) => fetchHandler(url, opts),
  };
  vm.runInNewContext(web("topbar.js") + "\nglobalThis.BTBar = BTBar;", tCtx);
  tCtx.BTBar.init(bar, "console");

  // rowView: retryable runtime failure enabled; startup-refused disabled; errorless failed enabled
  const rvRetry = tCtx.BTBar.rowView({ id: "M1", status: { value: "failed", error: "OOM", retryable: true } }, { busy: false, live: {} });
  assert.equal(rvRetry.power.off, false, "BUG-2: retryable failed model is loadable");
  const rvStartup = tCtx.BTBar.rowView({ id: "M2", status: { value: "failed", error: "no such flag" } }, { busy: false, live: {} });
  assert.equal(rvStartup.power.off, true, "BUG-2: startup-refused failed model stays disabled");
  const rvNoErr = tCtx.BTBar.rowView({ id: "M3", status: { value: "failed" } }, { busy: false, live: {} });
  assert.equal(rvNoErr.power.off, false, "BUG-2: failed model without error stays loadable");

  // BTBar.model(): awake non-parked -> asleep non-parked -> unloaded engine.model (--lazy) -> "" if engine.model failed
  tCtx.BTBar.update({ live: { state: "idle", slots: {} }, engine: { model: "B" }, models: [
    { id: "P", status: { value: "loaded" }, parked_mib: 512 }, { id: "S", status: { value: "loaded" }, asleep: true }, { id: "A", status: { value: "loaded" } },
  ] });
  assert.equal(tCtx.BTBar.model(), "A");
  tCtx.BTBar.update({ live: { state: "idle", slots: {} }, engine: { model: "B" }, models: [
    { id: "P", status: { value: "loaded" }, parked_mib: 512 }, { id: "S", status: { value: "loaded" }, asleep: true },
  ] });
  assert.equal(tCtx.BTBar.model(), "S");
  tCtx.BTBar.update({ live: { state: "unloaded", slots: {} }, engine: { model: "Lazy" }, models: [{ id: "Lazy", status: { value: "unloaded" } }] });
  assert.equal(tCtx.BTBar.model(), "Lazy", "BUG-2: preserves --lazy unloaded engine.model fallback");
  tCtx.BTBar.update({ live: { state: "unloaded", slots: {} }, engine: { model: "Bad" }, models: [{ id: "Bad", status: { value: "failed", error: "OOM", retryable: true } }] });
  assert.equal(tCtx.BTBar.model(), "", "BUG-2: failed preload must not masquerade as loaded model");
  const cmHtml = tCtx.BTBar.chatModelHtml(true, "", false);
  assert.ok(cmHtml.includes('role="menuitem" data-cm-act="rload" data-id="Bad"'), "BUG-2: chat composer row retries retryable failed model");
  assert.ok(!cmHtml.includes('data-cm-act="rload" data-id="Bad" aria-disabled="true"'), "BUG-2: chat composer power button enabled for retryable failed model");
  tCtx.BTBar.update({ live: { state: "unloaded", slots: {} }, engine: {}, models: [{ id: "Refused", status: { value: "failed", error: "no such flag" } }] });
  const refHtml = tCtx.BTBar.chatModelHtml(true, "", false);
  assert.ok(!refHtml.includes('role="menuitem" data-cm-act="rload" data-id="Refused"') && refHtml.includes('data-cm-pick="Refused" disabled') && refHtml.includes('data-cm-act="rload" data-id="Refused" aria-disabled="true"'), "BUG-2: startup-refused stays non-retryable in composer menu");
  assert.ok(cfgSyncs > 0, "Edge 2: BTBar.render invokes BTConfig.sync");

  // BUG-8 + v0.11.1 (topbar.js purityBadge/purityPop): unverified-upstream renders Exact Defaults + neutral slider when supported
  tCtx.BTBar.update({
    live: { state: "idle", slots: {} },
    engine: { model: "G4", lossy: "none", purity: "unverified-upstream", precision_supported: true },
    models: [{ id: "G4", status: { value: "loaded" } }],
    purity_summary: { purity: "unverified-upstream", lossless_certified: false, active_lossy_flags: [] },
  });
  assert.ok(bar.innerHTML.includes("purity-badge neutral pur-slider"), "v0.11.1: supported unverified-upstream renders neutral slider");
  assert.ok(bar.innerHTML.includes('role="switch" aria-checked="true" aria-label="Exact Defaults · Unverified Arch"'), "v0.11.1: truthful switch aria-label");
  assert.ok(bar.innerHTML.includes(">Exact Defaults<") && !bar.innerHTML.includes(">Unverified Arch<"), "v0.11.1: neutral slider shows Exact Defaults");
  barClick({ target: { closest: () => ({ dataset: { dd: "purity" }, getAttribute: () => null }) } });
  assert.ok(bar.innerHTML.includes('data-id="lossless" aria-pressed="true"'), "BUG-8: topbar purityPop highlights exact-default on supported unverified-upstream");
  barClick({ target: { closest: () => ({ dataset: { dd: "purity" }, getAttribute: () => null }) } }); // close
  tCtx.BTBar.update({
    live: { state: "idle", slots: {} },
    engine: { model: "G4", lossy: "--lossy-fp4-prefill", purity: "lossy", precision_supported: true },
    models: [{ id: "G4", status: { value: "loaded" } }],
    purity_summary: { purity: "lossy", lossless_certified: false, active_lossy_flags: ["--lossy-fp4-prefill"] },
  });
  assert.ok(bar.innerHTML.includes("purity-badge bad pur-slider fast") && bar.innerHTML.includes('aria-checked="false" aria-label="Lossless · Exact"'), "v0.11.1: fast slider announces Lossless · Exact OFF");
  tCtx.BTBar.update({
    live: { state: "idle", slots: {} },
    engine: { model: "DS", lossy: "none", purity: "unverified-upstream", precision_supported: false },
    models: [{ id: "DS", status: { value: "loaded" } }],
    purity_summary: { purity: "unverified-upstream", lossless_certified: false, active_lossy_flags: [] },
  });
  assert.ok(bar.innerHTML.includes("purity-badge neutral pur-pill") && bar.innerHTML.includes('data-dd="purity"') && bar.innerHTML.includes(">Exact Defaults<") && !bar.innerHTML.includes(">Unverified Arch<"), "v0.11.1: unsupported unverified-upstream keeps neutral pill with Exact Defaults");

  // BUG-8 (quick-config.js) + Edge 2 focus preservation
  let qcFocused = null;
  const qcNode = {
    innerHTML: "", hidden: false,
    contains: x => x === qcBtnEl,
    querySelector: sel => sel === '[data-qprec="lossless"]' ? { disabled: false, getAttribute: () => null, focus() { qcFocused = sel; } } : null,
  };
  const qcBtnEl = { dataset: { qprec: "lossless" }, hasAttribute: () => false };
  let qm = {
    live: { state: "idle", slots: { total: 1, active: 0 } },
    engine: { model: "G4", lossy: "none", purity: "unverified-upstream", precision_supported: true },
    models: [{ id: "G4", status: { value: "loaded" } }],
    purity_summary: { purity: "unverified-upstream", lossless_certified: false, active_lossy_flags: [] },
  };
  const qcCtx2 = { document: { activeElement: qcBtnEl }, BTI18N: { t: k => en.strings[k] || k, onChange() {} }, BTBar: { snapshot: () => qm, model: () => "G4" } };
  vm.runInNewContext(web("quick-config.js") + "\nglobalThis.BTQuickConfig = BTQuickConfig;", qcCtx2);
  qcCtx2.BTQuickConfig.render(qcNode, { file: { revision: "r1", text: "{}", why: "" }, draft: "{}" });
  assert.ok(qcNode.innerHTML.includes('data-qprec="lossless" aria-pressed="true"'), "BUG-8: quick-config highlights exact-default for supported unverified-upstream");
  assert.equal(qcFocused, '[data-qprec="lossless"]', "Edge 2: quick-config preserves focus across SSE redraws");
  qm = { ...qm, engine: { ...qm.engine, precision_supported: false } };
  qcCtx2.BTQuickConfig.render(qcNode, { file: { revision: "r1", text: "{}", why: "" }, draft: "{}" });
  assert.ok(qcNode.innerHTML.includes('data-qprec="lossless" aria-pressed="false"'), "BUG-8: unsupported unverified-upstream stays unchecked");
  qm = { ...qm, engine: { ...qm.engine, precision_supported: true }, purity_summary: { purity: "lossy-kv", lossless_certified: false, active_lossy_flags: [] } };
  qcCtx2.BTQuickConfig.render(qcNode, { file: { revision: "r1", text: "{}", why: "" }, draft: "{}" });
  assert.ok(qcNode.innerHTML.includes('data-qprec="lossless" aria-pressed="false"'), "BUG-8: lossy-kv stays fail-closed");

  // BUG-5: connect.js probeHealth uses same-origin basePath under --web-port (zero cross-origin /health fetch)
  const probed = [];
  const docSplit = { activeElement: null, body: { append() {} }, createElement: () => ({ className: "", innerHTML: "", addEventListener() {}, querySelector: () => ({ focus() {} }), remove() {} }), addEventListener() {}, removeEventListener() {}, contains: () => false };
  for (const [pathname, wantUrl] of [["/console/", "/health"], ["/llm/console/", "/llm/health"]]) {
    const sCtx = {
      document: docSplit, location: { origin: "http://127.0.0.1:9001", pathname },
      window: { BT_API_ORIGIN: "http://127.0.0.1:8080/" }, navigator: { platform: "Linux" }, console,
      setTimeout: () => 1, clearTimeout() {}, BTLock: { key: () => "" },
      BTBar: { snapshot: () => ({ engine: { model: "M", max_context: 8192 }, models: [] }), model: () => "M", refresh() {} },
      BTI18N: { t: k => k, onChange() {} },
      fetch: async url => { probed.push(url); return { ok: true, json: async () => ({ api_key: false }) }; },
    };
    vm.runInNewContext(web("connect.js") + "\nglobalThis.BTConnect = BTConnect;", sCtx);
    sCtx.BTConnect.open();
    assert.equal(probed.at(-1), wantUrl, `BUG-5: split-port probeHealth must fetch same-origin ${wantUrl}`);
  }

  // Edge 3: app.js guards keyboard shortcuts behind modals/dialogs/scrims/#chat
  const appSrc = web("app.js");
  assert.ok(appSrc.includes('e.target?.closest?.("input, textarea, .top, dialog, [role=\'dialog\'], .scrim, #chat")'), "Edge 3: app.js guards modal/chat shortcuts");

  // Async: BUG-4 (/sleep & /wake refusal reasons) + BUG-6 (no dead hidden open="purity" on console precision error) + Edge 2 (BTConfig.sync tab gating)
  (async () => {
    const flush = async () => { for (let i = 0; i < 6; i++) await new Promise(r => setImmediate(r)); };
    // BUG-4: parse error.message, reason, status, and handle null / non-JSON error bodies
    for (const [status, jsonFn, want] of [
      [503, async () => ({ status: "refused", reason: "needs 40 GiB RAM" }), "needs 40 GiB RAM"],
      [409, async () => ({ status: "busy" }), "busy"],
      [501, async () => ({ status: "unsupported" }), "unsupported"],
      [503, async () => null, "HTTP 503"],
      [502, async () => { throw new SyntaxError("bad json"); }, "HTTP 502"],
    ]) {
      fetchHandler = async () => ({ ok: false, status, json: jsonFn });
      tCtx.BTBar.control("sleep", "G4");
      await flush();
      assert.equal(tCtx.BTBar.state().failed.message, want, `BUG-4: expected ${want}`);
    }
    // BUG-6: precision error on console must NOT open hidden .dd.purity
    fetchHandler = async () => ({ ok: false, status: 409, json: async () => ({ error: { message: "model busy" } }) });
    tCtx.BTBar.setPrecision("fast", "G4");
    await flush();
    assert.ok(!bar.innerHTML.includes('<div class="dd purity" data-open>'), "BUG-6: hidden topbar purity popover must not open on console error");
    assert.equal(tCtx.BTBar.precisionState().err, "model busy");

    // Edge 2: BTConfig.sync() re-renders BTQuickConfig iff shown && tab === "quick"
    let qcRenders = 0;
    const mkN = () => {
      const ls = {}, cls = new Set();
      return { className: "", hidden: false, innerHTML: "", value: "", selectionStart: 0, selectionEnd: 0, style: { setProperty() {} }, dataset: {},
        classList: { add: c => cls.add(c), remove: c => cls.delete(c), toggle: (c, f) => f ? cls.add(c) : cls.delete(c), contains: c => cls.has(c) },
        setAttribute() {}, getAttribute: () => null, focus() {}, setSelectionRange() {},
        addEventListener(k, f) { (ls[k] ||= []).push(f); }, dispatch(k, e) { for (const f of ls[k] || []) f(e); },
        querySelector(sel) { return this._sub && this._sub[sel] || null; } };
    };
    const p2 = mkN(), h2 = mkN(); h2.firstElementChild = p2;
    p2._sub = Object.fromEntries([".ceh", ".qcp", ".cec", ".cel", ".cem", ".cst", ".csv", "textarea"].map(k => [k, mkN()]));
    const c2 = {
      document: { body: { classList: { add() {}, remove() {}, contains: () => false }, append() {} }, createElement: () => h2, getElementById: () => null, querySelector: () => null, querySelectorAll: () => [], addEventListener() {}, activeElement: null, hidden: false },
      window: {}, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {}, innerWidth: 1400,
      setInterval: () => 1, clearInterval() {}, setTimeout: () => 1, clearTimeout() {}, console,
      BTI18N: { t: k => k, onChange() {} }, BTChat: { auth: () => ({}), isOpen: () => false, card: () => null, toggle() {}, focus() {} },
      BTQuickConfig: { bind() {}, render() { qcRenders++; }, reset() {} },
      fetch: async () => ({ ok: true, json: async () => ({ file: "b.json", text: "{}", revision: "r1", why: "", keys: { server: [], engine: [], entry: [] } }) }),
    };
    vm.runInNewContext(web("config.js") + "\nglobalThis.BTConfig = BTConfig;", c2);
    c2.BTConfig.sync();
    assert.equal(qcRenders, 0, "Edge 2: sync is no-op while modal is closed");
    c2.BTConfig.open(); await flush();
    const before = qcRenders;
    c2.BTConfig.sync();
    assert.equal(qcRenders, before + 1, "Edge 2: sync re-renders Quick Controls immediately when open on quick tab");
    p2.dispatch("click", { target: { closest: () => ({ dataset: { a: "tab", tab: "raw" }, getAttribute: () => null }) } });
    const afterRaw = qcRenders;
    c2.BTConfig.sync();
    assert.equal(qcRenders, afterRaw, "Edge 2: sync skips Quick Controls on raw tab");
  })().catch(e => { console.error(e); process.exit(1); });
}

// ---- 8. W2, W4, W6, E3, E4, E5 regression tests ----
{
  const enCtx = { window: {} };
  vm.runInNewContext(web("i18n-en.js"), enCtx);
  const en = enCtx.window.BASALT_LOCALES.en;

  // W2: failed 2nd-model swap returns "" from BTBar.model() & includes error in chatModelHtml row title
  const barW = { innerHTML: "", addEventListener() {}, contains: () => false, querySelector: () => null };
  let loadDiscResp = async () => ({ ok: true, status: 200, json: async () => ({ status: "loading", model: "B" }) });
  const wCtx = {
    document: { addEventListener() {}, activeElement: null },
    window: { addEventListener() {} }, location: { host: "127.0.0.1:8080" },
    CSS: { escape: x => x }, BTLock: { key: () => "" }, console,
    BTI18N: { t: k => en.strings[k] || k, names: { en: "English" }, lang: "en", onChange() {} },
    fetch: (url) => url === "api/models/load-discovered" ? loadDiscResp() : Promise.resolve({ ok: true, json: async () => ({ models: [] }) }),
  };
  vm.runInNewContext(web("topbar.js") + "\nglobalThis.BTBar = BTBar;", wCtx);
  wCtx.BTBar.init(barW, "chat");
  wCtx.BTBar.update({
    live: { state: "unloaded", slots: {} },
    engine: { model: "A" },
    models: [
      { id: "A", status: { value: "unloaded" } },
      { id: "B", status: { value: "failed", error: "VRAM OOM", retryable: true } },
    ],
  });
  assert.equal(wCtx.BTBar.model(), "", "W2: failed 2nd-model swap must not fall back to unloaded A");
  const w2Menu = wCtx.BTBar.chatModelHtml(true, "", false);
  assert.ok(w2Menu.includes('title="B\nVRAM OOM"'), "W2: chatModelHtml row title includes status.error");

  // W4: multi-model per-row precisionState(target) & rowBusy
  wCtx.BTBar.update({
    live: { state: "idle", slots: {} },
    engine: { model: "A", lossy: "none", purity: "certified", precision_supported: true },
    models: [
      { id: "A", status: { value: "loaded" }, precision_supported: true, diag_w4a16_prefill: false, lossy: "none", purity: "certified", running: 0, queued: 0 },
      { id: "B", status: { value: "loaded" }, precision_supported: true, diag_w4a16_prefill: false, lossy: "--lossy-fp4-prefill", purity: "lossy", running: 1, queued: 0 },
      { id: "C", status: { value: "loaded" }, precision_supported: false, diag_w4a16_prefill: false, lossy: "none", purity: "certified", running: 0, queued: 0 },
    ],
    purity_summary: { purity: "lossy", lossless_certified: false, active_lossy_flags: ["--lossy-fp4-prefill"] },
  });
  const stA = wCtx.BTBar.precisionState("A"), stB = wCtx.BTBar.precisionState("B"), stC = wCtx.BTBar.precisionState("C");
  assert.equal(stA.isFast, false); assert.equal(stA.reqBusy, false); assert.equal(stA.supported, true);
  assert.equal(stB.isFast, true); assert.equal(stB.reqBusy, true); assert.equal(stB.supported, true);
  assert.equal(stC.supported, false);

  // E4: chat.js Fast stays checked even alongside other lossy flags
  const chatSrc = web("chat.js");
  assert.ok(!chatSrc.includes("isFast && fp4"), "E4: chat.js uses isFast without && fp4");
  assert.ok(chatSrc.includes("BTBar.precisionState(target())"), "W4: chat.js passes target() into precisionState");

  // W6: connect.js activeInfo().loaded is false for failed or parked models
  let verifyHits = 0;
  const connDoc = {
    activeElement: null, body: { append() {} }, addEventListener() {}, removeEventListener() {}, contains: () => false,
    createElement() {
      const el = { className: "", innerHTML: "", listeners: {}, addEventListener(k, f) { this.listeners[k] = f; }, querySelector: () => ({ focus() {} }), remove() {} };
      this._host = el; return el;
    },
  };
  let connSnap = { engine: { model: "A", max_context: 8192 }, models: [{ id: "A", status: { value: "unloaded" } }, { id: "B", status: { value: "failed", error: "OOM" } }] };
  const cnCtx = {
    document: connDoc, location: { origin: "http://127.0.0.1:8080", pathname: "/" },
    window: {}, navigator: { platform: "Linux" }, console, setTimeout: () => 1, clearTimeout() {},
    BTLock: { key: () => "" }, BTI18N: { t: k => en.strings[k] || k, onChange() {} },
    BTBar: { snapshot: () => connSnap, model: () => "", refresh() {} },
    fetch: async url => { if (url.includes("/v1/")) verifyHits++; return { ok: true, json: async () => ({ api_key: false }) }; },
  };
  vm.runInNewContext(web("connect.js") + "\nglobalThis.BTConnect = BTConnect;", cnCtx);
  cnCtx.BTConnect.open();
  connDoc._host.listeners.click({ target: { closest: () => ({ dataset: {}, getAttribute: () => null, hasAttribute: a => a === "data-verify" }) } });
  assert.equal(verifyHits, 0, "W6: connect.js must not treat failed/unloaded model as loaded");
  assert.ok(connDoc._host.innerHTML.includes(en.strings["chat.noModel"]), "W6: connect.js reports no model loaded");

  // E3 (quick-config.js close mid-applyPrecision does not leak Applied) & E5 (topbar loadDiscovered settles on j.model)
  (async () => {
    const flush = async () => { for (let i = 0; i < 6; i++) await new Promise(r => setImmediate(r)); };
    let resolvePrec;
    let qcClick = null;
    const qcEl = { innerHTML: "", hidden: false, addEventListener(k, f) { if (k === "click") qcClick = f; } };
    const qcM = {
      live: { state: "idle", slots: { total: 1, active: 0 } },
      engine: { model: "A", lossy: "none", purity: "certified", precision_supported: true },
      models: [{ id: "A", status: { value: "loaded" }, precision_supported: true, diag_w4a16_prefill: false, lossy: "none", purity: "certified", running: 0, queued: 0 }],
      purity_summary: { purity: "certified", lossless_certified: true, active_lossy_flags: [] },
    };
    const qcCtx = {
      document: {}, BTI18N: { t: k => en.strings[k] || k, onChange() {} }, BTChat: { auth: () => ({}) },
      BTBar: { snapshot: () => qcM, model: () => "A" },
      fetch: () => new Promise(res => { resolvePrec = res; }),
    };
    vm.runInNewContext(web("quick-config.js") + "\nglobalThis.BTQuickConfig = BTQuickConfig;", qcCtx);
    const fCtx = { file: { revision: "r1", text: "{}", why: "" }, draft: "{}" };
    qcCtx.BTQuickConfig.bind(qcEl, () => fCtx);
    qcCtx.BTQuickConfig.render(qcEl, fCtx);
    qcClick({ target: { closest: () => ({ dataset: { qprec: "fast" }, getAttribute: () => null, hasAttribute: () => false }) } });
    qcCtx.BTQuickConfig.reset(); // modal closed mid-request
    resolvePrec({ ok: true, json: async () => ({}) });
    await flush();
    qcCtx.BTQuickConfig.render(qcEl, fCtx); // reopen modal
    assert.ok(!qcEl.innerHTML.includes(en.strings["chat.cfgApplied"]), "E3: closing modal mid-request must not leak stale Applied banner");

    // E5: topbar loadDiscovered settles against target model B even when model A is already present
    wCtx.BTBar.update({ live: { state: "idle", slots: {} }, engine: { model: "A" }, models: [{ id: "A", status: { value: "loaded" } }] });
    wCtx.BTBar.chatModelAct("dload", "disc-b");
    await flush();
    assert.ok(wCtx.BTBar.state().pending, "E5: pending stays set while only A is in models[]");
    wCtx.BTBar.update({ live: { state: "idle", slots: {} }, engine: { model: "A" }, models: [{ id: "A", status: { value: "loaded" } }, { id: "B", status: { value: "unloaded" } }] });
    assert.ok(wCtx.BTBar.state().pending, "E5: pending stays set while B is still unloaded");
    wCtx.BTBar.update({ live: { state: "loading", slots: {} }, engine: { model: "B" }, models: [{ id: "A", status: { value: "unloaded" } }, { id: "B", status: { value: "loading" } }] });
    assert.equal(wCtx.BTBar.state().pending, null, "E5: pending clears once B enters loading");

    // v0.11.1 Quick Controls live context swapping (no-file vs null vs editable config) + mutual serialization + E3
    let liveClick = null, pendingResolve = null;
    const livePosts = [], liveEl = { innerHTML: "", hidden: false, addEventListener(k, f) { if (k === "click") liveClick = f; } };
    let liveM = {
      live: { state: "idle", slots: { total: 1, active: 0 } },
      engine: { model: "A", max_context: 8192, lossy: "none", purity: "certified", precision_supported: true, context_supported: true },
      models: [{ id: "A", status: { value: "loaded" }, context_length: 8192, context_supported: true, precision_supported: true, lossy: "none", purity: "certified", running: 0, queued: 0 }],
      purity_summary: { purity: "certified", lossless_certified: true, active_lossy_flags: [] },
    };
    let liveCtxObj = { file: null, draft: "", applyQuick: async () => ({}) };
    const liveEnv = {
      document: {}, BTI18N: { t: k => en.strings[k] || k, onChange() {} }, BTChat: { auth: () => ({}) },
      BTBar: { snapshot: () => liveM, model: () => "A" },
      fetch: (url, opts) => {
        livePosts.push({ url, body: JSON.parse(opts.body) });
        if (pendingResolve === "hold") return new Promise(res => { pendingResolve = res; });
        return Promise.resolve({ ok: true, json: async () => ({ status: "ok" }) });
      },
    };
    vm.runInNewContext(web("quick-config.js") + "\nglobalThis.BTQuickConfig = BTQuickConfig;", liveEnv);
    liveEnv.BTQuickConfig.bind(liveEl, () => liveCtxObj);
    const clickCtx = n => liveClick({ target: { closest: () => ({ dataset: { qctx: String(n) }, disabled: false, getAttribute: () => null, hasAttribute: () => false }) } });
    // 1. file === null keeps Context dimmed/disabled (zero first-frame flash, zero POSTs)
    liveEnv.BTQuickConfig.render(liveEl, liveCtxObj);
    assert.ok(liveEl.innerHTML.includes('data-qctx="32768" aria-pressed="false" disabled'), "file===null disables Context chips");
    clickCtx(32768); await flush();
    assert.equal(livePosts.length, 0);
    // 2. Confirmed no-file enables live Context; KV/Slots/GPUs stay disabled; active knownCtx matches .on & aria-pressed
    liveCtxObj = { file: { why: "no-file", text: "", revision: "" }, draft: "", applyQuick: async () => ({}) };
    liveEnv.BTQuickConfig.render(liveEl, liveCtxObj);
    assert.ok(liveEl.innerHTML.includes('class="qc-chip on" data-qctx="8192" aria-pressed="true">8K<'), "active 8K has .on and aria-pressed=true");
    assert.ok(liveEl.innerHTML.includes('class="qc-chip" data-qctx="32768" aria-pressed="false">32K<'), "32K enabled in no-file mode");
    assert.ok(liveEl.innerHTML.includes('data-qkv="fp16" aria-pressed="true" disabled') && liveEl.innerHTML.includes('data-qslots="1" aria-pressed="true" disabled'), "KV and Slots stay disabled without config file");
    // Clicking active 8192 fires 0 POSTs; clicking 32768 posts api/context
    clickCtx(8192); await flush();
    assert.equal(livePosts.length, 0, "clicking active knownCtx fires 0 POSTs");
    clickCtx(32768); await flush();
    assert.deepEqual(livePosts.at(-1), { url: "api/context", body: { model: "A", max_context: 32768 } });
    // 3. Unloaded knownCtx === 0 leaves all presets unchecked and DOES allow clicking 8192
    liveM = {
      live: { state: "unloaded", slots: { total: 1, active: 0 } },
      engine: { model: "A", max_context: 0, lossy: "", purity: "unverified", precision_supported: true, context_supported: true },
      models: [{ id: "A", status: { value: "unloaded" }, meta: { n_ctx: 0 }, context_supported: true, precision_supported: true, lossy: "", purity: "unverified", running: 0, queued: 0 }],
      purity_summary: { purity: "unverified", lossless_certified: false, active_lossy_flags: [] },
    };
    liveEnv.BTQuickConfig.render(liveEl, liveCtxObj);
    assert.ok(liveEl.innerHTML.includes('class="qc-chip" data-qctx="8192" aria-pressed="false">8K<'), "knownCtx===0 leaves 8K unchecked");
    clickCtx(8192); await flush();
    assert.deepEqual(livePosts.at(-1), { url: "api/context", body: { model: "A", max_context: 8192 } });
    // 4. Mutual serialization (busyCtx disables Precision) + close/reopen E3 parity (keeps busyCtx, suppresses stale Applied, re-enables on finish)
    liveM = {
      live: { state: "idle", slots: { total: 1, active: 0 } },
      engine: { model: "A", max_context: 8192, lossy: "none", purity: "certified", precision_supported: true, context_supported: true },
      models: [{ id: "A", status: { value: "loaded" }, context_length: 8192, context_supported: true, precision_supported: true, lossy: "none", purity: "certified", running: 0, queued: 0 }],
      purity_summary: { purity: "certified", lossless_certified: true, active_lossy_flags: [] },
    };
    liveEnv.BTQuickConfig.render(liveEl, liveCtxObj);
    pendingResolve = "hold";
    clickCtx(65536);
    assert.ok(liveEl.innerHTML.includes('data-qprec="fast" aria-pressed="false" disabled'), "busyCtx disables Precision chips");
    liveEnv.BTQuickConfig.reset();
    liveEnv.BTQuickConfig.render(liveEl, liveCtxObj); // reopen mid-flight
    assert.ok(liveEl.innerHTML.includes('data-qctx="32768" aria-pressed="false" disabled'), "busyCtx stays active across modal reopen");
    const finishCtx = pendingResolve; pendingResolve = null;
    finishCtx({ ok: true, json: async () => ({ status: "ok" }) });
    await flush();
    assert.ok(!liveEl.innerHTML.includes(en.strings["chat.cfgApplied"]), "E3: closing/reopening mid-context-swap suppresses stale Applied banner");
    assert.ok(liveEl.innerHTML.includes('data-qctx="32768" aria-pressed="false">32K<'), "reopened modal re-enables Context chips on completion");
    // Reverse mutual serialization: busyPrec disables Context chips
    pendingResolve = "hold";
    liveClick({ target: { closest: () => ({ dataset: { qprec: "fast" }, disabled: false, getAttribute: () => null, hasAttribute: () => false }) } });
    assert.ok(liveEl.innerHTML.includes('data-qctx="32768" aria-pressed="false" disabled'), "busyPrec disables Context chips");
    const finishPrec = pendingResolve; pendingResolve = null;
    finishPrec({ ok: true, json: async () => ({ status: "ok" }) });
    await flush();
    assert.ok(liveEl.innerHTML.includes('data-qctx="32768" aria-pressed="false">32K<'), "Context chips re-enable after precision finishes");
    // 5. Editable --config (file.why === "") still routes Context clicks through draft + applyQuick with 0 calls to api/context
    const applyCalls = [], postsBeforeCfg = livePosts.length;
    liveCtxObj = { file: { why: "", text: '{"engine":{"max-context":8192}}', revision: "r1" }, draft: '{"engine":{"max-context":8192}}', applyQuick: async (target, changes) => { applyCalls.push({ target, changes }); return {}; } };
    liveEnv.BTQuickConfig.render(liveEl, liveCtxObj);
    clickCtx(32768);
    liveClick({ target: { closest: () => ({ dataset: {}, disabled: false, getAttribute: () => null, hasAttribute: a => a === "data-qapply" }) } });
    await flush();
    assert.equal(livePosts.length, postsBeforeCfg, "editable config mode must NOT call api/context");
    assert.deepEqual(JSON.parse(JSON.stringify(applyCalls)), [{ target: "engine", changes: { "max-context": 32768 } }]);

    // 6. read-only / remote files stay non-live, disabled, 0 api/context POSTs; custom knownCtx sorting; error banner + E3 error suppression
    for (const why of ["read-only", "remote"]) {
      liveCtxObj = { file: { why, text: '{"engine":{"max-context":8192}}', revision: "r1" }, draft: '{"engine":{"max-context":8192}}', applyQuick: async () => ({}) };
      liveEnv.BTQuickConfig.render(liveEl, liveCtxObj);
      assert.ok(liveEl.innerHTML.includes('data-qctx="32768" aria-pressed="false" disabled'), `${why} disables Context`);
      clickCtx(32768); await flush();
      assert.equal(livePosts.length, postsBeforeCfg, `${why} fires 0 api/context POSTs`);
    }
    // Multi-model readQuickValues isolation (sameEng) + custom knownCtx (512 & 16384)
    const multiState = {
      engine: { model: "A", max_context: 131072, context_supported: true },
      models: [
        { id: "A", status: { value: "loaded" }, context_length: 131072, context_supported: true },
        { id: "B", status: { value: "loaded" }, context_length: 16384, context_supported: false },
      ],
    };
    const qB = quick.readQuickValues(null, { target: "engine", entry: null }, multiState, "B");
    assert.equal(qB.knownCtx, 16384); assert.equal(qB.contextSupported, false, "B must not inherit A's engine.context_supported");
    const q3 = quick.readQuickValues(null, { target: "engine", entry: null }, multiState);
    assert.equal(q3.knownCtx, 131072, "3-arg readQuickValues stays backwards compatible");
    liveCtxObj = { file: { why: "no-file", text: "", revision: "" }, draft: "", applyQuick: async () => ({}) };
    liveM = {
      live: { state: "idle", slots: { total: 1, active: 0 } },
      engine: { model: "A", max_context: 16384, lossy: "none", purity: "certified", precision_supported: true, context_supported: true },
      models: [{ id: "A", status: { value: "loaded" }, context_length: 16384, context_supported: true, precision_supported: true, lossy: "none", purity: "certified", running: 0, queued: 0 }],
      purity_summary: { purity: "certified", lossless_certified: true, active_lossy_flags: [] },
    };
    liveEnv.BTQuickConfig.render(liveEl, liveCtxObj);
    assert.ok(liveEl.innerHTML.includes('class="qc-chip on" data-qctx="16384" aria-pressed="true">16K<'), "custom 16K sorted & highlighted");
    assert.ok(liveEl.innerHTML.indexOf('data-qctx="8192"') < liveEl.innerHTML.indexOf('data-qctx="16384"') && liveEl.innerHTML.indexOf('data-qctx="16384"') < liveEl.innerHTML.indexOf('data-qctx="32768"'), "custom 16K sorted numerically");
    // Error banner & E3 stale-error suppression
    pendingResolve = "hold";
    clickCtx(131072);
    const fail1 = pendingResolve; pendingResolve = null;
    fail1({ ok: false, status: 503, json: async () => ({ error: { message: "out of device memory" } }) });
    await flush();
    assert.ok(liveEl.innerHTML.includes('<p class="qc-note bad">out of device memory</p>'), "HTTP error renders bad ctxMsg banner");
    pendingResolve = "hold";
    clickCtx(65536);
    liveEnv.BTQuickConfig.reset();
    const fail2 = pendingResolve; pendingResolve = null;
    fail2({ ok: false, status: 503, json: async () => ({ error: { message: "stale boom" } }) });
    await flush();
    liveEnv.BTQuickConfig.render(liveEl, liveCtxObj);
    assert.ok(!liveEl.innerHTML.includes("stale boom"), "E3: closing modal mid-request suppresses stale error banner");

    // 7. Real BTBar.model() integration (Auditor #2 High #1 & Medium #2): mid-reload never flashes No model loaded; W2 failed never injects custom active chip
    let realClick = null, realRes = null;
    const realBarEl = { innerHTML: "", addEventListener() {}, contains: () => false, querySelector: () => null };
    const realQcEl = { innerHTML: "", hidden: false, addEventListener(k, f) { if (k === "click") realClick = f; } };
    const realEnv = {
      document: { addEventListener() {}, activeElement: null },
      window: { addEventListener() {} }, location: { host: "127.0.0.1:8080" },
      CSS: { escape: x => x }, BTLock: { key: () => "" }, console,
      BTI18N: { t: k => en.strings[k] || k, names: { en: "English" }, lang: "en", onChange() {} },
      BTChat: { auth: () => ({}), isOpen: () => false },
      fetch: () => new Promise(res => { realRes = res; }),
    };
    vm.runInNewContext(web("topbar.js") + "\n" + web("quick-config.js") + "\nglobalThis.BTBar = BTBar; globalThis.BTQuickConfig = BTQuickConfig;", realEnv);
    realEnv.BTBar.init(realBarEl, "chat");
    const noFileCtx = { file: { why: "no-file", text: "", revision: "" }, draft: "" };
    realEnv.BTQuickConfig.bind(realQcEl, () => noFileCtx);
    realEnv.BTBar.update({
      live: { state: "idle", slots: { total: 1, active: 0 } },
      engine: { model: "A", max_context: 8192, lossy: "none", purity: "certified", precision_supported: true, context_supported: true },
      models: [{ id: "A", status: { value: "loaded" }, context_length: 8192, context_supported: true, precision_supported: true, lossy: "none", purity: "certified", running: 0, queued: 0 }],
      purity_summary: { purity: "certified", lossless_certified: true, active_lossy_flags: [] },
    });
    realEnv.BTQuickConfig.render(realQcEl, noFileCtx);
    realClick({ target: { closest: () => ({ dataset: { qctx: "32768" }, disabled: false, getAttribute: () => null, hasAttribute: () => false }) } });
    // SSE mid-reload frame arrives while busyCtx is true -> BTBar.model() returns ""
    realEnv.BTBar.update({
      live: { state: "loading", slots: { total: 1, active: 0 } },
      swap: { from: "A", to: "A", phase: "context" },
      engine: { model: "A", max_context: 8192, lossy: "", purity: "loading", precision_supported: true, context_supported: true },
      models: [{ id: "A", status: { value: "loading" }, context_length: 8192, context_supported: true, precision_supported: true, lossy: "", purity: "loading", running: 0, queued: 0 }],
      purity_summary: { purity: "loading", lossless_certified: false, active_lossy_flags: [] },
    });
    realEnv.BTQuickConfig.render(realQcEl, noFileCtx);
    assert.ok(!realQcEl.innerHTML.includes(en.strings["chat.noModel"]), "High #1: mid-reload SSE frame must NEVER flash No model loaded");
    assert.ok(!realQcEl.innerHTML.includes(en.strings["models.requestRunningOrQueued"]), "High #1: busyCtx must not stack requestRunningOrQueued above Loading");
    assert.ok(realQcEl.innerHTML.includes(en.strings["ui.loadingEllipsis"]), "High #1: Context row shows Loading...");
    realRes({ ok: true, json: async () => ({ status: "ok" }) });
    await flush();
    // W2 failed swap (BTBar.model() === ""): must show No model loaded with NO custom 16K chip and NO aria-pressed="true"
    realEnv.BTBar.update({
      live: { state: "unloaded", slots: { total: 1, active: 0 } },
      engine: { model: "A", max_context: 16384, lossy: "", purity: "unverified", precision_supported: true, context_supported: true },
      models: [
        { id: "A", status: { value: "unloaded" }, context_length: 16384, context_supported: true },
        { id: "B", status: { value: "failed", error: "VRAM OOM", retryable: true } },
      ],
      purity_summary: { purity: "unverified", lossless_certified: false, active_lossy_flags: [] },
    });
    realEnv.BTQuickConfig.render(realQcEl, noFileCtx);
    assert.equal(realEnv.BTBar.model(), "");
    assert.ok(realQcEl.innerHTML.includes(en.strings["chat.noModel"]), "Medium #2: W2 failed state shows No model loaded");
    assert.ok(!realQcEl.innerHTML.includes('data-qctx="16384"'), "Medium #2: must not inject stale custom 16K chip when no model is loaded");
    assert.ok(!realQcEl.innerHTML.includes('data-qctx="8192" aria-pressed="true"'), "Medium #2: no Context chip marked aria-pressed=true when no model is loaded");
  })().catch(e => { console.error(e); process.exit(1); });
}

console.log("Web UX tests: passed");
