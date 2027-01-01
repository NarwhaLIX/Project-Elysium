"use strict";
/* 1-click Connect popover (UX-4): auto-filled client snippets for Claude Code, Codex CLI, OpenAI/curl, and OpenCode,
   plus a live browser Verify probe. NEVER interpolates raw BTLock.key() into DOM or copyable snippets. */

const CONN_ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const connEsc = s => String(s ?? "").replace(/[&<>"']/g, c => CONN_ESC[c]);
const CONN_PWSH_Q = /['\u2018\u2019\u201a\u201b]/g;
const connClean = s => String(s ?? "").replace(/[\r\n\0]/g, "");
const quotePwsh = s => `'${connClean(s).replace(CONN_PWSH_Q, m => m + m)}'`;
const quoteBash = s => `'${connClean(s).replace(/'/g, "'\\''")}'`;

function resolveEndpoints(loc, apiOrigin) {
  const pathname = String((loc && loc.pathname) || "/"), origin = String((loc && loc.origin) || "");
  const basePath = pathname.replace(/(?:^|\/)(?:console|api-monitor)\/?$/, "").replace(/\/+$/, "");
  const explicit = apiOrigin ? String(apiOrigin).replace(/\/+$/, "") : "";
  return { basePath, apiRoot: explicit || (origin + basePath), fetchBase: explicit || basePath };
}

function buildSnippets({ apiRoot, model, ctx, apiKeyNeeded, shell }) {
  const root = connClean(apiRoot || "http://127.0.0.1:8080").replace(/\/+$/, ""), v1 = root + "/v1";
  const mdl = connClean(model || "basalt"), maxCtx = Math.max(1024, Number(ctx) || 32768);
  const maxOut = Math.max(4096, Math.min(32768, Math.floor(maxCtx / 8)));
  const token = apiKeyNeeded ? "<YOUR_API_KEY>" : "basalt-local", sh = shell === "pwsh" ? "pwsh" : "bash";
  const urlArg = root !== "http://127.0.0.1:8080" ? " --url " + (sh === "pwsh" ? quotePwsh(root) : quoteBash(root)) : "";
  const fmtEnv = pairs => pairs.map(([k, v]) => sh === "pwsh" ? `$env:${k} = ${quotePwsh(v)}` : `export ${k}=${quoteBash(v)}`).join("\n");

  const claudePairs = [
    ["ANTHROPIC_BASE_URL", root], ["ANTHROPIC_AUTH_TOKEN", token], ["ANTHROPIC_MODEL", mdl],
    ["ANTHROPIC_SMALL_FAST_MODEL", mdl], ["ANTHROPIC_DEFAULT_SONNET_MODEL", mdl],
    ["ANTHROPIC_DEFAULT_OPUS_MODEL", mdl], ["ANTHROPIC_DEFAULT_HAIKU_MODEL", mdl],
    ["CLAUDE_CODE_MAX_CONTEXT_TOKENS", String(maxCtx)], ["CLAUDE_CODE_MAX_OUTPUT_TOKENS", String(maxOut)],
    ["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"], ["DISABLE_AUTOUPDATER", "1"], ["DISABLE_TELEMETRY", "1"],
  ];
  if (maxCtx <= 40960) claudePairs.push(["CLAUDE_CODE_SIMPLE", "1"]);
  const claude = { code: fmtEnv(claudePairs), cli: `basalt connect claude${urlArg} --exec` };

  const codexToml = [
    `model = ${JSON.stringify(mdl)}`, 'model_provider = "basalt"',
    `model_context_window = ${maxCtx}`, `model_auto_compact_token_limit = ${Math.floor(maxCtx * 0.55)}`,
    "", "[model_providers.basalt]", 'name = "Basalt Local"', `base_url = ${JSON.stringify(v1)}`,
    'wire_api = "responses"', 'env_key = "OPENAI_API_KEY"', "stream_idle_timeout_ms = 600000",
    "", "[model_providers.basalt.capabilities]", 'remote_compaction = "unsupported"',
  ].join("\n");
  const codex = { code: codexToml, env: fmtEnv([["OPENAI_API_KEY", token]]), cli: `basalt connect codex${urlArg} --exec` };

  const chatBody = JSON.stringify({ model: mdl, messages: [{ role: "user", content: "Hello" }] });
  const openaiCode = sh === "pwsh"
    ? `Invoke-RestMethod -Method Post -Uri ${quotePwsh(v1 + "/chat/completions")} -Headers @{ Authorization = ${quotePwsh("Bearer " + token)} } -ContentType 'application/json' -Body ${quotePwsh(chatBody)}`
    : `curl -sS ${quoteBash(v1 + "/chat/completions")} -H 'Content-Type: application/json' -H ${quoteBash("Authorization: Bearer " + token)} -d ${quoteBash(chatBody)}`;
  const openai = { baseUrl: v1, model: mdl, code: openaiCode };

  const opencodeObj = {
    provider: {
      basalt: {
        npm: "@ai-sdk/openai-compatible", name: "Basalt Local",
        options: { baseURL: v1, apiKey: token },
        models: { [mdl]: { name: mdl, limit: { context: maxCtx, input: maxCtx, output: maxOut }, reasoning: true, options: { reasoning_content: true } } },
      },
    },
  };
  return { claude, codex, openai, opencode: { code: JSON.stringify(opencodeObj, null, 2) } };
}

function buildVerifyRequest(tab, fetchBase, model, rawKey) {
  const base = String(fetchBase || "").replace(/\/+$/, ""), headers = { "Content-Type": "application/json" };
  if (rawKey) headers.Authorization = `Bearer ${rawKey}`;
  const prompt = "Reply with exactly one word: pong";
  if (tab === "claude") {
    headers["anthropic-version"] = "2023-06-01";
    return { url: `${base}/v1/messages`, headers, body: { model, max_tokens: 64, stream: true, thinking: { type: "disabled" }, messages: [{ role: "user", content: prompt }] } };
  }
  if (tab === "codex") {
    return { url: `${base}/v1/responses`, headers, body: { model, max_output_tokens: 64, stream: true, reasoning: { effort: "none" }, input: prompt } };
  }
  return { url: `${base}/v1/chat/completions`, headers, body: { model, max_tokens: 64, stream: true, reasoning_effort: "none", chat_template_kwargs: { enable_thinking: false }, messages: [{ role: "user", content: prompt }] } };
}

function extractVerifyText(tab, obj, stream = false) {
  if (!obj || typeof obj !== "object") return "";
  if (tab === "claude") {
    if (obj.type === "content_block_delta" && obj.delta && obj.delta.type === "text_delta") return String(obj.delta.text || "");
    return !stream && Array.isArray(obj.content) ? obj.content.filter(b => b && b.type === "text").map(b => b.text || "").join("") : "";
  }
  if (tab === "codex") {
    if (obj.type === "response.output_text.delta" && typeof obj.delta === "string") return obj.delta;
    if (stream) return "";
    const out = (obj.response && obj.response.output) || obj.output;
    return Array.isArray(out) ? out.flatMap(it => Array.isArray(it && it.content) ? it.content : []).map(c => c && c.text || "").join("") : "";
  }
  const ch = obj.choices && obj.choices[0];
  if (ch && ch.delta && typeof ch.delta.content === "string") return ch.delta.content;
  return !stream && ch && ch.message && typeof ch.message.content === "string" ? ch.message.content : "";
}

function extractVerifyError(obj) {
  if (!obj || typeof obj !== "object") return "";
  if (obj.type === "error") return String((obj.error && obj.error.message) || obj.message || "stream error");
  if (obj.type === "response.failed") return String((obj.response && obj.response.error && obj.response.error.message) || "response failed");
  if (obj.error) return String(typeof obj.error === "object" ? (obj.error.message || "stream error") : obj.error);
  return "";
}

if (typeof module !== "undefined") {
  module.exports = { connEsc, quotePwsh, quoteBash, resolveEndpoints, buildSnippets, buildVerifyRequest, extractVerifyText, extractVerifyError };
}

const BTConnect = (typeof document === "undefined") ? null : (function () {
  const t = (k, p) => BTI18N.t(k, p);
  const TABS = [["claude", "Claude Code"], ["codex", "Codex"], ["openai", "OpenAI / curl"], ["opencode", "OpenCode"]];
  const ICO = {
    copy: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M10.5 5.5V4.5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v4a2 2 0 0 0 2 2h1"/><rect x="5.5" y="5.5" width="8" height="8" rx="2"/></svg>`,
    check: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7"/></svg>`,
    close: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>`,
  };
  let host = null, tab = "claude", returnTo = null, verifying = false, verifyCtl = null, verifyRes = null;
  let shell = /Win/i.test(String((typeof navigator !== "undefined" && (navigator.platform || navigator.userAgent)) || "")) ? "pwsh" : "bash";
  let copiedKey = "", copyTimer = 0, healthKeyNeeded = null;

  function activeInfo() {
    const M = typeof BTBar !== "undefined" && BTBar ? BTBar.snapshot() : null;
    const ep = resolveEndpoints(typeof location !== "undefined" ? location : null, typeof window !== "undefined" ? window.BT_API_ORIGIN : "");
    const model = (typeof BTBar !== "undefined" && BTBar && BTBar.model()) || ((M && M.engine) || {}).model || "basalt";
    const row = M && (M.models || []).find(m => m.id === model);
    const ctx = ((M && M.engine) || {}).max_context || (row && (row.context_length || (row.meta && row.meta.n_ctx))) || 32768;
    const hasKey = typeof BTLock !== "undefined" && BTLock ? !!BTLock.key() : false;
    return { ...ep, model, ctx, apiKeyNeeded: healthKeyNeeded !== null ? healthKeyNeeded : hasKey,
             loaded: row ? (row.status?.value === "loaded" && row.parked_mib == null) : (!!((M && M.engine) || {}).model && !(M && Array.isArray(M.models) && M.models.length > 0)) };
  }

  function probeHealth() {
    if (typeof fetch !== "function") return;
    const ep = resolveEndpoints(typeof location !== "undefined" ? location : null, typeof window !== "undefined" ? window.BT_API_ORIGIN : "");
    fetch(`${ep.basePath}/health`, { cache: "no-store" }).then(r => r && r.ok ? r.json() : null)
      .then(j => { if (j && typeof j.api_key === "boolean" && healthKeyNeeded !== j.api_key) { healthKeyNeeded = j.api_key; render(); } })
      .catch(() => {});
  }

  async function verify() {
    if (verifying || typeof fetch !== "function") return;
    const info = activeInfo();
    if (!info.loaded) { verifyRes = { ok: false, text: t("chat.noModel") }; render(); return; }
    verifying = true; verifyRes = { pending: true, text: t("connect.verifying") }; render();
    const rawKey = typeof BTLock !== "undefined" && BTLock ? BTLock.key() || "" : "";
    const req = buildVerifyRequest(tab, info.fetchBase, info.model, rawKey);
    const ctl = verifyCtl = new AbortController(), t0 = performance.now();
    try {
      const r = await fetch(req.url, { method: "POST", signal: ctl.signal, headers: req.headers, body: JSON.stringify(req.body) });
      if (!r.ok) {
        const msg = await r.json().then(j => (j.error && j.error.message) || j.message, () => null);
        throw new Error(`HTTP ${r.status}${msg ? ": " + msg : ""}`);
      }
      const ctype = (r.headers && r.headers.get && r.headers.get("content-type")) || "";
      let text = "", ttft = null, timings = null, chunks = 0, end = t0;
      if (ctype.includes("text/event-stream") && r.body && r.body.getReader) {
        const reader = r.body.getReader(), dec = new TextDecoder();
        let buf = "";
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let idx;
          while ((idx = buf.search(/\r?\n\r?\n/)) >= 0) {
            const frame = buf.slice(0, idx); buf = buf.slice(idx).replace(/^\r?\n\r?\n/, "");
            const data = frame.split(/\r?\n/).filter(l => l.startsWith("data:")).map(l => l.slice(5).replace(/^ /, "")).join("\n");
            if (!data || data === "[DONE]") continue;
            let obj = null;
            try { obj = JSON.parse(data); } catch (_) { continue; }
            const err = extractVerifyError(obj);
            if (err) throw new Error(err);
            if (obj && obj.timings) timings = obj.timings;
            const piece = extractVerifyText(tab, obj, true);
            if (piece) { if (ttft === null) ttft = performance.now() - t0; end = performance.now(); chunks++; text += piece; }
          }
        }
      } else {
        const j = await r.json().catch(() => null);
        const err = extractVerifyError(j);
        if (err) throw new Error(err);
        if (j && j.timings) timings = j.timings;
        text = extractVerifyText(tab, j, false); end = performance.now();
      }
      const elapsedMs = Math.max(1, Math.round(end - t0));
      const ttftMs = ttft !== null ? Math.round(ttft) : (timings && timings.prompt_ms >= 0 ? Math.round(timings.prompt_ms) : null);
      const tps = timings && timings.predicted_per_second > 0 ? timings.predicted_per_second
        : (ttft !== null && chunks > 1 && end - (t0 + ttft) > 0 ? (chunks - 1) / ((end - (t0 + ttft)) / 1000) : null);
      const parts = [/\bpong\b/i.test(text) ? "PASS" : "OK"];
      if (tps) parts.push(`${tps.toFixed(1)} tok/s`);
      parts.push(ttftMs !== null ? `TTFT ${ttftMs} ms` : `${elapsedMs} ms`);
      verifyRes = { ok: true, text: parts.join(" · ") };
    } catch (e) {
      if (e && e.name === "AbortError") return;
      verifyRes = { ok: false, text: `FAIL · ${e && e.message || String(e)}` };
    } finally {
      if (verifyCtl === ctl) verifyCtl = null;
      verifying = false; render();
    }
  }

  function copyItem(key, val) {
    (typeof BTBar !== "undefined" && BTBar && BTBar.copy ? BTBar.copy(val) : Promise.resolve(false)).then(ok => {
      if (!ok) return;
      copiedKey = key; render();
      clearTimeout(copyTimer); copyTimer = setTimeout(() => { copiedKey = ""; render(); }, 1500);
    });
  }
  function copyBtn(k, val, label) {
    const ok = copiedKey === k;
    return `<button type="button" class="btn sm q${ok ? " ok" : ""}" data-cp="${connEsc(k)}" data-val="${connEsc(val)}">${ok ? ICO.check : ICO.copy}<span>${connEsc(ok ? t("topbar.copied") : label || t("monitor.copy"))}</span></button>`;
  }

  function render() {
    if (!host) return;
    const info = activeInfo(), sn = buildSnippets({ ...info, shell });
    const tabs = TABS.map(([id, label]) => `<button type="button" role="tab" aria-selected="${tab === id}" data-ctab="${id}">${connEsc(label)}</button>`).join("");
    const shToggle = tab !== "opencode" ? `<div class="tog" role="group" aria-label="Shell"><button type="button" data-sh="pwsh" aria-pressed="${shell === "pwsh"}">PowerShell</button><span aria-hidden="true">·</span><button type="button" data-sh="bash" aria-pressed="${shell === "bash"}">Bash</button></div>` : "";
    let body = "";
    if (tab === "claude") {
      body = `<div class="cn-sec"><div class="cn-sh"><span>${connEsc(t("connect.envVars"))}</span>${shToggle}${copyBtn("claude", sn.claude.code)}</div><pre class="cn-pre"><code>${connEsc(sn.claude.code)}</code></pre></div>`
        + `<div class="cn-sec"><div class="cn-sh"><span>${connEsc(t("connect.cliOneLiner"))}</span>${copyBtn("claude-cli", sn.claude.cli)}</div><pre class="cn-pre one"><code>${connEsc(sn.claude.cli)}</code></pre></div>`;
    } else if (tab === "codex") {
      body = `<div class="cn-sec"><div class="cn-sh"><span>~/.codex/config.toml</span>${copyBtn("codex-toml", sn.codex.code)}</div><pre class="cn-pre"><code>${connEsc(sn.codex.code)}</code></pre></div>`
        + `<div class="cn-sec"><div class="cn-sh"><span>OPENAI_API_KEY</span>${shToggle}${copyBtn("codex-env", sn.codex.env)}</div><pre class="cn-pre one"><code>${connEsc(sn.codex.env)}</code></pre></div>`
        + `<div class="cn-sec"><div class="cn-sh"><span>${connEsc(t("connect.cliOneLiner"))}</span>${copyBtn("codex-cli", sn.codex.cli)}</div><pre class="cn-pre one"><code>${connEsc(sn.codex.cli)}</code></pre></div>`;
    } else if (tab === "openai") {
      body = `<div class="cn-kv"><div class="cn-row"><span class="cn-k">Base URL</span><code>${connEsc(sn.openai.baseUrl)}</code>${copyBtn("oai-url", sn.openai.baseUrl)}</div>`
        + `<div class="cn-row"><span class="cn-k">${connEsc(t("bench.model"))}</span><code>${connEsc(sn.openai.model)}</code>${copyBtn("oai-mdl", sn.openai.model)}</div></div>`
        + `<div class="cn-sec"><div class="cn-sh"><span>${shell === "pwsh" ? "PowerShell" : "curl"}</span>${shToggle}${copyBtn("oai-cmd", sn.openai.code)}</div><pre class="cn-pre"><code>${connEsc(sn.openai.code)}</code></pre></div>`;
    } else {
      body = `<div class="cn-sec"><div class="cn-sh"><span>opencode.json</span>${copyBtn("oc-json", sn.opencode.code)}</div><pre class="cn-pre"><code>${connEsc(sn.opencode.code)}</code></pre></div>`;
    }
    const ae = document.activeElement, fk = ae && host.contains && host.contains(ae) ? (
      ae.dataset && ae.dataset.ctab ? `[data-ctab="${ae.dataset.ctab}"]` : ae.dataset && ae.dataset.sh ? `[data-sh="${ae.dataset.sh}"]`
      : ae.dataset && ae.dataset.cp ? `[data-cp="${ae.dataset.cp}"]` : ae.hasAttribute && ae.hasAttribute("data-verify") ? "[data-verify]" : ""
    ) : "";
    const vCls = !verifyRes ? "" : verifyRes.pending ? " wait" : verifyRes.ok ? " ok" : " bad";
    host.innerHTML = `<section class="cnp" role="dialog" aria-modal="true" aria-label="${connEsc(t("connect.title"))}" tabindex="-1">`
      + `<div class="cnh"><h2>${connEsc(t("connect.title"))}</h2><span class="cn-meta">${connEsc(info.model)} · ${connEsc(String(info.ctx))} ctx${info.apiKeyNeeded ? " · " + connEsc(t("ui.apiKeyRequired")) : ""}</span>`
      + `<button type="button" class="xb" data-cclose aria-label="${connEsc(t("topbar.close"))}">${ICO.close}</button></div>`
      + `<div class="cn-tabs" role="tablist">${tabs}</div><div class="cn-body">${body}</div>`
      + `<div class="cn-foot"><button type="button" class="btn sm" data-verify${verifying ? ' aria-disabled="true"' : ""}>${connEsc(t("connect.verify"))}</button>`
      + `<span class="cn-res${vCls}" role="status">${verifyRes ? connEsc(verifyRes.text) : ""}</span></div></section>`;
    if (fk) { const el = host.querySelector(fk); if (el && el.getAttribute && el.getAttribute("aria-disabled") !== "true") el.focus({ preventScroll: true }); }
  }

  function close() {
    if (!host) return;
    verifyCtl?.abort(); verifyCtl = null; verifying = false; clearTimeout(copyTimer);
    host.remove(); host = null;
    document.removeEventListener("keydown", onKey, true);
    if (typeof BTBar !== "undefined" && BTBar) BTBar.refresh();
    if (returnTo && document.contains(returnTo)) returnTo.focus();
  }
  function onKey(e) { if (e.key === "Escape" && host) { e.stopPropagation(); close(); } }

  function open(initialTab) {
    if (initialTab && TABS.some(([id]) => id === initialTab)) tab = initialTab;
    close(); verifyRes = null; returnTo = document.activeElement;
    host = document.createElement("div"); host.className = "scrim cnm"; document.body.append(host);
    host.addEventListener("mousedown", e => { if (e.target === host) close(); });
    host.addEventListener("click", e => {
      const el = e.target.closest("[data-ctab],[data-sh],[data-cp],[data-verify],[data-cclose]");
      if (!el || el.getAttribute("aria-disabled") === "true") return;
      if (el.dataset.ctab) { tab = el.dataset.ctab; verifyRes = null; render(); }
      else if (el.dataset.sh) { shell = el.dataset.sh; render(); }
      else if (el.dataset.cp) copyItem(el.dataset.cp, el.dataset.val);
      else if (el.hasAttribute("data-verify")) verify();
      else if (el.hasAttribute("data-cclose")) close();
    });
    document.addEventListener("keydown", onKey, true);
    render(); host.querySelector(".cnp")?.focus({ preventScroll: true }); probeHealth();
    if (typeof BTBar !== "undefined" && BTBar) BTBar.refresh();
  }

  BTI18N.onChange(() => { if (host) render(); });
  return { open, close, toggle: tName => host ? close() : open(tName), isOpen: () => !!host };
})();
