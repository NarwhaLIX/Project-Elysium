"""1-command CLI agent hookup (`basalt connect`) for Claude Code, Codex CLI, OpenCode, and curl."""
from __future__ import annotations

import argparse, difflib, json, os, re, shlex, shutil, signal, subprocess, sys, tempfile, time, tomllib
import urllib.error, urllib.parse, urllib.request
from pathlib import Path

TARGETS = ("claude", "codex", "opencode", "curl")
DEFAULT_URL, DEFAULT_CTX, _STREAM_IDLE_MS = "http://127.0.0.1:8080", 32768, 600000
_PWSH_QUOTES = ("'", "\u2018", "\u2019", "\u201a", "\u201b")
_CODEX_PROVIDER = "basalt"
_CODEX_SECTIONS = frozenset({f"model_providers.{_CODEX_PROVIDER}", f"model_providers.{_CODEX_PROVIDER}.capabilities"})
_CODEX_TOP_KEYS = ("model", "model_provider", "model_context_window", "model_auto_compact_token_limit")


def _check_safe(name: str, val: str) -> str:
    if any(c in val for c in ("\r", "\n", "\0")):
        raise ValueError(f"{name} must not contain CR, LF, or NUL")
    return val


def validate_url(raw: str) -> str:
    """Validate an http/https server root URL (blocking file:// SSRF & control chars) and strip trailing /v1."""
    parsed = urllib.parse.urlsplit(_check_safe("url", raw.strip()))
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
        raise ValueError(f"invalid server URL {raw!r}: expected http(s)://HOST[:PORT]")
    try:
        port = parsed.port
    except ValueError as e:
        raise ValueError(f"invalid port in server URL {raw!r}: {e}") from None
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"invalid port {port} in server URL {raw!r}: expected 1..65535")
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def quote_pwsh(val: str) -> str:
    """PowerShell 5.1 single-quoted literal escaping ASCII ' and all 4 Unicode curly single-quote delimiters."""
    out = _check_safe("value", val)
    for q in _PWSH_QUOTES:
        out = out.replace(q, q + q)
    return f"'{out}'"


def quote_bash(val: str) -> str:
    return shlex.quote(_check_safe("value", val))


def _format_env_exports(env: dict[str, str], shell: str) -> str:
    return "\n".join(f"$env:{k} = {quote_pwsh(v)}" if shell == "pwsh" else f"export {k}={quote_bash(v)}" for k, v in env.items())


def _opener(url: str) -> urllib.request.OpenerDirector:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return urllib.request.build_opener(urllib.request.ProxyHandler({})) if (
        host in ("localhost", "127.0.0.1", "::1") or host.startswith("127.")) else urllib.request.build_opener()


def _http_json(url: str, *, method: str = "GET", headers: dict[str, str] | None = None,
               body: dict | None = None, timeout: float = 2.0) -> tuple[int, dict | None, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {**({"Content-Type": "application/json"} if data is not None else {}), **(headers or {})}
    try:
        with _opener(url).open(urllib.request.Request(url, data=data, headers=hdrs, method=method), timeout=timeout) as r:
            return r.status, json.loads(r.read(1 << 20).decode("utf-8")), ""
    except urllib.error.HTTPError as e:
        raw = e.read(1 << 16).decode("utf-8", "replace")
        try: return e.code, json.loads(raw), raw
        except ValueError: return e.code, None, raw
    except (OSError, ValueError) as e:
        return 0, None, str(e)


def probe_server(url: str, api_key: str | None = None, timeout: float = 2.0) -> dict:
    """Auto-probe /health and /v1/models on `url`, returning online status, active model, context, and purity."""
    base, hdrs = validate_url(url), ({"Authorization": f"Bearer {api_key}"} if api_key else {})
    h_code, health, _ = _http_json(f"{base}/health", headers=hdrs, timeout=timeout)
    m_code, models_doc = (0, None) if h_code == 0 else _http_json(f"{base}/v1/models", headers=hdrs, timeout=timeout)[:2]
    online = isinstance(health, dict) and health.get("service") == "basalt"
    rows = (models_doc.get("data") if isinstance(models_doc, dict) else None) or []
    ids = [r["id"] for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)]
    chosen = (health.get("model") if isinstance(health, dict) else None) or next(
        (r["id"] for r in rows if isinstance(r, dict) and (r.get("status") or {}).get("value") == "loaded"), ids[0] if ids else None)
    ctx = int(health.get("max_context") or 0) if isinstance(health, dict) else 0
    if ctx <= 0 and rows:
        m = next((r for r in rows if isinstance(r, dict) and r.get("id") == chosen), rows[0])
        ctx = int(m.get("context_length") or (m.get("meta") or {}).get("n_ctx") or 0) if isinstance(m, dict) else 0
    h = health if isinstance(health, dict) else {}
    idle = h.get("status") == "idle" and chosen is None
    return {"online": online, "health_code": h_code, "models_code": m_code, "status": h.get("status", "offline"),
            "model": None if idle else (chosen or "basalt"), "context": 0 if idle else (ctx if ctx > 0 else DEFAULT_CTX),
            "api_key_required": bool(h.get("api_key")), "purity": h.get("purity"),
            "lossless_certified": bool(h.get("lossless_certified")), "models": ids}


def claude_env(url: str, model: str, context: int, api_key: str | None = None) -> dict[str, str]:
    """Build live-verified Claude Code environment variables (root URL without trailing /v1)."""
    base, token, ctx = validate_url(url), (_check_safe("api_key", api_key) if api_key else "basalt-local"), max(1024, int(context))
    _check_safe("model", model)
    env = {"ANTHROPIC_BASE_URL": base, "ANTHROPIC_AUTH_TOKEN": token, "ANTHROPIC_MODEL": model,
           "ANTHROPIC_SMALL_FAST_MODEL": model, "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
           "ANTHROPIC_DEFAULT_OPUS_MODEL": model, "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
           "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(ctx), "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max(4096, min(32768, ctx // 8))),
           "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1"}
    if ctx <= 40960:
        env["CLAUDE_CODE_SIMPLE"] = "1"
    return env


def merge_claude_settings(existing_text: str | None, env: dict[str, str]) -> str:
    """Non-destructively merge `env` into ~/.claude/settings.json preserving all existing keys."""
    data = json.loads(existing_text) if existing_text and existing_text.strip() else {}
    if not isinstance(data, dict) or not isinstance(cur_env := data.get("env") or {}, dict):
        raise ValueError("settings.json root and 'env' must be JSON objects")
    return json.dumps({**data, "env": {**cur_env, **env}}, indent=2, ensure_ascii=False) + "\n"


def _split_toml_sections(text: str) -> list[tuple[str | None, list[str]]]:
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    in_ml: str | None = None
    for line in text.splitlines(keepends=True):
        if in_ml is None and (st := line.lstrip()).startswith("["):
            m = re.match(r"(\[\[?)\s*([^\]]+?)\s*(\]\]?)\s*(?:#.*)?$", st)
            if m and len(m.group(1)) == len(m.group(3)):
                sections.append((f"[[{m.group(2).strip()}]]" if m.group(1) == "[[" else m.group(2).strip(), [line]))
                continue
        sections[-1][1].append(line)
        i, n = 0, len(line)
        while i < n:
            if in_ml is not None:
                if in_ml == '"""' and line[i] == "\\": i += 2
                elif line.startswith(in_ml, i): in_ml, i = None, i + 3
                else: i += 1
            elif line[i] == "#": break
            elif line.startswith(('"""', "'''"), i): in_ml, i = line[i:i + 3], i + 3
            elif line[i] in ('"', "'"):
                q, i = line[i], i + 1
                while i < n and line[i] != q: i += 2 if (q == '"' and line[i] == "\\") else 1
                i += 1
            else: i += 1
    return sections


def codex_toml_block(url: str, model: str, context: int) -> tuple[dict[str, str], str]:
    base_v1, ctx = f"{validate_url(url)}/v1", max(1024, int(context))
    _check_safe("model", model)
    top = {"model": json.dumps(model), "model_provider": json.dumps(_CODEX_PROVIDER),
           "model_context_window": str(ctx), "model_auto_compact_token_limit": str(int(ctx * 0.55))}
    block = (f'[model_providers.{_CODEX_PROVIDER}]\nname = "Basalt Local"\nbase_url = {json.dumps(base_v1)}\n'
             f'wire_api = "responses"\nenv_key = "OPENAI_API_KEY"\nstream_idle_timeout_ms = {_STREAM_IDLE_MS}\n\n'
             f'[model_providers.{_CODEX_PROVIDER}.capabilities]\nremote_compaction = "unsupported"\n')
    return top, block


def merge_codex_toml(existing_text: str | None, url: str, model: str, context: int) -> str:
    """Section-aware non-destructive ~/.codex/config.toml merge validated via tomllib.loads()."""
    orig = existing_text or ""
    orig_parsed = tomllib.loads(orig) if orig.strip() else {}
    top_vals, provider_block = codex_toml_block(url, model, context)
    sections, seen, new_root = _split_toml_sections(orig), set(), []
    for line in sections[0][1]:
        m = re.match(r"^(\s*)([A-Za-z0-9_-]+)(\s*=\s*)", line)
        if m and m.group(2) in top_vals:
            seen.add(m.group(2))
            new_root.append(f"{m.group(1)}{m.group(2)} = {top_vals[m.group(2)]}\n")
        else:
            new_root.append(line)
    if missing := [f"{k} = {top_vals[k]}\n" for k in _CODEX_TOP_KEYS if k not in seen]:
        if new_root and not new_root[-1].endswith("\n"): new_root[-1] += "\n"
        new_root.extend(missing)
    parts = ["".join(new_root).rstrip("\n"), *["".join(ls).rstrip("\n") for h, ls in sections[1:] if h not in _CODEX_SECTIONS], provider_block.rstrip("\n")]
    merged = "\n\n".join(p for p in parts if p) + "\n"
    new_parsed = tomllib.loads(merged)
    for keep in ("mcp_servers", "profiles"):
        if keep in orig_parsed and new_parsed.get(keep) != orig_parsed.get(keep):
            raise ValueError(f"TOML merge failed to preserve [{keep}]")
    return merged


def merge_opencode_json(existing_text: str | None, url: str, model: str, context: int, api_key: str | None = None) -> str:
    """Non-destructive ~/.config/opencode/opencode.json merge preserving existing providers and models."""
    base_v1, token, ctx = f"{validate_url(url)}/v1", (_check_safe("api_key", api_key) if api_key else "basalt-local"), max(1024, int(context))
    _check_safe("model", model)
    data = json.loads(existing_text) if existing_text and existing_text.strip() else {}
    if not isinstance(data, dict):
        raise ValueError("opencode.json root must be a JSON object")
    providers = dict(data.get("provider") or {})
    cur = dict(providers.get("basalt") or {})
    models = {**dict(cur.get("models") or {}), model: {
        "name": model, "limit": {"context": ctx, "input": ctx, "output": max(4096, min(32768, ctx // 8))},
        "reasoning": True, "options": {"reasoning_content": True}}}
    providers["basalt"] = {**cur, "npm": "@ai-sdk/openai-compatible", "name": "Basalt Local",
                           "options": {**dict(cur.get("options") or {}), "baseURL": base_v1, "apiKey": token}, "models": models}
    return json.dumps({**data, "provider": providers}, indent=2, ensure_ascii=False) + "\n"


def _write_atomic_bytes(dest: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        if os.name != "nt": os.chmod(tmp, 0o600)
        os.replace(tmp, str(dest))
    except BaseException:
        try: os.unlink(tmp)
        except OSError: pass
        raise


def atomic_write_config(target: Path, new_text: str, *, dry_run: bool = False, secrets: tuple[str, ...] = ()) -> dict:
    """Symlink-safe atomic write with timestamped 0o600 backup and redacted --dry-run diff."""
    real = target.resolve(strict=False) if target.is_symlink() else target
    old = real.read_text(encoding="utf-8") if real.exists() else None
    if old == new_text:
        return {"action": "unchanged", "path": str(real), "backup": None, "diff": ""}
    diff = "".join(difflib.unified_diff((old or "").splitlines(keepends=True), new_text.splitlines(keepends=True),
                                        fromfile=f"{real.name} (before)", tofile=f"{real.name} (after)"))
    for secret in secrets:
        if secret and secret != "basalt-local": diff = diff.replace(secret, "***REDACTED***")
    if dry_run:
        return {"action": "would_create" if old is None else "would_merge", "path": str(real), "backup": None, "diff": diff}
    real.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if old is not None:
        ts, idx = time.strftime("%Y%m%d-%H%M%S"), 1
        cand = real.with_name(f"{real.name}.basalt-bak-{ts}")
        while cand.exists():
            cand, idx = real.with_name(f"{real.name}.basalt-bak-{ts}-{idx}"), idx + 1
        _write_atomic_bytes(cand, old.encode("utf-8"))
        backup = cand
    _write_atomic_bytes(real, new_text.encode("utf-8"))
    return {"action": "created" if old is None else "merged", "path": str(real), "backup": str(backup) if backup else None, "diff": diff}


def _curl_snippets(url: str, model: str, api_key: str | None, shell: str) -> str:
    base, token = validate_url(url), _check_safe("api_key", api_key) if api_key else "basalt-local"
    _check_safe("model", model)
    oai = json.dumps({"model": model, "messages": [{"role": "user", "content": "Hello"}]})
    ant = json.dumps({"model": model, "max_tokens": 256, "messages": [{"role": "user", "content": "Hello"}]})
    rsp = json.dumps({"model": model, "input": "Hello"})
    q = quote_pwsh if shell == "pwsh" else quote_bash
    if shell == "pwsh":
        return (f"# OpenAI Chat Completions\nInvoke-RestMethod -Method Post -Uri {q(base + '/v1/chat/completions')} -Headers @{{ Authorization = {q('Bearer ' + token)} }} -ContentType 'application/json' -Body {q(oai)}\n\n"
                f"# Anthropic Messages\nInvoke-RestMethod -Method Post -Uri {q(base + '/v1/messages')} -Headers @{{ 'x-api-key' = {q(token)}; 'anthropic-version' = '2023-06-01' }} -ContentType 'application/json' -Body {q(ant)}\n\n"
                f"# OpenAI Responses\nInvoke-RestMethod -Method Post -Uri {q(base + '/v1/responses')} -Headers @{{ Authorization = {q('Bearer ' + token)} }} -ContentType 'application/json' -Body {q(rsp)}")
    return (f"# OpenAI Chat Completions\ncurl -sS {q(base + '/v1/chat/completions')} -H 'Content-Type: application/json' -H {q('Authorization: Bearer ' + token)} -d {q(oai)}\n\n"
            f"# Anthropic Messages\ncurl -sS {q(base + '/v1/messages')} -H 'Content-Type: application/json' -H {q('x-api-key: ' + token)} -H 'anthropic-version: 2023-06-01' -d {q(ant)}\n\n"
            f"# OpenAI Responses\ncurl -sS {q(base + '/v1/responses')} -H 'Content-Type: application/json' -H {q('Authorization: Bearer ' + token)} -d {q(rsp)}")


def _find_tool(name: str) -> str | None:
    if (hit := shutil.which(name)): return hit
    cand = Path.home() / ".local" / "bin" / "claude.exe"
    return str(cand) if name == "claude" and os.name == "nt" and cand.is_file() else None


_CMD_META_RE = re.compile(r"[&|<>^%!\r\n]")


def _resolve_node_cmd_shim(shim_path: str) -> list[str] | None:
    """Resolve a standard npm/pnpm/yarn Windows .cmd Node wrapper to [node_exe, script_js] without cmd.exe."""
    p = Path(shim_path)
    try:
        text = p.read_text(encoding="utf-8", errors="replace")[:65536]
    except OSError:
        return None
    m = re.search(
        r'(?:node(?:\.exe)?|%_prog%)["\s]+(?:"(?:%~dp0|%dp0%)[\\/]?([^"\r\n]+\.(?:[cm]?js))"|(?:%~dp0|%dp0%)[\\/]?([^\s"\r\n]+\.(?:[cm]?js)))\s+%\*',
        text, re.IGNORECASE,
    )
    if not m:
        return None
    rel = (m.group(1) or m.group(2) or "").replace("/", "\\").lstrip("\\")
    script = (p.parent / rel).resolve()
    if not script.is_file():
        return None
    local_node = p.parent / "node.exe"
    node = str(local_node) if local_node.is_file() else shutil.which("node")
    return [node, str(script)] if node else None


def _exec_child(cmd: list[str], env: dict[str, str]) -> int:
    """Replace this process on POSIX (direct TTY/SIGINT delivery); on Windows bypass .cmd Node shims or reject unsafe metacharacters and ignore SIGINT while waiting."""
    if os.name != "nt":
        os.execvpe(cmd[0], cmd, env)
    run_cmd = list(cmd)
    if run_cmd and run_cmd[0].lower().endswith((".cmd", ".bat")):
        resolved = _resolve_node_cmd_shim(run_cmd[0])
        if resolved is not None:
            run_cmd = [*resolved, *run_cmd[1:]]
        else:
            for arg in run_cmd[1:]:
                if _CMD_META_RE.search(arg):
                    raise ValueError(f"refusing unsafe cmd.exe metacharacter in argument for {run_cmd[0]!r}: {arg!r}")
    prev_sigint = None
    try:
        prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError, AttributeError):
        prev_sigint = None
    try:
        return subprocess.Popen(run_cmd, env=env).wait()
    finally:
        if prev_sigint is not None:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
            except (ValueError, OSError, AttributeError):
                pass


def build_exec_invocation(target: str, url: str, model: str, context: int, api_key: str | None,
                          extra_args: list[str], exe: str) -> tuple[list[str], dict[str, str]]:
    """Build `(cmd, extra_env)` for `--exec` on `claude` or `codex`."""
    if target == "claude":
        return [exe, *extra_args], claude_env(url, model, context, api_key)
    if target == "codex":
        base_v1, ctx, p = f"{validate_url(url)}/v1", max(1024, int(context)), _CODEX_PROVIDER
        _check_safe("model", model)
        token = _check_safe("api_key", api_key) if api_key else "basalt-local"
        return ([exe, "-c", f"model={json.dumps(model)}", "-c", f"model_provider={json.dumps(p)}",
                 "-c", f"model_context_window={ctx}", "-c", f"model_auto_compact_token_limit={int(ctx * 0.55)}",
                 "-c", f"model_providers.{p}.base_url={json.dumps(base_v1)}", "-c", f'model_providers.{p}.wire_api="responses"',
                 "-c", f'model_providers.{p}.env_key="OPENAI_API_KEY"', "-c", f"model_providers.{p}.stream_idle_timeout_ms={_STREAM_IDLE_MS}",
                 "-c", f'model_providers.{p}.capabilities.remote_compaction="unsupported"', *extra_args], {"OPENAI_API_KEY": token})
    raise ValueError(f"--exec is supported for claude and codex, not {target!r}")


def _wire_headers(target: str, api_key: str | None) -> dict[str, str]:
    token = api_key or "basalt-local"
    if target == "claude":
        return {"Content-Type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": token,
                **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
    return {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}


def _stream_pong_check(target: str, base: str, model: str, api_key: str | None, timeout: float = 30.0) -> dict:
    prompt = "Reply with exactly one word: pong"
    ep, payload = (
        (f"{base}/v1/messages", {"model": model, "max_tokens": 256, "stream": True, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": prompt}]}) if target == "claude"
        else (f"{base}/v1/responses", {"model": model, "stream": True, "max_output_tokens": 256, "reasoning": {"effort": "none"}, "input": prompt}) if target == "codex"
        else (f"{base}/v1/chat/completions", {"model": model, "max_tokens": 256, "stream": True, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": prompt}]}))
    req = urllib.request.Request(ep, data=json.dumps(payload).encode("utf-8"), headers=_wire_headers(target, api_key), method="POST")
    t0, t_first, pieces, chunks, usage_tokens, server_tps = time.perf_counter(), None, [], 0, 0, 0.0
    try:
        with _opener(ep).open(req, timeout=timeout) as resp:
            status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or (body := line[5:].strip()) in ("", "[DONE]"): continue
                try: ev = json.loads(body)
                except ValueError: continue
                if not isinstance(ev, dict): continue
                tm = ev.get("timings") if isinstance(ev.get("timings"), dict) else (ev.get("response") or {}).get("timings") if isinstance(ev.get("response"), dict) else None
                if isinstance(tm, dict):
                    tps = tm.get("predicted_per_second")
                    if isinstance(tps, (int, float)) and not isinstance(tps, bool) and tps > 0:
                        server_tps = float(tps)
                txt, any_tok = "", False
                if target == "claude":
                    dl = ev.get("delta") if isinstance(ev.get("delta"), dict) else {}
                    if ev.get("type") == "content_block_delta":
                        if dl.get("type") == "text_delta": txt = str(dl.get("text") or ""); any_tok = bool(txt)
                        elif dl.get("type") == "thinking_delta": any_tok = bool(dl.get("thinking"))
                    elif ev.get("type") == "message_delta": usage_tokens = int((ev.get("usage") or {}).get("output_tokens") or usage_tokens)
                elif target == "codex":
                    et = ev.get("type")
                    if et == "response.output_text.delta": txt = str(ev.get("delta") or ""); any_tok = bool(txt)
                    elif et in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"): any_tok = bool(ev.get("delta"))
                    elif et == "response.completed": usage_tokens = int(((ev.get("response") or {}).get("usage") or {}).get("output_tokens") or usage_tokens)
                else:
                    ch = (ev.get("choices") or [{}])[0]
                    dl = (ch.get("delta") or {}) if isinstance(ch, dict) else {}
                    txt = str(dl.get("content") or "")
                    any_tok = bool(txt or dl.get("reasoning_content") or dl.get("reasoning"))
                    if isinstance(ev.get("usage"), dict): usage_tokens = int(ev["usage"].get("completion_tokens") or usage_tokens)
                if any_tok:
                    t_first = time.perf_counter() if t_first is None else t_first
                    chunks += 1
                if txt: pieces.append(txt)
        t_end = time.perf_counter()
    except urllib.error.HTTPError as e:
        raw = e.read(1 << 16).decode("utf-8", "replace")
        msg = raw.strip()
        try:
            doc = json.loads(raw)
            if isinstance(doc, dict):
                err = doc.get("error")
                msg = (err.get("message") if isinstance(err, dict) else err) or msg
        except ValueError: pass
        return {"ok": False, "status": e.code, "text": "", "ttft_ms": None, "tok_s": None, "error": str(msg or e)}
    except (OSError, ValueError) as e:
        return {"ok": False, "status": 0, "text": "", "ttft_ms": None, "tok_s": None, "error": str(e)}
    text = "".join(pieces).strip()
    ttft_ms = round(((t_first if t_first is not None else t_end) - t0) * 1000.0, 1)
    toks = usage_tokens if usage_tokens > 0 else chunks
    tok_s = (round(server_tps, 1) if server_tps > 0 else
             round((toks - 1) / (t_end - t_first), 1) if toks > 1 and t_first is not None and (t_end - t_first) >= 0.005 else
             round(toks / max(t_end - t0, 1e-4), 1) if toks > 0 else 0.0)
    ok = status == 200 and "pong" in text.lower()
    return {"ok": ok, "status": status, "text": text, "ttft_ms": ttft_ms, "tok_s": tok_s, "error": "" if ok else f"expected 'pong' in assistant text, got {text!r}"}


def _parse_args_obj(raw) -> dict:
    if isinstance(raw, dict): return raw
    if isinstance(raw, str):
        try: return obj if isinstance(obj := json.loads(raw), dict) else {}
        except ValueError: return {}
    return {}


def _tool_call_check(target: str, base: str, model: str, api_key: str | None, timeout: float = 30.0) -> dict:
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    prompt = "What is the weather in Paris? Use the get_weather tool."
    ep, payload = (
        (f"{base}/v1/messages", {"model": model, "max_tokens": 512, "stream": False, "messages": [{"role": "user", "content": prompt}],
                                 "tools": [{"name": "get_weather", "description": "Get weather for a city", "input_schema": schema}]}) if target == "claude"
        else (f"{base}/v1/responses", {"model": model, "stream": False, "max_output_tokens": 512, "input": prompt,
                                       "tools": [{"type": "function", "name": "get_weather", "description": "Get weather for a city", "parameters": schema}]}) if target == "codex"
        else (f"{base}/v1/chat/completions", {"model": model, "max_tokens": 512, "stream": False, "messages": [{"role": "user", "content": prompt}],
                                              "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city", "parameters": schema}}]}))
    status, doc, err = _http_json(ep, method="POST", headers=_wire_headers(target, api_key), body=payload, timeout=timeout)
    if status != 200 or not isinstance(doc, dict):
        return {"ok": False, "status": status, "tool": None, "city": None, "error": err or f"HTTP {status}"}
    tool_name, args_obj = None, {}
    if target == "claude":
        if (blk := next((b for b in (doc.get("content") or ()) if isinstance(b, dict) and b.get("type") == "tool_use"), None)):
            tool_name, args_obj = blk.get("name"), _parse_args_obj(blk.get("input"))
    elif target == "codex":
        if (item := next((x for x in (doc.get("output") or ()) if isinstance(x, dict) and x.get("type") == "function_call"), None)):
            tool_name, args_obj = item.get("name"), _parse_args_obj(item.get("arguments"))
    else:
        msg = ((doc.get("choices") or [{}])[0] or {}).get("message") or {}
        if (tc := next((c for c in (msg.get("tool_calls") or ()) if isinstance(c, dict) and isinstance(c.get("function"), dict)), None)):
            tool_name, args_obj = tc["function"].get("name"), _parse_args_obj(tc["function"].get("arguments"))
    city = args_obj.get("city")
    ok = tool_name == "get_weather" and isinstance(city, str) and "paris" in city.lower()
    return {"ok": ok, "status": status, "tool": tool_name, "city": city, "error": "" if ok else f"expected get_weather(city~'Paris'), got {tool_name}({args_obj!r})"}


def run_check(target: str, url: str, model: str, api_key: str | None = None, timeout: float = 30.0) -> dict:
    """Run live 2-call wire compatibility check (streaming pong + get_weather tool call)."""
    base = validate_url(url)
    pong, tool = _stream_pong_check(target, base, model, api_key, timeout=timeout), _tool_call_check(target, base, model, api_key, timeout=timeout)
    return {"ok": bool(pong["ok"] and tool["ok"]), "target": target, "url": base, "model": model, "stream_pong": pong, "tool_call": tool}


def config_path_for(target: str, home: Path | None = None) -> Path:
    root = home if home is not None else Path.home()
    paths = {"claude": root / ".claude" / "settings.json", "codex": root / ".codex" / "config.toml", "opencode": root / ".config" / "opencode" / "opencode.json"}
    if target not in paths:
        raise ValueError(f"--write is not supported for {target!r}")
    return paths[target]


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try: stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass  # noqa: BLE001
    raw = list(sys.argv[1:] if argv is None else argv)
    own, extra = (raw[:raw.index("--")], raw[raw.index("--") + 1:]) if "--" in raw else (raw, [])
    ap = argparse.ArgumentParser(prog="basalt connect", description="Connect CLI coding agents to a local Basalt server.")
    ap.add_argument("target", nargs="?", choices=TARGETS)
    for opt, kw in (("--url", {}), ("--port", {"type": int}), ("--api-key", {"dest": "api_key"}), ("--model", {}),
                    ("--shell", {"choices": ("pwsh", "bash"), "default": "pwsh" if os.name == "nt" else "bash"}),
                    ("--exec", {"action": "store_true", "dest": "do_exec"}), ("--write", {"action": "store_true", "dest": "do_write"}),
                    ("--dry-run", {"action": "store_true", "dest": "dry_run"}), ("--check", {"action": "store_true", "dest": "do_check"}),
                    ("--json", {"action": "store_true", "dest": "as_json"})):
        ap.add_argument(opt, **kw)
    args = ap.parse_args(own)
    if (extra and not args.do_exec) or (args.do_exec and args.do_write):
        print(f"basalt connect: error: {'extra arguments after -- require --exec' if extra else 'use --exec or --write separately'}", file=sys.stderr); return 2
    if args.dry_run: args.do_write = True
    try: base_url = validate_url(args.url or (f"http://127.0.0.1:{args.port}" if args.port is not None else DEFAULT_URL))
    except ValueError as e: print(f"basalt connect: error: {e}", file=sys.stderr); return 2
    if args.do_exec:
        if args.target is None:
            print("basalt connect: error: name a target (claude, codex)", file=sys.stderr); return 2
        if args.target not in ("claude", "codex"):
            print(f"basalt connect: error: --exec is supported for claude and codex, not {args.target!r}", file=sys.stderr); return 2
    info = probe_server(base_url, args.api_key)
    if info.get("api_key_required") and not args.api_key:
        print("basalt connect: warning: server requires an API key; pass --api-key KEY", file=sys.stderr)
    status = info.get("status")
    gen_model = args.model or info.get("model") or "basalt"
    gen_ctx = info["context"] if (info.get("context") or 0) > 0 else DEFAULT_CTX
    if args.target is None:
        if args.do_check: args.target = "curl"
        elif args.do_write or args.do_exec: print("basalt connect: error: name a target (claude, codex, opencode, curl)", file=sys.stderr); return 2
        else:
            st = ("offline" if not info["online"] else
                  "online (idle, no model loaded)" if status == "idle" and not info.get("model") else
                  f"online ({status or 'ok'}, model={gen_model}, ctx={gen_ctx})")
            print(json.dumps({"url": base_url, **info}, indent=2) if args.as_json else f"Server {base_url}: {st}\nRun: basalt connect [claude|codex|opencode|curl]")
            return 0
    if args.do_check:
        res = run_check(args.target, base_url, gen_model, args.api_key)
        p, tc = res["stream_pong"], res["tool_call"]
        ttft_s = "n/a" if p["ttft_ms"] is None else f"{p['ttft_ms']} ms"
        tps_s = "n/a" if p["tok_s"] is None else f"{p['tok_s']} tok/s"
        print(json.dumps(res, indent=2) if args.as_json else
              f"[{args.target}] stream pong: {'PASS' if p['ok'] else 'FAIL'} (ttft={ttft_s}, {tps_s})" + (f" -- {p['error']}" if p["error"] else "")
              + f"\n[{args.target}] tool call:   {'PASS' if tc['ok'] else 'FAIL'} (tool={tc['tool']}, city={tc['city']})" + (f" -- {tc['error']}" if tc["error"] else ""))
        return 0 if res["ok"] else 1
    if args.do_exec:
        if not (exe := _find_tool(args.target)): print(f"basalt connect: error: {args.target!r} executable not found on PATH", file=sys.stderr); return 1
        try: cmd, extra_env = build_exec_invocation(args.target, base_url, gen_model, gen_ctx, args.api_key, extra, exe)
        except ValueError as e: print(f"basalt connect: error: {e}", file=sys.stderr); return 2
        try: return _exec_child(cmd, {**os.environ, **extra_env})
        except ValueError as e: print(f"basalt connect: error: {e}", file=sys.stderr); return 2
        except OSError as e: print(f"basalt connect: error: could not launch {cmd[0]!r}: {e}", file=sys.stderr); return 1
    if args.do_write:
        try:
            dest = config_path_for(args.target)
            real = dest.resolve(strict=False) if dest.is_symlink() else dest
            old = real.read_text(encoding="utf-8") if real.exists() else None
            new_text = (merge_claude_settings(old, claude_env(base_url, gen_model, gen_ctx, args.api_key)) if args.target == "claude"
                        else merge_codex_toml(old, base_url, gen_model, gen_ctx) if args.target == "codex"
                        else merge_opencode_json(old, base_url, gen_model, gen_ctx, args.api_key))
            res = atomic_write_config(dest, new_text, dry_run=args.dry_run, secrets=(args.api_key,) if args.api_key else ())
        except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
            print(f"basalt connect: error: {e}", file=sys.stderr); return 1
        print(json.dumps(res, indent=2) if args.as_json else
              f"{res['action']}: {res['path']}" + (f" (backup: {res['backup']})" if res["backup"] else "") + (f"\n{res['diff']}" if args.dry_run and res["diff"] else ""))
        return 0
    if args.target == "claude": print(_format_env_exports(claude_env(base_url, gen_model, gen_ctx, args.api_key), args.shell))
    elif args.target == "codex":
        top, block = codex_toml_block(base_url, gen_model, gen_ctx)
        print(_format_env_exports({"OPENAI_API_KEY": args.api_key or "basalt-local"}, args.shell)
              + "\n\n# ~/.codex/config.toml\n" + "\n".join(f"{k} = {top[k]}" for k in _CODEX_TOP_KEYS) + "\n\n" + block, end="")
    elif args.target == "opencode": print(merge_opencode_json(None, base_url, gen_model, gen_ctx, args.api_key), end="")
    else: print(_curl_snippets(base_url, gen_model, args.api_key, args.shell))
    return 0


if __name__ == "__main__":
    sys.exit(main())
