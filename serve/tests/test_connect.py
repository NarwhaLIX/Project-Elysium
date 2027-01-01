"""UX-3 tests: `basalt connect` client generators, quoting, atomic symlink-safe --write, --exec, & live --check."""
from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from serve import connect, handler
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.router import Router
from serve.service import Service
from serve.startup import Registry, Shared
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class ConnectGeneratorsAndSafetyTests(unittest.TestCase):
    def test_validate_url_blocks_ssrf_and_strips_v1(self):
        self.assertEqual(connect.validate_url("http://127.0.0.1:8080/v1/"), "http://127.0.0.1:8080")
        self.assertEqual(connect.validate_url("https://llm.local:8443/prefix/v1"), "https://llm.local:8443/prefix")
        for bad in ("file:///etc/passwd", "ftp://127.0.0.1:8080", "http://127.0.0.1:8080\nEvil: 1", "not-a-url"):
            with self.assertRaises(ValueError):
                connect.validate_url(bad)

    def test_claude_env_omits_v1_and_gates_simple_mode(self):
        e_small = connect.claude_env("http://127.0.0.1:8080/v1", "my-model", 32768, "sk-real")
        self.assertEqual(e_small["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8080")
        self.assertNotIn("/v1", e_small["ANTHROPIC_BASE_URL"])
        self.assertEqual(e_small["ANTHROPIC_AUTH_TOKEN"], "sk-real")
        self.assertEqual(e_small["CLAUDE_CODE_SIMPLE"], "1")
        self.assertEqual(e_small["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "32768")
        self.assertEqual(e_small["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "4096")
        for k in ("ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
                  "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL"):
            self.assertEqual(e_small[k], "my-model")
        e_big = connect.claude_env("http://127.0.0.1:8080", "my-model", 65536, None)
        self.assertEqual(e_big["ANTHROPIC_AUTH_TOKEN"], "basalt-local")
        self.assertNotIn("CLAUDE_CODE_SIMPLE", e_big)
        self.assertEqual(e_big["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "8192")

    def test_shell_quoting_defeats_ascii_and_unicode_pwsh_breakouts(self):
        payload = "a'$(id)\u2018b\u2019c\u201ad\u201be"
        q = connect.quote_pwsh(payload)
        self.assertTrue(q.startswith("'") and q.endswith("'"))
        inner = q[1:-1]
        for ch in ("'", "\u2018", "\u2019", "\u201a", "\u201b"):
            self.assertIn(ch * 2, inner)
        qb = connect.quote_bash("a'$(id)")
        self.assertTrue(qb.startswith("'") and "'\"'\"'" in qb)
        with self.assertRaises(ValueError):
            connect.quote_pwsh("bad\nline")
        with self.assertRaises(ValueError):
            connect.quote_bash("bad\x00nul")


class ConnectWriteAndMergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_dry_run_does_not_create_dirs_and_redacts_secrets(self):
        dest = self.root / "missing_dir" / "settings.json"
        text = connect.merge_claude_settings(None, connect.claude_env("http://127.0.0.1:8080", "m", 32768, "sk-super-secret"))
        res = connect.atomic_write_config(dest, text, dry_run=True, secrets=("sk-super-secret",))
        self.assertEqual(res["action"], "would_create")
        self.assertFalse(dest.parent.exists())
        self.assertIn("***REDACTED***", res["diff"])
        self.assertNotIn("sk-super-secret", res["diff"])

    def test_claude_settings_merge_backup_unchanged_and_symlink_safety(self):
        dest = self.root / ".claude" / "settings.json"
        dest.parent.mkdir(parents=True)
        existing = {"theme": "dark", "hooks": {"pre": "echo hi"}, "env": {"FOO": "bar"}}
        dest.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        merged = connect.merge_claude_settings(dest.read_text(encoding="utf-8"),
                                               connect.claude_env("http://127.0.0.1:8080", "qwen", 32768, "sk-1"))
        res = connect.atomic_write_config(dest, merged, secrets=("sk-1",))
        self.assertEqual(res["action"], "merged")
        self.assertIsNotNone(res["backup"])
        bak = Path(res["backup"])
        self.assertTrue(bak.is_file())
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(bak.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(dest.stat().st_mode), 0o600)
        parsed = json.loads(dest.read_text(encoding="utf-8"))
        self.assertEqual((parsed["theme"], parsed["hooks"], parsed["env"]["FOO"]), ("dark", {"pre": "echo hi"}, "bar"))
        self.assertEqual(parsed["env"]["ANTHROPIC_MODEL"], "qwen")
        # Identical second write -> unchanged & no new backup
        res2 = connect.atomic_write_config(dest, merged)
        self.assertEqual((res2["action"], res2["backup"]), ("unchanged", None))
        # Symlink target preservation (real symlink on POSIX or mocked symlink resolution on Windows)
        real_target = self.root / "real_settings.json"
        real_target.write_text("{}\n", encoding="utf-8")
        link = self.root / "link_settings.json"
        try:
            link.symlink_to(real_target)
            res_sym = connect.atomic_write_config(link, merged)
            self.assertTrue(link.is_symlink())
            self.assertEqual(Path(res_sym["path"]).resolve(), real_target.resolve())
        except OSError:
            with mock.patch.object(Path, "is_symlink", return_value=True), \
                 mock.patch.object(Path, "resolve", return_value=real_target):
                res_sym = connect.atomic_write_config(link, merged)
                self.assertEqual(Path(res_sym["path"]), real_target)
                self.assertEqual(json.loads(real_target.read_text(encoding="utf-8"))["env"]["ANTHROPIC_MODEL"], "qwen")

    def test_codex_toml_merge_preserves_mcp_profiles_comments_and_multiline_strings(self):
        orig = (
            '# user top comment\n'
            'approval_policy = "on-request"\n'
            'note = """\n'
            '[not_a_real_header]\n'
            '"""\n'
            'model = "old-model"\n\n'
            '[mcp_servers.git]\n'
            'command = "uvx"\n'
            'args = ["mcp-server-git"]\n\n'
            '[profiles.fast]\n'
            'model = "gpt-5"\n\n'
            '[projects."/work"]\n'
            'trust_level = "trusted"\n'
        )
        merged = connect.merge_codex_toml(orig, "http://127.0.0.1:8080", "acme/Qwen35", 65536)
        doc = tomllib.loads(merged)
        self.assertEqual(doc["model"], "acme/Qwen35")
        self.assertEqual(doc["model_provider"], "basalt")
        self.assertEqual(doc["model_context_window"], 65536)
        self.assertEqual(doc["model_auto_compact_token_limit"], int(65536 * 0.55))
        self.assertEqual(doc["approval_policy"], "on-request")
        self.assertIn("[not_a_real_header]", doc["note"])
        self.assertEqual(doc["mcp_servers"]["git"]["args"], ["mcp-server-git"])
        self.assertEqual(doc["profiles"]["fast"]["model"], "gpt-5")
        self.assertEqual(doc["projects"]["/work"]["trust_level"], "trusted")
        prov = doc["model_providers"]["basalt"]
        self.assertEqual((prov["wire_api"], prov["env_key"], prov["base_url"], prov["stream_idle_timeout_ms"]),
                         ("responses", "OPENAI_API_KEY", "http://127.0.0.1:8080/v1", 600000))
        self.assertEqual(prov["capabilities"]["remote_compaction"], "unsupported")
        self.assertIn("# user top comment", merged)
        # Re-merging replaces basalt provider cleanly without duplicating sections
        merged2 = connect.merge_codex_toml(merged, "http://127.0.0.1:9090", "acme/Qwen35-v2", 32768)
        doc2 = tomllib.loads(merged2)
        self.assertEqual(doc2["model_providers"]["basalt"]["base_url"], "http://127.0.0.1:9090/v1")
        self.assertEqual(merged2.count("[model_providers.basalt]"), 1)

    def test_opencode_json_merge_preserves_existing_providers(self):
        orig = json.dumps({"provider": {"anthropic": {"options": {"apiKey": "x"}}}})
        merged = connect.merge_opencode_json(orig, "http://127.0.0.1:8080", "qwen", 65536, "k1")
        doc = json.loads(merged)
        self.assertIn("anthropic", doc["provider"])
        b = doc["provider"]["basalt"]
        self.assertEqual((b["options"]["baseURL"], b["options"]["apiKey"]), ("http://127.0.0.1:8080/v1", "k1"))
        self.assertEqual(b["models"]["qwen"]["limit"]["input"], 65536)
        self.assertTrue(b["models"]["qwen"]["options"]["reasoning_content"])


class ConnectLiveWireCheckAndExecTests(unittest.TestCase):
    def _serve_mock(self, script_fn):
        tok = ByteTokenizer()
        scripts = [
            "Thinking silently.</think>\n\npong",
            'Checking weather.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>',
            "Thinking silently.</think>\n\nwrong-word",
        ]
        eng = MockEngine(tok, scripts, max_context=32768, route=script_fn)
        svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), model_name="mock-qwen")
        router = Router([svc])
        httpd = handler.serve(router, port=0)
        port = httpd.server_address[1]
        self.addCleanup(lambda: (router.stop(), httpd.shutdown(), httpd.server_close()))
        return port

    def test_live_check_passes_all_three_wire_protocols_and_fails_on_bad_output(self):
        def route_good(ids):
            text = bytes(b for b in ids if 0 <= b < 256)
            return 1 if b"get_weather" in text else 0

        port = self._serve_mock(route_good)
        url = f"http://127.0.0.1:{port}"
        probed = connect.probe_server(url)
        self.assertTrue(probed["online"])
        self.assertEqual(probed["model"], "mock-qwen")
        for target in ("claude", "codex", "opencode", "curl"):
            with self.subTest(target=target):
                res = connect.run_check(target, url, "mock-qwen")
                self.assertTrue(res["ok"], res)
                self.assertTrue(res["stream_pong"]["ok"])
                self.assertGreaterEqual(res["stream_pong"]["ttft_ms"], 0.0)
                self.assertGreater(res["stream_pong"]["tok_s"], 0.0)
                self.assertTrue(res["tool_call"]["ok"])
                self.assertEqual((res["tool_call"]["tool"], res["tool_call"]["city"]), ("get_weather", "Paris"))

        # Bad output returns ok=False and CLI exit code 1
        port_bad = self._serve_mock(lambda _ids: 2)
        printed = []
        with mock.patch("builtins.print", side_effect=lambda *a, **kw: printed.append(" ".join(map(str, a)))):
            rc = connect.main(["claude", "--url", f"http://127.0.0.1:{port_bad}", "--check", "--json"])
        self.assertEqual(rc, 1)
        json_line = next(s for s in printed if s.lstrip().startswith("{"))
        out = json.loads(json_line)
        self.assertFalse(out["ok"])
        self.assertFalse(out["stream_pong"]["ok"])
        self.assertFalse(out["tool_call"]["ok"])

    def test_exec_preserves_cwd_quotes_toml_and_isolates_child_env(self):
        cmd_codex, env_codex = connect.build_exec_invocation(
            "codex", "http://127.0.0.1:8080", 'org/m"q', 65536, "sk-k", ["--full-auto"], "/usr/bin/codex"
        )
        self.assertEqual(cmd_codex[0], "/usr/bin/codex")
        self.assertIn('model="org/m\\"q"', cmd_codex)
        self.assertIn('model_providers.basalt.wire_api="responses"', cmd_codex)
        self.assertIn('model_providers.basalt.env_key="OPENAI_API_KEY"', cmd_codex)
        self.assertIn('model_providers.basalt.stream_idle_timeout_ms=600000', cmd_codex)
        self.assertIn('model_providers.basalt.capabilities.remote_compaction="unsupported"', cmd_codex)
        self.assertEqual(cmd_codex[-1], "--full-auto")
        self.assertEqual(env_codex, {"OPENAI_API_KEY": "sk-k"})

        captured = {}
        orig_anth = os.environ.get("ANTHROPIC_BASE_URL")
        with mock.patch.object(connect, "probe_server", return_value={"online": False, "model": "m", "context": 32768}), \
             mock.patch.object(connect, "_find_tool", return_value="/bin/claude"), \
             mock.patch.object(connect, "_exec_child",
                               side_effect=lambda cmd, env: (captured.update(cmd=cmd, env=env, cwd=os.getcwd()), 0)[1]):
            rc = connect.main(["claude", "--url", "http://127.0.0.1:8080", "--exec", "--", "--print", "hi"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["cmd"], ["/bin/claude", "--print", "hi"])
        self.assertEqual(captured["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8080")
        self.assertEqual(captured["cwd"], os.getcwd())
        self.assertEqual(os.environ.get("ANTHROPIC_BASE_URL"), orig_anth)

    def test_thinking_disable_timings_idle_and_cp1252_cli(self):
        # P1-17: thinking/reasoning disabled across all 3 wire payloads + timings preference + None/1-tok guard
        seen_bodies = {}
        class _FakeResp:
            status = 200
            def __init__(self, lines): self._lines = lines
            def __enter__(self): return self
            def __exit__(self, *_a): return False
            def __iter__(self): return iter(self._lines)

        def fake_open_for(lines):
            def _open(req, timeout=30.0):
                seen_bodies[req.full_url] = json.loads(req.data.decode("utf-8"))
                return _FakeResp(lines)
            return mock.MagicMock(open=_open)

        with mock.patch.object(connect, "_opener", return_value=fake_open_for([
            b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"pong"}}\n',
            b'data: {"type":"message_delta","usage":{"output_tokens":1},"timings":{"predicted_per_second":142.6}}\n',
        ])):
            r = connect._stream_pong_check("claude", "http://127.0.0.1:8080", "m", None)
        self.assertEqual(seen_bodies["http://127.0.0.1:8080/v1/messages"]["thinking"], {"type": "disabled"})
        self.assertTrue(r["ok"] and r["tok_s"] == 142.6)

        with mock.patch.object(connect, "_opener", return_value=fake_open_for([
            b'data: {"type":"response.output_text.delta","delta":"pong"}\n',
            b'data: {"type":"response.completed","response":{"usage":{"output_tokens":1}},"timings":{"predicted_per_second":null}}\n',
        ])):
            # Simulate 20 ms round-trip -> 1-token pong uses t_end - t0 (no 10K tok/s spike!)
            times = iter([10.0, 10.02, 10.02001])
            with mock.patch.object(connect.time, "perf_counter", side_effect=lambda: next(times)):
                r2 = connect._stream_pong_check("codex", "http://127.0.0.1:8080", "m", None)
        self.assertEqual(seen_bodies["http://127.0.0.1:8080/v1/responses"]["reasoning"], {"effort": "none"})
        self.assertTrue(r2["ok"] and 10.0 <= r2["tok_s"] <= 100.0)

        with mock.patch.object(connect, "_opener", return_value=fake_open_for([
            b'data: {"choices":[{"delta":{"content":"pong"}}],"usage":{"completion_tokens":1},"timings":{"predicted_per_second":true}}\n',
        ])):
            times3 = iter([20.0, 20.02, 20.02001])
            with mock.patch.object(connect.time, "perf_counter", side_effect=lambda: next(times3)):
                r3 = connect._stream_pong_check("curl", "http://127.0.0.1:8080", "m", None)
        oai_body = seen_bodies["http://127.0.0.1:8080/v1/chat/completions"]
        self.assertEqual((oai_body["reasoning_effort"], oai_body["chat_template_kwargs"]), ("none", {"enable_thinking": False}))
        self.assertTrue(r3["ok"] and r3["tok_s"] > 10.0)

        # P2-28: idle server returns model=None, context=0; bare CLI prints idle; --check extracts 503 error & n/a
        reg = Registry([]); reg.finish()
        idle_r = Router([], shared=Shared(None), registry=reg)
        idle_httpd = handler.serve(idle_r, port=0)
        self.addCleanup(lambda: (idle_r.stop(), idle_httpd.shutdown(), idle_httpd.server_close()))
        idle_url = f"http://127.0.0.1:{idle_httpd.server_address[1]}"
        probed = connect.probe_server(idle_url)
        self.assertEqual((probed["online"], probed["status"], probed["model"], probed["context"]), (True, "idle", None, 0))
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_idle = connect.main(["--url", idle_url])
        self.assertEqual(rc_idle, 0)
        self.assertIn("online (idle, no model loaded)", buf.getvalue())
        buf_chk = io.StringIO()
        with redirect_stdout(buf_chk):
            rc_chk = connect.main(["curl", "--url", idle_url, "--check"])
        self.assertEqual(rc_chk, 1)
        pong_line = buf_chk.getvalue().splitlines()[0]
        self.assertIn("ttft=n/a, n/a", pong_line)
        self.assertNotIn("None ms", pong_line)
        self.assertIn("no model is loaded yet", pong_line)
        self.assertNotIn('{"error":', pong_line)

        # P1-09: connect.main exits 0 under redirected cp1252 stdout emitting raw Unicode (claude)
        env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0", "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
        proc = subprocess.run([sys.executable, "-m", "serve.connect", "claude", "--url", "http://127.0.0.1:1", "--model", "模型_🚀"],
                              capture_output=True, env=env, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        self.assertIn("模型_🚀", proc.stdout.decode("utf-8"))

    def test_h4_exec_child_posix_windows_sigint_cmd_shim_and_l1_validation(self):
        # H4: POSIX uses os.execvpe directly
        with mock.patch.object(connect.os, "name", "posix"), \
             mock.patch.object(connect.os, "execvpe", side_effect=RuntimeError("execvpe-called")) as ex:
            with self.assertRaisesRegex(RuntimeError, "execvpe-called"):
                connect._exec_child(["/usr/bin/claude", "--print"], {"A": "1"})
            ex.assert_called_once_with("/usr/bin/claude", ["/usr/bin/claude", "--print"], {"A": "1"})

        # H4: Windows resolves npm .cmd Node shim to [node, script.js] & ignores/restores SIGINT around Popen.wait
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            native_path = type(root)
            js = root / "node_modules" / "@openai" / "codex" / "bin" / "codex.js"
            js.parent.mkdir(parents=True)
            js.write_text("console.log('ok');\n", encoding="utf-8")
            shim = root / "codex.cmd"
            shim.write_text(
                '@ECHO off\r\nendLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & "%_prog%"  "%dp0%\\node_modules\\@openai\\codex\\bin\\codex.js" %*\r\n',
                encoding="utf-8",
            )
            fake_proc = mock.MagicMock(wait=mock.MagicMock(return_value=0))
            sig_calls = []
            def fake_sig(sig, handler):
                sig_calls.append((sig, handler))
                return "PREV_HANDLER"
            with mock.patch.object(connect.os, "name", "nt"), \
                 mock.patch.object(connect, "Path", native_path), \
                 mock.patch.object(connect.shutil, "which", return_value=r"C:\node\node.exe"), \
                 mock.patch.object(connect.signal, "signal", side_effect=fake_sig), \
                 mock.patch.object(connect.subprocess, "Popen", return_value=fake_proc) as popen:
                rc = connect._exec_child([str(shim), "-c", "model=\"a&b\""], {"OPENAI_API_KEY": "k"})
            self.assertEqual(rc, 0)
            self.assertEqual(popen.call_args.args[0], [r"C:\node\node.exe", str(js.resolve()), "-c", 'model="a&b"'])
            self.assertEqual(sig_calls[0][1], connect.signal.SIG_IGN)
            self.assertEqual(sig_calls[-1][1], "PREV_HANDLER")

            # H4: Non-Node .cmd/.bat rejects unsafe cmd.exe metacharacters fail-closed
            bat = root / "custom.cmd"
            bat.write_text("@echo off\r\necho %*\r\n", encoding="utf-8")
            with mock.patch.object(connect.os, "name", "nt"), \
                 mock.patch.object(connect, "Path", native_path), \
                 mock.patch.object(connect.subprocess, "Popen") as popen_bad:
                with self.assertRaisesRegex(ValueError, "metacharacter"):
                    connect._exec_child([str(bat), "foo&calc"], {})
                popen_bad.assert_not_called()

        # L1: URL port validation, --port 0 rejection, --exec target check before probe_server, fast offline skip, api_key warning
        for bad_url in ("http://127.0.0.1:0", "http://127.0.0.1:65536", "http://127.0.0.1:abc"):
            with self.assertRaises(ValueError):
                connect.validate_url(bad_url)
        err_buf = io.StringIO()
        with mock.patch.object(sys, "stderr", err_buf), \
             mock.patch.object(connect, "probe_server") as probe_mock:
            self.assertEqual(connect.main(["claude", "--port", "0"]), 2)
            self.assertEqual(connect.main(["curl", "--exec"]), 2)
            probe_mock.assert_not_called()
        with mock.patch.object(connect, "_http_json", return_value=(0, None, "refused")) as hj:
            info_off = connect.probe_server("http://127.0.0.1:8080")
            self.assertFalse(info_off["online"])
            self.assertEqual(hj.call_count, 1, "skip /v1/models when /health returned h_code == 0")
        warn_err, out_buf = io.StringIO(), io.StringIO()
        with mock.patch.object(connect, "probe_server", return_value={"online": True, "status": "ok", "model": "m", "context": 8192, "api_key_required": True}), \
             mock.patch.object(sys, "stderr", warn_err), redirect_stdout(out_buf):
            self.assertEqual(connect.main(["claude", "--url", "http://127.0.0.1:8080"]), 0)
        self.assertIn("requires an API key", warn_err.getvalue())


if __name__ == "__main__":
    unittest.main()
