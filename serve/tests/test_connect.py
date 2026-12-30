"""UX-3 tests: `basalt connect` client generators, quoting, atomic symlink-safe --write, --exec, & live --check."""
from __future__ import annotations

import io
import json
import os
import stat
import tempfile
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
             mock.patch.object(connect.subprocess, "call",
                               side_effect=lambda cmd, env: (captured.update(cmd=cmd, env=env, cwd=os.getcwd()), 0)[1]):
            rc = connect.main(["claude", "--url", "http://127.0.0.1:8080", "--exec", "--", "--print", "hi"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["cmd"], ["/bin/claude", "--print", "hi"])
        self.assertEqual(captured["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8080")
        self.assertEqual(captured["cwd"], os.getcwd())
        self.assertEqual(os.environ.get("ANTHROPIC_BASE_URL"), orig_anth)


if __name__ == "__main__":
    unittest.main()
