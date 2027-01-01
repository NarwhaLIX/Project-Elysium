"""UX-1 & UX-2 tests: read-only HF/.basalt discovery, short-name resolution, idle picker, & dynamic model loader."""
from __future__ import annotations

import contextlib
import gc
import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import model_file as mf_mod

from serve import config, handler, router_ux, server, start_checks
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.models import discovery
from serve.router import Router
from serve.service import Service
from serve.startup import Registry, Shared
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


def _make_hf_dir(root: Path, *, arch: str = "qwen3_5", with_shard: bool = True,
                 with_tok: bool = True, shard_bytes: int = 128) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": arch, "vocab_size": 32}), encoding="utf-8")
    if with_tok:
        (root / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"a": 0}, "merges": []}}), encoding="utf-8")
    if with_shard:
        (root / "model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}" + b"\x00" * shard_bytes)
    else:
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "missing.safetensors"}}), encoding="utf-8")
    return root


class FakeDynamicEngine(MockEngine):
    def __init__(self, tok, model_path: str, *, delay_load: float = 0.02):
        super().__init__(tok, "ok", max_context=8192)
        self.model_path, self.delay_load = model_path, delay_load
        self._loaded, self.asleep, self.unloaded, self.stopped = False, False, True, False
        self.vram_reserves, self.info = [], {"lossy": "none", "purity": "certified"}

    def alive(self) -> bool: return self._loaded

    def start(self, *_a, **_kw) -> None:
        if self.delay_load:
            time.sleep(self.delay_load)
        self._loaded, self.unloaded = True, False

    def close(self) -> None:
        self._loaded, self.unloaded, self.stopped = False, True, True

    def unload(self, idle_for=None) -> str:
        if not self._loaded:
            return "not loaded"
        self._loaded, self.unloaded = False, True
        return "unloaded"


def _make_dynamic_svc(name: str, model_path: str, *, delay_load: float = 0.02) -> Service:
    tok = ByteTokenizer()
    eng = FakeDynamicEngine(tok, model_path, delay_load=delay_load)
    svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), model_name=name)
    svc.loaded, svc.load, svc.swap_out = (lambda: eng._loaded), (lambda: eng.start()), (lambda: eng.close())
    svc.stop = lambda: setattr(eng, "stopped", True)
    svc.vram = lambda r: (eng.vram_reserves.append(r), {"status": "ok", "reserve_mib": r})[1]
    svc.gpu_indices, svc.gpu_index = [0], 0
    return svc


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.hub, self.local = self.root / "hf_hub", self.root / "local_models"
        self.hub.mkdir()
        self.local.mkdir()

    def test_hf_cache_refs_fallback_invalid_refs_broken_symlink_and_basalt_parts(self):
        r1 = self.hub / "models--acme--Qwen35-Good"
        (r1 / "refs").mkdir(parents=True)
        (r1 / "refs" / "main").write_text("rev111\n", encoding="utf-8")
        s1 = _make_hf_dir(r1 / "snapshots" / "rev111", shard_bytes=2048)
        r2 = self.hub / "models--beta--Detached"
        s2_old = _make_hf_dir(r2 / "snapshots" / "aaa111", shard_bytes=64)
        s2_new = _make_hf_dir(r2 / "snapshots" / "bbb222", shard_bytes=512)
        os.utime(s2_old, (1000, 1000))
        os.utime(s2_new, (2000, 2000))
        for idx, bad in enumerate((b".", b"..", b"../escape", b"abc\x00def", b"a" * 300)):
            rb = self.hub / f"models--bad{idx}--Evil"
            (rb / "refs").mkdir(parents=True)
            (rb / "refs" / "main").write_bytes(bad)
            (rb / "snapshots").mkdir(parents=True)
        _make_hf_dir(self.hub / "models--meta--ZeroShards" / "snapshots" / "s0", with_shard=False)
        _make_hf_dir(self.hub / "models--other--LlamaOld" / "snapshots" / "s1", arch="llama")
        pid = b"\x11" * 32
        (self.local / "Split-01.basalt").write_bytes(mf_mod.build_header(0, 1, pid, mf_mod.HEADER_BYTES, [], [mf_mod.HEADER_BYTES], version=mf_mod.VERSION))
        (self.local / "Split-02.basalt").write_bytes(mf_mod.build_header(1, 1, pid, mf_mod.HEADER_BYTES, [], version=mf_mod.VERSION))
        _make_hf_dir(self.local / "LocalHF", shard_bytes=256)
        _make_hf_dir(self.local / "LocalMetaOnly", with_shard=False)
        (self.local / "NotAModel").mkdir()
        (self.local / "NotAModel" / "config.json").write_text(json.dumps({"host": "127.0.0.1", "port": 8080}), encoding="utf-8")

        items = discovery.discover_models(
            extra_dirs=[self.local], environ={"HF_HUB_CACHE": str(self.hub)},
            include_default_local=False, cards=[{"index": 0, "name": "GPU", "gib": 16}], ram_bytes=32 << 30)
        by_name = {m.short_name: m for m in items}
        self.assertEqual((by_name["acme/Qwen35-Good"].status, Path(by_name["acme/Qwen35-Good"].path).resolve()), ("ready", s1.resolve()))
        self.assertEqual((by_name["beta/Detached"].status, Path(by_name["beta/Detached"].path).resolve()), ("ready", s2_new.resolve()))
        self.assertNotIn("bad0/Evil", by_name)
        self.assertNotIn("bad2/Evil", by_name)
        self.assertEqual(by_name["meta/ZeroShards"].status, "incomplete")
        self.assertIn("metadata only", by_name["meta/ZeroShards"].reason)
        self.assertEqual(by_name["other/LlamaOld"].status, "needs_convert")
        self.assertIn("Split", by_name)
        self.assertNotIn("Split-02", by_name)
        self.assertIn("LocalHF", by_name)
        self.assertEqual(by_name["LocalMetaOnly"].status, "incomplete")
        self.assertIn("metadata only", by_name["LocalMetaOnly"].reason)
        self.assertNotIn("NotAModel", by_name)
        self.assertNotIn("path", by_name["acme/Qwen35-Good"].to_public_dict())

        with mock.patch.object(discovery, "safetensors_dir_problem", side_effect=OSError("broken link")):
            broken = discovery.discover_models(extra_dirs=[], environ={"HF_HUB_CACHE": str(self.hub)},
                                               include_default_local=False, cards=[], ram_bytes=None)
            self.assertTrue(all(m.status == "incomplete" for m in broken))

    def test_estimate_fit_tiers(self):
        cards = [{"index": 0, "name": "RTX", "gib": 12}]
        self.assertEqual(discovery.estimate_fit(8 << 30, cards, 32 << 30), "VRAM")
        self.assertEqual(discovery.estimate_fit(20 << 30, cards, 32 << 30), "VRAM+RAM")
        self.assertEqual(discovery.estimate_fit(80 << 30, cards, 32 << 30), "3-Tier NVMe")
        self.assertEqual((discovery.estimate_fit(0, cards, 32 << 30), discovery.estimate_fit(8 << 30, [], None)), ("Unknown", "Unknown"))

    def test_resolve_model_ref_and_cli_argv(self):
        s1 = _make_hf_dir(self.hub / "models--org1--Qwen35" / "snapshots" / "rev1")
        _make_hf_dir(self.hub / "models--org2--DupTail" / "snapshots" / "rev1")
        _make_hf_dir(self.hub / "models--org3--DupTail" / "snapshots" / "rev1")
        env = {"HF_HUB_CACHE": str(self.hub)}
        p, alias = discovery.resolve_model_ref("org1/Qwen35", environ=env, include_default_local=False)
        self.assertEqual((Path(p).resolve(), alias), (s1.resolve(), "org1/Qwen35"))
        p2, alias2 = discovery.resolve_model_ref("Qwen35", environ=env, include_default_local=False)
        self.assertEqual((Path(p2).resolve(), alias2), (s1.resolve(), "org1/Qwen35"))
        with self.assertRaisesRegex(ValueError, r"(?s)1\..*2\."):
            discovery.resolve_model_ref("DupTail", environ=env, include_default_local=False)
        with self.assertRaisesRegex(ValueError, "model path not found"):
            discovery.resolve_model_ref("./Qwen35.basalt", environ=env, include_default_local=False)
        argv = discovery.resolve_cli_argv(["--model", "org1/Qwen35", "--port", "8080", "--", "--extra"],
                                          environ=env, include_default_local=False)
        self.assertEqual((argv[:4], argv[-2:]), (["--model", str(s1.resolve()), "--alias", "org1/Qwen35"], ["--", "--extra"]))
        for bypass in (["--help", "--model", "missing"], ["--config", "c.json"], ["--mock-engine", "--model", "x"]):
            self.assertEqual(discovery.resolve_cli_argv(bypass, environ=env, include_default_local=False), bypass)
        missing = str(self.root / "gone.basalt")
        self.assertEqual(discovery.resolve_cli_argv(["--model", missing], environ=env, include_default_local=False), ["--model", missing])

    def test_corrupt_basalt_hf_singleflight_and_cp1252_cli(self):
        # P2-16: 0-byte, 32-byte, garbage .basalt, corrupt dense shard-0, and invalid tokenizer.json -> incomplete
        (self.local / "Zero.basalt").write_bytes(b"")
        (self.local / "Short.basalt").write_bytes(b"BASALTMF" + b"\x00" * 24)
        (self.local / "Garbage.basalt").write_bytes(b"not-a-basalt-file" * 10)
        bad_shard = _make_hf_dir(self.hub / "models--bad--CorruptShard" / "snapshots" / "s1")
        (bad_shard / "model.safetensors").write_bytes(b"\xff\xff")
        bad_tok = _make_hf_dir(self.hub / "models--bad--CorruptTok" / "snapshots" / "s1")
        (bad_tok / "tokenizer.json").write_text("{broken json", encoding="utf-8")
        items = discovery.discover_models(extra_dirs=[self.local], environ={"HF_HUB_CACHE": str(self.hub)},
                                          include_default_local=False, cards=[], ram_bytes=None)
        by_name = {m.short_name: m for m in items}
        for nm in ("Zero", "Short", "Garbage", "bad/CorruptShard", "bad/CorruptTok"):
            self.assertEqual(by_name[nm].status, "incomplete", nm)

        # P2-27: 4 concurrent DiscoveryRegistry.snapshot() calls invoke discover_models ONCE + recover after error
        reg = discovery.DiscoveryRegistry(extra_dirs=[self.local], environ={"HF_HUB_CACHE": str(self.hub)},
                                          include_default_local=False, ttl_s=60.0)
        calls, gate, entered = [0], threading.Event(), threading.Event()
        def slow_discover(**_kw):
            calls[0] += 1
            entered.set()
            gate.wait(5)
            return [by_name["Zero"]]
        with mock.patch.object(discovery, "discover_models", side_effect=slow_discover):
            out = []
            ts = [threading.Thread(target=lambda: out.append(reg.snapshot())) for _ in range(4)]
            [t.start() for t in ts]
            self.assertTrue(entered.wait(5))
            time.sleep(0.05)
            gate.set()
            [t.join(5) for t in ts]
        self.assertEqual((calls[0], len(out)), (1, 4))
        reg_err = discovery.DiscoveryRegistry(include_hf=False, include_default_local=False)
        with mock.patch.object(discovery, "discover_models", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                reg_err.snapshot()
        with mock.patch.object(discovery, "discover_models", return_value=[]):
            self.assertEqual(reg_err.snapshot(), [])

        # P1-09: discovery.main exits 0 under redirected cp1252 stdout with CJK/emoji model name
        u_dir = self.root / "u_models"
        _make_hf_dir(u_dir / "模型_🚀")
        env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0", "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
        proc = subprocess.run([sys.executable, "-m", "serve.models.discovery", "--dir", str(u_dir)],
                              capture_output=True, env=env, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))

    def test_local_nonready_cli_reason_direct_root_and_two_level_org_repo(self):
        # 1. Non-ready local HF checkpoints (Llama + dense qwen3_5 AWQ) stay discovered with redacted reason
        only_nr = self.root / "only_nr"
        _make_hf_dir(only_nr / "LlamaLocal", arch="llama")
        awq = _make_hf_dir(only_nr / "Qwen35-AWQ", arch="qwen3_5")
        (awq / "config.json").write_text(json.dumps({
            "model_type": "qwen3_5", "vocab_size": 32, "quantization_config": {"quant_method": "awq"},
        }), encoding="utf-8")
        nr_items = discovery.discover_models(extra_dirs=[only_nr], include_hf=False, include_default_local=False, cards=[], ram_bytes=None)
        nr_by = {m.short_name: m for m in nr_items}
        for nm in ("LlamaLocal", "Qwen35-AWQ"):
            self.assertEqual(nr_by[nm].status, "needs_convert")
            self.assertTrue(nr_by[nm].reason)
            self.assertNotIn(self.root.name, nr_by[nm].reason)

        def _run_cli(argv: list[str]) -> str:
            buf = io.StringIO()
            with mock.patch.object(discovery, "hf_cache_roots", return_value=[]), \
                 mock.patch.object(discovery, "local_model_roots",
                                   side_effect=lambda extra=(), **kw: discovery._dedup_existing_dirs([Path(d) for d in extra])), \
                 contextlib.redirect_stdout(buf):
                self.assertEqual(discovery.main(argv), 0)
            return buf.getvalue()

        out_nr = _run_cli(["--dir", str(only_nr)])
        self.assertIn("2 non-ready; run `basalt models --all` for details", out_nr)
        out_all = _run_cli(["--dir", str(only_nr), "--all"])
        self.assertIn("REASON", out_all.splitlines()[0])
        self.assertIn("Qwen35-AWQ", out_all)
        self.assertIn("convert.py", out_all)
        self.assertNotIn(self.root.name, out_all)

        # Mix ready + non-ready: default hides non-ready and omits REASON; --all shows REASON and trims ready rows
        _make_hf_dir(only_nr / "ReadyQ35", arch="qwen3_5")
        out_def = _run_cli(["--dir", str(only_nr)])
        self.assertIn("ReadyQ35", out_def)
        self.assertNotIn("Qwen35-AWQ", out_def)
        self.assertNotIn("REASON", out_def.splitlines()[0])
        out_mix = _run_cli(["--dir", str(only_nr), "--all"])
        ready_line = next(ln for ln in out_mix.splitlines() if ln.startswith("ReadyQ35"))
        self.assertEqual(ready_line, ready_line.rstrip())

        # 2. Direct --dir <checkpoint_dir> (ready & needs_convert), dedup with parent, and no descent into tensors/
        direct_ok = _make_hf_dir(self.root / "DirectReady", arch="qwen3_5")
        (direct_ok / "tensors").mkdir()
        _make_hf_dir(direct_ok / "tensors" / "Nested", arch="qwen3_5")
        d_items = discovery.discover_models(extra_dirs=[direct_ok, awq], include_hf=False, include_default_local=False, cards=[], ram_bytes=None)
        d_by = {m.short_name: m for m in d_items}
        self.assertEqual(set(d_by), {"DirectReady", "Qwen35-AWQ"})
        self.assertEqual((d_by["DirectReady"].status, d_by["Qwen35-AWQ"].status), ("ready", "needs_convert"))
        dedup = discovery.discover_models(extra_dirs=[only_nr, awq], include_hf=False, include_default_local=False, cards=[], ram_bytes=None)
        self.assertEqual(sum(1 for m in dedup if Path(m.path).resolve() == awq.resolve()), 1)

        # 3. 2-level org/repo folders, short-name resolution, depth-3/non-model/level-2-.basalt ignore, & Pass-1 priority
        sub = _make_hf_dir(self.local / "acme" / "Qwen35-Sub", arch="qwen3_5")
        (self.local / "acme" / "app").mkdir(parents=True)
        (self.local / "acme" / "app" / "config.json").write_text(json.dumps({"port": 8080}), encoding="utf-8")
        _make_hf_dir(self.local / "deep" / "mid" / "TooDeep", arch="qwen3_5")
        (self.local / "old").mkdir()
        (self.local / "old" / "Archived.basalt").write_bytes(b"BASALTMF")
        z_lvl1 = _make_hf_dir(self.local / "ZModel", arch="qwen3_5")
        a_loop = self.local / "a_loop"
        a_loop.mkdir()
        _make_hf_dir(a_loop / "ShouldSkip", arch="qwen3_5")
        a_alias = self.local / "a_alias"
        alias_z = _make_hf_dir(a_alias / "ZModel", arch="qwen3_5")
        real_rp = os.path.realpath
        loop_key = os.path.normcase(real_rp(str(a_loop)))
        alias_key = os.path.normcase(real_rp(str(alias_z)))

        def _fake_realpath(p):
            rp = real_rp(p)
            key = os.path.normcase(rp)
            if key == loop_key:
                return real_rp(str(self.local))
            if key == alias_key:
                return real_rp(str(z_lvl1))
            return rp

        with mock.patch.object(os.path, "realpath", side_effect=_fake_realpath):
            l2 = discovery.discover_models(extra_dirs=[self.local], include_hf=False, include_default_local=False, cards=[], ram_bytes=None)
        l2_by = {m.short_name: m for m in l2}
        self.assertEqual(set(l2_by), {"acme/Qwen35-Sub", "ZModel"})
        self.assertEqual(l2_by["acme/Qwen35-Sub"].status, "ready")
        no_hub = {"HF_HUB_CACHE": str(self.root / "no_hub")}
        for ref in ("acme/Qwen35-Sub", "Qwen35-Sub"):
            got_p, got_alias = discovery.resolve_model_ref(ref, extra_dirs=[self.local], environ=no_hub, include_default_local=False)
            self.assertEqual((Path(got_p).resolve(), got_alias), (sub.resolve(), "acme/Qwen35-Sub"))
        with self.assertRaisesRegex(ValueError, "needs_convert"):
            discovery.resolve_model_ref("Qwen35-AWQ", extra_dirs=[only_nr], environ=no_hub, include_default_local=False)

    def test_oserror_isolation_bom_config_and_zero_resource_warnings(self):
        # 1. Per-entry PermissionError during _looks_like_hf_dir still finds a sibling valid shard
        probe_dir = self.root / "perm_probe"
        probe_dir.mkdir()
        (probe_dir / "config.json").write_text(json.dumps({"host": "localhost"}), encoding="utf-8")
        bad_ent = SimpleNamespace(name="bad.safetensors", is_file=mock.Mock(side_effect=PermissionError("denied")))
        good_ent = SimpleNamespace(name="model.safetensors", is_file=lambda: True)

        class _FakeScan:
            def __enter__(self): return iter([bad_ent, good_ent])
            def __exit__(self, *_a): return False

        with mock.patch.object(os, "scandir", return_value=_FakeScan()):
            self.assertTrue(discovery._looks_like_hf_dir(probe_dir))

        # 2. Unreadable local root does not crash discover_models (verified via hit counter with realpath)
        unreadable = self.root / "no_read"
        unreadable.mkdir()
        real_scandir = os.scandir
        unreadable_key = os.path.normcase(os.path.realpath(str(unreadable)))
        denied = [0]

        def _deny_root(p):
            if os.path.normcase(os.path.realpath(str(p))) == unreadable_key:
                denied[0] += 1
                raise PermissionError("access denied")
            return real_scandir(p)

        with mock.patch.object(os, "scandir", side_effect=_deny_root):
            self.assertEqual(discovery.discover_models(extra_dirs=[unreadable], include_hf=False,
                                                       include_default_local=False, cards=[], ram_bytes=None), [])
        self.assertGreaterEqual(denied[0], 1)

        # 3. UTF-8 BOM config.json + oversized >4 MiB config.json with shard -> incomplete (never needs_convert)
        bom_dir = self.local / "BomModel"
        bom_dir.mkdir()
        (bom_dir / "config.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"model_type": "qwen3_5", "vocab_size": 32}).encode("utf-8"))
        (bom_dir / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"a": 0}, "merges": []}}), encoding="utf-8")
        self.assertTrue(discovery._looks_like_hf_dir(bom_dir))
        big_dir = _make_hf_dir(self.local / "requires_big_cfg", arch="qwen3_5")
        (big_dir / "config.json").write_bytes(b"{" + b" " * (4 << 20) + b"}")

        # 4. Zero ResourceWarnings emitted across HF cache + local root + direct root + level-2 scans
        _make_hf_dir(self.hub / "models--acme--WarnCheck" / "snapshots" / "rev1")
        _make_hf_dir(self.local / "org" / "SubModel")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            items = discovery.discover_models(extra_dirs=[self.local, bom_dir], environ={"HF_HUB_CACHE": str(self.hub)},
                                              include_default_local=False, cards=[], ram_bytes=None)
            gc.collect()
        by_name = {m.short_name: m for m in items}
        self.assertEqual(by_name["BomModel"].status, "incomplete")
        self.assertEqual(by_name["requires_big_cfg"].status, "incomplete")
        self.assertIn("exceeds 4 MiB", by_name["requires_big_cfg"].reason)
        self.assertEqual([w for w in caught if issubclass(w.category, ResourceWarning)], [])


class IdleAndDynamicLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.hub = self.root / "hf_hub"
        self.m1 = _make_hf_dir(self.hub / "models--acme--ModelA" / "snapshots" / "revA")
        self.m2 = _make_hf_dir(self.hub / "models--acme--ModelB" / "snapshots" / "revB")
        self.disc = discovery.DiscoveryRegistry(environ={"HF_HUB_CACHE": str(self.hub)}, include_default_local=False)
        self.items = {m.short_name: m for m in self.disc.snapshot(force=True)}

    def _make_server(self, *, api_key: str = "", registering: bool = False, with_loader: bool = True):
        registry = Registry([])
        if not registering:
            registry.finish()
        shared = Shared(None)
        shared.api_key, shared.discovery = api_key, self.disc
        router = Router([], shared=shared, registry=registry)
        tel_snap = {"now": {"gpus": []}, "history": {"gpus": []}, "static": {"gpus": []}}
        router.telemetry_stub = SimpleNamespace(tag="tel", snapshot=lambda: tel_snap, stop=lambda: None)
        shared.telemetry = router.telemetry_stub
        build_calls, build_lock = [], threading.Lock()

        def loader(item):
            with build_lock:
                for s in router.services_snapshot():
                    if os.path.realpath(getattr(s.engine, "model_path", "")) == os.path.realpath(item.path):
                        return s
                build_calls.append(item.id)
                return router.register_discovered(_make_dynamic_svc(item.short_name, item.path, delay_load=0.03))

        shared.dynamic_loader = loader if with_loader else None
        httpd = handler.serve(router, port=0)
        port = httpd.server_address[1]
        self.addCleanup(lambda: (router.stop(), httpd.shutdown(), httpd.server_close()))
        return router, shared, port, build_calls

    def _req(self, port: int, method: str, path: str, body=None, headers: dict | None = None):
        hdrs = {"Host": f"127.0.0.1:{port}", **({"Content-Type": "application/json"} if body is not None else {}), **(headers or {})}
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None, hdrs)
            r = conn.getresponse()
            return r.status, json.loads(r.read().decode("utf-8"))
        finally:
            conn.close()

    def test_start_checks_zero_arg_idle_and_guards(self):
        ap = config.build_parser()
        start_checks.check_start(config.model_settings(ap, ["--engine-bin", "bin/basalt"]))
        with self.assertRaisesRegex(ValueError, "engine flags need --model"):
            start_checks.check_start(config.model_settings(ap, ["--engine-bin", "bin/basalt", "--kv", "q8_0"]))
        with self.assertRaisesRegex(ValueError, "the server needs --model and the engine binary"):
            start_checks.check_start(config.model_settings(ap, ["--model", "m.basalt"]))

    def test_idle_mode_health_starting_frame_and_discovered_hides_path(self):
        router, _, port, _ = self._make_server()
        st, h = self._req(port, "GET", "/health")
        self.assertEqual((st, h["status"], h["loaded"], h["lossless_certified"]), (200, "idle", False, False))
        frame = router.starting_frame()
        self.assertEqual((frame["live"]["state"], frame["models"]), ("unloaded", []))
        self.assertIn("no model is loaded yet", router.starting_text())
        st_c, err_c = self._req(port, "POST", "/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st_c, 503)
        self.assertIn("no model is loaded yet", err_c["error"]["message"])
        st_d, disc = self._req(port, "GET", "/api/discovered")
        self.assertEqual((st_d, disc["can_load"], len(disc["models"])), (200, True, 2))
        for row in disc["models"]:
            self.assertNotIn("path", row)
            self.assertFalse(row["configured"])

    def test_discovered_and_load_errors_never_leak_host_paths(self):
        # Missing-tokenizer HF dir (incomplete) + BF16 qwen3_5_moe HF dir (needs_convert) embed snap path upstream
        _make_hf_dir(self.hub / "models--acme--NoTok" / "snapshots" / "s_notok", with_tok=False)
        bf16_moe = _make_hf_dir(self.hub / "models--acme--Bf16Moe" / "snapshots" / "s_bf16", arch="qwen3_5_moe")
        hdr = json.dumps({"model.layers.0.mlp.experts.0.gate_proj.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
        (bf16_moe / "model.safetensors").write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\x00" * 8)
        self.disc.snapshot(force=True)
        _, shared, port, _ = self._make_server()
        st, disc = self._req(port, "GET", "/api/discovered?refresh=1")
        self.assertEqual(st, 200)
        root_str, root_name = str(self.root), self.root.name
        root_esc = root_str.replace("\\", "\\\\")
        blob = json.dumps(disc)
        self.assertNotIn(root_name, blob)
        self.assertNotIn(root_esc, blob)
        by_name = {m["short_name"]: m for m in disc["models"]}
        for row in disc["models"]:
            self.assertNotIn(root_str, row["reason"])
            self.assertNotIn(root_name, row["reason"])
        self.assertEqual((by_name["acme/NoTok"]["status"], by_name["acme/Bf16Moe"]["status"]), ("incomplete", "needs_convert"))
        self.assertIn("tokenizer.json", by_name["acme/NoTok"]["reason"])
        self.assertIn("2D NVFP4", by_name["acme/Bf16Moe"]["reason"])
        good = {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"}
        # Non-ready 400 + loader ModelError + Windows repr-escaped OSError must all redact host paths
        st_nr, err_nr = self._req(port, "POST", "/api/models/load-discovered", {"id": by_name["acme/NoTok"]["id"]}, good)
        self.assertEqual(st_nr, 400)
        self.assertNotIn(root_str, err_nr["error"]["message"])
        self.assertNotIn(root_name, err_nr["error"]["message"])
        shared.dynamic_loader = lambda it: (_ for _ in ()).throw(server.ModelError(f"{it.path}: unsupported flag"))
        st_me, err_me = self._req(port, "POST", "/api/models/load-discovered", {"id": by_name["acme/ModelA"]["id"]}, good)
        self.assertEqual(st_me, 400)
        self.assertNotIn(root_str, err_me["error"]["message"])
        self.assertNotIn(root_name, err_me["error"]["message"])
        self.assertIn("acme/ModelA: unsupported flag", err_me["error"]["message"])
        shared.dynamic_loader = lambda it: (_ for _ in ()).throw(PermissionError(13, "Permission denied", it.path + r"\config.json"))
        st_pe, err_pe = self._req(port, "POST", "/api/models/load-discovered", {"id": by_name["acme/ModelA"]["id"]}, good)
        self.assertEqual(st_pe, 500)
        msg_pe = err_pe["error"]["message"]
        self.assertNotIn(root_name, msg_pe)
        self.assertNotIn(root_esc, msg_pe)
        self.assertIn("acme/ModelA", msg_pe)

    def test_load_discovered_security_and_validation_guards(self):
        _, _, port, _ = self._make_server()
        good = {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"}
        id_a = self.items["acme/ModelA"].id
        self.assertEqual(self._req(port, "POST", "/api/models/load-discovered", {"id": id_a}, {"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self._req(port, "POST", "/api/models/load-discovered", {"id": id_a})[0], 403)
        self.assertEqual(self._req(port, "POST", "/api/models/load-discovered", {"id": id_a}, {**good, "X-Forwarded-For": "1.2.3.4"})[0], 403)
        for bad in ({}, {"path": str(self.m1)}, {"id": id_a, "path": str(self.m1)}, {"id": "../etc/passwd"}):
            self.assertEqual(self._req(port, "POST", "/api/models/load-discovered", bad, good)[0], 400)
        self.assertEqual(self._req(port, "POST", "/api/models/load-discovered", {"id": "0" * 16}, good)[0], 404)
        _, _, pk, _ = self._make_server(api_key="topsecret")
        self.assertEqual(self._req(pk, "POST", "/api/models/load-discovered", {"id": id_a},
                                   {"Origin": f"http://127.0.0.1:{pk}", "Authorization": "Bearer wrong"})[0], 401)
        _, _, preg, _ = self._make_server(registering=True)
        self.assertEqual(self._req(preg, "POST", "/api/models/load-discovered", {"id": id_a},
                                   {"Origin": f"http://127.0.0.1:{preg}"})[0], 503)
        _, _, pnol, _ = self._make_server(with_loader=False)
        self.assertEqual(self._req(pnol, "POST", "/api/models/load-discovered", {"id": id_a},
                                   {"Origin": f"http://127.0.0.1:{pnol}"})[0], 501)

    def test_concurrent_dedup_0_1_2_unload_reload_and_health_race(self):
        router, _, port, build_calls = self._make_server()
        hdrs = {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"}
        id_a, id_b = self.items["acme/ModelA"].id, self.items["acme/ModelB"].id
        stop, torn, errs = threading.Event(), [], []

        def hammer():
            while not stop.is_set():
                try:
                    for ep in ("/health", "/v1/models", "/metrics"):
                        _, data = self._req(port, "GET", ep)
                        if ep == "/health" and data.get("loading") and data.get("lossless_certified"):
                            torn.append(data)
                except Exception as e:
                    errs.append(e)
                time.sleep(0.005)

        t_ham = threading.Thread(target=hammer, daemon=True)
        t_ham.start()
        try:
            results = []
            ts = [threading.Thread(target=lambda: results.append(
                self._req(port, "POST", "/api/models/load-discovered", {"id": id_a}, hdrs))) for _ in range(4)]
            [t.start() for t in ts]
            [t.join(10) for t in ts]
            self.assertTrue(all(st == 200 for st, _ in results), results)
            self.assertEqual(len(build_calls), 1)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not (router.services_snapshot() and router.services_snapshot()[0].loaded()):
                time.sleep(0.02)
            svc_a = router.services_snapshot()[0]
            self.assertTrue(svc_a.loaded() and svc_a.telemetry is router.telemetry_stub and svc_a in router.engines_snapshot())
            self.assertIsNone(svc_a.boot_error)
            self.assertEqual(router.unload(svc_a), "unloaded")
            self.assertEqual(self._req(port, "POST", "/api/models/load-discovered", {"id": id_a}, hdrs)[0], 200)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not svc_a.loaded():
                time.sleep(0.02)
            self.assertTrue(svc_a.loaded())
            self.assertEqual(self._req(port, "POST", "/api/models/load-discovered", {"id": id_b}, hdrs)[0], 200)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not (len(router.services_snapshot()) == 2 and router.services_snapshot()[1].loaded()):
                time.sleep(0.02)
            svc_b = router.services_snapshot()[1]
            self.assertTrue(svc_b.loaded() and len(router.engines_snapshot()) == 2)
            router.vram(1024)
            self.assertIn(1024, svc_b.engine.vram_reserves)
            router.stop()
            self.assertTrue(svc_a.engine.stopped and svc_b.engine.stopped)
        finally:
            stop.set()
            t_ham.join(5)
        self.assertEqual((torn, errs), ([], []))

    def test_make_dynamic_loader_caches_known_flags_and_sanitizes_vision_and_config(self):
        ap = config.build_parser()
        a, *_ = config.parse_settings(ap, ["--engine-bin", "bin/basalt", "--config", "c.json", "--vision", "dynamic", "--gpu", "1"])
        registry = Registry([])
        registry.finish()
        router = Router([], shared=Shared(None), registry=registry)
        captured = {}

        def fake_build(m, cfg, logs, multi, known):
            captured.update(m=m, known=known, multi=multi)
            return _make_dynamic_svc(m.alias or "m", m.model)

        loader = router_ux.make_dynamic_loader(ap, a, "bin/basalt", None, router, lambda s, m: (lambda: None))
        with mock.patch.object(router_ux, "engine_flags_of", return_value={"--grammar", "--model"}) as flags_fn, \
             mock.patch.object(server, "plan_of", return_value={"devices": "0", "cards": [{"smi": 0}]}), \
             mock.patch.object(server, "check_model", side_effect=lambda m, *_: {"model_name": m.alias, "args": ["--model", m.model], "items": [], "start_lines": []}), \
             mock.patch.object(server, "build_model", side_effect=fake_build):
            self.assertIsNotNone(loader(self.items["acme/ModelA"]))
            self.assertEqual(flags_fn.call_count, 1)
            self.assertIn("--grammar", captured["known"])
            self.assertTrue(captured["multi"])
            self.assertEqual((captured["m"].vision, captured["m"].config, captured["m"].gpu), ("off", None, None))
            loader(self.items["acme/ModelB"])
            self.assertEqual(flags_fn.call_count, 1)

    def test_runtime_failure_is_retryable_and_preload_clears_stale_error(self):
        svc = _make_dynamic_svc("RetryModel", str(self.m1), delay_load=0.0)
        attempts = {"n": 0}
        orig_start = svc.engine.start

        def flaky_start():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("transient OOM")
            orig_start()

        svc.load = flaky_start
        router = Router([svc], max_loaded=1)
        router.active.clear()
        self.addCleanup(router.stop)

        router.preload(svc)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and router.models()[0]["status"]["value"] != "failed":
            time.sleep(0.01)
        row = router.models()[0]
        self.assertEqual(row["status"], {"value": "failed", "error": "transient OOM", "retryable": True})
        self.assertIn(id(svc), router.errors)

        # Contrast: startup-refused placeholder stays non-retryable (no "retryable" key)
        reg = Registry([("Bad", "bad.basalt")])
        reg.failed(0, "no such flag")
        self.assertEqual(reg.placeholder(reg.slots[0], 0)["status"], {"value": "failed", "error": "no such flag"})

        # Retrying via preload() clears stale error immediately before _swap() runs, then loads cleanly
        gate = threading.Event()
        entered = threading.Event()

        def gated_start():
            entered.set()
            gate.wait(5)
            orig_start()

        svc.load = gated_start
        router.preload(svc)
        self.assertNotIn(id(svc), router.errors)
        self.assertTrue(entered.wait(5))
        self.assertEqual(router.models()[0]["status"]["value"], "loading")
        gate.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and router.models()[0]["status"]["value"] != "loaded":
            time.sleep(0.01)
        self.assertEqual(router.models()[0]["status"]["value"], "loaded")
        self.assertNotIn(id(svc), router.errors)

    def test_w8_dash_prefixed_model_name_and_e1_monotonic_error_seq(self):
        # W8: '-' prefixed model short_name does not trigger argparse SystemExit
        ap = config.build_parser()
        a, *_ = config.parse_settings(ap, ["--engine-bin", "bin/basalt"])
        reg = Registry([])
        reg.finish()
        router = Router([], shared=Shared(None), registry=reg)
        dash_item = discovery.DiscoveredModel(
            id="f" * 16, name="-weird-model", short_name="-weird-model", path=str(self.m1),
            format="basalt", arch="qwen35", size_gib=1.0, status="ready", reason="", fit="fits",
        )
        loader = router_ux.make_dynamic_loader(ap, a, "bin/basalt", None, router, lambda s, m: (lambda: None))
        with mock.patch.object(router_ux, "engine_flags_of", return_value={"--model"}), \
             mock.patch.object(server, "plan_of", return_value={"devices": "0", "cards": [{"smi": 0}]}), \
             mock.patch.object(server, "check_model", side_effect=lambda m, *_: {"model_name": m.alias, "args": ["--model", m.model], "items": [], "start_lines": []}), \
             mock.patch.object(server, "build_model", side_effect=lambda m, *_: _make_dynamic_svc(m.alias, m.model)):
            svc = loader(dash_item)
        self.assertEqual(svc.model, "-weird-model")

        # E1: identical repeated failure bumps monotonic error_seq outside row["status"]
        svc_f = _make_dynamic_svc("Flaky", str(self.m1), delay_load=0.0)
        svc_f.load = lambda: (_ for _ in ()).throw(RuntimeError("same OOM"))
        r2 = Router([svc_f], max_loaded=1)
        r2.active.clear()
        self.addCleanup(r2.stop)
        r2.preload(svc_f)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and r2.models()[0]["status"]["value"] != "failed":
            time.sleep(0.01)
        row1 = r2.models()[0]
        self.assertEqual(row1["status"], {"value": "failed", "error": "same OOM", "retryable": True})
        seq1 = row1["error_seq"]
        r2.preload(svc_f)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and r2.models()[0].get("error_seq", 0) <= seq1:
            time.sleep(0.01)
        row2 = r2.models()[0]
        self.assertEqual(row2["status"], {"value": "failed", "error": "same OOM", "retryable": True})
        self.assertGreater(row2["error_seq"], seq1)


if __name__ == "__main__":
    unittest.main()
