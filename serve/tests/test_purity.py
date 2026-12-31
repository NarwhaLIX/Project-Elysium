"""Tests for fail-closed /health lossless purity badge (serve/purity.py + serve/handler.py + serve/web/topbar.js)."""
from __future__ import annotations

from pathlib import Path
import re
from types import SimpleNamespace

from serve.engine.process import info_facts
from serve.purity import aggregate_purity, health_payload, parse_lossy_flags, purity_fields


def _make_shown(*, loaded: bool, loading: bool, info: dict | None):
    eng = SimpleNamespace(max_context=32768, info=info if info is not None else {})
    return SimpleNamespace(
        engine=eng,
        model="test-model",
        vision=None,
        loaded=lambda: loaded,
        loading=loading,
        load_progress=lambda: {"percent": 50, "kind": "weights"} if loading else None,
    )


def _make_router(shown, *, registering: bool = False, loaded: list | None = None,
                 replicas: dict | None = None, swap: dict | None = None):
    rep_map = replicas or {}
    return SimpleNamespace(
        registering=registering,
        services=[] if registering else [shown],
        registry=SimpleNamespace(status=lambda: {"phase": "scan"}),
        shown=lambda: shown,
        loaded_models=lambda: list(loaded) if loaded is not None else ([shown] if shown is not None else []),
        replicas_for=lambda svc: tuple(rep_map.get(id(svc), (svc,))),
        swap_status=lambda: swap,
        extra_fields=lambda: {},
    )


def test_parse_lossy_flags_and_engine_info_facts():
    assert parse_lossy_flags(None) == []
    assert parse_lossy_flags("none") == []
    assert parse_lossy_flags("NONE") == []
    assert parse_lossy_flags("") == []
    assert parse_lossy_flags("gdn-tc,fp4-prefill") == ["fp4-prefill", "gdn-tc"]
    assert parse_lossy_flags("fp8-prefill; gdn-tc, fp8-prefill") == ["fp8-prefill", "gdn-tc"]
    # Real C++ protocol.cpp INFO line parsing via serve.engine.process.info_facts:
    assert info_facts("INFO lossy=none") == {"lossy": "none"}
    assert info_facts("INFO purity=certified") == {"purity": "certified"}
    assert info_facts("INFO purity=lossy-kv") == {"purity": "lossy-kv"}
    assert info_facts("INFO purity=unverified-upstream") == {"purity": "unverified-upstream"}
    assert info_facts("INFO lossy=") == {"lossy": ""}
    assert info_facts("INFO lossy=--lossy-fp4-prefill,--lossy-gdn-tc") == {"lossy": "--lossy-fp4-prefill,--lossy-gdn-tc"}


def test_purity_fail_closed_states():
    clean_cert = {**info_facts("INFO lossy=none"), **info_facts("INFO purity=certified")}
    # None / unloaded / loading -> fail-closed
    assert purity_fields(None) == {"purity": "unverified", "lossless_certified": False, "active_lossy_flags": []}
    assert purity_fields(_make_shown(loaded=False, loading=False, info=clean_cert)) == {
        "purity": "unverified", "lossless_certified": False, "active_lossy_flags": [],
    }
    assert purity_fields(_make_shown(loaded=True, loading=True, info=clean_cert)) == {
        "purity": "loading", "lossless_certified": False, "active_lossy_flags": [],
    }
    # Missing, None, empty, or whitespace-only lossy OR missing/unknown/non-certified purity -> MUST fail CLOSED!
    for bad_info, expected_purity in (
        ({}, "unverified"),
        ({"lossy": None, "purity": "certified"}, "unverified"),
        ({"lossy": "", "purity": "certified"}, "unverified"),
        ({"lossy": "   ", "purity": "certified"}, "unverified"),
        (info_facts("INFO lossy="), "unverified"),
        (info_facts("INFO lossy=none"), "unverified"),
        ({"lossy": "none", "purity": ""}, "unverified"),
        ({"lossy": "none", "purity": "mystery"}, "unverified"),
        ({"lossy": "none", "purity": "lossy-kv"}, "lossy-kv"),
        ({"lossy": "none", "purity": "unverified-upstream"}, "unverified-upstream"),
        ({"lossy": "none", "purity": "lossy"}, "lossy"),
    ):
        assert purity_fields(_make_shown(loaded=True, loading=False, info=bad_info)) == {
            "purity": expected_purity, "lossless_certified": False, "active_lossy_flags": [],
        }
    # Active lossy flags -> fail-closed purity="lossy" + sorted flags (even if INFO purity=certified)
    for tier in ("lossy", "certified"):
        lossy_info = {**info_facts("INFO lossy=--lossy-gdn-tc,--lossy-fp4-prefill"), "purity": tier}
        assert purity_fields(_make_shown(loaded=True, loading=False, info=lossy_info)) == {
            "purity": "lossy", "lossless_certified": False, "active_lossy_flags": ["--lossy-fp4-prefill", "--lossy-gdn-tc"],
        }
    # Explicit clean INFO lossy=none AND INFO purity=certified -> certified!
    assert purity_fields(_make_shown(loaded=True, loading=False, info=clean_cert)) == {
        "purity": "certified", "lossless_certified": True, "active_lossy_flags": [],
    }
    assert aggregate_purity(_make_router(None, loaded=[]), None, None) == {
        "purity": "unverified", "lossless_certified": False, "active_lossy_flags": [],
    }


def test_health_payload_starting_loading_ready_and_aggregation():
    shared = SimpleNamespace(api_key=None, health_loading_503=True)
    cert_info = {**info_facts("INFO lossy=none"), **info_facts("INFO purity=certified")}
    unver_info = {**info_facts("INFO lossy=none"), **info_facts("INFO purity=unverified-upstream")}
    kv_info = {**info_facts("INFO lossy=none"), **info_facts("INFO purity=lossy-kv")}
    lossy_info = {**info_facts("INFO lossy=--lossy-fp8-prefill"), **info_facts("INFO purity=lossy")}

    shown_ok = _make_shown(loaded=True, loading=False, info=cert_info)
    code, body, hdrs = health_payload(_make_router(shown_ok, registering=True), shared, 5)
    assert code == 503 and body["purity"] == "starting" and body["lossless_certified"] is False and body["active_lossy_flags"] == []
    assert hdrs == {"Retry-After": "5"}

    shown_load = _make_shown(loaded=False, loading=True, info=cert_info)
    code, body, _ = health_payload(_make_router(shown_load), shared, 5)
    assert code == 503 and body["status"] == "loading" and body["purity"] == "loading" and body["lossless_certified"] is False

    code, body, hdrs = health_payload(_make_router(shown_ok), shared, 5)
    assert code == 200 and hdrs is None and body["purity"] == "certified" and body["lossless_certified"] is True and body["active_lossy_flags"] == []

    shown_kv = _make_shown(loaded=True, loading=False, info=kv_info)
    code, body, _ = health_payload(_make_router(shown_kv), shared, 5)
    assert code == 200 and body["purity"] == "lossy-kv" and body["lossless_certified"] is False and body["active_lossy_flags"] == []

    shown_lossy = _make_shown(loaded=True, loading=False, info=lossy_info)
    code, body, _ = health_payload(_make_router(shown_lossy), shared, 5)
    assert code == 200 and body["purity"] == "lossy" and body["lossless_certified"] is False and body["active_lossy_flags"] == ["--lossy-fp8-prefill"]

    # Multi-model co-resident aggregation: [certified, unverified] -> unverified-upstream; [certified, lossy] -> lossy
    other_unver = _make_shown(loaded=True, loading=False, info=unver_info)
    code, body, _ = health_payload(_make_router(shown_ok, loaded=[shown_ok, other_unver]), shared, 5)
    assert code == 200 and body["purity"] == "unverified-upstream" and body["lossless_certified"] is False and body["active_lossy_flags"] == []

    other_lossy = _make_shown(loaded=True, loading=False, info={**info_facts("INFO lossy=--script-filter"), "purity": "lossy"})
    code, body, _ = health_payload(_make_router(shown_ok, loaded=[shown_ok, other_lossy]), shared, 5)
    assert code == 200 and body["purity"] == "lossy" and body["lossless_certified"] is False and body["active_lossy_flags"] == ["--script-filter"]

    # Active swap: loading/swap -> "loading", except active lossy stays "lossy"
    code, body, _ = health_payload(_make_router(shown_load, loaded=[shown_ok]), shared, 5)
    assert code == 503 and body["purity"] == "loading" and body["lossless_certified"] is False
    code, body, _ = health_payload(
        _make_router(shown_ok, loaded=[shown_ok], swap={"from": "A", "to": "B", "phase": "loading"}), shared, 5
    )
    assert code == 200 and body["purity"] == "loading" and body["lossless_certified"] is False
    code, body, _ = health_payload(
        _make_router(shown_lossy, loaded=[shown_lossy], swap={"from": "A", "to": "B", "phase": "loading"}), shared, 5
    )
    assert code == 200 and body["purity"] == "lossy" and body["lossless_certified"] is False

    # P2-15: unloaded shown during active swap keeps HTTP 200 + purity="loading" (NEVER flashes "unverified")
    shown_unloaded = _make_shown(loaded=False, loading=False, info={})
    code, body, _ = health_payload(
        _make_router(shown_unloaded, loaded=[], swap={"from": "A", "to": "A", "phase": "precision"}), shared, 5
    )
    assert code == 200 and body["purity"] == "loading" and body["lossless_certified"] is False
    # P2-15: asymmetric pool loading (replica 0 unloaded+!loading, replica 1 loading) stays "loading"
    rep_loading = _make_shown(loaded=False, loading=True, info={})
    code, body, _ = health_payload(
        _make_router(shown_unloaded, loaded=[], replicas={id(shown_unloaded): (shown_unloaded, rep_loading)}), shared, 5
    )
    assert code == 200 and body["purity"] == "loading" and body["lossless_certified"] is False

    # Pooled replicas (gpu-mode pool): replica unverified or lossy flips /health False + worst purity + union flags
    rep_unver = _make_shown(loaded=True, loading=False, info=unver_info)
    code, body, _ = health_payload(
        _make_router(shown_ok, loaded=[shown_ok], replicas={id(shown_ok): (shown_ok, rep_unver)}), shared, 5
    )
    assert code == 200 and body["purity"] == "unverified-upstream" and body["lossless_certified"] is False and body["active_lossy_flags"] == []

    rep_lossy = _make_shown(loaded=True, loading=False, info=lossy_info)
    code, body, _ = health_payload(
        _make_router(shown_ok, loaded=[shown_ok], replicas={id(shown_ok): (shown_ok, rep_lossy)}), shared, 5
    )
    assert code == 200 and body["purity"] == "lossy" and body["lossless_certified"] is False and body["active_lossy_flags"] == ["--lossy-fp8-prefill"]

    rep_cert = _make_shown(loaded=True, loading=False, info=cert_info)
    code, body, _ = health_payload(
        _make_router(shown_ok, loaded=[shown_ok], replicas={id(shown_ok): (shown_ok, rep_cert)}), shared, 5
    )
    assert code == 200 and body["purity"] == "certified" and body["lossless_certified"] is True and body["active_lossy_flags"] == []


def test_handler_cap_and_topbar_badge_present():
    root = Path(__file__).resolve().parents[2]
    handler_lines = len((root / "serve" / "handler.py").read_text(encoding="utf-8").splitlines())
    assert handler_lines <= 990, f"serve/handler.py exceeded 990 LOC cap: {handler_lines}"
    topbar = (root / "serve" / "web" / "topbar.js").read_text(encoding="utf-8")
    assert "purityBadge" in topbar and "explicitClean" in topbar and "purity-badge" in topbar
    assert "M.purity_summary" in topbar and "M.engine.purity" in topbar and "UNVERIFIED PURITY" in topbar and "LOSSY KV" in topbar
    css = (root / "serve" / "web" / "config.css").read_text(encoding="utf-8")
    assert ".purity-badge.warn" in css and ".purity-badge.bad" in css and ".purity-badge.ok" in css and ".purity-badge.neutral" in css


def test_metrics_and_starting_frame_stream_coresident_purity_summary():
    from serve.router_status import RouterStatus
    from serve.router_ux import RouterUx

    class StubRouter(RouterUx, RouterStatus):
        clock = staticmethod(lambda: 0.0)
        pools = {}
        queue = []
        max_loaded = 2
        registry = None
        registering = False
        def __init__(self, shown, others, swap=None):
            self._shown = shown
            self.services = [shown, *others]
            self.active = list(self.services)
            self._swap = swap
            import threading
            self.cv = threading.Condition()
        def replicas_for(self, svc): return (svc,)
        def loaded_models(self): return list(self.active)
        def models(self): return []
        def swap_status(self): return self._swap
        def extra_fields(self): return {}
        def build(self): return None

    class _Svc:
        def __init__(self, info, arch=None):
            self.engine = SimpleNamespace(max_context=32768, info=info)
            self.model = "test-model"
            self.arch = arch
            self.loading = False
        def loaded(self): return True
        def metrics(self, include_slots=False): return {"engine": {"model": "A"}, "live": {"state": "idle", "queued": 0, "queue": []}}

    cert = _Svc({"lossy": "none", "purity": "certified"}, arch="qwen35moe")
    lossy = _Svc({"lossy": "--lossy-fp4-prefill", "purity": "lossy"})
    r = StubRouter(cert, [lossy])
    m = r.metrics(cert)
    assert m["purity_summary"] == {"purity": "lossy", "lossless_certified": False, "active_lossy_flags": ["--lossy-fp4-prefill"]}
    assert m["engine"]["arch"] == "qwen35moe" and m["engine"]["precision_supported"] is True
    # P2-15: RouterStatus.metrics() preserves purity="loading" when live_state=="unloaded" during an active swap
    unloaded_svc = _Svc({}, arch="qwen35moe")
    unloaded_svc.loaded = lambda: False
    unloaded_svc.metrics = lambda include_slots=False: {"engine": {"model": "A"}, "live": {"state": "unloaded", "queued": 0, "queue": []}}
    r_swap = StubRouter(unloaded_svc, [], swap={"from": "A", "phase": "precision"})
    ms = r_swap.metrics(unloaded_svc)
    assert ms["purity_summary"] == {"purity": "loading", "lossless_certified": False, "active_lossy_flags": []}
    r.services, r.registry = [], SimpleNamespace(done=True, status=lambda: {"checked": 0, "total": 0})
    sf = r.starting_frame()
    assert sf["purity_summary"] == {"purity": "unverified", "lossless_certified": False, "active_lossy_flags": []}


def _parse_cmake_targets(root: Path):
    exes, links = {}, {}
    strip_c = lambda s: re.sub(r'"(?:\\.|[^"\\])*"|#.*', lambda m: m.group(0) if m.group(0)[0] == '"' else "", s)
    for cf in sorted(list((root / "cmake").glob("*.cmake")) + list((root / "src/models").rglob("*.cmake"))):
        fe, expanded = None, []
        for ln in (strip_c(x) for x in cf.read_text(encoding="utf-8").splitlines()):
            s = ln.strip()
            if (mfe := re.match(r"foreach\(\s*(\w+)\s+(.*)\)", s, re.I)) and not re.match(r"IN\b", mfe.group(2).strip(), re.I):
                fe = (mfe.group(1), mfe.group(2).split(), [])
            elif fe is not None and re.match(r"endforeach\(", s, re.I):
                expanded.extend(bl.replace("${" + fe[0] + "}", v) for v in fe[1] for bl in fe[2])
                fe = None
            elif fe is not None:
                fe[2].append(ln)
            else:
                expanded.append(ln)
        text, i, if_stack = "\n".join(expanded), 0, ["src/models/" in cf.as_posix()]
        while (m := re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", text[i:])):
            cmd, j, depth, in_q = m.group(1).lower(), i + m.end(), 1, False
            while j < len(text) and depth > 0:
                if text[j] == "\\" and in_q:
                    j += 2
                    continue
                in_q = (not in_q) if text[j] == '"' else in_q
                depth += ((text[j] == "(") - (text[j] == ")")) if not in_q else 0
                j += 1
            body, i = text[i + m.end():j - 1], j
            if cmd == "if":
                if_stack.append("BASALT_MODEL_" in body)
            elif cmd == "endif" and len(if_stack) > 1:
                if_stack.pop()
            elif cmd in ("add_executable", "add_library") and body.split():
                tgt = body.split()[0]
                if cmd == "add_executable":
                    exes[tgt] = any(if_stack)
                links.setdefault(tgt, set())
            elif cmd == "target_link_libraries" and body.split():
                toks = body.split()
                dst = links.setdefault(toks[0], set())
                for tok in toks[1:]:
                    if tok not in ("PRIVATE", "PUBLIC", "INTERFACE"):
                        dst.add(tok)
                        dst.update(re.findall(r":([A-Za-z0-9_${}.:-]+)>", tok))
    return exes, links


def test_ci_sanitizers_targets_are_pure_host_and_unconditional():
    root = Path(__file__).resolve().parents[2]
    ci = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    targets = re.search(r"TARGETS=\(([^)]*)\)", ci, re.S).group(1).split()
    model_st = re.search(r"MODEL_ST_TESTS=\(([^)]*)\)", ci, re.S).group(1).split()
    assert len(targets) == len(set(targets)) == 45 and len(model_st) == len(set(model_st)) == 6
    assert set(targets).isdisjoint(model_st)
    req_uncond = {"unitary_grammar_dualsam_test", "nvfp4_f32_avx2_test", "leaf_shedding_mc_test", "dekker_ring_test",
                  "safetensors_repack_test", "ple_reader_split_test", "safetensors_tokenizer_test",
                  "rls_cache_policy_test", "shed_request_wiring_test", "qwen4exp_tier_rank_test", "tree_wy_policy_test"}
    req_gated = {"safetensors_type45_test", "safetensors_museglimmer_test", "safetensors_inkling2_test",
                 "safetensors_gemma4_test", "safetensors_deepseek41_test", "safetensors_qwen4exp_test"}
    gpu_excluded = {"moe_tier_unwind_test", "expert_tier_direct_staging_test", "loader_coalesce_preload_test",
                    "nvfp4_type40_ozaki_parity", "nvfp4_planes_ozaki_parity", "safetensors_reader_test",
                    "elysium_tier_policy_test", "win11_wddm_irp_ntfs_test", "e1_seed_and_direct_hf_test"}
    assert req_uncond <= set(targets) and set(model_st) == req_gated and gpu_excluded.isdisjoint(set(targets) | set(model_st))
    exes, links = _parse_cmake_targets(root)
    assert {"platform", "model_file", "warnings"} <= set(links)
    banned = {"${_gpu_runtime_target}", "CUDA::cudart_static", "CUDA::cudart", "cudart_static", "expert_tier",
              "tiers", "dense", "core", "kernels", "prefill_fp4", "model_qwen35", "model_qwen4exp_engine"}
    def transitive(name: str) -> set[str]:
        seen, q = set(), list(links.get(name, ()))
        while q:
            if (cur := q.pop()) not in seen:
                seen.add(cur)
                q.extend(links.get(cur, ()))
        return seen
    for grp, gated in ((targets, False), (model_st, True)):
        for t in grp:
            assert t in exes and exes[t] is gated, f"gating mismatch for {t}: got {exes.get(t)}, want {gated}"
            assert not (transitive(t) & banned), f"CI sanitizer target links GPU/CUDA dep: {t} -> {transitive(t) & banned}"


def test_protocol_forbids_qwen4exp_certification_while_fast_math_active():
    root = Path(__file__).resolve().parents[2]
    prefill = (root / "cmake" / "cpu_prefill_libs.cmake").read_text(encoding="utf-8")
    m_fm = re.search(r"target_compile_options\(\s*model_qwen4exp_moe_fused\b([^)]*)\)", prefill, re.S)
    assert m_fm and "-use_fast_math" in m_fm.group(1)
    proto = (root / "src" / "program" / "serve" / "protocol.cpp").read_text(encoding="utf-8")
    certified = set(re.findall(r'"([^"]+)"', re.search(r"const\s+bool\s+certified_arch\s*=\s*([^;]+);", proto, re.S).group(1)))
    assert "qwen4exp" not in certified and certified == {"qwen35", "qwen35moe"}
