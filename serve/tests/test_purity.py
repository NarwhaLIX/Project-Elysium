"""Tests for fail-closed /health lossless purity badge (serve/purity.py + serve/handler.py + serve/web/topbar.js)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from serve.engine.process import info_facts
from serve.purity import health_payload, parse_lossy_flags, purity_fields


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


def _make_router(shown, *, registering: bool = False):
    return SimpleNamespace(
        registering=registering,
        services=[] if registering else [shown],
        registry=SimpleNamespace(status=lambda: {"phase": "scan"}),
        shown=lambda: shown,
        swap_status=lambda: None,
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
    assert info_facts("INFO lossy=") == {"lossy": ""}
    assert info_facts("INFO lossy=--lossy-fp4-prefill,--lossy-gdn-tc") == {"lossy": "--lossy-fp4-prefill,--lossy-gdn-tc"}


def test_purity_fail_closed_states():
    # Unloaded / loading -> fail-closed
    assert purity_fields(_make_shown(loaded=False, loading=False, info={"lossy": "none"})) == {
        "lossless_certified": False, "active_lossy_flags": [],
    }
    assert purity_fields(_make_shown(loaded=True, loading=True, info={"lossy": "none"})) == {
        "lossless_certified": False, "active_lossy_flags": [],
    }
    # Missing, None, empty, or whitespace-only lossy value -> MUST fail CLOSED!
    for bad_info in ({}, {"lossy": None}, {"lossy": ""}, {"lossy": "   "}, info_facts("INFO lossy=")):
        assert purity_fields(_make_shown(loaded=True, loading=False, info=bad_info)) == {
            "lossless_certified": False, "active_lossy_flags": [],
        }
    # Active lossy flags -> fail-closed + sorted flags reported
    assert purity_fields(_make_shown(loaded=True, loading=False, info=info_facts("INFO lossy=--lossy-gdn-tc,--lossy-fp4-prefill"))) == {
        "lossless_certified": False, "active_lossy_flags": ["--lossy-fp4-prefill", "--lossy-gdn-tc"],
    }
    # Explicit clean INFO lossy=none from live protocol.cpp -> certified!
    assert purity_fields(_make_shown(loaded=True, loading=False, info=info_facts("INFO lossy=none"))) == {
        "lossless_certified": True, "active_lossy_flags": [],
    }


def test_health_payload_starting_loading_and_ready():
    shared = SimpleNamespace(api_key=None, health_loading_503=True)
    shown_ok = _make_shown(loaded=True, loading=False, info=info_facts("INFO lossy=none"))
    code, body, hdrs = health_payload(_make_router(shown_ok, registering=True), shared, 5)
    assert code == 503 and body["lossless_certified"] is False and body["active_lossy_flags"] == []
    assert hdrs == {"Retry-After": "5"}

    shown_load = _make_shown(loaded=False, loading=True, info=info_facts("INFO lossy=none"))
    code, body, _ = health_payload(_make_router(shown_load), shared, 5)
    assert code == 503 and body["status"] == "loading" and body["lossless_certified"] is False

    code, body, hdrs = health_payload(_make_router(shown_ok), shared, 5)
    assert code == 200 and hdrs is None and body["lossless_certified"] is True and body["active_lossy_flags"] == []

    shown_lossy = _make_shown(loaded=True, loading=False, info=info_facts("INFO lossy=--lossy-fp8-prefill"))
    code, body, _ = health_payload(_make_router(shown_lossy), shared, 5)
    assert code == 200 and body["lossless_certified"] is False and body["active_lossy_flags"] == ["--lossy-fp8-prefill"]


def test_handler_cap_and_topbar_badge_present():
    root = Path(__file__).resolve().parents[2]
    handler_lines = len((root / "serve" / "handler.py").read_text(encoding="utf-8").splitlines())
    assert handler_lines <= 990, f"serve/handler.py exceeded 990 LOC cap: {handler_lines}"
    topbar = (root / "serve" / "web" / "topbar.js").read_text(encoding="utf-8")
    assert "purityBadge" in topbar and "explicitClean" in topbar and "purity-badge" in topbar
    css = (root / "serve" / "web" / "config.css").read_text(encoding="utf-8")
    assert ".purity-badge.warn" in css and ".purity-badge.bad" in css
