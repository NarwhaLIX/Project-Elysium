"""Tests for fail-closed /health lossless purity badge (serve/purity.py + serve/handler.py + serve/web/topbar.js)."""
from __future__ import annotations

from pathlib import Path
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
    assert "M.engine.purity" in topbar and "UNVERIFIED PURITY" in topbar and "LOSSY KV" in topbar
    css = (root / "serve" / "web" / "config.css").read_text(encoding="utf-8")
    assert ".purity-badge.warn" in css and ".purity-badge.bad" in css
