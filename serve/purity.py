"""Fail-closed /health purity badge and payload builder (extracted from serve/handler.py)."""
from __future__ import annotations

import re
from typing import Any


_CLEAN_SENTINELS = frozenset({"none", "0", "false", "off"})
_KNOWN_PURITY_TIERS = frozenset({"certified", "lossy-kv", "unverified-upstream", "lossy"})
_PURITY_SEVERITY = {
    "lossy": 5,
    "loading": 4,
    "unverified": 3,
    "unverified-upstream": 2,
    "lossy-kv": 1,
    "certified": 0,
}


def parse_lossy_flags(raw: Any) -> list[str]:
    """Parse engine INFO lossy=... fact into a sorted list of active lossy flags."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        items = [str(x).strip() for x in raw]
    else:
        text = str(raw).strip()
        if not text or text.lower() in _CLEAN_SENTINELS:
            return []
        items = [tok.strip() for tok in re.split(r"[,;\s]+", text)]
    flags = sorted({tok for tok in items if tok and tok.lower() not in _CLEAN_SENTINELS})
    return flags


def purity_fields(shown: Any) -> dict[str, Any]:
    """Return fail-closed purity tier, lossless_certified, and active_lossy_flags from engine INFO."""
    if shown is None:
        return {"purity": "unverified", "lossless_certified": False, "active_lossy_flags": []}
    engine = getattr(shown, "engine", None)
    info = getattr(engine, "info", None)
    info_dict = info if isinstance(info, dict) else {}
    raw = info_dict.get("lossy") if "lossy" in info_dict else None
    flags = parse_lossy_flags(raw)
    explicit_clean = isinstance(raw, str) and raw.strip().lower() in _CLEAN_SENTINELS
    raw_purity = info_dict.get("purity")
    purity_tier = raw_purity.strip().lower() if isinstance(raw_purity, str) else ""
    loaded_fn = getattr(shown, "loaded", None)
    is_loaded = bool(loaded_fn()) if callable(loaded_fn) else bool(loaded_fn)
    is_loading = bool(getattr(shown, "loading", False))
    # Strictly fail-closed: certified ONLY when loaded, not loading, explicit clean sentinel reported,
    # no active lossy flags, AND explicit INFO purity=certified.
    certified = is_loaded and not is_loading and explicit_clean and len(flags) == 0 and purity_tier == "certified"
    if flags:
        purity = "lossy"
    elif is_loading:
        purity = "loading"
    elif not is_loaded or not explicit_clean:
        purity = "unverified"
    elif purity_tier in _KNOWN_PURITY_TIERS:
        purity = purity_tier
    else:
        purity = "unverified"
    return {"purity": purity, "lossless_certified": certified, "active_lossy_flags": flags}


def _collect_purity_targets(router: Any, shown: Any) -> list[Any]:
    """Deduplicated union of shown, router.loaded_models(), and any pooled replicas (gpu-mode pool)."""
    seeds: list[Any] = []
    if shown is not None:
        seeds.append(shown)
    loaded_fn = getattr(router, "loaded_models", None)
    if callable(loaded_fn):
        for svc in (loaded_fn() or ()):
            if svc is not None:
                seeds.append(svc)
    replicas_fn = getattr(router, "replicas_for", None)
    targets: list[Any] = []
    seen: set[int] = set()
    for svc in seeds:
        group = (replicas_fn(svc) or (svc,)) if callable(replicas_fn) else (svc,)
        for item in group:
            if item is not None and id(item) not in seen:
                seen.add(id(item))
                targets.append(item)
    return targets


def aggregate_purity(router: Any, shown: Any, swap: Any) -> dict[str, Any]:
    """Aggregate purity across shown, every loaded model, and every pooled replica; fail closed during swaps."""
    targets = _collect_purity_targets(router, shown)
    if not targets:
        return {"purity": "unverified", "lossless_certified": False, "active_lossy_flags": []}
    results = [purity_fields(t) for t in targets]
    flags = sorted({f for r in results for f in r["active_lossy_flags"]})
    worst = max((r["purity"] for r in results), key=lambda p: _PURITY_SEVERITY.get(p, 3))
    if swap is not None and worst != "lossy":
        worst = "loading"
    certified = swap is None and all(r["lossless_certified"] for r in results) and len(flags) == 0
    return {"purity": worst, "lossless_certified": certified, "active_lossy_flags": flags}


def health_payload(router: Any, shared: Any, retry_after_s: int) -> tuple[int, dict[str, Any], dict[str, str] | None]:
    """Build the /health and /api/health HTTP status code, JSON body, and optional headers."""
    svcs = router.services_snapshot() if hasattr(router, "services_snapshot") else router.services
    if router.registering and not svcs:
        body = {
            "status": "starting",
            "service": "basalt",
            "api_key": bool(shared.api_key),
            "startup": router.registry.status(),
            "purity": "starting",
            "lossless_certified": False,
            "active_lossy_flags": [],
        }
        return 503, body, {"Retry-After": str(retry_after_s)}
    if not svcs:
        return 200, {
            "status": "idle", "max_context": 0, "model": None, "images": False,
            "api_key": bool(shared.api_key), "loaded": False, "loading": False, "service": "basalt",
            "percent": None, "swap": None, "purity": "unverified", "lossless_certified": False,
            "active_lossy_flags": [], **router.extra_fields(),
        }, None
    shown = router.shown()
    load = shown.load_progress()
    swap = router.swap_status()
    purity = aggregate_purity(router, shown, swap)
    loaded = bool(shown.loaded())
    loading = bool(shown.loading)
    replicas_fn = getattr(router, "replicas_for", None)
    group = (replicas_fn(shown) or (shown,)) if callable(replicas_fn) else (shown,)
    any_loading = loading or any(bool(getattr(r, "loading", False)) for r in group)
    if (any_loading or not loaded) and purity["purity"] not in ("lossy", "loading"):
        purity = {**purity, "purity": "loading" if any_loading else "unverified", "lossless_certified": False}
    body = {
        "status": "ok",
        "max_context": shown.engine.max_context,
        "model": shown.model,
        "images": shown.vision is not None,
        "api_key": bool(shared.api_key),
        "loaded": loaded,
        "loading": loading,
        "service": "basalt",
        "percent": load.get("percent") if load else None,
        "swap": swap,
        **purity,
        **router.extra_fields(),
    }
    if loading and getattr(shared, "health_loading_503", False):
        pct = body["percent"]
        message = {"ngram": "loading the n-gram table", "wake": "waking the model"}.get(
            (load or {}).get("kind"), "loading the model's weights"
        )
        loading_body = {
            **body,
            "status": "loading",
            "progress": pct / 100.0 if isinstance(pct, (int, float)) else None,
            "message": message,
        }
        return 503, loading_body, {"Retry-After": str(retry_after_s)}
    return 200, body, None
