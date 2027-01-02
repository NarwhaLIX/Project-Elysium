"""The server's own routes: /props, the control bodies, the console's pages, logs and events, model lookups."""
from __future__ import annotations

import os
import re
from urllib.parse import parse_qs, unquote, urlsplit

from serve.api.responses import error_body as responses_error_body
from serve.engine.errors import EngineDied, EngineStartError, EngineStuck, GpuBusy
from serve.config_edit import Conflict
from serve.docs_api import INDEX as DOCS_INDEX, DocsError
from serve.purity import aggregate_purity
from serve.service_core import LOG_FIRST_LINES, LOG_MAX_LINES
from serve.handler_body import BadBody
from serve.security import may_save, on_this_machine, own_page


CONTROL_BODY_MAX = 64 << 10                 # the body limit for control routes (/load, /unload, /api/pricing, ...)
# What this server offers beyond the OpenAI, Anthropic and llama.cpp APIs, listed under /props "basalt"
CAPABILITIES = ["answer_now", "logprobs", "documents"]
# OpenAI families this server has no route of at all: any path in one - the family or anything under it - is refused
# as not implemented (501), the same way, rather than as an unknown URL. A family it partly serves is not here
# (/v1/chat/completions, /v1/completions, /v1/responses, /v1/messages, /v1/models); their unserved subpaths, like
# stored chat completions, stay unknown URLs.
NOT_IMPLEMENTED_FAMILIES = (
    "/v1/assistants", "/v1/audio", "/v1/batches", "/v1/chatkit", "/v1/containers", "/v1/conversations",
    "/v1/embeddings", "/v1/evals", "/v1/files", "/v1/fine-tunes", "/v1/fine_tuning", "/v1/images",
    "/v1/moderations", "/v1/organization", "/v1/realtime", "/v1/skills", "/v1/threads", "/v1/uploads",
    "/v1/vector_stores", "/v1/videos", "/v1/webhooks",
)
_OPAQUE_ID_RE = re.compile(r"[0-9a-f]{16}")


def page_routes(router, shared):
    """The mixin over make_handler's router and shared."""
    class PageRoutes:
        """The Handler methods behind the console's own routes and the model lookups."""

        def _props(self):
            name = parse_qs(urlsplit(self.path).query).get("model", [None])[0]
            svc = router.shown() if name is None else router.service_for(name)
            if svc is None:
                self._json(404, {"error": {"message": "model not found"}})
                return
            try:
                if not router.multi:
                    svc.wait_load()                          # a load in progress is waited for, not refused
            except (GpuBusy, EngineStuck, EngineDied) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in svc.sampling_defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = -1
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     "total_slots": sum(r.slot_stats()["total"] for r in router.replicas_for(svc)),
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.vision is not None, "video": svc.video_on()},
                     "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded(), "chat_template_caps": dict(svc.dialect.caps)}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            build = router.build()
            version = build["version"] if build else None
            if version:
                props["build_info"] = "basalt " + str(version)
            # "video" only where a video can be read: image input on, a model that reads video, FFmpeg found
            props["basalt"] = {"version": str(version) if version else None,
                               "capabilities": list(CAPABILITIES) + (["video"] if svc.video_on() else [])}
            self._json(200, props)

        def _control_body(self) -> bool:
            """Read the unused body before replying so the client sees no TCP reset."""
            chunked = self._chunked()
            length = 0
            if not chunked:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._json(400, {"error": {"message": "invalid Content-Length"}})
                    return False
                if not 0 <= length <= CONTROL_BODY_MAX:
                    self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                    return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                if chunked:
                    self._read_chunked(CONTROL_BODY_MAX, keep=False)
                    complete = True
                else:
                    complete = len(self.rfile.read(length)) == length
            except BadBody as e:
                self.close_connection = True
                self._json(e.status, {"error": {"message": f"control request: {e}"}})
                return False
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
            if not complete:
                self.close_connection = True
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _own_page(self, what) -> bool:
            """Require a JSON body and no foreign Origin, so another site's page cannot control the model."""
            if not self._is_json_content_type():
                self._drain_body()
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            # Origin must be this server's address (http/https) or a trusted origin; proxy-added headers prove nothing
            origin = (self.headers.get("Origin") or "").strip().rstrip("/")
            if origin:
                host = (self.headers.get("Host") or "").strip().lower()
                scheme, sep, rest = origin.lower().partition("://")
                same_host = bool(sep and host and scheme in ("http", "https") and rest == host)
                trusted = any(origin.lower() == t.strip().rstrip("/").lower() for t in shared.trusted_origins)
                if not same_host and not trusted:
                    self._drain_body()
                    self._json(403, {"error": {"message": f"{what} only from the server's own page"}})
                    return False
            return True

        def _logs(self):
            """GET /api/logs?after=<id>&limit=<n>: the newest lines after that id, and the newest id."""
            query = parse_qs(urlsplit(self.path).query)

            def number(name, default):
                try:
                    return max(0, int(query.get(name, [default])[0]))
                except ValueError:
                    return default
            after = number("after", None) if "after" in query else None
            limit = min(number("limit", LOG_FIRST_LINES), LOG_MAX_LINES) if after is None else \
                min(number("limit", LOG_MAX_LINES), LOG_MAX_LINES)
            lines, last = shared.logs.since(after or 0, limit)
            self._json(200, {"lines": lines, "last": last})

        def _sse(self):
            if self.sse_open:
                return
            self.sse_open = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # proxies pass each event at once
            self._cors()
            self.end_headers()

        def _unknown_model(self, path, name):
            """404 for a name that serves nothing, or no name where several models are configured, in the shape of the
            API called. A request naming no model reaches here only through `Router.service_for`."""
            anthropic = path.startswith("/v1/messages")
            if name is None:
                text = "model: required" if anthropic else "model is required"
            else:
                text = f"model: {name}" if anthropic else f"The model '{name}' does not exist"
            if anthropic:
                self._json(404, {"type": "error", "error": {"type": "not_found_error", "message": text}})
            else:
                self._json(404, responses_error_body(text, "invalid_request_error", "model", "model_not_found"))

        def _one_model(self, name: str) -> None:
            """OpenAI's model retrieve (GET /v1/models/{id}): the row the list has for this id, else OpenAI's 404."""
            name = unquote(name).strip("/")
            row = next((m for m in router.models() if m.get("id") == name), None)
            if row is None:
                return self._json(404, {"error": {"type": "invalid_request_error", "param": None,
                                                  "message": f"The model '{name}' does not exist",
                                                  "code": "model_not_found"}})
            self._json(200, row)

        def _salty(self, path: str) -> None:
            """The read-only routes of the console chat's tools: the docs (search, read) and what the server was started with
            (the --config file and the command line, secrets dropped)."""
            q = parse_qs(urlsplit(self.path).query)
            one = lambda k: (q.get(k) or [None])[0]
            try:
                if path == "/api/docs/search":
                    return self._json(200, {"results": DOCS_INDEX.search(one("q") or "")})
                if path == "/api/docs/read":
                    return self._json(200, DOCS_INDEX.read(one("path") or "", one("section")))
            except DocsError as e:
                return self._json(e.status, {"error": {"message": e.message}})
            view = getattr(shared, "settings_view", None)
            if not view:
                return self._json(409, {"error": {"message": "this server's settings are not known"}})
            editor = getattr(shared, "config_editor", None)
            self._json(200, editor.view(view) if editor else view)

        def _salty_change(self, path: str, req: dict) -> None:
            """POST /api/salty/propose {target, changes or remove}: what a change to the config file would do, with nothing written.
            POST /api/salty/save, the same and `revision`, makes it. 409 when the file is another one by now, with the change proposed again against it."""
            editor = getattr(shared, "config_editor", None)
            if editor is None:
                return self._json(409, {"error": {"message": "this server's settings are not known"}})
            save = path == "/api/salty/save"
            if set(req) - {"target", "changes", "remove", *(["revision"] if save else [])}:
                raise ValueError('send {"target": BLOCK, "changes": {KEY: VALUE}}, or {"target": BLOCK, "remove": true}')
            target, changes, remove = req.get("target"), req.get("changes"), req.get("remove") or False
            if not isinstance(remove, bool):
                raise ValueError("remove: true or false")
            if not own_page(self.headers):
                return self._json(403, {"error": {"message": "the config can be changed only from the server's own page"}})
            local = may_save(self.client_address, self.headers, shared.api_key, shared.host_names)
            if not save:
                return self._json(200, editor.propose(target, changes, local, remove))
            if not local:
                return self._json(403, {"error": {"message": "without an API key the config can be changed only from a "
                                                             "browser on the server's own machine or its private network"}})
            if router.registering:                       # the start still reads the file for its models
                return self._json(503, {"error": {"message": "the server is still starting: save again in a moment"}})
            try:
                done = editor.save(target, changes, req.get("revision"), remove)
            except Conflict as e:
                try:
                    again = {"proposal": editor.propose(target, changes, local, remove)}
                except ValueError:                       # the change no longer fits the file
                    again = {}
                return self._json(409, {"error": {"message": str(e)}, **again})
            except OSError as e:
                return self._json(500, {"error": {"message": f"the config file can't be written: {e.strerror or e}"}})
            keys = ", ".join(c["key"] for c in done["changes"])
            print(f"[server] {done['file']}: {keys} changed from the console, the file before is {done['backup']} "
                  "(used at the next start)", flush=True)
            self._json(200, done)

        def _config_text(self, what: str, req: dict) -> None:
            """The console's config editor, all POSTs of the server's own page: read {revision?} gives the file as text; check {text}
            its problems by line, or {target, changes or remove} the text a change of Salty's makes; merge {base, text, picks?} an
            edit put on the file as it is now, or with one of Salty's changes too; save {text, revision} writes it, 409 when the file is another one by now."""
            editor = getattr(shared, "config_text", None)
            if editor is None:
                return self._json(409, {"error": {"message": "this server's settings are not known"}})
            if not own_page(self.headers):
                return self._json(403, {"error": {"message": "the config is shown only to the server's own page"}})
            here = on_this_machine(self.client_address, self.headers)
            local = may_save(self.client_address, self.headers, shared.api_key, shared.host_names)
            if what == "read":
                return self._json(200, editor.read(req.get("revision"), local))
            if what == "check" and "target" in req:
                return self._json(200, editor.preview(req["target"], req.get("changes"), req.get("remove") is True, local))
            if what == "check":
                return self._json(200, editor.check(req.get("text"), local, here))
            if what == "merge":
                change = (req["target"], req.get("changes"), req.get("remove") is True) if "target" in req else None
                return self._json(200, editor.merge(req.get("base"), req.get("text"), req.get("picks"), local, change))
            if what != "save":
                return self._json(404, {"error": {"message": "not found"}})
            if not local:
                return self._json(403, {"error": {"message": "without an API key the config can be changed only from a "
                                                             "browser on the server's own machine or its private network"}})
            if router.registering:                       # the start still reads the file for its models
                return self._json(503, {"error": {"message": "the server is still starting: save again in a moment"}})
            try:
                done = editor.save(req.get("text"), req.get("revision"), here)
            except Conflict as e:
                return self._json(409, {"error": {"message": str(e)}})
            except OSError as e:
                return self._json(500, {"error": {"message": f"the config file can't be written: {e.strerror or e}"}})
            print(f"[server] {done['file']}: edited in the console, the file before is {done['backup']} (used at the next start)",
                  flush=True)
            self._json(200, done)

        def _discovered(self) -> None:
            """GET /api/discovered[?refresh=1]: list discovered local HF/.basalt models without exposing raw paths."""
            q = parse_qs(urlsplit(self.path).query)
            force = (q.get("refresh") or [""])[0].lower() in ("1", "true", "yes")
            disc = getattr(shared, "discovery", None)
            items = disc.snapshot(force=force) if disc is not None else []
            svcs = router.services_snapshot() if hasattr(router, "services_snapshot") else list(getattr(router, "services", ()))
            by_real = {}
            for s in svcs:
                mp = getattr(getattr(s, "engine", None), "model_path", "") or ""
                if mp:
                    by_real[os.path.realpath(mp)] = s
            rows = []
            for item in items:
                pub = item.to_public_dict()
                svc = by_real.get(os.path.realpath(item.path))
                pub["configured"] = svc is not None
                pub["loaded"] = bool(svc.loaded()) if svc is not None else False
                if svc is not None:
                    pub["served_model"] = svc.model
                rows.append(pub)
            self._json(200, {"models": rows, "can_load": bool(getattr(shared, "dynamic_loader", None))})

        def _load_discovered(self, req: dict) -> None:
            """POST /api/models/load-discovered {"id": "<16-hex>"}: dynamically register & preload a discovered model."""
            if not own_page(self.headers):
                return self._json(403, {"error": {"message": "a local model can be loaded only from the server's own page"}})
            if not may_save(self.client_address, self.headers, shared.api_key, shared.host_names):
                return self._json(403, {"error": {"message": "without an API key a local model can be loaded only from this machine"}})
            if not shared.api_key and not on_this_machine(self.client_address, self.headers):
                return self._json(403, {"error": {"message": "without an API key a local model can be loaded only from a browser on this machine"}})
            if router.registering:
                return self._json(503, {"error": {"message": "the server is still starting: try again in a moment"}})
            disc = getattr(shared, "discovery", None)
            loader = getattr(shared, "dynamic_loader", None)
            if disc is None or loader is None:
                return self._json(501, {"error": {"message": "dynamic model loading requires an engine binary"}})
            if set(req) != {"id"} or not isinstance(req.get("id"), str) or not _OPAQUE_ID_RE.fullmatch(req["id"]):
                return self._json(400, {"error": {"message": 'send {"id": "<16-hex-id>"} from /api/discovered'}})
            item = disc.lookup(req["id"])
            if item is None:
                return self._json(404, {"error": {"message": "discovered model not found"}})
            if item.status != "ready":
                return self._json(400, {"error": {"message": f"model is not ready ({item.status}): {item.redact_text(item.reason)}"}})
            with router.cv:
                if router.paused or router.slept or router._sleep_control:
                    return self._json(503, {"error": {"message": "server is paused or GPU control is held"}})
            try:
                svc = loader(item)
            except Exception as e:  # noqa: BLE001
                code = 400 if isinstance(e, ValueError) or type(e).__name__ == "ModelError" else 500
                return self._json(code, {"error": {"message": item.redact_text(str(e))}})
            with router.cv:
                if svc in router.active and svc.loaded() and getattr(svc.engine, "asleep", False) is not True:
                    code, payload = 200, {"status": "loaded", "model": svc.model, "id": item.id}
                elif (router.swap and router.swap["svc"] is svc) or any(t.svc is svc for t in router.queue) or svc.loading:
                    code, payload = 200, {"status": "loading", "model": svc.model, "id": item.id}
                elif router.paused or router.slept or router._sleep_control:
                    code, payload = 503, {"error": {"message": "server is paused or GPU control is held"}}
                elif router.busy[svc] > 0 or router._unloading is svc:
                    code, payload = 409, {"error": {"message": "model is busy or unloading"}}
                else:
                    router.active.pop(svc, None)
                    router.preload(svc)
                    code, payload = 200, {"status": "loading", "model": svc.model, "id": item.id}
            return self._json(code, payload)

        def _precision(self, req: dict) -> None:
            """POST /api/precision {"model"?: str, "mode": "lossless"|"fast"}: toggle --lossy-fp4-prefill."""
            if not own_page(self.headers):
                return self._json(403, {"error": {"message": "model precision can be changed only from the server's own page"}})
            if not may_save(self.client_address, self.headers, shared.api_key, shared.host_names):
                return self._json(403, {"error": {"message": "without an API key model precision can be changed only from this machine"}})
            if not shared.api_key and not on_this_machine(self.client_address, self.headers):
                return self._json(403, {"error": {"message": "without an API key model precision can be changed only from a browser on this machine"}})
            if set(req) - {"model", "mode"}:
                return self._json(400, {"error": {"message": 'send {"mode": "lossless"|"fast", "model"?: NAME}'}})
            mode = req.get("mode")
            if mode not in ("lossless", "fast"):
                return self._json(400, {"error": {"message": 'mode must be "lossless" or "fast"'}})
            model_name = req.get("model")
            if model_name is not None and (not isinstance(model_name, str) or not model_name.strip()):
                return self._json(400, {"error": {"message": "model must be a non-empty string"}})
            if model_name is not None:
                router.await_model(model_name)
                target = router.service_for(model_name)
            else:
                if router.registering:
                    return self._json(503, {"error": {"message": "the server is still starting: try again in a moment"}})
                if not router.services_snapshot():
                    return self._json(404, {"error": {"message": "no model is loaded"}})
                target = router.shown()
            if target is None:
                return self._json(404, {"error": {"message": "model not found"}})
            try:
                result = router.set_precision(target, mode)
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e)}})
            except (EngineStartError, EngineDied, EngineStuck, GpuBusy) as e:
                return self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            if result == "unsupported":
                return self._json(501, {"error": {"message": "this engine does not support live precision changes"}})
            if result == "busy":
                msg = getattr(result, "reason", None) or "model is busy"
                return self._json(409, {"error": {"type": "model_busy", "message": msg}})
            shown = router.shown() if router.services_snapshot() else None
            self._json(200, {
                "status": "ok",
                "model": target.model,
                "mode": mode,
                "purity": aggregate_purity(router, shown, router.swap_status()),
            })

        def _context(self, req: dict) -> None:
            """POST /api/context {"model"?: str, "max_context": int}: update --max-context live."""
            if not own_page(self.headers):
                return self._json(403, {"error": {"message": "model context can be changed only from the server's own page"}})
            if not may_save(self.client_address, self.headers, shared.api_key, shared.host_names):
                return self._json(403, {"error": {"message": "without an API key model context can be changed only from this machine"}})
            if not shared.api_key and not on_this_machine(self.client_address, self.headers):
                return self._json(403, {"error": {"message": "without an API key model context can be changed only from a browser on this machine"}})
            if set(req) - {"model", "max_context"} or "max_context" not in req:
                return self._json(400, {"error": {"message": 'send {"max_context": INT, "model"?: NAME}'}})
            max_ctx = req.get("max_context")
            if isinstance(max_ctx, bool) or not isinstance(max_ctx, int):
                return self._json(400, {"error": {"message": "max_context must be an integer"}})
            model_name = req.get("model")
            if model_name is not None and (not isinstance(model_name, str) or not model_name.strip()):
                return self._json(400, {"error": {"message": "model must be a non-empty string"}})
            if model_name is not None:
                router.await_model(model_name)
                target = router.service_for(model_name)
            else:
                if router.registering:
                    return self._json(503, {"error": {"message": "the server is still starting: try again in a moment"}})
                if not router.services_snapshot():
                    return self._json(404, {"error": {"message": "no model is loaded"}})
                target = router.shown()
            if target is None:
                return self._json(404, {"error": {"message": "model not found"}})
            try:
                result = router.set_context(target, max_ctx)
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e)}})
            except (EngineStartError, EngineDied, EngineStuck, GpuBusy) as e:
                return self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            if result == "unsupported":
                return self._json(501, {"error": {"message": "this engine does not support live context changes"}})
            if result == "busy":
                msg = getattr(result, "reason", None) or "model is busy"
                return self._json(409, {"error": {"type": "model_busy", "message": msg}})
            shown = router.shown() if router.services_snapshot() else None
            actual_ctx = (target.engine.max_context or getattr(target.engine, "known_ctx", 0)
                          or getattr(target.engine, "configured_ctx", 0) or max_ctx)
            self._json(200, {
                "status": "ok",
                "model": target.model,
                "max_context": actual_ctx,
                "purity": aggregate_purity(router, shown, router.swap_status()),
            })

        def _unsupported(self, family: str) -> None:
            """The 501 for an OpenAI family this server does not implement, naming what it does serve."""
            self._json(501, {"error": {"type": "unsupported", "param": None, "code": "unsupported_endpoint",
                                       "message": f"{family} is not implemented: this server serves "
                                                  "/v1/chat/completions, /v1/completions, /v1/responses "
                                                  "and /v1/messages"}})

    return PageRoutes
