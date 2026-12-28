"""Direct Hugging Face .safetensors directory checks and config/tokenizer synthesis for `basalt serve`."""
from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from serve.engine.modelfile import ModelSpec

UNUSED, NORMAL, CONTROL, USER_DEFINED = 5, 1, 3, 4
HF_SAMPLING_KEYS = ("temperature", "top_p", "top_k", "repetition_penalty")


def _resolve_tokenizer_json(root: Path) -> Path | None:
    """Resolve `<root>/tokenizer.json`, falling back to `<root>/tokenizer-compat/tokenizer.json`."""
    for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
        if (cand := root / rel).is_file():
            return cand
    return None


def _is_readable_file(path: Path) -> bool:
    try:
        with open(path, "rb"):
            return True
    except OSError:
        return False


def safetensors_dir_problem(path: str) -> str | None:
    """Validate an HF .safetensors checkpoint directory for preflight (`start_checks` / `doctor`)."""
    root = Path(path)
    try:
        entries = list(os.scandir(root))
    except OSError as e:
        return f"{path} is a directory that cannot be read ({e.strerror or e})"
    if not (cfg := root / "config.json").is_file() or not _is_readable_file(cfg):
        return f"{path} is a directory without a readable config.json (not a Hugging Face safetensors checkpoint)"
    tok = _resolve_tokenizer_json(root)
    if tok is None or not _is_readable_file(tok):
        return f"{path} is a directory without a readable tokenizer.json (or tokenizer-compat/tokenizer.json)"
    shards = [root / e.name for e in entries if e.name.endswith(".safetensors") and e.is_file()]
    if shards:
        return None if all(_is_readable_file(s) for s in shards) else f"{path} is a directory with unreadable .safetensors shard(s)"
    if (index := root / "model.safetensors.index.json").is_file():
        return None if _is_readable_file(index) else f"{path} is a directory with an unreadable model.safetensors.index.json"
    return f"{path} is a directory without *.safetensors shards or model.safetensors.index.json"


def hf_arch(config: dict) -> str:
    """Map an HF config.json strictly to `qwen35moe` or `qwen35`; reject unsupported families."""
    tc = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    for raw in (tc.get("model_type"), config.get("model_type")):
        if isinstance(raw, str) and (s := raw.strip().lower()):
            norm = (s[:-5] if s.endswith("_text") else s).replace("_", "")
            if norm in ("qwen35moe", "qwen35"):
                return norm
            raise ValueError(f"unsupported Hugging Face architecture {raw!r}: direct .safetensors serving supports "
                             "qwen35 and qwen35moe only; convert to a .basalt pack")
    for a in (config.get("architectures") if isinstance(config.get("architectures"), list) else ()):
        if isinstance(a, str):
            low = a.lower().replace("_", "")
            if low.startswith("qwen35moe"):
                return "qwen35moe"
            if low.startswith("qwen35"):
                return "qwen35"
    raise ValueError("unsupported Hugging Face architecture in config.json: direct .safetensors serving supports "
                     "qwen35 and qwen35moe only; convert to a .basalt pack")


def _extract_chat_template(root: Path, tok_dir: Path) -> bytes | None:
    for base in (root, tok_dir):
        if (p := base / "chat_template.jinja").is_file() and (text := p.read_text(encoding="utf-8")):
            return text.encode("utf-8")
    for base in (tok_dir, root):
        if not (p := base / "tokenizer_config.json").is_file():
            continue
        tcfg = json.loads(p.read_text(encoding="utf-8"))
        tpl = tcfg.get("chat_template") if isinstance(tcfg, dict) else None
        if isinstance(tpl, str) and tpl:
            return tpl.encode("utf-8")
        if isinstance(tpl, list):
            for e in tpl:
                if isinstance(e, dict) and e.get("name") == "default" and isinstance(e.get("template"), str) and e["template"]:
                    return e["template"].encode("utf-8")
        return None
    return None


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def hf_tokenizer_files(root: Path, text_cfg: dict) -> dict[str, bytes]:
    """Synthesize in-memory `.basalt` `tokenizer/*` payloads from an HF checkpoint directory."""
    tok_path = _resolve_tokenizer_json(root)
    if tok_path is None:
        raise ValueError(f"{root}: missing tokenizer.json")
    tj = json.loads(tok_path.read_text(encoding="utf-8"))
    model = tj.get("model") if isinstance(tj, dict) else None
    if not isinstance(model, dict):
        raise ValueError(f"{tok_path}: malformed tokenizer.json")
    if model.get("type") != "BPE":
        raise ValueError(f"{tok_path}: unsupported model.type {model.get('type')!r} (expected 'BPE')")
    if model.get("ignore_merges") is True:
        raise ValueError(f"{tok_path}: ignore_merges=true is unsupported on qwen35/qwen35moe direct serving")
    vocab_raw, merges_raw = model.get("vocab"), model.get("merges")
    added_raw = tj.get("added_tokens") or []
    if not isinstance(vocab_raw, dict) or not isinstance(merges_raw, list) or not isinstance(added_raw, list):
        raise ValueError(f"{tok_path}: missing vocab, merges, or added_tokens")

    max_id = -1
    for tok, idx in vocab_raw.items():
        if not isinstance(tok, str) or not _is_int(idx) or idx < 0:
            raise ValueError(f"{tok_path}: invalid vocab entry")
        max_id = max(max_id, idx)
    added_items: list[tuple[int, str, bool]] = []
    for entry in added_raw:
        idx = entry.get("id") if isinstance(entry, dict) else None
        content = entry.get("content") if isinstance(entry, dict) else None
        if not _is_int(idx) or idx < 0 or not isinstance(content, str):
            raise ValueError(f"{tok_path}: invalid added_tokens entry")
        added_items.append((idx, content, bool(entry.get("special"))))
        max_id = max(max_id, idx)

    cfg_vocab = text_cfg.get("vocab_size")
    n_vocab = cfg_vocab if (_is_int(cfg_vocab) and cfg_vocab > 0) else (max_id + 1)
    if n_vocab <= 0 or max_id >= n_vocab:
        raise ValueError(f"{tok_path}: token id {max_id} exceeds vocab_size {n_vocab}")

    tokens, types, is_added = [f"[PAD{i}]" for i in range(n_vocab)], [UNUSED] * n_vocab, [False] * n_vocab
    for tok, idx in vocab_raw.items():
        tokens[idx], types[idx] = tok, NORMAL
    for idx, content, special in added_items:
        tokens[idx], is_added[idx] = content, True
        types[idx] = CONTROL if (special or (content.startswith("<|") and content.endswith("|>"))) else USER_DEFINED

    seen: dict[str, int] = {}
    for i in range(n_vocab):
        tok = tokens[i]
        if (prev := seen.get(tok)) is None:
            seen[tok] = i
            continue
        loser = i if (is_added[prev] and not is_added[i]) else prev
        if loser == prev:
            seen[tok], is_added[prev] = i, False
        cand, k = f"[DUP{loser}]", 1
        while cand in seen:
            cand, k = f"[DUP{loser}_{k}]", k + 1
        tokens[loser], types[loser], seen[cand] = cand, UNUSED, loser

    merges: list[str] = []
    for m in merges_raw:
        if isinstance(m, str) and "\n" not in m and "\r" not in m:
            merges.append(m)
        elif (isinstance(m, list) and len(m) == 2 and all(isinstance(x, str) for x in m)
              and not any(c in x for x in m for c in (" ", "\n", "\r"))):
            merges.append(f"{m[0]} {m[1]}")
        else:
            raise ValueError(f"{tok_path}: invalid merge entry")

    files = {"vocab.json": json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False).encode("utf-8"),
             "merges.txt": "\n".join(merges).encode("utf-8"), "token_type.json": json.dumps(types).encode("utf-8"),
             "tokenizer.json": b'{"pre": "qwen35"}'}
    if tpl := _extract_chat_template(root, tok_path.parent):
        files["chat_template.jinja"] = tpl
    return files


def _hf_sampling(root: Path) -> dict:
    if not (p := root / "generation_config.json").is_file():
        return {}
    gen = json.loads(p.read_text(encoding="utf-8"))
    return {k: gen[k] for k in HF_SAMPLING_KEYS
            if isinstance(gen, dict) and isinstance(gen.get(k), (int, float)) and not isinstance(gen.get(k), bool)}


def _hf_cache_dir(root: Path, config_bytes: bytes) -> Path:
    from serve.engine import modelfile
    h = hashlib.sha256(str(root).encode("utf-8") + b"\0" + config_bytes)
    for p in sorted(root.iterdir(), key=lambda x: x.name):
        if p.name.endswith(".safetensors") and p.is_file():
            h.update(b"\0" + p.name.encode("utf-8") + b":" + str(p.stat().st_size).encode("ascii"))
    return modelfile.cache_root() / h.hexdigest()[:16]


def hf_model_config(spec: ModelSpec, engine_bin: str) -> dict:
    """Build the server `cfg` dict for a direct Hugging Face .safetensors checkpoint directory."""
    from serve.engine import modelfile
    if spec.vision:
        raise ValueError("direct .safetensors serving is text-only; drop --vision or use a .basalt pack")
    root = Path(os.path.abspath(spec.path))
    config_bytes = (root / "config.json").read_bytes()
    config = json.loads(config_bytes.decode("utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{root / 'config.json'}: expected JSON object")
    arch = hf_arch(config)
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    cdir = _hf_cache_dir(root, config_bytes)
    words = modelfile.with_conversation_dir(list(spec.engine_words), cdir)
    try:
        cdir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        if not isinstance(e, PermissionError) and e.errno != errno.EROFS:
            raise
        raise type(e)(e.errno, f"{e.strerror}. Cannot create the model cache for engine.log. "
                      "Give the server user write access to the cache parent. In a container, check that /data is writable",
                      str(cdir)) from e
    return {"engine_bin": os.path.abspath(engine_bin), "args": ["--model", str(root), *words],
            "model_name": spec.alias or root.name or "basalt", "sampling": _hf_sampling(root), "arch": arch,
            "chat_protocol": None, "log": str(cdir / "engine.log"), "tokenizer": hf_tokenizer_files(root, text_cfg)}
