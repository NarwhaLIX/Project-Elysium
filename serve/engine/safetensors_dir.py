"""Model-agnostic direct Hugging Face .safetensors directory dispatcher for `basalt serve`."""
from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from serve.models import PROTOCOL_PRETOKENIZERS
from serve.models.hf_layouts import resolve_hf_layout, tokenizer_path_for
from serve.models.hf_tokenizer import hf_tokenizer_files

if TYPE_CHECKING:
    from serve.engine.modelfile import ModelSpec

HF_SAMPLING_KEYS = ("temperature", "top_p", "top_k", "repetition_penalty")


def _is_readable_file(path: Path) -> bool:
    try:
        with open(path, "rb"):
            return True
    except OSError:
        return False


def _valid_json_file_fast(p: Path, *, markers: tuple[bytes, ...] = ()) -> bool:
    try:
        size = p.stat().st_size
        if size <= 0: return False
        if size <= 256 << 10: return isinstance(json.loads(p.read_text(encoding="utf-8-sig")), dict)
        with open(p, "rb") as f:
            head = f.read(4096)
            f.seek(max(0, size - 4096))
            tail = f.read(4096)
        head = head[3:] if head.startswith(b"\xef\xbb\xbf") else head
        return head.lstrip().startswith(b"{") and tail.rstrip().endswith(b"}") and (not markers or any(m in head for m in markers))
    except (OSError, ValueError):
        return False


def safetensors_dir_problem(path: str, *, return_layout: bool = False):
    """Validate an HF .safetensors checkpoint directory for preflight (`start_checks` / `doctor`)."""
    ret = (lambda prob, lay=None: (prob, lay)) if return_layout else (lambda prob, lay=None: prob)
    root = Path(path)
    try:
        list(os.scandir(root))
    except OSError as e:
        return ret(f"{path} is a directory that cannot be read ({e.strerror or e})")
    cfg_path = root / "config.json"
    if not cfg_path.is_file() or not _is_readable_file(cfg_path):
        return ret(f"{path} is a directory without a readable config.json (not a Hugging Face safetensors checkpoint)")
    try:
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ret(f"{path} is a directory with an invalid config.json ({e})")
    if not isinstance(config, dict):
        return ret(f"{path} is a directory whose config.json is not a JSON object")
    try:
        layout = resolve_hf_layout(root, config)
    except (OSError, ValueError) as e:
        return ret(str(e))
    tok = tokenizer_path_for(root, layout)
    if tok is None or not _is_readable_file(tok):
        alts = ([*(["tiktoken.model"] if layout.tiktoken_fallback else []),
                 *(["tokenizer-compat/tokenizer.json"] if layout.compat_subdir_fallback else [])])
        hint = f" (or {' / '.join(alts)})" if alts else ""
        return ret(f"{path} is a directory without a readable tokenizer.json{hint}", layout)
    if tok.suffix == ".json" and not _valid_json_file_fast(tok, markers=(b'"version"', b'"model"', b'"added_tokens"')):
        return ret(f"{path} is a directory with an invalid {tok.name}", layout)
    if tok.name == "tiktoken.model":
        try:
            tok_nonempty = tok.stat().st_size > 0
        except OSError:
            tok_nonempty = False
        if not tok_nonempty:
            return ret(f"{path} is a directory with an empty tiktoken.model", layout)
        tcfg = root / "tokenizer_config.json"
        if not (tcfg.is_file() and _valid_json_file_fast(tcfg, markers=())):
            return ret(f"{path} is a directory with tiktoken.model but no readable tokenizer_config.json", layout)
    if layout.shards:
        return ret(None if all(_is_readable_file(s) for s in layout.shards)
                   else f"{path} is a directory with unreadable .safetensors shard(s)", layout)
    if layout.index_path is not None:
        return ret(f"{path}: metadata only (0 .safetensors shards on disk)", layout)
    return ret(f"{path} is a directory without *.safetensors shards or model.safetensors.index.json", layout)


def _hf_sampling(root: Path) -> dict:
    if not (p := root / "generation_config.json").is_file():
        return {}
    gen = json.loads(p.read_text(encoding="utf-8"))
    return {k: gen[k] for k in HF_SAMPLING_KEYS
            if isinstance(gen, dict) and isinstance(gen.get(k), (int, float)) and not isinstance(gen.get(k), bool)}


def _hf_cache_dir(root: Path, config_bytes: bytes, shards: tuple[Path, ...]) -> Path:
    from serve.engine import modelfile
    h = hashlib.sha256(str(root).encode("utf-8") + b"\0" + config_bytes)
    for p in shards:
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            rel = p.name
        h.update(b"\0" + rel.encode("utf-8") + b":" + str(p.stat().st_size).encode("ascii"))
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
    layout = resolve_hf_layout(root, config)
    cdir = _hf_cache_dir(root, config_bytes, layout.shards)
    words = modelfile.with_conversation_dir(list(spec.engine_words), cdir)
    try:
        cdir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        if not isinstance(e, PermissionError) and e.errno != errno.EROFS:
            raise
        raise type(e)(e.errno, f"{e.strerror}. Cannot create the model cache for engine.log. "
                      "Give the server user write access to the cache parent. In a container, check that /data is writable",
                      str(cdir)) from e
    tok_files = hf_tokenizer_files(root, layout)
    pre_name = json.loads(tok_files["tokenizer.json"].decode("utf-8")).get("pre")
    return {
        "engine_bin": os.path.abspath(engine_bin),
        "args": ["--model", str(root), *words],
        "model_name": spec.alias or root.name or "basalt",
        "sampling": _hf_sampling(root),
        "arch": layout.arch,
        "chat_protocol": layout.chat_protocol or PROTOCOL_PRETOKENIZERS.get(pre_name),
        "log": str(cdir / "engine.log"),
        "tokenizer": tok_files,
    }
