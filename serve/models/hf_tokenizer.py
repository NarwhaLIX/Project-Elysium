"""Options-driven Hugging Face tokenizer synthesis for direct `.safetensors` serving."""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from serve.models.hf_layouts import HfLayout, tokenizer_path_for

UNUSED, NORMAL, CONTROL, USER_DEFINED, BYTE = 5, 1, 3, 4, 6
_BYTE_RE = re.compile(r"<0x([0-9A-F]{2})>")


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _byte_spelling() -> dict[int, str]:
    out, nxt = {}, 256
    for b in range(256):
        plain = 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255
        out[b] = chr(b) if plain else chr(nxt)
        if not plain:
            nxt += 1
    return out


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


def _check_split_regex(tj: dict, expected: str | None, tok_path: Path, pre_name: str) -> None:
    if not expected:
        return
    pre = tj.get("pre_tokenizer")
    if not isinstance(pre, dict):
        raise ValueError(f"{tok_path}: missing pre_tokenizer for {pre_name}")
    splits: list[str | None] = []
    if pre.get("type") == "Sequence":
        for p in pre.get("pretokenizers") or ():
            if isinstance(p, dict) and p.get("type") == "Split":
                pat = p.get("pattern")
                splits.append(pat.get("Regex") if isinstance(pat, dict) else None)
    elif pre.get("type") == "Split":
        pat = pre.get("pattern")
        splits.append(pat.get("Regex") if isinstance(pat, dict) else None)
    if splits != [expected]:
        raise ValueError(f"{tok_path}: pre_tokenizer split regex does not match {pre_name}")


def _validate_spm_config(tj: dict, model: dict, tok_path: Path) -> None:
    if not model.get("byte_fallback"):
        raise ValueError(f"{tok_path}: sentencepiece BPE requires byte_fallback=true")
    norm = tj.get("normalizer") or {}
    if norm.get("type") != "Replace" or (norm.get("pattern") or {}).get("String") != " " or norm.get("content") != "\u2581":
        raise ValueError(f"{tok_path}: sentencepiece normalizer must be space -> U+2581 Replace")
    pre = tj.get("pre_tokenizer") or {}
    if pre and not (pre.get("type") == "Split" and (pre.get("pattern") or {}).get("String") == " "):
        raise ValueError(f"{tok_path}: unsupported sentencepiece pre_tokenizer")


def _synthesize_tiktoken_files(root: Path, tok_path: Path, layout: HfLayout) -> dict[str, bytes]:
    ranks: dict[bytes, int] = {}
    for n, line in enumerate(tok_path.read_bytes().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"{tok_path}:{n}: malformed tiktoken entry")
        try:
            raw, rank = base64.b64decode(parts[0], validate=True), int(parts[1])
        except ValueError:
            raise ValueError(f"{tok_path}:{n}: invalid base64 or rank") from None
        if raw in ranks:
            raise ValueError(f"{tok_path}:{n}: duplicate tiktoken entry")
        ranks[raw] = rank
    base = len(ranks)
    if base < 256 or sorted(ranks.values()) != list(range(base)):
        raise ValueError(f"{tok_path}: tiktoken ranks must be contiguous 0..{base - 1}")
    if any(bytes([b]) not in ranks for b in range(256)):
        raise ValueError(f"{tok_path}: missing single-byte entry")
    cfg_path = root / "tokenizer_config.json"
    if not cfg_path.is_file():
        raise ValueError(f"{root}: tiktoken.model requires tokenizer_config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_path}: expected JSON object")
    if layout.expected_split_regex and cfg.get("pretokenize_regex") != layout.expected_split_regex:
        raise ValueError(f"{cfg_path}: pretokenize_regex does not match {layout.pre}")
    cfg_vocab = layout.unpadded_vocab_size if layout.unpadded_vocab_size > 0 else layout.text_config.get("vocab_size")
    n_vocab = cfg_vocab if (_is_int(cfg_vocab) and cfg_vocab > 0) else base
    if n_vocab < base:
        raise ValueError(f"{tok_path}: {base} entries exceed vocab_size {n_vocab}")
    special_names: dict[int, str] = {}
    for k, entry in (cfg.get("added_tokens_decoder") or {}).items():
        try:
            idx = int(k)
        except ValueError:
            raise ValueError(f"{cfg_path}: invalid added_tokens_decoder key {k!r}") from None
        content = entry.get("content") if isinstance(entry, dict) else None
        if not isinstance(content, str) or not (base <= idx < n_vocab):
            raise ValueError(f"{cfg_path}: invalid added_tokens_decoder entry {k!r}")
        special_names[idx] = content
    spell = _byte_spelling()
    by_rank = [b""] * base
    for raw, r in ranks.items():
        by_rank[r] = raw
    tokens = ["".join(spell[b] for b in raw) for raw in by_rank]
    types = [NORMAL] * base + [CONTROL] * (n_vocab - base)
    seen_special: set[str] = set()
    for idx in range(base, n_vocab):
        name = special_names.get(idx, f"<|reserved_token_{idx}|>")
        if name in seen_special:
            raise ValueError(f"{cfg_path}: duplicate special token {name!r}")
        seen_special.add(name)
        tokens.append(name)
    # Exact all-splits merge synthesis (NO rank < r filter): matches tiktoken_tokenizer.py & safetensors_tiktoken.cpp.
    merges: list[str] = []
    for tok in by_rank:
        if len(tok) < 2:
            continue
        splits = [(ranks[tok[:i]], ranks[tok[i:]]) for i in range(1, len(tok)) if tok[:i] in ranks and tok[i:] in ranks]
        splits.sort()
        merges.extend(f"{tokens[ra]} {tokens[rb]}" for ra, rb in splits)
    pre_eff = layout.ignore_merges_pre or layout.pre
    files = {
        "vocab.json": json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False).encode("utf-8"),
        "merges.txt": "\n".join(merges).encode("utf-8"),
        "token_type.json": json.dumps(types).encode("utf-8"),
        "tokenizer.json": json.dumps({"pre": pre_eff}).encode("utf-8"),
    }
    if tpl := _extract_chat_template(root, tok_path.parent):
        files["chat_template.jinja"] = tpl
    return files


def hf_tokenizer_files(root: Path, layout: HfLayout) -> dict[str, bytes]:
    """Synthesize in-memory `.basalt` `tokenizer/*` payloads from an HF checkpoint directory."""
    tok_path = tokenizer_path_for(root, layout)
    if tok_path is None:
        raise ValueError(f"{root}: missing tokenizer.json")
    if tok_path.name == "tiktoken.model":
        return _synthesize_tiktoken_files(root, tok_path, layout)
    tj = json.loads(tok_path.read_text(encoding="utf-8"))
    model = tj.get("model") if isinstance(tj, dict) else None
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise ValueError(f"{tok_path}: unsupported or malformed BPE tokenizer.json")
    if model.get("ignore_merges") is True and not layout.allow_ignore_merges:
        raise ValueError(f"{tok_path}: ignore_merges=true is unsupported on {layout.arch} direct serving")
    _check_split_regex(tj, layout.expected_split_regex, tok_path, layout.pre)
    if layout.sentencepiece_respell:
        _validate_spm_config(tj, model, tok_path)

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

    cfg_vocab = layout.unpadded_vocab_size if layout.unpadded_vocab_size > 0 else layout.text_config.get("vocab_size")
    n_vocab = cfg_vocab if (_is_int(cfg_vocab) and cfg_vocab > 0) else (max_id + 1)
    if n_vocab <= 0 or max_id >= n_vocab:
        raise ValueError(f"{tok_path}: token id {max_id} exceeds vocab_size {n_vocab}")

    tokens, types, is_added = [f"[PAD{i}]" for i in range(n_vocab)], [UNUSED] * n_vocab, [False] * n_vocab
    raw_of: dict[str, str] = {}
    if layout.sentencepiece_respell:
        spell = _byte_spelling()
        added_ids = {idx for idx, _, _ in added_items}
        for tok, idx in vocab_raw.items():
            if idx in added_ids:
                continue
            m = _BYTE_RE.fullmatch(tok)
            if m:
                raw_of[tok] = spell[int(m.group(1), 16)]
                tokens[idx], types[idx] = tok, BYTE
            else:
                sp = "".join(spell[b] for b in tok.replace("\u2581", " ").encode("utf-8"))
                raw_of[tok] = sp
                tokens[idx], types[idx] = sp, NORMAL
    else:
        for tok, idx in vocab_raw.items():
            tokens[idx], types[idx] = tok, NORMAL
    for idx, content, special in added_items:
        tokens[idx], is_added[idx] = content, True
        angle = layout.angle_pipe_specials and content.startswith("<|") and content.endswith("|>")
        fw = layout.fullwidth_specials and content.startswith("<\uff5c") and content.endswith("\uff5c>")
        types[idx] = CONTROL if (special or angle or fw) else USER_DEFINED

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
        if layout.sentencepiece_respell:
            if isinstance(m, str) and "\n" not in m and "\r" not in m:
                parts = m.split(" ")
                if len(parts) != 2:
                    raise ValueError(f"{tok_path}: invalid sentencepiece merge entry")
                a, b = parts
            elif isinstance(m, list) and len(m) == 2 and all(isinstance(x, str) for x in m):
                a, b = m[0], m[1]
            else:
                raise ValueError(f"{tok_path}: invalid merge entry")
            if a not in raw_of or b not in raw_of or (a + b) not in raw_of:
                raise ValueError(f"{tok_path}: sentencepiece merge {a!r} {b!r} outside vocab")
            merges.append(f"{raw_of[a]} {raw_of[b]}")
        elif isinstance(m, str) and "\n" not in m and "\r" not in m:
            merges.append(m)
        elif (isinstance(m, list) and len(m) == 2 and all(isinstance(x, str) for x in m)
              and not any(c in x for x in m for c in (" ", "\n", "\r"))):
            merges.append(f"{m[0]} {m[1]}")
        else:
            raise ValueError(f"{tok_path}: invalid merge entry")

    pre_eff = (layout.ignore_merges_pre or layout.pre) if model.get("ignore_merges") is True else layout.pre
    files = {
        "vocab.json": json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False).encode("utf-8"),
        "merges.txt": "\n".join(merges).encode("utf-8"),
        "token_type.json": json.dumps(types).encode("utf-8"),
        "tokenizer.json": json.dumps({"pre": pre_eff}).encode("utf-8"),
    }
    if tpl := _extract_chat_template(root, tok_path.parent):
        files["chat_template.jinja"] = tpl
    return files
