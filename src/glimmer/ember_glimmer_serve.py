"""Ember Muse-Glimmer-1.5-30B EXL3 OpenAI-Compatible Server (zero external pip dependencies).

Serves /health, /v1/models, and /v1/chat/completions (streaming SSE + non-streaming) on port 19125,
backed by the native CUDA worker (glimmer_worker.exe on Windows, glimmer_worker on Linux) with:
  - Exact pure-stdlib o200k_base / Muse-Glimmer byte-level BPE tokenizer
  - Exact official chat_template.jinja formatting (reasoning_effort: low/medium/high/xhigh -> 8/32/256/512)
  - Multi-channel recipient parser (to=self -> reasoning_content, to=user/commentary -> content,
    to=<tool> -> <atem:function_calls> OpenAI tool_calls)
  - Empty-reply thought-channel recovery guard (if model emits <|eot|> after to=self with no user reply)
"""

import argparse
import base64
import codecs
import collections
from collections import OrderedDict
import datetime
import hashlib
import heapq
import html
import http.server
import io
import itertools
import json
import math
import os
import re
import select
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import uuid

try:
    from PIL import Image as _PILImage
    import numpy as _np
except ImportError:
    _PILImage = None
    _np = None

try:
    # Optional Rust tokenizer fast path (same tokenizer.json, exact same ids).
    from tokenizers import Tokenizer as _HFTokenizer
except Exception:
    _HFTokenizer = None


# -----------------------------------------------------------------------------
# Pure-Python Exact Byte-Level BPE Tokenizer (o200k_base / Muse-Glimmer regex)
# -----------------------------------------------------------------------------
def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _glimmer_pretokenize(text: str) -> list[str]:
    """Exact stdlib implementation of Muse-Glimmer's tokenizer.json Split regex (o200k_base):
      [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    | [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    | \\p{N}{1,3}
    |  ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*
    | \\s*[\\r\\n]+
    | \\s+(?!\\S)
    | \\s+
    """
    cat = unicodedata.category
    n = len(text)
    out: list[str] = []

    def is_L(c: str) -> bool:
        return cat(c)[0] == "L"

    def is_N(c: str) -> bool:
        return cat(c)[0] == "N"

    def is_upper_like(c: str) -> bool:
        ct = cat(c)
        return ct in ("Lu", "Lt", "Lm", "Lo") or ct[0] == "M"

    def is_lower_like(c: str) -> bool:
        ct = cat(c)
        return ct in ("Ll", "Lm", "Lo") or ct[0] == "M"

    def is_punct(c: str) -> bool:
        return (not c.isspace()) and cat(c)[0] not in ("L", "N")

    def match_contraction(pos: int) -> int:
        if pos < n and text[pos] == "'" and pos + 1 < n:
            two = text[pos + 1:pos + 3].lower()
            if two in ("re", "ve", "ll"):
                return 3
            if two[:1] in ("s", "t", "m", "d"):
                return 2
        return 0

    def try_alt1(pos: int) -> int:
        # [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
        # Note: regex engine is greedy on prefix -> try with optional prefix first, then without.
        for start in (pos + 1, pos):
            if start == pos + 1:
                c0 = text[pos]
                if c0 in "\r\n" or is_L(c0) or is_N(c0) or start >= n:
                    continue
            # Greedy upper_like* followed by >=1 lower_like (backtrack over shared Lm/Lo/M if needed)
            k = start
            while k < n and is_upper_like(text[k]):
                k += 1
            # Now try longest lower_like run starting at j <= k
            best_end = -1
            for j in range(k, start - 1, -1):
                if j < n and is_lower_like(text[j]):
                    m = j
                    while m < n and is_lower_like(text[m]):
                        m += 1
                    best_end = m
                    break
            if best_end > start:
                return best_end + match_contraction(best_end)
        return -1

    def try_alt2(pos: int) -> int:
        # [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
        for start in (pos + 1, pos):
            if start == pos + 1:
                c0 = text[pos]
                if c0 in "\r\n" or is_L(c0) or is_N(c0) or start >= n:
                    continue
            if start < n and is_upper_like(text[start]):
                k = start
                while k < n and is_upper_like(text[k]):
                    k += 1
                while k < n and is_lower_like(text[k]):
                    k += 1
                return k + match_contraction(k)
        return -1

    i = 0
    while i < n:
        end = try_alt1(i)
        if end > i:
            out.append(text[i:end])
            i = end
            continue
        end = try_alt2(i)
        if end > i:
            out.append(text[i:end])
            i = end
            continue
        # 3. \p{N}{1,3}
        if is_N(text[i]):
            k = i + 1
            while k < n and k - i < 3 and is_N(text[k]):
                k += 1
            out.append(text[i:k])
            i = k
            continue
        # 4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
        s = i + 1 if (text[i] == " " and i + 1 < n and is_punct(text[i + 1])) else i
        if is_punct(text[s]):
            k = s
            while k < n and is_punct(text[k]):
                k += 1
            while k < n and text[k] in "\r\n/":
                k += 1
            out.append(text[i:k])
            i = k
            continue
        # 5-7. whitespace runs
        k = i
        while k < n and text[k].isspace():
            k += 1
        ws = text[i:k]
        last_nl = max(ws.rfind("\n"), ws.rfind("\r"))
        if last_nl >= 0:
            out.append(ws[:last_nl + 1])
            i += last_nl + 1
            continue
        if k == n:
            out.append(ws)
            i = k
            continue
        if len(ws) >= 2:
            out.append(ws[:-1])
            i = k - 1
            continue
        out.append(ws)
        i = k
    return out


class GlimmerBpeTokenizer:
    def __init__(self, tokenizer_json_path: str):
        t0 = time.perf_counter()
        self._hf = None
        if _HFTokenizer is not None and os.environ.get("EMBER_FAST_TOKENIZER", "1") != "0":
            try:
                hf = _HFTokenizer.from_file(tokenizer_json_path)
                hf.no_truncation()
                hf.no_padding()
                self.vocab = hf.get_vocab()
                self.specials = {
                    at.content: tid for tid, at in hf.get_added_tokens_decoder().items()
                    if at.special or at.content.startswith("<|")
                }
                self._hf = hf
            except Exception as e:
                print(f"[GLIMMER-TOK] fast tokenizer disabled: {e}", flush=True)
        if self._hf is None:
            self._load_python(tokenizer_json_path)
        self.id2tok = {v: k for k, v in self.vocab.items()}
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        # Cache complete, independent fields between control tokens. Never split
        # within a BPE word. Bound both total storage and entry count.
        self._segments = OrderedDict()
        self._cache_size = 0
        self._cache_limit = max(0, int(os.environ.get("EMBER_TOKEN_CACHE_MIB", "16"))) * 1024**2
        spec = sorted(self.specials, key=len, reverse=True)
        if spec and all(re.fullmatch(r"<\|[^<>|]+\|>", s) for s in spec):
            self._spec_re = re.compile(r"<\|[^<>|]+\|>")
        else:
            self._spec_re = re.compile("|".join(map(re.escape, spec))) if spec else None
        print(
            f"[GLIMMER-TOK] Loaded {len(self.vocab)} vocab in {time.perf_counter()-t0:.2f}s"
            f" (fast={'on' if self._hf is not None else 'off'})",
            flush=True,
        )

    def _load_python(self, tokenizer_json_path: str):
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            tj = json.load(f)
        self.vocab = tj["model"]["vocab"]
        self.specials: dict[str, int] = {}
        for at in tj.get("added_tokens", []):
            self.vocab[at["content"]] = at["id"]
            if at.get("special", False) or at["content"].startswith("<|"):
                self.specials[at["content"]] = at["id"]

        merges = tj["model"]["merges"]
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.bpe_ranks[(a, b)] = i

        self._bpe_cache: dict[str, list[str]] = {}

    def _bpe_long(self, token: str) -> list[str]:
        # A long CJK run can be a single pre-token. Re-scanning that whole
        # string after every merge is quadratic. Maintain left/right links and
        # update only the two adjacent ranks, breaking ties left-to-right.
        pieces = list(token)
        n = len(pieces)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        pending = []

        def enqueue(i):
            if i >= 0 and nxt[i] < n:
                rank = self.bpe_ranks.get((pieces[i], pieces[nxt[i]]))
                if rank is not None:
                    heapq.heappush(pending, (rank, i))

        for i in range(n - 1):
            enqueue(i)
        while pending:
            rank, i = heapq.heappop(pending)
            j = nxt[i]
            # Entries invalidated by a neighboring merge stay in the heap.
            if not pieces[i] or j == n or self.bpe_ranks.get((pieces[i], pieces[j])) != rank:
                continue
            pieces[i] += pieces[j]
            pieces[j] = ""
            nxt[i] = nxt[j]
            if nxt[i] < n:
                prev[nxt[i]] = i
            enqueue(prev[i])
            enqueue(i)
        return [s for s in pieces if s]

    def _bpe(self, token: str) -> list[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        if len(token) > 128:
            return self._bpe_long(token)
        word = tuple(token)
        if len(word) <= 1:
            return [token]
        while True:
            best_pair = None
            best_rank = 10**18
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        res = list(word)
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[token] = res
        return res

    def encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        if self._hf is not None:
            return self._hf.encode(text, add_special_tokens=False).ids
        ids: list[int] = []
        for chunk in _glimmer_pretokenize(text):
            u_chunk = "".join(self.b2u[b] for b in chunk.encode("utf-8"))
            tid = self.vocab.get(u_chunk)
            if tid is not None:
                ids.append(tid)
            else:
                for sub in self._bpe(u_chunk):
                    st = self.vocab.get(sub)
                    if st is not None:
                        ids.append(st)
        return ids

    def _encode_segment(self, text):
        # Called under req_lock. Do not retain tiny, arbitrary user fragments.
        if not self._cache_limit or len(text) < 64:
            return self.encode_plain(text)
        hit = self._segments.get(text)
        if hit is not None:
            self._segments.move_to_end(text)
            return hit[0]
        ids = self.encode_plain(text)
        size = sys.getsizeof(text) + sys.getsizeof(ids) + 32 * len(ids) + 256
        if size <= self._cache_limit:
            while self._cache_size + size > self._cache_limit or len(self._segments) >= 1024:
                _, (_, cost) = self._segments.popitem(last=False)
                self._cache_size -= cost
            self._segments[text] = (ids, size)
            self._cache_size += size
        return ids

    def encode_with_specials(self, text: str) -> list[int]:
        if not self._spec_re:
            return self.encode_plain(text)
        ids: list[int] = []
        pos = 0
        for m in self._spec_re.finditer(text):
            special = self.specials.get(m.group(0))
            if special is None:
                continue
            if m.start() > pos:
                ids.extend(self._encode_segment(text[pos:m.start()]))
            ids.append(special)
            pos = m.end()
        if pos < len(text):
            ids.extend(self._encode_segment(text[pos:]))
        return ids

    def decode_token(self, tid: int, pending_bytes: bytearray) -> str:
        t = self.id2tok.get(tid, "")
        if t in self.specials:
            return t
        for ch in t:
            b = self.u2b.get(ch)
            if b is not None:
                pending_bytes.append(b)
        # Keep only an incomplete trailing sequence. A single invalid byte must
        # never swallow the remainder of a Chinese/emoji response.
        text, used = codecs.utf_8_decode(pending_bytes, "replace", False)
        del pending_bytes[:used]
        return text


# -----------------------------------------------------------------------------
# Official Muse-Glimmer-1.5 Chat Template Renderer (exact match to chat_template.jinja)
# -----------------------------------------------------------------------------
REASONING_EFFORT_MAP = {
    "off": 8,
    "none": 8,
    "minimal": 8,
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
    "max": 512,
}

# Sampling defaults exactly follow the official generation_config.json
# (temp=1.0 / top_p=0.95 / top_k=64), so output quality matches upstream.
# Env overrides remain available, and explicit per-request values always win.
DEFAULT_TEMPERATURE = float(os.environ.get("EMBER_DEFAULT_TEMPERATURE", "1.0"))
DEFAULT_TOP_P = float(os.environ.get("EMBER_DEFAULT_TOP_P", "0.95"))
DEFAULT_TOP_K = int(os.environ.get("EMBER_DEFAULT_TOP_K", "64"))
DEFAULT_REP_PENALTY = float(os.environ.get("EMBER_DEFAULT_REP_PENALTY", "1.0"))
DEFAULT_PRES_PENALTY = float(os.environ.get("EMBER_DEFAULT_PRES_PENALTY", "0.0"))
# Match chat_template.jinja at every output budget (its own default is xhigh).
DEFAULT_REASONING_EFFORT = os.environ.get("EMBER_REASONING_EFFORT", "xhigh")


def _esc(val) -> str:
    return str(val).replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def _esc_header(val) -> str:
    return _esc(val).replace("\r", " ").replace("\n", " ")


def _esc_attr(val) -> str:
    return (
        _esc_header(val)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _extract_image_url(part: dict) -> str:
    url = part.get("image_url") or part.get("url") or ""
    if isinstance(url, dict):
        url = url.get("url", "")
    if not url and isinstance(part.get("source"), dict):
        src = part["source"]
        if src.get("data"):
            mt = src.get("media_type", "image/png")
            url = f"data:{mt};base64,{src['data']}"
        elif src.get("url"):
            url = src["url"]
    if not url and isinstance(part.get("data"), str):
        mt = part.get("mimeType") or part.get("media_type") or "image/png"
        url = f"data:{mt};base64,{part['data']}"
    return str(url or "")


def _render_content(content, on_image=None) -> str:
    if isinstance(content, str):
        return _esc(content)
    if content is None:
        return ""
    out = []
    for part in content:
        if not isinstance(part, dict):
            continue
        pt = part.get("type", "")
        if pt in ("image", "input_image", "image_url"):
            n_tok = on_image(_extract_image_url(part)) if on_image is not None else 0
            if n_tok > 0:
                out.append("<|image_start|>" + ("<|patch|>" * n_tok) + "<|image_end|>")
            else:
                out.append("<|patch|>")
        elif pt in ("video", "input_video", "video_url"):
            out.append("<|video|>")
        elif pt in ("text", "input_text", "output_text"):
            out.append(_esc(part.get("text", "")))
    return "".join(out)


def _render_atem(tc: dict) -> str:
    fn = tc.get("function", tc) if isinstance(tc, dict) else {}
    name = fn.get("name", "")
    args = fn.get("arguments", {})
    if isinstance(args, str):
        s = args.strip()
        try:
            args = json.loads(s) if s else {}
        except Exception:
            args = {"raw": args}
    if not isinstance(args, dict):
        args = {}
    lines = [f'<atem:function_calls>\n<atem:invoke name="{_esc_attr(name)}">\n']
    for k, v in args.items():
        if isinstance(v, bool):
            val_s = "true" if v else "false"
        elif v is None:
            val_s = "null"
        elif isinstance(v, (dict, list)):
            val_s = _esc(json.dumps(v, ensure_ascii=False))
        else:
            val_s = _esc(v)
        lines.append(f'<atem:parameter name="{_esc_attr(k)}">{val_s}</atem:parameter>\n')
    lines.append("</atem:invoke>\n</atem:function_calls>")
    return "".join(lines)


def _fn_line(name: str, fn: dict, deferred: bool = False, deferred_render_mode: str = "tool_name_and_description") -> str:
    desc = fn.get("description") or ""
    if deferred:
        desc = (
            "[deferred: use tool_search to load full schema]"
            if deferred_render_mode == "tool_name_only"
            else desc + " [deferred: use tool_search to load full schema]"
        )
        return (
            f'\n{{"name": {_esc(json.dumps(name, ensure_ascii=False))}, '
            f'"description": {_esc(json.dumps(desc, ensure_ascii=False))}, "defer_loading": true}}'
        )
    p = fn.get("parameters") or {}
    if isinstance(p, dict) and len(p) == 0:
        p_str = '{"type": "object", "properties": {}, "additionalProperties": false}'
    elif isinstance(p, dict) and "additionalProperties" not in p:
        p_str = json.dumps(p, ensure_ascii=False)[:-1] + ', "additionalProperties": false}'
    else:
        p_str = json.dumps(p, ensure_ascii=False)
    return (
        f'\n{{"name": {_esc(json.dumps(name, ensure_ascii=False))}, '
        f'"description": {_esc(json.dumps(desc, ensure_ascii=False))}, '
        f'"parameters": {_esc(p_str)}}}'
    )


def _render_tool_defs(tools: list, deferred_render_mode: str = "tool_name_and_description") -> str:
    header = (
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n'
        '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
        '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n...\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
    )
    meta = ""
    fns = ""
    loose = False
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "namespace":
            ns_name = tool.get("name", "")
            ns_desc = tool.get("description") or ""
            ns_deferred = bool(tool.get("defer_loading"))
            members = tool.get("tools") or []
            # Same eager/deferred rules as chat_template.jinja: a member only stays eager when
            # the namespace mixes deferred and explicitly eager functions.
            has_deferred = False
            has_eager = False
            for m in members:
                mfn = m.get("function", m) if isinstance(m, dict) else {}
                d = mfn.get("defer_loading", None)
                has_deferred = has_deferred or (d is not False)
                has_eager = has_eager or (d is False)
            if ns_deferred:
                if deferred_render_mode == "tool_name_only":
                    ns_desc = "[deferred: use tool_search to load descriptions and schemas]"
                else:
                    ns_desc = (ns_desc + " " if ns_desc else "") + "[deferred: use tool_search to discover functions]"
            ns_extra = ', "has_deferred_functions": true' if ns_deferred else ""
            meta += (
                f'\n{{"name": {_esc(json.dumps(ns_name, ensure_ascii=False))}, '
                f'"description": {_esc(json.dumps(ns_desc, ensure_ascii=False))}{ns_extra}}}'
            )
            for m in members:
                mfn = m.get("function", m) if isinstance(m, dict) else {}
                d = mfn.get("defer_loading", None)
                eager = has_deferred and has_eager and (d is False)
                if (not ns_deferred) or eager or deferred_render_mode == "tool_name_only":
                    df = (not eager) if ns_deferred else (d is not None and bool(d))
                    fns += _fn_line(
                        f"{ns_name}.{mfn.get('name', '')}", mfn, df, deferred_render_mode
                    )
        else:
            fn = tool.get("function", tool)
            if not loose:
                meta += '\n{"name": "", "description": ""}'
                loose = True
            fns += _fn_line(
                fn.get("name", ""), fn, bool(fn.get("defer_loading")), deferred_render_mode
            )

    footer = (
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
        '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
        '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n'
        '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."
    )
    return header + "// Tool metadata" + meta + "\n// Function schemas" + fns + footer


def _render_valid_recipients(tools: list | None) -> str:
    recipients = ['"self"', '"commentary"']
    lines = [
        "Use the appropriate recipient for each message:\n\n",
        '- "self": private reasoning and tool planning.\n',
        '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n',
    ]
    if tools:
        first = None
        names: list[str] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") == "namespace":
                names.append(f"{tool.get('name', '')}.*")
            elif first is None:
                fn = tool.get("function", tool)
                first = fn.get("name", "")
                names.append(f"[func_name] (e.g., {first})")
        for nm in sorted(set(names)):
            recipients.append(f'"{_esc_header(nm)}"')
        lines.append('- "tool" or "[tool name]": the name of the tool to call.\n')
    recipients.append('"user"')
    lines.append(
        '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n'
    )
    lines.append(f"\n# Valid recipients: {', '.join(recipients)}.")
    return "".join(lines)


def render_glimmer_chat(
    messages: list[dict],
    tools: list | None = None,
    reasoning_effort: str = "xhigh",
    response_format: dict | None = None,
    current_date: str | None = None,
    add_generation_prompt: bool = True,
    on_image=None,
    deferred_render_mode: str = "tool_name_and_description",
    cutoff_date: str = "2026-02-28",
) -> str:
    if reasoning_effort is None or reasoning_effort == "":
        reasoning_effort = "xhigh"
    if not isinstance(reasoning_effort, str):
        raise ValueError(f"Unsupported reasoning_effort: {reasoning_effort!r}. Expected one of: low, medium, high, xhigh.")
    eff_key = reasoning_effort.strip().lower()
    if eff_key not in REASONING_EFFORT_MAP:
        raise ValueError(
            f"Unsupported reasoning_effort: {reasoning_effort!r}. "
            "Expected one of: low, medium, high, xhigh (aliases: off, none, minimal, max)."
        )
    strength = REASONING_EFFORT_MAP[eff_key]
    if deferred_render_mode is None:
        deferred_render_mode = "tool_name_and_description"
    if current_date is None:
        current_date = datetime.date.today().strftime("%Y-%m-%d")

    instructions = None
    rest = list(messages)
    if rest and rest[0].get("role") in ("system", "developer"):
        instructions = (
            _render_content(rest[0].get("content"), on_image=on_image)
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH")
        )
        rest = rest[1:]

    sys_parts = [
        "You are an open source large language model trained by Meta Superintelligence Labs",
        f"Knowledge cutoff: {cutoff_date}.",
    ]
    if current_date:
        sys_parts.append(f"Current date: {current_date}.")
    if instructions:
        sys_parts.append(instructions)
    if tools:
        sys_parts.append(_render_tool_defs(tools, deferred_render_mode=deferred_render_mode).strip())
    if (
        isinstance(response_format, dict)
        and response_format.get("type") == "json_schema"
        and isinstance(response_format.get("json_schema"), dict)
        and isinstance(response_format["json_schema"].get("schema"), dict)
    ):
        sch = json.dumps(response_format["json_schema"]["schema"], ensure_ascii=False)
        sys_parts.append(f"In your final response to the user's latest message the output must adhere to the following json schema: {_esc(sch)}")
    elif isinstance(response_format, dict) and response_format.get("type") == "json_object":
        sys_parts.append("Return exactly one valid JSON object as the final answer, without Markdown or extra text.")
    if "reasoning strength:" not in (instructions or "").lower():
        sys_parts.append(f"Reasoning strength: {strength}.")
    sys_parts.append(_render_valid_recipients(tools).strip())

    out = ["<|begin_of_text|><|start|>system<|message|>", "\n\n".join(sys_parts), "<|eot|>"]

    for idx, msg in enumerate(rest):
        role = msg.get("role", "user")
        same_next = (idx + 1 < len(rest)) and (rest[idx + 1].get("role") == role)
        end_token = "<|eom|>" if same_next else "<|eot|>"

        if role in ("system", "developer"):
            out.append(f"<|start|>{role}<|message|>{_render_content(msg.get('content'), on_image=on_image)}<|eot|>")
        elif role == "user":
            ts_prefix = ""
            if msg.get("render_timestamp") and msg.get("timestamp"):
                ts = msg["timestamp"]
                if isinstance(ts, str):
                    ts_prefix = f"[{_esc_header(ts)}] "
                elif hasattr(ts, "strftime"):
                    ts_prefix = f"[{ts.strftime('%a %Y-%m-%d %H:%M %Z').strip()}] "
            out.append(
                f"<|start|>user<|message|>{ts_prefix}{_render_content(msg.get('content'), on_image=on_image)}<|eot|>"
            )
        elif role == "tool":
            tname = msg.get("name")
            if not tname:
                tcid = msg.get("tool_call_id")
                for m in messages:
                    for tc in m.get("tool_calls") or []:
                        if tcid is not None and tc.get("id") == tcid:
                            tname = (tc.get("function") or {}).get("name")
                tname = tname or tcid or "tool"
            out.append(
                f'<|start|>tool {_esc_header(tname)}<|message|><tool_output name="{_esc_attr(tname)}">\n'
                f"{_render_content(msg.get('content'), on_image=on_image)}\n</tool_output><|eot|>"
            )
        elif role == "assistant":
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning:
                out.append(f"<|start|>assistant to=self<|message|>{_esc(reasoning)}<|eom|>")
            body = _render_content(msg.get("content"), on_image=on_image)
            tcs = msg.get("tool_calls") or []
            if tcs:
                if body:
                    out.append(f"<|start|>assistant to=commentary<|message|>{body}<|eom|>")
                for j, tc in enumerate(tcs):
                    fn_name = (tc.get("function") or tc).get("name", "")
                    tok_end = end_token if j == len(tcs) - 1 else "<|eom|>"
                    out.append(f"<|start|>assistant to={_esc_header(fn_name)}<|message|>{_render_atem(tc)}{tok_end}")
            elif body or not reasoning:
                recipient = msg.get("recipient") or "user"
                end_turn = True if recipient == "user" else (False if recipient in ("self", "commentary") else bool(msg.get("end_turn", False)))
                out.append(f"<|start|>assistant to={_esc_header(recipient)}<|message|>{body}{'<|eot|>' if end_turn else '<|eom|>'}")

    if add_generation_prompt:
        out.append("<|start|>assistant")
    return "".join(out)


# Context kept free: the worker stops when a full 16-token round no longer fits, and
# guarded_glimmer_stream may insert a few tokens of its own.
CTX_RESERVE = 32


class ContextLengthError(ValueError):
    """The prompt does not fit in the context window. Sent to the client as HTTP 400."""


def prepare_chat(tok, messages, tools, max_tokens, max_ctx, reasoning_effort=None, **kwargs):
    """Render, tokenize, and reserve room for the response for either response path."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    effort = reasoning_effort or DEFAULT_REASONING_EFFORT
    text = render_glimmer_chat(messages, tools, effort, **kwargs)
    ids = tok.encode_with_specials(text)
    available = max_ctx - len(ids) - CTX_RESERVE
    if available < 1:
        raise ContextLengthError(
            f"The prompt has {len(ids)} tokens and does not fit in the {max_ctx} token context."
        )
    return ids, min(max_tokens, available), effort


# -----------------------------------------------------------------------------
# <atem:function_calls> Tool-Call Parser
# -----------------------------------------------------------------------------
_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)">\r?\n?([\s\S]*?)</atem:invoke>')
_ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)">([\s\S]*?)</atem:parameter>')


def _tool_param_schemas(fn_name: str, tools: list | None) -> dict:
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "namespace":
            ns = t.get("name", "")
            if ns and "." in fn_name:
                prefix, member = fn_name.split(".", 1)
                if prefix != ns:
                    continue
                for m in t.get("tools") or []:
                    mfn = m.get("function", m) if isinstance(m, dict) else {}
                    if mfn.get("name") == member:
                        params = mfn.get("parameters") or {}
                        props = params.get("properties") or {}
                        return props if isinstance(props, dict) else {}
                continue
        fn = t.get("function", t)
        if isinstance(fn, dict) and fn.get("name") == fn_name:
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            return props if isinstance(props, dict) else {}
    return {}


def _decode_param_val(raw: str, schema: dict | None):
    kind = schema.get("type") if isinstance(schema, dict) else None
    if isinstance(kind, list):
        kind = next((x for x in kind if x != "null"), None)
    if kind == "string":
        return raw
    try:
        val = json.loads(raw)
        if kind == "integer" and isinstance(val, float) and val.is_integer():
            return int(val)
        return val
    except Exception:
        return raw


def parse_atem_tool_calls(body: str, tools: list | None = None) -> list[dict]:
    calls = []
    for im in _ATEM_INVOKE_RE.finditer(body):
        name = html.unescape(im.group(1)).strip()
        inner = im.group(2)
        schemas = _tool_param_schemas(name, tools)
        args = {}
        for pm in _ATEM_PARAM_RE.finditer(inner):
            pk = html.unescape(pm.group(1)).strip()
            pv = pm.group(2)
            args[pk] = _decode_param_val(pv, schemas.get(pk))
        calls.append({"name": name, "arguments": json.dumps(args, ensure_ascii=False)})
    return calls


# -----------------------------------------------------------------------------
# Native CUDA glimmer_worker Process Bridge
# -----------------------------------------------------------------------------
def _muse_smart_resize(width: int, height: int, patch_size: int = 28, max_tokens: int = 1024) -> tuple[int, int]:
    """Exact match to MuseGlimmerImageProcessor.smart_resize (returns (new_width, new_height))."""
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    cands = list(set(itertools.product(
        [math.floor(ideal_h), math.ceil(ideal_h)],
        [math.floor(ideal_w), math.ceil(ideal_w)],
    )))
    cands = [(ph, pw) for ph, pw in cands if ph >= 1 and pw >= 1 and ph * pw <= max_tokens]
    if not cands:
        cands = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    ph, pw = min(cands, key=lambda g: abs(g[0] / g[1] - height / width))
    return pw * patch_size, ph * patch_size


class ImageError(Exception):
    """An image in the request cannot be used. Sent to the client as HTTP 400."""


class WorkerError(RuntimeError):
    """The worker could not start, exited, or failed a request. Carries its exit code and the end of its stderr."""

    def __init__(self, message: str, returncode: int | None = None, stderr_tail: list[str] | None = None):
        self.returncode = returncode
        self.stderr_tail = list(stderr_tail or [])
        detail = f" (rc={returncode})" if returncode is not None else ""
        if self.stderr_tail:
            detail += "\n  worker stderr:\n    " + "\n    ".join(self.stderr_tail[-12:])
        super().__init__(message + detail)


_DONE_STOP_RE = re.compile(r"\bstop=(\w+)")


class GlimmerWorkerBridge:
    def __init__(self, worker_exe: str, model_dir: str, max_ctx: int):
        self.lock = threading.Lock()
        self.req_lock = threading.Lock()
        self.args = (worker_exe, model_dir, max_ctx)
        self.max_ctx = max_ctx
        self._has_images = False
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=200)
        self.last_stop: str | None = None  # stop= of the last DONE (eos, length, ctx, loop, cancel); None if not reported
        self.exit_method: str | None = None
        self.proc = None
        self._stderr_thread = None
        self._launch()

    def clear_images(self):
        if not self._has_images:
            return
        with self.lock:
            self.ensure_alive()
            self.proc.stdin.write("CLEAR_IMGS\n")
            self.proc.stdin.flush()
            for line in self.proc.stdout:
                if line.strip() == "IMG_CLEARED":
                    break
            self._has_images = False

    def encode_image_url(self, url: str) -> int:
        if _PILImage is None or _np is None:
            raise ImageError("image input needs pillow and numpy on the server: pip install pillow numpy")
        try:
            raw_bytes = None
            if url.startswith("data:"):
                b64 = url.split(",", 1)[1]
                raw_bytes = base64.b64decode(b64)
                img = _PILImage.open(io.BytesIO(raw_bytes)).convert("RGB")
            elif os.path.exists(url):
                raw_bytes = open(url, "rb").read()
                img = _PILImage.open(io.BytesIO(raw_bytes)).convert("RGB")
            else:
                raise ImageError("image not found; use a data: URL or a path to an existing file")

            max_toks = int(os.environ.get("EMBER_IMG_MAX_TOKENS", "1024"))
            max_toks = max(16, min(4096, max_toks))
            nw, nh = _muse_smart_resize(img.width, img.height, patch_size=28, max_tokens=max_toks)
            if (nw, nh) != img.size:
                img = img.resize((nw, nh), _PILImage.Resampling.LANCZOS)

            arr = _np.asarray(img, dtype=_np.float32)
            arr = (arr * (1.0 / 255.0) - 0.5) * 2.0
            arr = _np.ascontiguousarray(arr.transpose(2, 0, 1))
            h_key = hashlib.sha256(raw_bytes + f"|{nw}x{nh}".encode()).hexdigest()[:16]

            tmp_path = os.path.join(tempfile.gettempdir(), f"glimmer_img_{uuid.uuid4().hex[:8]}.bin")
            arr.tofile(tmp_path)
            try:
                with self.lock:
                    self.ensure_alive()
                    self.proc.stdin.write(f"IMG {nh} {nw} {tmp_path} {h_key}\n")
                    self.proc.stdin.flush()
                    for line in self.proc.stdout:
                        s = line.strip()
                        if s.startswith("IMG_OK "):
                            n_tok = int(s.split()[1])
                            self._has_images = True
                            print(f"[IMG] {img.width}x{img.height} -> {n_tok} tokens (hash={h_key})", flush=True)
                            return n_tok
                        if s == "IMG_ERR":
                            raise ImageError("the worker could not encode the image")
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        except ImageError:
            raise
        except Exception as e:
            print(f"[IMG] {e}", flush=True)
            raise ImageError("could not read the image; it may be damaged or in an unsupported format") from e
        raise ImageError("the worker stopped while encoding the image")

    def ensure_alive(self):
        rc = self.proc.poll()
        if rc is not None:
            print(f"[GLIMMER-SERVE] worker died (rc={rc}); respawning", flush=True)
            self._release_pipes()
            self._launch()

    def _pump_stderr(self, pipe):
        """Mirrors the worker's stderr and keeps its last lines for WorkerError messages."""
        try:
            for line in pipe:
                self.stderr_tail.append(line.rstrip("\n"))
                sys.stderr.write(line)
                sys.stderr.flush()
        except (OSError, ValueError):
            pass

    def _launch(self):
        worker_exe, model_dir, max_ctx = self.args
        self.ready = False
        self._has_images = False
        self.stderr_tail.clear()
        print(f"[GLIMMER-SERVE] Launching {worker_exe} ({model_dir}, ctx={max_ctx}) ...", flush=True)
        try:
            self.proc = subprocess.Popen(
                [worker_exe, model_dir, str(max_ctx)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as e:
            raise WorkerError(f"cannot start worker {worker_exe}: {e}") from e
        self._stderr_thread = threading.Thread(target=self._pump_stderr, args=(self.proc.stderr,), daemon=True)
        self._stderr_thread.start()
        for line in self.proc.stdout:
            line = line.strip()
            if line == "READY":
                self.ready = True
                print("[GLIMMER-SERVE] Muse-Glimmer-1.5-30B EXL3 worker READY!", flush=True)
                break
            elif line:
                print(line, flush=True)
        if not self.ready:
            rc = self._reap()
            raise WorkerError(f"{os.path.basename(worker_exe)} exited before READY", rc, list(self.stderr_tail))

    def _reap(self, timeout: float = 5.0) -> int | None:
        """Waits for an exiting worker (kills it after `timeout`), then releases its pipes."""
        try:
            rc = self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait()
        self._release_pipes()
        return rc

    def _release_pipes(self):
        p = self.proc
        for pipe in (p.stdin, p.stdout):
            try:
                if pipe:
                    pipe.close()
            except (OSError, ValueError):
                pass
        if self._stderr_thread:
            self._stderr_thread.join(5.0)  # ends at EOF, so the tail is complete
        if p.stderr:
            p.stderr.close()

    def generate_stream(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        client_gone=None,
    ):
        """Yields generated token ids. Raises WorkerError if the worker dies, rejects the request or reports a
        CUDA error; afterwards `self.last_stop` holds the stop reason of the DONE line."""
        n_prompt = len(prompt_ids)
        with self.lock:
            self.ensure_alive()
            self.last_stop = None
            cmd = (
                f"GENX {max_tokens} {temperature:.4f} {top_p:.4f} {top_k} "
                f"{repetition_penalty:.4f} {presence_penalty:.4f} "
                + " ".join(map(str, prompt_ids))
                + "\n"
            )
            try:
                self.proc.stdin.write(cmd)
                self.proc.stdin.flush()
            except OSError as e:
                raise WorkerError("worker stdin closed", self._reap(), list(self.stderr_tail)) from e
            done_seen = False
            t_start = t_last = time.time()
            n_tok = n_last = 0
            try:
                for line in self.proc.stdout:
                    line = line.strip()
                    if line.startswith("T "):
                        if client_gone is not None and client_gone():
                            raise ConnectionAbortedError("client disconnected")
                        n_tok += 1
                        now = time.time()
                        if now - t_last >= 5.0:
                            print(
                                f"[LIVE] {n_tok} tok | {(n_tok - n_last) / (now - t_last):.1f} tok/s now | "
                                f"{n_tok / (now - t_start):.1f} tok/s avg",
                                flush=True,
                            )
                            t_last, n_last = now, n_tok
                        yield int(line[2:])
                    elif line.startswith("DONE"):
                        done_seen = True
                        m = _DONE_STOP_RE.search(line)
                        self.last_stop = m[1] if m else None
                        parts = line.split()
                        tps = float(parts[2]) if len(parts) >= 3 else 0.0
                        extra = " ".join(parts[3:]).replace("(", "").replace(")", "")
                        print(f"[GEN] {parts[1]} tokens @ {tps:.1f} tok/s (prompt={n_prompt}) {extra}", flush=True)
                        break
            finally:
                if not done_seen:
                    try:
                        self.proc.stdin.write("CANCEL\n")
                        self.proc.stdin.flush()
                    except OSError:
                        pass  # worker died; the drain below ends at once
                    for line in self.proc.stdout:
                        if line.strip().startswith("DONE"):
                            break
            # Only reached when the loop ended by itself: no DONE means the worker's stdout closed
            if not done_seen:
                raise WorkerError(f"worker exited during generation after {n_tok} tokens",
                                  self._reap(), list(self.stderr_tail))
            if self.last_stop == "invalid":
                raise WorkerError(f"worker rejected the request (prompt={n_prompt} tokens, max_tokens={max_tokens}, "
                                  f"max_ctx={self.max_ctx})")
            if self.last_stop == "error":
                # the CUDA context is unusable after a device fault: restart the worker on the next request
                self.proc.kill()
                raise WorkerError("CUDA error during generation; worker restarted on the next request",
                                  self._reap(), list(self.stderr_tail))

    def close(self, timeout: float = 30.0) -> int | None:
        """CANCEL + QUIT, then terminate, then kill, each followed by wait(): leaves no orphan or zombie.
        Records the step that worked in `self.exit_method` and returns the exit code."""
        p = self.proc
        if p is None:
            return None
        if p.poll() is not None:
            self.exit_method = self.exit_method or "already_exited"
        else:
            self.exit_method = "quit"
            try:
                p.stdin.write("CANCEL\nQUIT\n")  # CANCEL ends a running generation; it does nothing otherwise
                p.stdin.flush()
            except (OSError, ValueError):
                pass
            try:
                p.wait(timeout)
            except subprocess.TimeoutExpired:
                self.exit_method = "terminate"
                p.terminate()
                try:
                    p.wait(min(timeout, 10.0))
                except subprocess.TimeoutExpired:
                    self.exit_method = "kill"
                    p.kill()
                    p.wait()
        self._release_pipes()
        self.ready = False
        return p.returncode


# -----------------------------------------------------------------------------
# Multi-Channel Glimmer Stream Parser + Empty-Reply Thought-Channel Guard
# -----------------------------------------------------------------------------
class GlimmerTurnParser:
    """Parses Muse-Glimmer's `to=<recipient><|message|><body><|eom|><|start|>assistant...` stream
    into structured events: ('reasoning', str), ('content', str), ('tool_call', dict).
    """

    def __init__(self, tools: list | None = None):
        self.tools = tools
        self.state = "header"  # header -> body
        self.hdr_buf = ""
        self.recipient = "user"
        self.tool_buf = []
        self.seen_self = False
        self.seen_user_content = False
        self.seen_tool_call = False

    def feed(self, piece: str) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        if not piece:
            return events

        if piece in ("<|eom|>", "<|eot|>", "<|end_of_text|>"):
            events.extend(self._flush_segment())
            self.state = "header"
            self.hdr_buf = ""
            return events

        if piece == "<|start|>":
            events.extend(self._flush_segment())
            self.state = "header"
            self.hdr_buf = ""
            return events

        if piece == "<|message|>":
            # Extract recipient from header (e.g. " to=self", "assistant to=user", "assistant to=read_file")
            m = re.search(r"to=([^\s<>]+)", self.hdr_buf)
            self.recipient = m.group(1).strip() if m else "user"
            self.hdr_buf = ""
            self.tool_buf.clear()
            self.state = "body"
            if self.recipient == "self":
                self.seen_self = True
            return events

        if self.state == "header":
            self.hdr_buf += piece
            return events

        # Body routing by recipient
        if self.recipient == "self":
            events.append(("reasoning", piece))
        elif self.recipient in ("user", "commentary"):
            self.seen_user_content = True
            events.append(("content", piece))
        else:
            # Tool recipient (e.g., to=read_file or to=tool)
            self.tool_buf.append(piece)
        return events

    def finish(self) -> list[tuple[str, object]]:
        return self._flush_segment()

    def _flush_segment(self) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        if self.state == "body" and self.recipient not in ("self", "user", "commentary") and self.tool_buf:
            body = "".join(self.tool_buf)
            parsed = parse_atem_tool_calls(body, self.tools)
            if parsed:
                for call in parsed:
                    self.seen_tool_call = True
                    events.append(("tool_call", call))
            elif "<atem:" not in body:
                # Fallback: if model wrote plain text under an unknown recipient, surface it
                self.seen_user_content = True
                events.append(("content", body))
            self.tool_buf.clear()
        return events


_GLIMMER_CONTROL_TOKENS = {"<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"}


def _is_noise_special(tok: GlimmerBpeTokenizer, piece: str) -> bool:
    """Stray reserved/control special tokens must never leak into visible text/tool args."""
    return bool(piece) and piece in tok.specials and piece not in _GLIMMER_CONTROL_TOKENS


def guarded_glimmer_stream(worker, tok: GlimmerBpeTokenizer, prompt_ids: list[int], max_tokens: int, tools, *samp, stats=None):
    """Streams tokens from glimmer_worker and recovers from Glimmer's empty-reply thought-channel quirk:
    if the model finishes a turn with <|eot|> and emits zero user content & zero tool calls,
    we inject `<|eom|><|start|>assistant to=user<|message|>` and continue via prefix cache!
    `samp` is passed through to worker.generate_stream (sampling parameters and client_gone).
    """
    parser = GlimmerTurnParser(tools=tools)
    pending = bytearray()
    generated = []
    n_comp = 0

    for tid in worker.generate_stream(prompt_ids, max_tokens, *samp):
        generated.append(tid)
        n_comp += 1
        if pending and tok.id2tok.get(tid) in _GLIMMER_CONTROL_TOKENS:
            pending.clear()
            for ev in parser.feed("\ufffd"):
                yield ev, n_comp
        piece = tok.decode_token(tid, pending)
        if _is_noise_special(tok, piece):
            continue
        for ev in parser.feed(piece):
            yield ev, n_comp

    for ev in parser.finish():
        yield ev, n_comp

    # Empty-reply guard: thought channel ran, then hit <|eot|> without writing to=user or any tool call.
    truncated = n_comp >= max_tokens
    if parser.seen_self and not parser.seen_user_content and not parser.seen_tool_call and n_comp < max_tokens - 16:
        nudge = tok.encode_with_specials("<|eom|><|start|>assistant to=user<|message|>")
        while generated and tok.id2tok.get(generated[-1]) in ("<|eot|>", "<|end_of_text|>", "<|eom|>"):
            generated.pop()
        all_ids = prompt_ids + generated + nudge
        rem = min(max_tokens - n_comp, worker.max_ctx - len(all_ids) - CTX_RESERVE)
        if rem > 0:
            print("[GLIMMER-GUARD] Empty reply after reasoning; requesting a final answer", flush=True)
            pending.clear()
            end = n_comp + rem
            for tid in worker.generate_stream(all_ids, rem, *samp):
                n_comp += 1
                piece = tok.decode_token(tid, pending)
                if piece in _GLIMMER_CONTROL_TOKENS:
                    break
                if piece and not _is_noise_special(tok, piece):
                    yield ("content", piece), n_comp
            truncated = n_comp >= end
        else:
            truncated = True

    if stats is not None:
        stats["n_comp"] = n_comp
        stats["truncated"] = truncated


def _finish_reason(n_comp: int, max_tokens: int, has_tool_calls: bool, truncated: bool | None = None) -> str:
    """Hitting the limit wins over tool calls: a call that was cut off may have incomplete arguments."""
    if truncated is None:
        truncated = n_comp >= max_tokens
    if truncated:
        return "length"
    return "tool_calls" if has_tool_calls else "stop"


# -----------------------------------------------------------------------------
# OpenAI-Compatible HTTP Server (/health, /v1/models, /v1/chat/completions)
# -----------------------------------------------------------------------------
def make_handler(tok: GlimmerBpeTokenizer, worker: GlimmerWorkerBridge, model_id: str):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _write_sse_chunk(self, payload_str: str):
            # One write syscall per SSE event (chunk header + body + CRLF together).
            raw = payload_str.encode("utf-8")
            self.wfile.write(f"{len(raw):X}\r\n".encode("ascii") + raw + b"\r\n")
            self.wfile.flush()

        def _client_gone(self) -> bool:
            """True once the client has closed the connection."""
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200 if worker.ready else 503, {"status": "ok" if worker.ready else "loading"})
            elif self.path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {"id": model_id, "object": "model", "owned_by": "ember"},
                        {"id": "muse-glimmer-1.5-30b-exl3", "object": "model", "owned_by": "ember"},
                    ],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            try:
                self._chat()
            except WorkerError as e:  # streaming requests report failures in-band
                print(f"[GLIMMER-SERVE] worker error: {e}", flush=True)
                self._send_json(500, {"error": {"message": str(e), "type": "worker_error"}})

        def _chat(self):
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                if clen < 0 or clen > 64 * 1024 * 1024:
                    raise ValueError("invalid Content-Length")
                req = json.loads(self.rfile.read(clen).decode("utf-8"))
                if not isinstance(req, dict):
                    raise ValueError("request body must be a JSON object")

                messages = req.get("messages", [])
                if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
                    raise ValueError("messages must be a list of objects")
                tools = req.get("tools") or None
                budget = req.get("max_tokens")
                if budget is None:
                    budget = req.get("max_completion_tokens")
                max_tokens = 16384 if budget is None else int(budget)
                stream = bool(req.get("stream", False))
                stream_options = req.get("stream_options")
                if stream_options is not None and not isinstance(stream_options, dict):
                    raise ValueError("stream_options must be an object")
                ctk = req.get("chat_template_kwargs") or {}
                if not isinstance(ctk, dict):
                    ctk = {}
                reasoning_effort = (
                    req.get("reasoning_effort")
                    or ctk.get("reasoning_effort")
                    or DEFAULT_REASONING_EFFORT
                )
                deferred_render_mode = ctk.get(
                    "deferred_render_mode",
                    req.get("deferred_render_mode", "tool_name_and_description"),
                )
                current_date = ctk.get("current_date", req.get("current_date"))
                cutoff_date = ctk.get("cutoff_date", req.get("cutoff_date", "2026-02-28"))
                v = req.get("temperature")
                temperature = DEFAULT_TEMPERATURE if v is None else float(v)
                v = req.get("top_p")
                top_p = DEFAULT_TOP_P if v is None else float(v)
                v = req.get("top_k")
                top_k = DEFAULT_TOP_K if v is None else int(v)
                v = req.get("repetition_penalty")
                if v is None:
                    v = req.get("repeat_penalty")
                rep_pen = DEFAULT_REP_PENALTY if v is None else float(v)
                v = req.get("presence_penalty")
                pres_pen = DEFAULT_PRES_PENALTY if v is None else float(v)
                if not all(map(math.isfinite, (temperature, top_p, rep_pen, pres_pen))):
                    raise ValueError("sampling parameters must be finite")
                response_format = req.get("response_format")
            except (ValueError, TypeError, OverflowError) as e:
                self._send_json(400, {"error": {"message": f"invalid request: {e}", "type": "invalid_request_error"}})
                return

            with worker.req_lock:
                worker.clear_images()
                n_imgs = 0
                def _on_img(u: str) -> int:
                    nonlocal n_imgs
                    nt = worker.encode_image_url(u)
                    if nt > 0:
                        n_imgs += 1
                    return nt

                try:
                    prompt_ids, max_tokens, reasoning_effort = prepare_chat(
                        tok=tok,
                        messages=messages,
                        tools=tools,
                        max_tokens=max_tokens,
                        max_ctx=worker.max_ctx,
                        reasoning_effort=reasoning_effort,
                        response_format=response_format,
                        on_image=_on_img,
                        current_date=current_date,
                        deferred_render_mode=deferred_render_mode,
                        cutoff_date=cutoff_date,
                    )
                except ImageError as e:
                    print(f"[IMG] {e}", flush=True)
                    self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                    return
                except ContextLengthError as e:
                    self._send_json(400, {"error": {
                        "message": str(e),
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                    }})
                    return
                except ValueError as e:
                    self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                    return
                print(
                    f"[REQ] prompt={len(prompt_ids)} max_tokens={max_tokens} temp={temperature} top_p={top_p} "
                    f"top_k={top_k} effort={reasoning_effort} tools={len(tools or [])} imgs={n_imgs}",
                    flush=True,
                )

                cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()

                    tc_count = 0
                    n_comp = 0
                    stats: dict = {}
                    include_usage = bool((stream_options or {}).get("include_usage", False))
                    try:
                        init_chunk = {
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                        }
                        self._write_sse_chunk(f"data: {json.dumps(init_chunk)}\n\n")

                        for (kind, payload), n_comp in guarded_glimmer_stream(
                            worker, tok, prompt_ids, max_tokens, tools,
                            temperature, top_p, top_k, rep_pen, pres_pen, self._client_gone,
                            stats=stats,
                        ):
                            if kind == "reasoning":
                                delta = {"reasoning_content": payload}
                            elif kind == "content":
                                delta = {"content": payload}
                            else:
                                delta = {"tool_calls": [{
                                    "index": tc_count,
                                    "id": f"call_{uuid.uuid4().hex[:10]}",
                                    "type": "function",
                                    "function": payload,
                                }]}
                                tc_count += 1
                            chunk = {
                                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                            self._write_sse_chunk(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")

                        n_comp = stats.get("n_comp", n_comp)
                        finish_reason = _finish_reason(n_comp, max_tokens, tc_count > 0, stats.get("truncated"))
                        done_chunk = {
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                        self._write_sse_chunk(f"data: {json.dumps(done_chunk)}\n\n")
                        if include_usage:
                            usage_chunk = {
                                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                "choices": [],
                                "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": n_comp, "total_tokens": len(prompt_ids) + n_comp},
                            }
                            self._write_sse_chunk(f"data: {json.dumps(usage_chunk)}\n\n")
                        self._write_sse_chunk("data: [DONE]\n\n")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                        pass
                    except WorkerError as e:
                        print(f"[GLIMMER-SERVE] worker error during stream: {e}", flush=True)
                        try:
                            err = {"error": {"message": str(e), "type": "worker_error"}}
                            self._write_sse_chunk(f"data: {json.dumps(err)}\n\n")
                            self._write_sse_chunk("data: [DONE]\n\n")
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                            pass
                else:
                    content_parts, think_parts, tool_calls = [], [], []
                    n_comp = 0
                    stats = {}
                    for (kind, payload), n_comp in guarded_glimmer_stream(
                        worker, tok, prompt_ids, max_tokens, tools,
                        temperature, top_p, top_k, rep_pen, pres_pen, self._client_gone,
                        stats=stats,
                    ):
                        if kind == "reasoning":
                            think_parts.append(payload)
                        elif kind == "content":
                            content_parts.append(payload)
                        else:
                            tool_calls.append({
                                "id": f"call_{uuid.uuid4().hex[:10]}",
                                "type": "function",
                                "function": payload,
                            })

                    n_comp = stats.get("n_comp", n_comp)
                    finish_reason = _finish_reason(n_comp, max_tokens, bool(tool_calls), stats.get("truncated"))
                    msg: dict = {"role": "assistant", "content": "".join(content_parts) or None}
                    if think_parts:
                        msg["reasoning_content"] = "".join(think_parts)
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                    self._send_json(200, {
                        "id": cid, "object": "chat.completion", "created": created, "model": model_id,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                        "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": n_comp, "total_tokens": len(prompt_ids) + n_comp},
                    })

    return Handler


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def worker_binary_name(platform: str | None = None) -> str:
    """glimmer_worker.exe on Windows, glimmer_worker elsewhere (Linux build of build_glimmer.sh)."""
    return "glimmer_worker" + (".exe" if (platform or sys.platform).startswith("win") else "")


def _default_worker(here: str | None = None, platform: str | None = None) -> str:
    """First existing worker: next to this script, in build/, or in src/glimmer/build/ from the repository root.
    Otherwise the build output the user is told to create."""
    here = here or os.path.dirname(os.path.abspath(__file__))
    name = worker_binary_name(platform)
    cands = (
        os.path.join(here, name),
        os.path.join(here, "build", name),
        os.path.join(here, "src", "glimmer", "build", name),
    )
    for cand in cands:
        if os.path.isfile(cand):
            return cand
    return cands[2] if os.path.isdir(os.path.join(here, "src", "glimmer")) else cands[1]


def check_worker_path(path: str) -> str | None:
    """None if `path` can be launched, else an actionable error message."""
    if not os.path.isfile(path):
        hint = "src\\glimmer\\build_glimmer.cmd" if sys.platform.startswith("win") else "src/glimmer/build_glimmer.sh"
        return f"worker not found: {path}. Build it with {hint} or pass --worker."
    if not sys.platform.startswith("win") and not os.access(path, os.X_OK):
        return f"worker is not executable: {path} (chmod +x)"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to Muse-Glimmer-1.5-30B EXL3 checkpoint directory")
    ap.add_argument("--worker", default=_default_worker())
    ap.add_argument("--max-context", type=int, default=131072)
    ap.add_argument("--port", type=int, default=19125)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--model-id", default="ember-glimmer-1.5-30b")
    args = ap.parse_args()

    err = check_worker_path(args.worker)
    if err:
        print(f"[GLIMMER-SERVE] {err}", file=sys.stderr, flush=True)
        sys.exit(2)
    if _PILImage is None or _np is None:
        print("[GLIMMER-SERVE] Image input is off: pip install pillow numpy", flush=True)
    tok = GlimmerBpeTokenizer(os.path.join(args.model, "tokenizer.json"))
    try:
        worker = GlimmerWorkerBridge(args.worker, args.model, args.max_context)
    except WorkerError as e:
        print(f"[GLIMMER-SERVE] {e}", file=sys.stderr, flush=True)
        sys.exit(1)

    def _on_sigterm(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)  # systemd / docker stop: same clean shutdown as Ctrl+C
    srv = None
    try:
        srv = ThreadedHTTPServer((args.bind, args.port), make_handler(tok, worker, args.model_id))
        print(f"[GLIMMER-SERVE] Ember Muse-Glimmer-1.5-30B OpenAI server listening on http://{args.bind}:{args.port}/v1", flush=True)
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if srv is not None:
            srv.server_close()
        rc = worker.close()
        print(f"[GLIMMER-SERVE] worker stopped ({worker.exit_method}, rc={rc})", flush=True)


if __name__ == "__main__":
    main()
