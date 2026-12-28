"""Ember Qwen4-35B-A3B EXL3 OpenAI-Compatible Server (zero external pip dependencies).
Serves /health, /v1/models, and /v1/chat/completions (streaming SSE + non-streaming) on port 19124
for Pi (`launch_pi_ember.bat qwen4`) and any OpenAI client, backed by native CUDA qwen4_worker.exe.
"""

import argparse
import base64
import http.server
import io
import json
import os
import re
import select
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid

try:
    from PIL import Image
except ImportError:
    Image = None


# -----------------------------------------------------------------------------
# Pure-Python Exact Byte-Level BPE Tokenizer (loads Qwen4's tokenizer.json)
# -----------------------------------------------------------------------------
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _qwen4_pretokenize(text: str) -> list[str]:
    """Exact stdlib implementation of Qwen4's tokenizer.json Split regex:
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
    (The old GPT-2 style regex split '.Color', ';\\n', '(x' etc. differently -> out-of-distribution
    tokens whenever history was re-encoded, which the model read as corrupted code.)"""
    import unicodedata
    cat = unicodedata.category
    n = len(text)
    out: list[str] = []

    def is_L(c): return cat(c)[0] == "L"
    def is_LM(c): return cat(c)[0] in "LM"
    def is_N(c): return cat(c)[0] == "N"
    def is_punct(c): return not c.isspace() and cat(c)[0] not in "LMN"

    i = 0
    while i < n:
        c = text[i]
        # 1. contractions
        if c == "'" and i + 1 < n:
            two = text[i + 1:i + 3].lower()
            if two in ("re", "ve", "ll"):
                out.append(text[i:i + 3]); i += 3; continue
            if two[:1] in ("s", "t", "m", "d"):
                out.append(text[i:i + 2]); i += 2; continue
        # 2. optional non-(CR/LF/L/N) prefix + run of L/M
        j = -1
        if c not in "\r\n" and not is_L(c) and not is_N(c) and i + 1 < n and is_LM(text[i + 1]):
            j = i + 1
        elif is_LM(c):
            j = i
        if j >= 0:
            k = j
            while k < n and is_LM(text[k]):
                k += 1
            out.append(text[i:k]); i = k; continue
        # 3. single number char
        if is_N(c):
            out.append(c); i += 1; continue
        # 4. optional space + punct run + trailing CR/LF
        s = i + 1 if (c == " " and i + 1 < n and is_punct(text[i + 1])) else i
        if is_punct(text[s]):
            k = s
            while k < n and is_punct(text[k]):
                k += 1
            while k < n and text[k] in "\r\n":
                k += 1
            out.append(text[i:k]); i = k; continue
        # whitespace alternatives
        k = i
        while k < n and text[k].isspace():
            k += 1
        ws = text[i:k]
        # 5. \s*[\r\n]+  -> up to and including the last newline in the run
        last_nl = max(ws.rfind("\n"), ws.rfind("\r"))
        if last_nl >= 0:
            out.append(ws[:last_nl + 1]); i += last_nl + 1; continue
        # 6. \s+(?!\S)
        if k == n:
            out.append(ws); i = k; continue
        if len(ws) >= 2:
            out.append(ws[:-1]); i = k - 1; continue
        # 7. \s+
        out.append(ws); i = k
    return out


class Qwen4BpeTokenizer:
    def __init__(self, tokenizer_json_path: str):
        t0 = time.time()
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            tj = json.load(f)
        self.vocab: dict[str, int] = dict(tj["model"]["vocab"])
        self.id2tok: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.specials: dict[str, int] = {}
        for at in tj.get("added_tokens", []):
            self.vocab[at["content"]] = at["id"]
            self.id2tok[at["id"]] = at["content"]
            self.specials[at["content"]] = at["id"]

        merges = tj["model"]["merges"]
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.bpe_ranks[(a, b)] = i

        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self._bpe_cache: dict[str, list[str]] = {}
        # GPT-4 / Qwen pre-tokenization split regex (ASCII/Unicode word + digit + punct + whitespace)
        self._pat = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""",
            re.IGNORECASE,
        )
        print(f"[TOKENIZER] Loaded {len(self.vocab)} vocab + {len(self.bpe_ranks)} merges in {time.time()-t0:.2f}s", flush=True)

    def _bpe(self, token: str) -> list[str]:
        if token in self._bpe_cache:
            return self._bpe_cache[token]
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
        ids = []
        for chunk in _qwen4_pretokenize(text):
            bs = chunk.encode("utf-8")
            u_chunk = "".join(self.b2u[b] for b in bs)
            if u_chunk in self.vocab:
                ids.append(self.vocab[u_chunk])
            else:
                for sub in self._bpe(u_chunk):
                    tid = self.vocab.get(sub)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def encode_chat(
        self,
        messages: list[dict],
        enable_thinking: bool | None = None,
        worker=None,
        tools: list | None = None,
        reasoning_effort: str | None = None,
    ) -> list[int]:
        """Official Qwen4 chat + XML tool-calling protocol (exact match to encoding_qwen4.py)."""
        im_s = self.specials["<|im_start|>"]
        im_e = self.specials["<|im_end|>"]
        vis_s = self.specials.get("<|vision_start|>", 248053)
        vis_e = self.specials.get("<|vision_end|>", 248054)
        img_pad = self.specials.get("<|image_pad|>", 248056)
        tc_s = self.specials.get("<tool_call>", 248058)
        tc_e = self.specials.get("</tool_call>", 248059)
        think_s = self.specials.get("<think>", 248068)
        think_e = self.specials.get("</think>", 248069)
        nl = self.encode_plain("\n")

        # Normalize reasoning effort: off | low | high | xhigh
        effort_map = {"off": "off", "none": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
        if reasoning_effort is not None:
            eff = effort_map.get(str(reasoning_effort).lower(), "off")
        elif enable_thinking is True:
            eff = "high"
        else:
            eff = "off"

        def encode_content(c, strip_outer: bool = False) -> list[int]:
            out: list[int] = []
            if isinstance(c, list):
                for p in c:
                    if not isinstance(p, dict):
                        continue
                    ptype = p.get("type", "")
                    if ptype == "text":
                        t = p.get("text", "")
                        if strip_outer:
                            t = t.strip()
                        if t:
                            out += self.encode_plain(t)
                    elif ptype == "image_url" and worker is not None:
                        url = p.get("image_url", {})
                        if isinstance(url, dict):
                            url = url.get("url", "")
                        n_img = worker.encode_image_url(url)
                        if n_img > 0:
                            out += [vis_s] + [img_pad] * n_img + [vis_e]
            elif c:
                t = str(c)
                if strip_outer:
                    t = t.strip()
                if t:
                    out += self.encode_plain(t)
            return out

        def encode_tools_block() -> list[int]:
            if not tools:
                return []
            norm_tools = []
            for t in tools:
                if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                    norm_tools.append(t)
                elif isinstance(t, dict) and "function" in t:
                    norm_tools.append({"type": "function", "function": t["function"]})
                elif isinstance(t, dict):
                    norm_tools.append({"type": "function", "function": t})
            out = self.encode_plain(
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n"
            )
            for t in norm_tools:
                out += self.encode_plain(json.dumps(t, ensure_ascii=False)) + nl
            out += self.encode_plain("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
            out += [tc_s] + nl
            out += self.encode_plain(
                "<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n"
            )
            out += [tc_e]
            return out

        def encode_xml_tool_call(tc: dict) -> list[int]:
            fn = tc.get("function", {}) if isinstance(tc.get("function"), dict) else tc
            name = str(fn.get("name", ""))
            args = fn.get("arguments", {})
            if isinstance(args, str):
                s = args.strip()
                try:
                    args = json.loads(s) if s else {}
                except Exception:
                    args = {"raw": args}
            pairs = list(args.items()) if isinstance(args, dict) else []
            body = ["<function=", name, ">\n"]
            for k, v in pairs:
                v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                body.extend(("<parameter=", str(k), ">\n", v_str, "\n</parameter>\n"))
            body.append("</function>\n")
            return [tc_s] + nl + self.encode_plain("".join(body)) + [tc_e]

        ids: list[int] = []
        tools_ids = encode_tools_block()

        # Leading system message with Qwen4 reasoning effort instruction + tools block (exact encoding_qwen4.py order)
        ids += [im_s] + self.encode_plain(f"system\nReasoning effort is set to {eff}.")
        if tools_ids:
            ids += self.encode_plain("\n\n") + tools_ids
        ids += [im_e] + nl

        for m in messages:
            role = m.get("role", "user")
            if role == "developer":
                role = "system"
            content = m.get("content", "")
            if role == "tool":
                # Qwen4 native tool result turn (no legacy <tool_response> wrapper!)
                ids += [im_s] + self.encode_plain("tool\n")
                ids += encode_content(content)
                ids += nl + [im_e] + nl
                continue
            if role == "assistant":
                ids += [im_s] + self.encode_plain("assistant\n")
                reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
                if isinstance(reasoning, list):
                    reasoning = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in reasoning)
                reasoning_str = str(reasoning).strip()
                ids += [think_s]
                if reasoning_str:
                    ids += self.encode_plain(reasoning_str)
                ids += [think_e]
                ids += encode_content(content, strip_outer=True)
                for tc in m.get("tool_calls") or []:
                    ids += encode_xml_tool_call(tc)
                ids += [im_e] + nl
                continue
            ids += [im_s] + self.encode_plain(f"{role}\n")
            ids += encode_content(content)
            ids += [im_e] + nl

        # Generation prompt: tight <think></think> when off, <think> when thinking enabled (zero padding newlines!)
        ids += [im_s] + self.encode_plain("assistant\n") + [think_s]
        if eff == "off":
            ids += [think_e]
        return ids

    def decode_token(self, tid: int, pending_bytes: bytearray) -> str:
        t = self.id2tok.get(tid, "")
        if t in self.specials:
            return t
        for ch in t:
            b = self.u2b.get(ch)
            if b is not None:
                pending_bytes.append(b)
        try:
            text = pending_bytes.decode("utf-8")
            pending_bytes.clear()
            return text
        except UnicodeDecodeError:
            return ""


# -----------------------------------------------------------------------------
# Native CUDA qwen4_worker.exe Process Bridge
# -----------------------------------------------------------------------------
class ImageError(Exception):
    """An image in the request cannot be used. Sent to the client as HTTP 400."""


class Qwen4WorkerBridge:
    def __init__(self, worker_exe: str, model_dir: str, max_ctx: int):
        self.lock = threading.Lock()
        self.args = (worker_exe, model_dir, max_ctx)
        self.max_ctx = max_ctx
        self._launch()

    def ensure_alive(self):
        """Respawn the worker if it died (caller holds self.lock). Logs the exit code for diagnosis."""
        rc = self.proc.poll()
        if rc is not None:
            print(f"[SERVE] worker died (exit code {rc} / 0x{rc & 0xFFFFFFFF:08X}); respawning", flush=True)
            self._launch()

    def _launch(self):
        worker_exe, model_dir, max_ctx = self.args
        self.ready = False
        print(f"[SERVE] Launching {worker_exe} ({model_dir}, ctx={max_ctx}) ...", flush=True)
        self.proc = subprocess.Popen(
            [worker_exe, model_dir, str(max_ctx)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        for line in self.proc.stdout:
            line = line.strip()
            if line == "READY":
                self.ready = True
                print("[SERVE] Qwen4-35B-A3B EXL3 worker READY on RTX 5070 Ti!", flush=True)
                break
            elif line:
                print(line, flush=True)
        if not self.ready:
            raise RuntimeError("qwen4_worker.exe exited before READY")

    def clear_images(self):
        """Drop images the worker already holds for a request that will not be sent."""
        with self.lock:
            self.ensure_alive()
            self.proc.stdin.write("IMG_CLEAR\n")
            self.proc.stdin.flush()
            for line in self.proc.stdout:
                if line.startswith("IMG_OK"):
                    break

    def encode_image_url(self, url: str) -> int:
        if Image is None:
            raise ImageError("image input needs pillow on the server: pip install pillow")
        try:
            if url.startswith("data:"):
                b64 = url.split(",", 1)[1]
                img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            elif os.path.exists(url):
                img = Image.open(url).convert("RGB")
            else:
                raise ImageError("image not found; use a data: URL or a path to an existing file")
            # Resize to multiple of 32 (max side EMBER_IMG_MAX, default 896 -> ~28x17 patches; 384 lost too much detail for screenshot checks)
            w, h = img.size
            img_max = float(os.environ.get("EMBER_IMG_MAX", "896"))
            scale = min(img_max / max(w, h), 1.0)
            nw = max(32, (int(w * scale + 16) // 32) * 32)
            nh = max(32, (int(h * scale + 16) // 32) * 32)
            img = img.resize((nw, nh), Image.BICUBIC)
            # Normalize with mean/std 0.5 (preprocessor_config.json): v/127.5 - 1, planar CHW float32.
            lut = [v / 127.5 - 1.0 for v in range(256)]
            import array as _array
            buf = _array.array("f")
            for ch in img.split():
                buf.extend(map(lut.__getitem__, ch.tobytes()))
            tmp_path = os.path.join(tempfile.gettempdir(), f"ember_vis_{uuid.uuid4().hex[:8]}.bin")
            with open(tmp_path, "wb") as f:
                buf.tofile(f)
            try:
                with self.lock:
                    self.ensure_alive()
                    self.proc.stdin.write(f"IMG_RGB {nh} {nw} {tmp_path}\n")
                    self.proc.stdin.flush()
                    for line in self.proc.stdout:
                        line = line.strip()
                        if line.startswith("IMG_OK "):
                            return int(line.split()[1])
                        if line == "IMG_ERR":
                            raise ImageError("the worker could not encode the image")
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        except ImageError:
            raise
        except Exception as e:
            print(f"[VISION] {e}", flush=True)
            raise ImageError("could not read the image; it may be damaged or in an unsupported format") from e
        raise ImageError("the worker stopped while encoding the image")

    def generate_stream(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float = 0.7,
        top_p: float = 0.90,
        top_k: int = 20,
        repetition_penalty: float = 1.05,
        presence_penalty: float = 0.4,
        client_gone=None,
    ):
        n_prompt = len(prompt_ids)
        with self.lock:
            self.ensure_alive()
            cmd = (
                f"GENX {max_tokens} {temperature:.4f} {top_p:.4f} {top_k} "
                f"{repetition_penalty:.4f} {presence_penalty:.4f} "
                + " ".join(str(i) for i in prompt_ids)
                + "\n"
            )
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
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
                            print(f"[LIVE] {n_tok} tokens | {(n_tok - n_last) / (now - t_last):.1f} tok/s now | "
                                  f"{n_tok / (now - t_start):.1f} tok/s avg | {now - t_start:.0f}s", flush=True)
                            t_last, n_last = now, n_tok
                        yield int(line[2:])
                    elif line.startswith("DONE"):
                        done_seen = True
                        parts = line.split()
                        tps = float(parts[2]) if len(parts) >= 3 else 0.0
                        extra = " ".join(parts[3:]).strip("()")   # rounds=N avg_acc=X (spec-decode health)
                        print(f"[GEN] {parts[1]} tokens @ {tps:.1f} tok/s (prompt={n_prompt}) {extra}", flush=True)
                        break
            finally:
                # CRITICAL: if client disconnected mid-stream, drain stdout until DONE so next request never desyncs!
                if not done_seen:
                    try:
                        self.proc.stdin.write("CANCEL\n")
                        self.proc.stdin.flush()
                    except OSError:
                        pass  # worker died; the drain below ends at once
                    for line in self.proc.stdout:
                        if line.strip().startswith("DONE"):
                            break


# Thinking budgets per requested effort (tokens of <think> before we force </think>).
# Qwen4's template only knows off/low/high/xhigh; "medium" = high prompt + a tighter budget.
THINK_BUDGET = {"minimal": 2048, "low": 8192, "medium": 32768, "high": 65536}  # xhigh: no cap
# Soft landing injected before </think> when the budget runs out (Qwen-recommended pattern).
THINK_WRAP = "\n\nI've thought this through enough; time to act on the plan directly now.\n"


def budgeted_stream(worker, tok, prompt_ids, max_tokens, think_budget, thinking_on, *samp):
    """Generate with a cap on thinking. Runs the worker in phases; if thinking is still open when
    the budget is spent, appends </think> and continues (prefix cache makes the resume cheap).
    Yields token ids, including the injected </think> so callers switch out of reasoning."""
    think_e = tok.specials.get("</think>", 248069)
    ids = list(prompt_ids)
    in_think = thinking_on
    n_think = 0
    remaining = max_tokens
    while remaining > 0:
        chunk = min(remaining, think_budget - n_think) if (in_think and think_budget) else remaining
        if chunk <= 0:
            print(f"[THINK-BUDGET] {n_think} thinking tokens >= {think_budget}; wrapping up + </think>", flush=True)
            wrap = tok.encode_plain(THINK_WRAP) + [think_e]
            ids.extend(wrap)
            in_think = False
            remaining -= len(wrap)
            yield from wrap
            continue
        got = 0
        for tid in worker.generate_stream(ids, chunk, *samp):
            got += 1
            ids.append(tid)
            if tid == think_e:
                in_think = False
            elif in_think:
                n_think += 1
            yield tid
        remaining -= got
        if got < chunk:   # EOS / loop guard / ctx end -> genuinely finished
            return


_XML_FN_RE =re.compile(r"<function=([^>\r\n]+)>\r?\n?([\s\S]*?)(?:</function>|$)")
_XML_PARAM_OPEN_RE = re.compile(r"<parameter=([^>\r\n]+)>")


def _scan_xml_params(fn_body: str) -> list[tuple[str, str]]:
    """Tolerant <parameter=k>v</parameter> scanner.

    Accepts inline values (<parameter=path>F:/x</parameter>), a missing newline before
    </parameter>, and a missing </parameter> (value ends at the next <parameter= or the end).
    Strips exactly one leading and one trailing newline, like the reference qwen3_coder parser.
    """
    out: list[tuple[str, str]] = []
    opens = list(_XML_PARAM_OPEN_RE.finditer(fn_body))
    for i, om in enumerate(opens):
        start = om.end()
        if i + 1 < len(opens) and opens[i + 1].start() < start:
            continue
        nxt = opens[i + 1].start() if i + 1 < len(opens) else len(fn_body)
        close = fn_body.find("</parameter>", start, nxt)
        end = close if close >= 0 else nxt
        val = fn_body[start:end]
        if val.startswith("\n"):
            val = val[1:]
        if val.endswith("\n"):
            val = val[:-1]
        out.append((om.group(1).strip(), val))
    return out


def _tool_param_schemas(fn_name: str, tools: list | None) -> dict:
    for t in tools or []:
        if not isinstance(t, dict):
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


def _parse_tool_call_body(body: str, tools: list | None = None) -> dict | None:
    body = body.replace("\r\n", "\n").strip()
    # 1. Official Qwen4 XML tool-call format: <function=name>\n<parameter=k>\nv\n</parameter>\n</function>
    m = _XML_FN_RE.search(body)
    if m:
        name = m.group(1).strip()
        fn_body = m.group(2)
        schemas = _tool_param_schemas(name, tools)
        args = {}
        for k, v in _scan_xml_params(fn_body):
            args[k] = _decode_param_val(v, schemas.get(k))
        return {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}
    # 2. JSON fallback: {"name": "...", "arguments": {...}}
    try:
        jstart = body.find("{")
        if jstart >= 0:
            obj, _ = json.JSONDecoder(strict=False).raw_decode(body[jstart:])
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, dict) and list(args.keys()) == ["arguments"] and isinstance(args["arguments"], str):
                    try:
                        args = json.loads(args["arguments"])
                    except Exception:
                        pass
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                return {"name": str(obj["name"]), "arguments": args}
    except Exception:
        pass
    return None


# Context kept free: the worker stops when a full 8-token round no longer fits.
CTX_RESERVE = 16


def _finish_reason(n_comp: int, max_tokens: int, has_tool_calls: bool) -> str:
    """Hitting the limit wins over tool calls: a call that was cut off may have incomplete arguments."""
    if n_comp >= max_tokens:
        return "length"
    return "tool_calls" if has_tool_calls else "stop"


# -----------------------------------------------------------------------------
# OpenAI-Compatible HTTP Server (/health, /v1/models, /v1/chat/completions)
# -----------------------------------------------------------------------------
def make_handler(tok: Qwen4BpeTokenizer, worker: Qwen4WorkerBridge, model_id: str):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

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
            raw = payload_str.encode("utf-8")
            # Proper HTTP/1.1 Transfer-Encoding: chunked framing (fixes Node/undici/Pi disconnects!)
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
                        {"id": "qwen4-35b-a3b-exl3", "object": "model", "owned_by": "ember"},
                        {"id": "ember-v6-inkblot40", "object": "model", "owned_by": "ember"},
                    ],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen)
            req = json.loads(raw.decode("utf-8"))

            messages = req.get("messages", [])
            tools = req.get("tools") or None
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 16384)
            stream = bool(req.get("stream", False))
            reasoning_effort = req.get("reasoning_effort")
            enable_thinking = req.get("enable_thinking")
            if reasoning_effort is not None:
                thinking_on = str(reasoning_effort).lower() not in ("off", "none")
            else:
                thinking_on = bool(enable_thinking)
            temperature = float(req.get("temperature", 1.0 if thinking_on else 0.7))
            top_p = float(req.get("top_p", 0.95 if thinking_on else 0.80))
            top_k = int(req.get("top_k", 20))
            # Penalties default OFF: in code/tool-call output they penalize the right token
            # (THREE, ., 0x, identifiers recur constantly) and corrupt identifiers/hex literals.
            rep_pen = float(req.get("repetition_penalty", req.get("repeat_penalty", 1.0)))
            pres_pen = float(req.get("presence_penalty", 0.0))
            think_budget = THINK_BUDGET.get(str(reasoning_effort).lower(), 0) if thinking_on else 0
            if "thinking_budget" in req:
                think_budget = int(req["thinking_budget"] or 0)
            print(f"[REQ] max_tokens={max_tokens} temp={temperature} top_p={top_p} top_k={top_k} "
                  f"rep={rep_pen} pres={pres_pen} effort={reasoning_effort} think_budget={think_budget or 'none'} "
                  f"tools={len(tools or [])}", flush=True)

            try:
                prompt_ids = tok.encode_chat(
                    messages,
                    enable_thinking=enable_thinking,
                    worker=worker,
                    tools=tools,
                    reasoning_effort=reasoning_effort,
                )
            except ImageError as e:
                print(f"[VISION] {e}", flush=True)
                worker.clear_images()
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            room = worker.max_ctx - len(prompt_ids) - CTX_RESERVE
            if room < 1:
                if tok.specials.get("<|image_pad|>", 248056) in prompt_ids:
                    worker.clear_images()
                self._send_json(400, {"error": {
                    "message": f"The prompt has {len(prompt_ids)} tokens and does not fit in the {worker.max_ctx} token context.",
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }})
                return
            max_tokens = min(max_tokens, room)  # so running out of context also counts as "length"

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                pending = bytearray()
                in_think = thinking_on
                in_tc = False
                tc_buf = ""
                tc_count = 0
                n_comp = 0
                include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
                try:
                    # Send initial role chunk per OpenAI SSE spec
                    init_chunk = {
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                    self._write_sse_chunk(f"data: {json.dumps(init_chunk)}\n\n")

                    for tid in budgeted_stream(worker, tok, prompt_ids, max_tokens, think_budget, thinking_on, temperature, top_p, top_k, rep_pen, pres_pen, self._client_gone):
                        n_comp += 1
                        piece = tok.decode_token(tid, pending)
                        if not piece:
                            continue
                        if piece == "<think>":
                            in_think = True
                            continue
                        if piece == "</think>":
                            in_think = False
                            continue
                        if piece == "<tool_call>":
                            in_tc = True
                            tc_buf = ""
                            continue
                        if piece == "</tool_call>":
                            in_tc = False
                            parsed = _parse_tool_call_body(tc_buf, tools)
                            if parsed:
                                print(f"[TC] {parsed['name']} ({len(parsed['arguments'])} chars)", flush=True)
                                tc_id = f"call_{uuid.uuid4().hex[:10]}"
                                tc_chunk = {
                                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"tool_calls": [{
                                            "index": tc_count,
                                            "id": tc_id,
                                            "type": "function",
                                            "function": parsed,
                                        }]},
                                        "finish_reason": None,
                                    }],
                                }
                                tc_count += 1
                                self._write_sse_chunk(f"data: {json.dumps(tc_chunk)}\n\n")
                            else:
                                print(f"[TC] PARSE_FAIL len={len(tc_buf)} head={tc_buf[:120]!r} tail={tc_buf[-120:]!r}", flush=True)
                            tc_buf = ""
                            continue
                        if in_tc:
                            tc_buf += piece
                            if (n_comp & 127) == 0:
                                self._write_sse_chunk(": keep-alive\n\n")
                            continue
                        delta = {"reasoning_content": piece} if in_think else {"content": piece}
                        chunk = {
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        self._write_sse_chunk(f"data: {json.dumps(chunk)}\n\n")

                    if in_tc and tc_buf:
                        parsed = _parse_tool_call_body(tc_buf, tools)
                        if parsed:
                            print(f"[TC] (eof) {parsed['name']} ({len(parsed['arguments'])} chars)", flush=True)
                            tc_id = f"call_{uuid.uuid4().hex[:10]}"
                            tc_chunk = {
                                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"tool_calls": [{
                                        "index": tc_count,
                                        "id": tc_id,
                                        "type": "function",
                                        "function": parsed,
                                    }]},
                                    "finish_reason": None,
                                }],
                            }
                            tc_count += 1
                            self._write_sse_chunk(f"data: {json.dumps(tc_chunk)}\n\n")
                        else:
                            print(f"[TC] UNCLOSED len={len(tc_buf)} head={tc_buf[:120]!r} tail={tc_buf[-120:]!r}", flush=True)

                    done_chunk = {
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": _finish_reason(n_comp, max_tokens, tc_count > 0)}],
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
            else:
                pending = bytearray()
                content_parts, think_parts, tool_calls = [], [], []
                in_think = thinking_on
                in_tc = False
                tc_buf = ""
                n_comp = 0
                for tid in budgeted_stream(worker, tok, prompt_ids, max_tokens, think_budget, thinking_on, temperature, top_p, top_k, rep_pen, pres_pen, self._client_gone):
                    n_comp += 1
                    piece = tok.decode_token(tid, pending)
                    if not piece:
                        continue
                    if piece == "<think>":
                        in_think = True
                        continue
                    if piece == "</think>":
                        in_think = False
                        continue
                    if piece == "<tool_call>":
                        in_tc = True
                        tc_buf = ""
                        continue
                    if piece == "</tool_call>":
                        in_tc = False
                        parsed = _parse_tool_call_body(tc_buf, tools)
                        tc_buf = ""
                        if parsed:
                            tool_calls.append({
                                "id": f"call_{uuid.uuid4().hex[:10]}",
                                "type": "function",
                                "function": parsed,
                            })
                        continue
                    if in_tc:
                        tc_buf += piece
                        continue
                    (think_parts if in_think else content_parts).append(piece)

                msg: dict = {"role": "assistant", "content": "".join(content_parts) or None}
                if think_parts:
                    msg["reasoning_content"] = "".join(think_parts)
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": msg, "finish_reason": _finish_reason(n_comp, max_tokens, bool(tool_calls))}],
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


def _default_worker():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "qwen4_worker.exe"),
        os.path.join(here, "build", "qwen4_worker.exe"),
    ):
        if os.path.exists(cand):
            return cand
    return os.path.join(here, "qwen4_worker.exe")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "Ember-4-35B-A3B"))
    ap.add_argument("--worker", default=_default_worker())
    ap.add_argument("--max-context", type=int, default=131072)
    ap.add_argument("--port", type=int, default=19124)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--model-id", default="ember-4-35b-a3b")
    args = ap.parse_args()

    if Image is None:
        print("[SERVE] Image input is off: pip install pillow", flush=True)
    tok = Qwen4BpeTokenizer(os.path.join(args.model, "tokenizer.json"))
    worker = Qwen4WorkerBridge(args.worker, args.model, args.max_context)
    srv = ThreadedHTTPServer((args.bind, args.port), make_handler(tok, worker, args.model_id))
    print(f"[SERVE] Ember Qwen4-35B-A3B OpenAI server listening on http://{args.bind}:{args.port}/v1", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if worker.proc.poll() is None:
            worker.proc.terminate()


if __name__ == "__main__":
    main()
