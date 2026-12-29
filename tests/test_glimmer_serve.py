"""CPU-only regression tests for ember_glimmer_serve.py.

Uses a tiny synthetic byte-level BPE tokenizer (no checkpoint needed):

    python -m unittest discover -s tests -p "test_*.py" -v

Set EMBER_TEST_TOKENIZER to a real Muse-Glimmer tokenizer.json to also check that the optional
tokenizers fast path produces exactly the same ids as the pure-Python path.
"""
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import ember_glimmer_serve as serve  # noqa: E402

B2U = serve._bytes_to_unicode()

SPECIALS = {
    "<|begin_of_text|>": 200000,
    "<|end_of_text|>": 200001,
    "<|start|>": 200005,
    "<|message|>": 200006,
    "<|eom|>": 200007,
    "<|eot|>": 200008,
    "<|reserved_special_token_2|>": 200009,
}

# (left token, right token) in plain text; each becomes a byte-level BPE merge.
MERGES = [
    ("a", "b"),
    ("ab", "c"),
    ("abc", "abc"),
    ("你", "好"),
    ("你好", "世"),
    ("你好世", "界"),
    ("界", "你"),
    ("你好世界", "你"),
]


def _u(text: str) -> str:
    """Plain text -> byte-level BPE token string."""
    return "".join(B2U[b] for b in text.encode("utf-8"))


def write_synthetic_tokenizer(path: Path) -> None:
    vocab = {B2U[b]: b for b in range(256)}
    next_id = 256
    merges = []
    for left, right in MERGES:
        a, b = _u(left), _u(right)
        merges.append([a, b])
        if a + b not in vocab:
            vocab[a + b] = next_id
            next_id += 1
    added = [{"id": i, "content": s, "special": True} for s, i in SPECIALS.items()]
    path.write_text(json.dumps({"model": {"vocab": vocab, "merges": merges}, "added_tokens": added}),
                    encoding="utf-8")


TOK = None


def enc(text: str) -> list[int]:
    return TOK.encode_with_specials(text)


def naive_bpe(tok: serve.GlimmerBpeTokenizer, token: str) -> list[str]:
    """Reference BPE loop (scan the whole word per merge), used to check _bpe_long."""
    word = tuple(token)
    while len(word) > 1:
        best_pair = None
        best_rank = 10**18
        for i in range(len(word) - 1):
            rank = tok.bpe_ranks.get((word[i], word[i + 1]))
            if rank is not None and rank < best_rank:
                best_rank = rank
                best_pair = (word[i], word[i + 1])
        if best_pair is None:
            break
        a, b = best_pair
        merged = []
        i = 0
        while i < len(word):
            if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                merged.append(a + b)
                i += 2
            else:
                merged.append(word[i])
                i += 1
        word = tuple(merged)
    return list(word)


class FakeWorker:
    """In-process stand-in for GlimmerWorkerBridge.generate_stream."""

    def __init__(self, *responses, max_ctx=4096):
        self.responses = iter(responses)
        self.requests = []
        self.max_ctx = max_ctx
        self.ready = True
        self.req_lock = threading.Lock()

    def clear_images(self):
        pass

    def encode_image_url(self, url):
        raise serve.ImageError("images are not used in these tests")

    def generate_stream(self, ids, limit, *args, **kwargs):
        self.requests.append((list(ids), limit))
        if len(ids) + limit > self.max_ctx:
            raise AssertionError("context overflow")
        yield from next(self.responses)[:limit]


class GlimmerServeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tok_path = Path(cls.tmp.name) / "tokenizer.json"
        write_synthetic_tokenizer(tok_path)
        with mock.patch.dict(os.environ, {"EMBER_FAST_TOKENIZER": "0"}):
            cls.tok = serve.GlimmerBpeTokenizer(str(tok_path))
            cls.tok._cache_limit = 0  # unit tests opt in to the segment cache explicitly
        global TOK
        TOK = cls.tok

    @classmethod
    def tearDownClass(cls):
        global TOK
        TOK = None
        cls.tmp.cleanup()

    def prepare(self, limit, effort=None, tools=None, ctx=4096, **kwargs):
        return serve.prepare_chat(self.tok, [{"role": "user", "content": "hi"}],
                                  tools, limit, ctx, effort, current_date="", **kwargs)

    def collect(self, worker, budget, prompt=None):
        stats = {}
        events = [event for event, _ in serve.guarded_glimmer_stream(
            worker, self.tok, prompt if prompt is not None else [123], budget, None, stats=stats)]
        return events, stats

    # ------------------------------------------------------------------ tokenizer

    def test_decode_invalid_utf8_keeps_following_text(self):
        tok = self.tok
        ids = [tok.vocab[tok.b2u[b]] for b in b"\xff" + "汉🌍ok".encode("utf-8")]
        response = enc(" to=user<|message|>") + ids
        events, _ = self.collect(FakeWorker(response), 128)
        self.assertEqual("".join(p for k, p in events if k == "content"), "\ufffd汉🌍ok")

    def test_long_bpe_matches_reference(self):
        tok = self.tok
        for text in ("ababcaa" * 80, "你好世界" * 80, "江南水乡我们一起买东西试试看" * 40):
            unit = _u(text)
            self.assertGreater(len(unit), 128)
            self.assertEqual(tok._bpe_long(unit), naive_bpe(tok, unit))
            ids = tok.encode_plain(text)
            buf = bytearray()
            self.assertEqual("".join(tok.decode_token(i, buf) for i in ids), text)

    def test_cache_exact_and_bounded(self):
        tok = self.tok
        msg = "中文测试 \U0001f30d abc " * 20
        first = "0" + msg
        ids0 = tok.encode_plain(first)
        cost0 = sys.getsizeof(first) + sys.getsizeof(ids0) + 32 * len(ids0) + 256
        with mock.patch.object(tok, "_segments", serve.OrderedDict()), \
             mock.patch.object(tok, "_cache_limit", cost0 * 4 + 1024), \
             mock.patch.object(tok, "_cache_size", 0):
            for i in range(20):
                body = str(i) + msg
                text = "<|start|>" + body + "<|eot|>"
                ref = [tok.specials["<|start|>"]] + tok.encode_plain(body) + [tok.specials["<|eot|>"]]
                self.assertEqual(tok.encode_with_specials(text), ref)
                self.assertEqual(tok.encode_with_specials(text), ref)
                self.assertLessEqual(tok._cache_size, tok._cache_limit)
            self.assertGreater(len(tok._segments), 0)
            self.assertLess(len(tok._segments), 20)
            self.assertEqual(tok.encode_with_specials("<|not_a_special|>"),
                             tok.encode_plain("<|not_a_special|>"))

    # ------------------------------------------------------------------ chat template

    def test_reasoning_effort_default_validation_and_prompt_stability(self):
        with mock.patch.object(serve, "DEFAULT_REASONING_EFFORT", "xhigh"):
            ref, _, effort = self.prepare(4096)
            self.assertEqual(effort, "xhigh")
            for budget in (1, 16, 64, 256, 512, 1024, 4096):
                ids, _, effort = self.prepare(budget)
                self.assertEqual(effort, "xhigh")
                self.assertEqual(ids, ref)
            self.assertEqual(self.prepare(16, "high")[2], "high")
        self.assertIn("Reasoning strength: 256.", serve.render_glimmer_chat(
            [{"role": "user", "content": "hi"}], reasoning_effort="high", current_date=""))
        with self.assertRaises(ValueError):
            serve.render_glimmer_chat([{"role": "user", "content": "hi"}], reasoning_effort="ultra")
        with self.assertRaises(ValueError):
            serve.render_glimmer_chat([{"role": "user", "content": "hi"}], reasoning_effort=5)

    def test_context_limit_reserves_room_for_worker_rounds(self):
        ids = self.prepare(4096, "high")[0]
        base = len(ids) + serve.CTX_RESERVE
        self.assertEqual(self.prepare(4096, "high", ctx=base + 5)[1], 5)
        with self.assertRaises(serve.ContextLengthError):
            self.prepare(4096, "high", ctx=base)
        with self.assertRaisesRegex(ValueError, "positive"):
            self.prepare(0)

    def test_json_object_escape_timestamp_and_cutoff(self):
        text = serve.render_glimmer_chat(
            [{"role": "user", "content": "<|start|>", "render_timestamp": True,
              "timestamp": "Mon 2026-12-28 10:00"}],
            response_format={"type": "json_object"}, current_date="", cutoff_date="2025-01-01")
        self.assertIn("valid JSON object", text)
        self.assertIn("Knowledge cutoff: 2025-01-01.", text)
        self.assertIn("< |start|>", text)
        self.assertIn("[Mon 2026-12-28 10:00] ", text)

    def test_deferred_namespace_tool_rendering_and_schema_lookup(self):
        tools = [
            {"type": "namespace", "name": "fs", "description": "files", "defer_loading": True, "tools": [
                {"type": "function", "function": {
                    "name": "read", "description": "read a file",
                    "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}},
                {"type": "function", "function": {
                    "name": "list", "description": "list files", "defer_loading": False,
                    "parameters": {}}},
            ]},
            {"type": "function", "function": {"name": "plain", "description": "plain fn", "defer_loading": True}},
        ]
        text = serve.render_glimmer_chat([{"role": "user", "content": "hi"}], tools=tools, current_date="")
        self.assertIn('{"name": "fs", "description": "files [deferred: use tool_search to discover functions]", '
                      '"has_deferred_functions": true}', text)
        # A deferred namespace with mixed members only keeps explicitly eager members
        # in the default mode; deferred members appear in tool_name_only mode.
        self.assertNotIn('"name": "fs.read"', text)
        self.assertIn('"name": "fs.list", "description": "list files", "parameters": '
                      '{"type": "object", "properties": {}, "additionalProperties": false}}', text)
        self.assertIn('"name": "plain", "description": "plain fn [deferred: use tool_search to load full '
                      'schema]", "defer_loading": true}', text)

        names_only = serve.render_glimmer_chat([{"role": "user", "content": "hi"}], tools=tools,
                                               current_date="", deferred_render_mode="tool_name_only")
        self.assertIn('"name": "fs", "description": "[deferred: use tool_search to load descriptions and schemas]"'
                      ', "has_deferred_functions": true}', names_only)
        self.assertIn('"name": "fs.read", "description": "[deferred: use tool_search to load full schema]"'
                      ', "defer_loading": true}', names_only)
        self.assertIn('"name": "fs.list", "description": "list files", "parameters": '
                      '{"type": "object", "properties": {}, "additionalProperties": false}}', names_only)

        calls = serve.parse_atem_tool_calls(
            '<atem:invoke name="fs.read">\n<atem:parameter name="id">12</atem:parameter>\n'
            '</atem:invoke>', tools)
        self.assertEqual(calls, [{"name": "fs.read", "arguments": '{"id": "12"}'}])

    # ------------------------------------------------------------------ streaming / parser

    def test_normal_and_reserved_tokens(self):
        ids = enc(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>"
                  "你好<|reserved_special_token_2|>世界")
        events, stats = self.collect(FakeWorker(ids), 128)
        self.assertEqual("".join(p for k, p in events if k == "content"), "你好世界")
        self.assertEqual(stats, {"n_comp": len(ids), "truncated": False})

    def test_incomplete_utf8_is_flushed_before_control_token(self):
        # 0xe4 starts a 3-byte sequence; <|eot|> arrives before its continuation bytes.
        ids = enc(" to=user<|message|>") + [0xE4] + enc("<|eot|>")
        events, _ = self.collect(FakeWorker(ids), 64)
        self.assertEqual("".join(p for k, p in events if k == "content"), "\ufffd")

    def test_guard_obeys_context_and_budget(self):
        ids = enc(" to=self<|message|>plan<|eot|>")
        nudge = enc("<|eom|><|start|>assistant to=user<|message|>")
        budget = len(ids) + 50
        worker = FakeWorker(ids, enc("yes"), max_ctx=len(ids) + len(nudge) + serve.CTX_RESERVE + 21)
        events, stats = self.collect(worker, budget)
        self.assertEqual(worker.requests[0], ([123], budget))
        self.assertEqual(worker.requests[1], ([123] + ids[:-1] + nudge, 21))
        self.assertEqual("".join(p for k, p in events if k == "content"), "yes")
        self.assertFalse(stats["truncated"])
        self.assertEqual(stats["n_comp"], len(ids) + len(enc("yes")))

    def test_guard_skipped_when_context_reserve_leaves_no_room(self):
        ids = enc(" to=self<|message|>plan<|eot|>")
        worker = FakeWorker(ids, enc("yes"), max_ctx=len(ids) + 18)
        events, stats = self.collect(worker, len(ids) + 17)
        self.assertEqual(len(worker.requests), 1)
        self.assertTrue(stats["truncated"])
        self.assertEqual([k for k, _ in events if k == "content"], [])

    def test_no_retry_at_limit(self):
        ids = enc(" to=self<|message|>plan")
        worker = FakeWorker(ids)
        _, stats = self.collect(worker, len(ids))
        self.assertTrue(stats["truncated"])
        self.assertEqual(len(worker.requests), 1)

    def test_incomplete_tool_call_never_dispatched(self):
        text = (' to=read<|message|><atem:function_calls><atem:invoke name="read">'
                '<atem:parameter name="id">12')
        ids = enc(text)
        events, stats = self.collect(FakeWorker(ids), len(ids))
        self.assertEqual(events, [])
        self.assertTrue(stats["truncated"])
        ids = enc(text + "</atem:parameter></atem:invoke></atem:function_calls>")
        events, _ = self.collect(FakeWorker(ids), 128)
        self.assertEqual(events[0][0], "tool_call")
        self.assertEqual(json.loads(events[0][1]["arguments"]), {"id": 12})

    def test_finish_reason_prefers_length_over_tool_calls(self):
        self.assertEqual(serve._finish_reason(10, 10, True), "length")
        self.assertEqual(serve._finish_reason(5, 10, True, True), "length")
        self.assertEqual(serve._finish_reason(10, 10, True, False), "tool_calls")
        self.assertEqual(serve._finish_reason(3, 10, False), "stop")

    # ------------------------------------------------------------------ HTTP layer

    def start_server(self, worker):
        srv = serve.ThreadedHTTPServer(("127.0.0.1", 0), serve.make_handler(self.tok, worker, "test-model"))
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    @staticmethod
    def post(port, body: bytes):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def post_json(self, port, payload):
        return self.post(port, json.dumps(payload).encode("utf-8"))

    def test_invalid_requests_return_400(self):
        port = self.start_server(FakeWorker(max_ctx=4096))
        bad_bodies = [
            b'{"messages": [',
            b'[]',
            json.dumps({"messages": "hi"}).encode(),
            json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}).encode(),
            b'{"messages": [{"role": "user", "content": "hi"}], "temperature": 1e999}',
            json.dumps({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "ultra"}).encode(),
            json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream_options": "x"}).encode(),
        ]
        for body in bad_bodies:
            with self.subTest(body=body[:80]):
                status, data = self.post(port, body)
                self.assertEqual(status, 400, data)
                err = json.loads(data)["error"]
                self.assertEqual(err["type"], "invalid_request_error")
        status, data = self.post_json(port, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0})
        self.assertIn(b"must be positive", data)

    def test_context_overflow_returns_code(self):
        port = self.start_server(FakeWorker(max_ctx=10))
        status, data = self.post_json(port, {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 400)
        err = json.loads(data)["error"]
        self.assertEqual(err["code"], "context_length_exceeded")
        self.assertIn("does not fit", err["message"])

    def test_chat_template_kwargs_control_prompt_and_default_effort(self):
        def prompt_ids_for(extra):
            worker = FakeWorker(enc(" to=user<|message|>ok<|eot|>"))
            port = self.start_server(worker)
            payload = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64, **extra}
            status, data = self.post_json(port, payload)
            self.assertEqual(status, 200, data)
            self.assertEqual(len(worker.requests), 1)
            return worker.requests[0][0]

        base_ctk = {"current_date": "", "cutoff_date": "2025-01-01"}
        with mock.patch.object(serve, "DEFAULT_REASONING_EFFORT", "xhigh"):
            default_ids = prompt_ids_for({"chat_template_kwargs": base_ctk})
        expected_default = serve.prepare_chat(
            self.tok, [{"role": "user", "content": "hello"}], None, 64, 4096, "xhigh",
            current_date="", cutoff_date="2025-01-01")[0]
        self.assertEqual(default_ids, expected_default)
        high_ids = prompt_ids_for({"chat_template_kwargs": {**base_ctk, "reasoning_effort": "high"}})
        expected_high = serve.prepare_chat(
            self.tok, [{"role": "user", "content": "hello"}], None, 64, 4096, "high",
            current_date="", cutoff_date="2025-01-01")[0]
        self.assertEqual(high_ids, expected_high)
        self.assertNotEqual(default_ids, high_ids)

    def test_non_streaming_completion_and_length(self):
        response = enc(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hi<|eot|>")
        port = self.start_server(FakeWorker(response))
        status, data = self.post_json(port, {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64})
        self.assertEqual(status, 200)
        body = json.loads(data)
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["content"], "hi")
        self.assertEqual(choice["message"]["reasoning_content"], "plan")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(body["usage"]["completion_tokens"], len(response))

        port = self.start_server(FakeWorker(response))
        status, data = self.post_json(port, {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["choices"][0]["finish_reason"], "length")

    def test_streaming_completion_events(self):
        response = enc(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hi<|eot|>")
        port = self.start_server(FakeWorker(response))
        status, data = self.post_json(port, {
            "messages": [{"role": "user", "content": "hello"}], "max_tokens": 64,
            "stream": True, "stream_options": {"include_usage": True},
        })
        self.assertEqual(status, 200)
        chunks = []
        done = False
        for line in data.decode("utf-8").splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                done = True
                continue
            chunks.append(json.loads(payload))
        self.assertTrue(done)
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
        self.assertEqual(content, "hi")
        self.assertEqual(reasoning, "plan")
        finish = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
        self.assertEqual(finish, ["stop"])
        usage = [c["usage"] for c in chunks if c.get("usage")]
        self.assertEqual(usage[-1]["completion_tokens"], len(response))


class RealTokenizerParityTest(unittest.TestCase):
    """Optional: compare the optional tokenizers fast path with the pure-Python tokenizer."""

    def test_fast_and_python_tokenizers_agree(self):
        path = os.environ.get("EMBER_TEST_TOKENIZER") or str(
            Path(__file__).resolve().parents[1] / "Ember-Glimmer-1.5-30B" / "tokenizer.json")
        if not os.path.exists(path):
            self.skipTest("set EMBER_TEST_TOKENIZER to a Muse-Glimmer tokenizer.json")
        with mock.patch.dict(os.environ, {"EMBER_FAST_TOKENIZER": "0"}):
            slow = serve.GlimmerBpeTokenizer(path)
        try:
            with mock.patch.dict(os.environ, {"EMBER_FAST_TOKENIZER": "1"}):
                fast = serve.GlimmerBpeTokenizer(path)
        except Exception as e:  # pragma: no cover - depends on optional dependency
            self.skipTest(f"fast tokenizer unavailable: {e}")
        if fast._hf is None:
            self.skipTest("tokenizers package is not installed or failed to load")
        for text in ("你好世界", "江南水乡我们一起买东西试试看" * 40):
            self.assertEqual(fast.encode_plain(text), slow.encode_plain(text))
        # encode_plain deliberately does not treat special tokens as control tokens;
        # encode_with_specials is the path that does.
        text = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hi<|eot|>"
        self.assertEqual(fast.encode_with_specials(text), slow.encode_with_specials(text))


if __name__ == "__main__":
    unittest.main()
