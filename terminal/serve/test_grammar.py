"""Grammar-constrained response_format (#3758): python -m pytest serve/test_grammar.py

A stand-in engine process speaks the MASK protocol of serve/grammar.py (INFO token_mask=1, ` grammar=1` on the GEN
line, one `MASK <hex>` line before every sampling step) and samples only from the masks it is sent - checking each
one (its length, the padding bits, at least one token allowed) and that its own choice is in it.  No GPU or model.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import grammar, server
from serve.frontend import ChatTemplate

try:
    import llguidance  # noqa: F401
    import jsonschema
    HAVE = True
except ImportError:
    HAVE = False

TEMPLATE = Path(__file__).parent / "chat_template.jinja"

# merged tokens over the byte alphabet, as a BPE vocabulary has them: JSON punctuation pairs, words, whole and
# split UTF-8 characters (é = c3 a9 whole and as its two bytes; € = e2 82 ac as e2 82 + ac)
MERGES = [b'{"', b'":', b'": ', b'", "', b', "', b'"}', b' "', b'["', b'"]', b'}, ', b'}]', b'": [', b'": {',
          b'active', b'act', b'ive', b'inactive', b'banned', b'name', b'tags', b'age', b'status', b'address', b'city',
          b'zip', b'12', b'345', b'00', b'ab', b'\xc3\xa9', b'\xe2\x82', b'caf\xc3\xa9', b'null', b'true', b'false',
          b'\n\n', b'  ', b'Paris', b'unknown', b'"unknown"']
N_PAD = 7                                  # padding rows (type 5) past the real tokens, as the packs have


class MergedTokenizer(server.ByteTokenizer):
    """ByteTokenizer (ids 0-255 bytes, then the specials) plus MERGES and padding: a vocabulary with multi-byte
    tokens.  It encodes byte by byte (a prompt does not need merges); the engine below writes the merged ones."""
    SPECIALS = server.ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")

    def __init__(self):
        self.base = 256 + len(self.SPECIALS)
        self._bytes = [bytes([b]) for b in range(256)] + [s.encode() for s in self.SPECIALS] + list(MERGES)
        self._bytes += [b""] * N_PAD
        self.tokens = [b.decode("latin-1") if i < self.base + len(MERGES) else f"[PAD{i}]"
                       for i, b in enumerate(self._bytes)]
        self.token_types = [1] * 256 + [3] * len(server.ByteTokenizer.SPECIALS) + [4, 4] + [1] * len(MERGES) \
            + [5] * N_PAD

    def token_bytes(self, i):
        return self._bytes[i]

    def decode(self, ids, errors="replace"):
        return b"".join(self._bytes[i] for i in ids).decode("utf-8", errors=errors)

    def encode(self, text, parse_special=False, plain=()):
        """The specials as ByteTokenizer finds them, the text between them merged (llguidance tokenizes the bytes a
        grammar forces with this, and allows only that tokenization)."""
        out, run = [], bytearray()
        for t in super().encode(text, parse_special, plain):
            if t < 256:
                run.append(t)
                continue
            out += self.greedy(bytes(run))
            run.clear()
            out.append(t)
        return out + self.greedy(bytes(run))

    def greedy(self, data: bytes) -> list[int]:
        """The longest-match ids of `data` (merges included): what a model would write."""
        out, i = [], 0
        while i < len(data):
            best = data[i]
            for j, b in enumerate(MERGES):
                if data.startswith(b, i) and len(b) > len(self._bytes[best]):
                    best = self.base + j
            out.append(best)
            i += len(self._bytes[best])
        return out


FAKE = r'''import json, queue, random, sys, threading
cfg = json.load(open(sys.argv[sys.argv.index('--fake-config') + 1]))
log = open(sys.argv[sys.argv.index('--fake-log') + 1], 'a')
n_vocab, stops = cfg['n_vocab'], set(cfg['stops'])
lines = queue.Queue()
def reader():
    for line in sys.stdin:
        lines.put(line.rstrip('\n'))
    lines.put('QUIT')
threading.Thread(target=reader, daemon=True).start()
def note(**kw):
    log.write(json.dumps(kw) + '\n'); log.flush()
def allowed_of(hexs):
    if len(hexs) != 8 * ((n_vocab + 31) // 32):
        return None, 'length'
    raw = bytes.fromhex(hexs)
    bits = int.from_bytes(raw, 'little')
    if bits >> n_vocab:
        return None, 'padding'
    ids = [i for i in range(n_vocab) if bits >> i & 1]
    return (ids, None) if ids else (None, 'empty')
print('INFO logit_bias=1' + (' token_mask=1' if cfg['mask'] else ''), flush=True)
print('READY 16384 stop', flush=True)
req = 0
while True:
    line = lines.get()
    if line == 'QUIT':
        break
    if line.startswith('MASK'):
        note(kind='stray_mask'); continue
    if not line.startswith('GEN '):
        continue
    fields = line.split(' ')
    grammar = 'grammar=1' in fields
    plan = cfg['plans'][min(req, len(cfg['plans']) - 1)]
    req += 1
    note(kind='gen', grammar=grammar, req=req)
    max_new, wish, n = int(fields[1]), list(plan['wish']), 0
    rng = random.Random(plan.get('seed', 0))
    finish = 'length'
    while n < max_new:
        if grammar:
            m = lines.get()
            if m == 'STOP':
                finish = 'cancel'; break
            if not m.startswith('MASK '):
                note(kind='not_mask', line=m[:40]); print('ERR expected MASK', flush=True); finish = None; break
            ids, bad = allowed_of(m[5:])
            if bad:
                note(kind='bad_mask', why=bad); print('ERR malformed mask: ' + bad, flush=True); finish = None; break
            allowed = set(ids)
            note(kind='mask', n=n, count=len(ids), all=len(ids) == n_vocab)
            rogue = plan.get('rogue')
            if rogue is not None and n == rogue['at']:
                t = rogue['token']                         # an engine that ignores the mask once
            elif wish and wish[0] in allowed:
                t = wish.pop(0)
            else:
                wish = []
                pref = [x for x in plan.get('prefer', []) if x in allowed]
                t = pref[0] if pref and rng.random() < plan.get('close', 0.6) else rng.choice(sorted(allowed))
            if t not in allowed and rogue is None:
                note(kind='outside_mask', t=t)
        else:
            if not wish:
                break
            t = wish.pop(0)
        n += 1
        note(kind='token', t=t)
        print('T %d' % t, flush=True)
        if t in stops:
            finish = 'stop'; break
    if finish is not None:
        print('DONE %d 10 1 1 %s' % (n, finish), flush=True)
'''

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 12},
        "age": {"type": "integer", "minimum": 0, "maximum": 130},
        "status": {"enum": ["active", "inactive", "banned"]},
        "tags": {"type": "array", "items": {"type": "string", "maxLength": 6}, "minItems": 1, "maxItems": 3},
        "address": {"type": "object",
                    "properties": {"city": {"type": "string", "maxLength": 10},
                                   "zip": {"type": "string", "pattern": "^[0-9]{5}$"}},
                    "required": ["city", "zip"], "additionalProperties": False},
    },
    "required": ["name", "age", "status", "tags", "address"],
    "additionalProperties": False,
}
FORMAT = {"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": PERSON}}
# what the "model" would like to write: the wrong enum, a fraction, a missing field, a bad zip
WRONG = '{"name": "café", "age": 41.5, "status": "unknown", "tags": [], "address": {"city": "Paris"}}'
RIGHT = '{"name": "café", "age": 41, "status": "active", "tags": ["ab"], "address": {"city": "Paris", "zip": "12345"}}'


@unittest.skipUnless(HAVE, "llguidance and jsonschema are not installed")
class GrammarProtocol(unittest.TestCase):
    def setUp(self):
        self.tok = MergedTokenizer()

    def start(self, plans, mask=True, batch=0):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        self.log = root / "log.jsonl"
        stops = sorted(server.end_token_ids(self.tok))
        cfg = {"n_vocab": len(self.tok.tokens), "stops": stops, "mask": mask, "plans": plans, "pad": N_PAD}
        (root / "cfg.json").write_text(json.dumps(cfg))
        (root / "engine.py").write_text(FAKE)
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real(
                [sys.executable, str(root / "engine.py"), *cmd[1:]], **kw)):
            self.engine = server.StrataEngine("strata", ["--fake-config", str(root / "cfg.json"),
                                                         "--fake-log", str(self.log)])
        if batch:
            self.engine.batch = batch
        self.svc = server.Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
        self.http = server.serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.http.server_address[1]}"

    def tearDown(self):
        http = getattr(self, "http", None)
        if http is not None:
            http.shutdown()
            http.server_close()
            self.engine.close()
            self.dir.cleanup()

    def events(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = response.read().decode()
            return response.status, data if "event-stream" in response.headers.get("Content-Type", "") \
                else json.loads(data)

    def chat(self, fmt=FORMAT, **kw):
        body = {"messages": [{"role": "user", "content": "A person, please."}], "response_format": fmt,
                "reasoning_effort": "none", "max_tokens": 200, **kw}
        return self.post("/v1/chat/completions", body)

    def plan(self, text, **kw):
        return {"wish": self.tok.encode(text, parse_special=True), **kw}

    def prefer(self):
        """Closing tokens first, so a random walk over the masks ends inside max_tokens."""
        t = self.tok
        return [t.greedy(x)[0] for x in (b'"', b'}', b']', b'0', b'a')] + sorted(server.end_token_ids(t))

    def check_protocol(self, events, grammar_on=True):
        kinds = [e["kind"] for e in events]
        self.assertNotIn("stray_mask", kinds)
        self.assertNotIn("bad_mask", kinds)
        self.assertNotIn("not_mask", kinds)
        self.assertNotIn("outside_mask", kinds)
        if not grammar_on:
            self.assertNotIn("mask", kinds)
            return
        # the first MASK comes before any token, and every token is preceded by its own mask
        gens = [i for i, k in enumerate(kinds) if k == "gen"]
        for start, end in zip(gens, gens[1:] + [len(kinds)]):
            seq = [k for k in kinds[start + 1:end] if k in ("mask", "token")]
            self.assertEqual(seq[:1], ["mask"])
            self.assertEqual(seq, ["mask", "token"] * (len(seq) // 2))

    def content(self, reply):
        return reply["choices"][0]["message"]["content"]

    # ------------------------------------------------------------------------------------------------ tests
    def test_masks_hold_a_wrong_answer_to_the_schema(self):
        self.start([self.plan(WRONG, prefer=self.prefer())])
        code, reply = self.chat()
        self.assertEqual(code, 200, reply)
        value = json.loads(self.content(reply))
        jsonschema.validate(value, PERSON)
        self.assertEqual(value["name"], "café")            # the parts that fit the schema are the model's own
        self.assertIsInstance(value["age"], int)
        ev = self.events()
        self.assertTrue(ev[0]["grammar"])
        self.check_protocol(ev)

    def test_a_right_answer_passes_through_unchanged(self):
        self.start([self.plan(RIGHT + "<|im_end|>")])
        # the wish ends with the end token: the plan's last id is <|im_end|>
        code, reply = self.chat()
        self.assertEqual(code, 200, reply)
        self.assertEqual(json.loads(self.content(reply)), json.loads(RIGHT))
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        self.check_protocol(self.events())

    def test_random_walks_over_the_masks_always_validate(self):
        plans = [{"wish": [], "seed": s, "prefer": self.prefer(), "close": 0.5} for s in range(12)]
        self.start(plans)
        for s in range(len(plans)):
            with self.subTest(seed=s):
                code, reply = self.chat(max_tokens=400)
                self.assertEqual(code, 200, reply)
                jsonschema.validate(json.loads(self.content(reply)), PERSON)
        self.check_protocol(self.events())

    def test_json_object_and_streaming(self):
        self.start([self.plan('{"a": [1, {"b": null}], "c": "x"}<|im_end|>'),
                    self.plan('here you go: {"a": 1}', prefer=self.prefer())])
        code, reply = self.chat(fmt={"type": "json_object"})
        self.assertEqual(code, 200, reply)
        self.assertEqual(json.loads(self.content(reply)), {"a": [1, {"b": None}], "c": "x"})
        code, body = self.chat(fmt={"type": "json_object"}, stream=True)
        self.assertEqual(code, 200)
        chunks = [json.loads(x[6:]) for x in body.split("\n\n") if x.startswith("data: {")]
        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
        self.assertIsInstance(json.loads(text), dict)       # the prose before the JSON was masked away
        self.assertFalse(text.startswith("here"))
        self.check_protocol(self.events())

    def test_thinking_is_not_constrained(self):
        text = "Let me think: a person.</think>\n\n" + RIGHT + "<|im_end|>"
        self.start([self.plan(text)])
        code, reply = self.chat(reasoning_effort="high")
        self.assertEqual(code, 200, reply)
        msg = reply["choices"][0]["message"]
        self.assertEqual(json.loads(msg["content"]), json.loads(RIGHT))
        self.assertIn("Let me think", msg.get("reasoning_content") or "")
        ev = self.events()
        self.check_protocol(ev)
        masks = [e for e in ev if e["kind"] == "mask"]
        think = len(self.tok.greedy(b"Let me think: a person.")) + 1    # ... and the </think> token
        self.assertTrue(all(m["all"] for m in masks[:think]), "the thinking must not be masked")
        self.assertFalse(any(m["all"] for m in masks[think:]), "the answer must be masked")

    def test_without_token_mask_the_old_path_runs(self):
        self.start([self.plan(RIGHT + "<|im_end|>")], mask=False)
        self.assertEqual(self.post_get("/v1/status")[1]["structured_output"]["method"], "prompt_and_validate")
        code, reply = self.chat()
        self.assertEqual(code, 200, reply)
        self.assertEqual(json.loads(self.content(reply)), json.loads(RIGHT))
        ev = self.events()
        self.assertFalse(ev[0]["grammar"])
        self.check_protocol(ev, grammar_on=False)

    def test_batch_slots_and_tools_keep_the_old_path(self):
        self.start([self.plan(RIGHT + "<|im_end|>")])
        self.assertTrue(grammar.engine_can_mask(self.engine))
        self.engine.batch = 2
        self.assertFalse(grammar.engine_can_mask(self.engine))
        self.assertIsNone(grammar.session_for(self.svc, FORMAT, False))
        self.engine.batch = 0
        self.engine.multi = 2
        self.assertFalse(grammar.engine_can_mask(self.engine))
        self.engine.multi = 0
        self.assertIsNotNone(grammar.session_for(self.svc, FORMAT, False))

    def test_a_dead_end_ends_the_reply_cleanly(self):
        # the engine ignores the mask once (writes "x" where only a key can follow): the matcher refuses it, the
        # next masks allow only the end tokens, the reply ends and fails validation - the engine stays in step
        x = self.tok.greedy(b"x")[0]
        self.start([self.plan(RIGHT, rogue={"at": 1, "token": x}), self.plan(RIGHT + "<|im_end|>")])
        code, reply = self.chat()
        self.assertEqual(code, 502, reply)
        self.assertEqual(reply["error"]["code"], "structured_output_failed")
        ev = self.events()
        tokens = [e["t"] for e in ev if e["kind"] == "token"]
        self.assertIn(tokens[2], server.end_token_ids(self.tok))   # right after the rogue token: an end token
        code, reply = self.chat()                                  # the next request is answered normally
        self.assertEqual(code, 200, reply)
        self.assertTrue(self.engine.alive())

    def test_responses_route(self):
        self.start([self.plan(WRONG, prefer=self.prefer())])
        code, reply = self.post("/v1/responses", {
            "input": "A person, please.", "reasoning": {"effort": "none"}, "max_output_tokens": 200,
            "text": {"format": {"type": "json_schema", "name": "person", "schema": PERSON}}})
        self.assertEqual(code, 200, reply)
        text = "".join(c["text"] for o in reply["output"] if o["type"] == "message" for c in o["content"])
        jsonschema.validate(json.loads(text), PERSON)
        ev = self.events()
        self.assertTrue(ev[0]["grammar"])
        self.check_protocol(ev)

    def test_status_says_grammar(self):
        self.start([self.plan(RIGHT + "<|im_end|>")])
        code, status = self.post_get("/v1/status")
        self.assertEqual(code, 200)
        self.assertEqual(status["structured_output"]["method"], "grammar")
        self.assertTrue(status["structured_output"]["constrained_decoding"])

    def post_get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, json.loads(r.read())


@unittest.skipUnless(HAVE, "llguidance and jsonschema are not installed")
class GrammarSessionUnit(unittest.TestCase):
    def setUp(self):
        self.tok = MergedTokenizer()
        self.n = len(self.tok.tokens)
        self.stops = server.end_token_ids(self.tok)
        self.lt = grammar.lltokenizer(self.tok, self.n, self.stops)

    def session(self, schema, gate=None):
        return grammar.GrammarSession(grammar.matcher_for(self.lt, schema), self.n, self.stops, gate=gate)

    def allowed(self, mask):
        bits = int.from_bytes(mask, "little")
        self.assertEqual(bits >> self.n, 0, "padding bits must be zero")
        return {i for i in range(self.n) if bits >> i & 1}

    def test_mask_line_format(self):
        s = self.session(PERSON)
        line = grammar.mask_line(s.first_mask())
        self.assertTrue(line.startswith("MASK "))
        self.assertEqual(len(line) - 5, 8 * ((self.n + 31) // 32))
        first = self.allowed(s.first_mask())
        self.assertTrue(first)
        self.assertTrue(first <= {self.tok.greedy(b'{"')[0], ord("{"), ord(" "), ord("\n"), ord("\t"), ord("\r"),
                                  self.tok.greedy(b"\n\n")[0], self.tok.greedy(b"  ")[0]})

    def test_enum_integer_pattern_required(self):
        s = self.session(PERSON)
        for t in self.tok.greedy(b'{"name": "ab", "age": 4'):
            self.assertIn(t, self.allowed(s.first_mask()), self.tok.decode([t]))
            s.advance(t)
        mask = self.allowed(s.first_mask())
        self.assertNotIn(ord("."), mask)                    # an integer: no fraction
        for t in self.tok.greedy(b', "status": "'):
            self.assertIn(t, self.allowed(s.first_mask()))
            s.advance(t)
        mask = self.allowed(s.first_mask())
        self.assertNotIn(self.tok.greedy(b"unknown")[0], mask)
        self.assertNotIn(ord("u"), mask)                    # no enum value starts with u
        self.assertIn(ord("a"), mask)
        for t in self.tok.greedy(b'banned", "tags": ["ab"], "address": {"city": "P", "zip": "'):
            self.assertIn(t, self.allowed(s.first_mask()), self.tok.decode([t]))
            s.advance(t)
        mask = self.allowed(s.first_mask())
        self.assertEqual(mask & set(range(256)), set(b"0123456789"))   # the pattern ^[0-9]{5}$
        for t in self.tok.greedy(b'12345"'):
            s.advance(t)
        mask = self.allowed(s.first_mask())
        self.assertEqual(mask, {ord("}")} | ({self.tok.greedy(b'"}')[0]} & mask))
        s.advance(ord("}"))
        s.advance(ord("}"))
        self.assertEqual(self.allowed(s.first_mask()), set(self.stops))   # done: only the end tokens
        self.assertTrue(s.accepting())
        self.assertIsNone(s.advance(min(self.stops)))
        self.assertTrue(s.done)

    def test_required_fields_cannot_be_skipped(self):
        s = self.session(PERSON)
        for t in self.tok.greedy(b'{"name": "ab"'):
            s.advance(t)
        mask = self.allowed(s.first_mask())
        self.assertNotIn(ord("}"), mask)
        self.assertNotIn(self.tok.greedy(b'"}')[0], mask)

    def test_split_utf8_characters(self):
        s = self.session({"type": "object", "properties": {"w": {"enum": ["café", "caff"]}}, "required": ["w"],
                          "additionalProperties": False})
        for t in self.tok.greedy(b'{"w": "caf'):
            s.advance(t)
        mask = self.allowed(s.first_mask())
        self.assertIn(0xC3, mask)                           # the first byte of é alone
        self.assertIn(self.tok.greedy(b"\xc3\xa9")[0], mask)
        self.assertIn(ord("f"), mask)
        self.assertNotIn(0xE2, mask)
        s.advance(0xC3)
        self.assertEqual(self.allowed(s.first_mask()) & set(range(256)), {0xA9})

    def test_thinking_gate(self):
        gate = self.tok.encode("</think>")[0]
        s = self.session(PERSON, gate=gate)
        self.assertEqual(len(self.allowed(s.first_mask())), self.n)        # as without a grammar
        self.assertEqual(len(self.allowed(s.advance(ord("h")))), self.n)
        self.assertIsNone(s.advance(min(self.stops)))       # the reply ended in its thinking: not done
        self.assertFalse(s.done)
        masked = self.allowed(s.advance(gate))
        self.assertLess(len(masked), 20)

    def test_dead_end(self):
        s = self.session(PERSON)
        s.advance(ord("{"))
        mask = s.advance(ord("x"))                          # not allowed here
        self.assertIsNotNone(s.error)
        self.assertEqual(self.allowed(mask), set(self.stops))

    def test_unsupported_schema_falls_back(self):
        with self.assertRaises(grammar.GrammarUnsupported):
            grammar.matcher_for(self.lt, {"type": "object", "properties": {"x": {"type": "string",
                                                                                 "pattern": "(?<=a)b"}}})

    def test_session_for_says_none_for_text_and_no_engine(self):
        svc = SimpleNamespace(engine=SimpleNamespace(info={}, batch=0, multi=0), tok=self.tok, stop_ids=self.stops)
        self.assertIsNone(grammar.session_for(svc, FORMAT, False))
        svc.engine.info = {"token_mask": 1}
        self.assertIsNotNone(grammar.session_for(svc, FORMAT, False))
        self.assertIsNone(grammar.session_for(svc, {"type": "text"}, False))
        self.assertIsNone(grammar.session_for(svc, None, False))
        bad = {"type": "json_schema", "json_schema": {"name": "x", "schema": {
            "type": "object", "properties": {"x": {"type": "string", "pattern": "(?<=a)b"}}}}}
        self.assertIsNone(grammar.session_for(svc, bad, False))

    def test_request_key_and_no_import_at_start(self):
        import subprocess
        s = self.session(PERSON)
        self.assertEqual(server.StrataEngine.sampling_keys({grammar.SAMPLING_KEY: s}), " grammar=1")
        self.assertEqual(server.StrataEngine.sampling_keys({}), "")
        code = "import sys, serve.server; print('llguidance' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parents[1], timeout=60)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False", out.stderr)


class GrammarVocabSize(unittest.TestCase):
    """The mask is ceil(n_vocab / 32) words of the ENGINE's vocabulary: INFO n_vocab= (engine 0.1.57+) wins over the
    tokenizer's length, which can differ (a pack's vocab.json without or with padding rows)."""

    def test_info_n_vocab_wins(self):
        tok = SimpleNamespace(tokens=["x"] * 100)
        self.assertEqual(grammar.vocab_size(tok, SimpleNamespace(info={"n_vocab": 248320, "token_mask": 1})), 248320)

    def test_tokenizer_length_without_info(self):
        tok = SimpleNamespace(tokens=["x"] * 100)
        self.assertEqual(grammar.vocab_size(tok, SimpleNamespace(info={"token_mask": 1})), 100)
        self.assertEqual(grammar.vocab_size(tok, None), 100)


if __name__ == "__main__":
    unittest.main()
