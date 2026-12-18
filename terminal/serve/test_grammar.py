"""Grammar-constrained response_format (#3758): python -m pytest serve/test_grammar.py

A stand-in engine process speaks the MASK protocol of serve/grammar.py (INFO token_mask=1, ` grammar=1` on the GEN
line, one `MASK <hex>` line before every sampling step) and samples only from the masks it is sent - checking each
one (its length, the padding bits, at least one token allowed) and that its own choice is in it.  No GPU or model.
"""
from __future__ import annotations

import json
import os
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
def emit(t):
    note(kind='token', t=t)
    print('T %d' % t, flush=True)
def drafts(plan, max_new, rng):
    """grammar=2: windows of plan['win'] rows drawn WITHOUT a mask (the plan's wish by stream position, then the
    preferred / random tokens), row 0 checked against the window's MASK (skip_row0_check: not), WIN / KEEP when more
    than one row would be kept.  inject {pos: token}: that position's unmasked draw; rogue: the token at that
    position, whatever the masks say.  -> the finish, or None after an ERR."""
    wish, n, W = list(plan['wish']), 0, int(plan.get('win', 3))
    inject = {int(k): v for k, v in plan.get('inject', {}).items()}
    rogue = plan.get('rogue')
    pref, close = plan.get('prefer', []), plan.get('close', 0.6)
    def unmasked(pos):
        if pos in inject:
            return inject.pop(pos)
        if pos < len(wish):
            return wish[pos]
        return pref[0] if pref and rng.random() < close else rng.randrange(n_vocab)
    def masked(pos, allowed):
        nonlocal wish
        if pos < len(wish) and wish[pos] in allowed:
            return wish[pos]
        del wish[pos:]                                # diverged from the wish
        p = [x for x in pref if x in allowed]
        return p[0] if p and rng.random() < close else rng.choice(sorted(allowed))
    while n < max_new:
        m = lines.get()
        if m == 'STOP':
            return 'cancel', n
        if not m.startswith('MASK '):
            note(kind='not_mask', line=m[:40]); print('ERR expected MASK', flush=True); return None, n
        ids, bad = allowed_of(m[5:])
        if bad:
            note(kind='bad_mask', why=bad); print('ERR malformed mask: ' + bad, flush=True); return None, n
        allowed = set(ids)
        note(kind='mask', n=n, count=len(ids), all=len(ids) == n_vocab)
        cands = []
        for r in range(min(W, max_new - n)):
            pos = n + r
            if rogue is not None and pos == rogue['at']:
                t = rogue['token']
            else:
                t = unmasked(pos)
                if r == 0 and not plan.get('skip_row0_check') and t not in allowed:
                    t = masked(pos, allowed)
                    note(kind='fix0', t=t)
            cands.append(t)
            if t in stops:
                break
        if len(cands) > 1:
            note(kind='win', n=len(cands), toks=cands)
            print('WIN %d %s' % (len(cands), ' '.join(str(x) for x in cands)), flush=True)
            k = lines.get()
            if k == 'STOP':
                emit(cands[0])
                return 'cancel', n + 1
            f = k.split(' ')
            if f[0] != 'KEEP' or len(f) not in (2, 3) or not f[1].isdigit():
                note(kind='not_keep', line=k[:40]); print('ERR expected KEEP', flush=True); return None, n
            kk = int(f[1])
            if len(f) == 2:
                if kk != len(cands):
                    note(kind='bad_keep', line=k[:40]); print('ERR bad KEEP', flush=True); return None, n
                note(kind='keep', k=kk, all=True)
            else:
                ids2, bad2 = allowed_of(f[2])
                if bad2 or kk >= len(cands):
                    note(kind='bad_keep', line=k[:40]); print('ERR bad KEEP', flush=True); return None, n
                al2 = set(ids2)
                note(kind='keep', k=kk, all=False, refused=cands[kk])
                if rogue is not None and n + kk == rogue['at']:
                    r = rogue['token']
                else:
                    r = masked(n + kk, al2)
                    if r not in al2:
                        note(kind='outside_mask', t=r)
                cands = cands[:kk] + [r]
        elif cands and cands[0] not in allowed and rogue is None and not plan.get('skip_row0_check'):
            note(kind='outside_mask', t=cands[0])
        for t in cands:
            n += 1
            emit(t)
            if t in stops:
                return 'stop', n
    return 'length', n
print('INFO logit_bias=1' + (' token_mask=1' if cfg['mask'] else '') +
      (' token_mask_drafts=1' if cfg.get('drafts') else ''), flush=True)
print('READY 16384 stop', flush=True)
req = 0
while True:
    line = lines.get()
    if line == 'QUIT':
        break
    if line.startswith('MASK') or line.startswith('KEEP'):
        note(kind='stray_mask', line=line[:12]); continue
    if not line.startswith('GEN '):
        continue
    fields = line.split(' ')
    grammar = 'grammar=1' in fields
    plan = cfg['plans'][min(req, len(cfg['plans']) - 1)]
    req += 1
    note(kind='gen', grammar=grammar or 'grammar=2' in fields, drafts='grammar=2' in fields, req=req,
         prompt=fields[-1])
    max_new, wish, n = int(fields[1]), list(plan['wish']), 0
    rng = random.Random(plan.get('seed', 0))
    if 'grammar=2' in fields:
        finish, n = drafts(plan, max_new, rng)
        if finish is not None:
            print('DONE %d 10 1 1 %s 0 0 0 0 0 0 0 0 0 0 0 grammar_wins=0' % (n, finish), flush=True)
        continue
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

    DRAFTS = False                         # the stand-in engine says token_mask_drafts=1 (grammar=2)

    def start(self, plans, mask=True, batch=0, drafts=None):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        self.log = root / "log.jsonl"
        stops = sorted(server.end_token_ids(self.tok))
        cfg = {"n_vocab": len(self.tok.tokens), "stops": stops, "mask": mask, "plans": plans, "pad": N_PAD,
               "drafts": self.DRAFTS if drafts is None else drafts}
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

    # ---- schema_in_prompt: nothing in the system prompt changes while the grammar masks the answer
    DIRECTIVE = "OUTPUT FORMAT REQUIREMENT"

    def gens(self):
        return [e for e in self.events() if e["kind"] == "gen"]

    def prompt_of(self, gen):
        return self.tok.decode([int(x) for x in gen["prompt"].split(",")])

    def chat_prompt(self, fmt):
        """Send a chat request; the text of the prompt the engine got, and the reply."""
        code, reply = self.chat(fmt)
        self.assertEqual(code, 200, reply)
        return self.prompt_of(self.gens()[-1]), reply

    def test_schema_in_prompt_off_leaves_the_prompt_alone_under_a_grammar(self):
        self.start([self.plan(RIGHT + "<|im_end|>"), self.plan(RIGHT + "<|im_end|>")])
        prompt_on, _ = self.chat_prompt(FORMAT)
        self.assertIn(self.DIRECTIVE, prompt_on)
        prompt_off, reply = self.chat_prompt({**FORMAT, "schema_in_prompt": False})
        self.assertNotIn(self.DIRECTIVE, prompt_off)
        self.assertNotIn("JSON Schema", prompt_off)
        self.assertEqual(json.loads(self.content(reply)), json.loads(RIGHT))
        self.assertTrue(self.gens()[-1]["grammar"])                      # and the answer was still masked

    def test_schema_in_prompt_off_gives_the_same_prompt_as_a_plain_request(self):
        self.start([self.plan(RIGHT + "<|im_end|>"), self.plan("hello<|im_end|>")])
        self.chat_prompt({**FORMAT, "schema_in_prompt": False})
        body = {"messages": [{"role": "user", "content": "A person, please."}], "reasoning_effort": "none",
                "max_tokens": 200}
        code, _ = self.post("/v1/chat/completions", body)
        self.assertEqual(code, 200)
        first, second = self.gens()[:2]
        self.assertEqual(first["prompt"], second["prompt"])               # byte for byte the same prompt

    def test_schema_in_prompt_off_puts_the_schema_back_when_nothing_masks_the_answer(self):
        self.start([self.plan(RIGHT + "<|im_end|>")], mask=False)
        prompt, reply = self.chat_prompt({**FORMAT, "schema_in_prompt": False})
        self.assertIn(self.DIRECTIVE, prompt)
        self.assertEqual(json.loads(self.content(reply)), json.loads(RIGHT))

    def test_the_environment_turns_it_off_and_the_request_wins(self):
        self.start([self.plan(RIGHT + "<|im_end|>"), self.plan(RIGHT + "<|im_end|>")])
        with mock.patch.dict(os.environ, {"STRATA_SCHEMA_IN_PROMPT": "0"}):
            prompt, _ = self.chat_prompt(FORMAT)
            self.assertNotIn(self.DIRECTIVE, prompt)
            prompt, _ = self.chat_prompt({**FORMAT, "schema_in_prompt": True})
            self.assertIn(self.DIRECTIVE, prompt)

    def test_schema_in_prompt_must_be_boolean(self):
        self.start([self.plan(RIGHT + "<|im_end|>")])
        code, reply = self.chat({**FORMAT, "schema_in_prompt": "no"})
        self.assertEqual(code, 400, reply)
        self.assertIn("schema_in_prompt must be boolean", json.dumps(reply))

    def test_responses_route_schema_in_prompt_off(self):
        self.start([self.plan(RIGHT + "<|im_end|>"), self.plan(RIGHT + "<|im_end|>")])
        fmt = {"type": "json_schema", "name": "person", "schema": PERSON, "strict": True}
        for flag, wanted in ((None, True), (False, False)):
            body = {"input": "A person, please.", "reasoning": {"effort": "none"}, "max_output_tokens": 200,
                    "text": {"format": {**fmt, **({} if flag is None else {"schema_in_prompt": flag})}}}
            code, reply = self.post("/v1/responses", body)
            self.assertEqual(code, 200, reply)
            self.assertEqual(self.DIRECTIVE in self.prompt_of(self.gens()[-1]), wanted)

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
class GrammarDrafts(GrammarProtocol):
    """grammar=2 (INFO token_mask_drafts=1): the tests above again with an engine that keeps its drafts (windows of
    three rows drawn without a mask, WIN / KEEP), and the cases of a window: all valid, refused at row 0 / 1 / the
    last row, a stop token inside a window, the thinking, max_tokens, a dead end, the old path on request."""
    DRAFTS = True

    def check_protocol(self, events, grammar_on=True):
        kinds = [e["kind"] for e in events]
        for bad in ("stray_mask", "bad_mask", "not_mask", "outside_mask", "not_keep", "bad_keep"):
            self.assertNotIn(bad, kinds)
        if not grammar_on:
            self.assertNotIn("mask", kinds)
            self.assertNotIn("win", kinds)
            return
        gens = [i for i, k in enumerate(kinds) if k == "gen"]
        for start, end in zip(gens, gens[1:] + [len(kinds)]):
            seq = [e for e in events[start + 1:end] if e["kind"] in ("mask", "win", "keep", "token", "fix0")]
            self.assertTrue(events[start]["drafts"])
            i = 0
            while i < len(seq):
                # one window: its MASK, maybe the row-0 redraw, then one token or WIN / KEEP / its tokens
                self.assertEqual(seq[i]["kind"], "mask", seq[i:i + 3])
                i += 1
                if i < len(seq) and seq[i]["kind"] == "fix0":
                    i += 1
                if i < len(seq) and seq[i]["kind"] == "win":
                    self.assertEqual(seq[i + 1]["kind"], "keep")
                    want = seq[i + 1]["k"] + (0 if seq[i + 1]["all"] else 1)
                    i += 2
                    got = 0
                    while i < len(seq) and seq[i]["kind"] == "token":
                        got += 1
                        i += 1
                    self.assertEqual(got, want)
                else:
                    self.assertEqual(seq[i]["kind"], "token")
                    i += 1

    def wins(self, events):
        return [e for e in events if e["kind"] in ("win", "keep")]

    def cuts(self, events):
        return [e for e in events if e["kind"] == "keep" and not e["all"]]

    def again(self):
        """A second request: a MASK or KEEP the server sent after the first one ended reaches the engine first."""
        code, reply = self.chat()
        self.assertEqual(code, 200, reply)

    def right(self, **kw):
        return [self.plan(RIGHT + "<|im_end|>", **kw), self.plan(RIGHT + "<|im_end|>")]

    # the inherited ones that count masks per token or need one-token windows
    def test_thinking_is_not_constrained(self):
        text = "Let me think: x{[ a person.</think>\n\n" + RIGHT + "<|im_end|>"
        think = len(self.tok.greedy(b"Let me think: x{[ a person.")) + 1
        win = next(w for w in (4, 5, 3) if (think - 1) % w != w - 1)   # the </think> inside a window, not its end
        self.start([self.plan(text, win=win)])
        code, reply = self.chat(reasoning_effort="high")
        self.assertEqual(code, 200, reply)
        msg = reply["choices"][0]["message"]
        self.assertEqual(json.loads(msg["content"]), json.loads(RIGHT))
        self.assertIn("Let me think", msg.get("reasoning_content") or "")
        ev = self.events()
        self.check_protocol(ev)
        self.assertEqual(self.cuts(ev), [])                 # nothing refused: the thinking is not checked
        masks = [e for e in ev if e["kind"] == "mask"]
        self.assertTrue(masks[0]["all"])
        for m in masks:                                     # a window's mask: all-allowed only inside the thinking
            self.assertEqual(m["all"], m["n"] < think, m)
        gate = self.tok.encode("</think>")[0]
        crossing = [e for e in ev if e["kind"] == "win" and gate in e["toks"] and e["toks"][-1] != gate]
        self.assertTrue(crossing, "a window with the </think> inside it")

    def test_a_dead_end_ends_the_reply_cleanly(self):
        # one-token windows (no WIN): the rogue token reaches the matcher through its T line, as with grammar=1
        x = self.tok.greedy(b"x")[0]
        self.start([self.plan(RIGHT, rogue={"at": 1, "token": x}, win=1), self.plan(RIGHT + "<|im_end|>")])
        code, reply = self.chat()
        self.assertEqual(code, 502, reply)
        self.assertEqual(reply["error"]["code"], "structured_output_failed")
        tokens = [e["t"] for e in self.events() if e["kind"] == "token"]
        self.assertIn(tokens[2], server.end_token_ids(self.tok))
        self.again()
        self.assertTrue(self.engine.alive())

    # the cases of a window
    def test_all_valid_windows(self):
        self.start(self.right(win=4))
        code, reply = self.chat()
        self.assertEqual(code, 200, reply)
        self.assertEqual(json.loads(self.content(reply)), json.loads(RIGHT))
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        self.again()
        ev = self.events()
        self.check_protocol(ev)
        self.assertTrue(self.wins(ev))
        self.assertEqual(self.cuts(ev), [])
        self.assertNotIn("fix0", [e["kind"] for e in ev])
        n = len(self.tok.encode(RIGHT + "<|im_end|>", parse_special=True))
        first = ev[:[i for i, e in enumerate(ev) if e["kind"] == "gen"][1]]
        self.assertEqual(len([e for e in first if e["kind"] == "mask"]), -(-n // 4))   # one MASK a window

    def cut_at(self, pos, **kw):
        x = self.tok.greedy(b"x")[0]
        self.start(self.right(win=4, inject={str(pos): x}, **kw))
        code, reply = self.chat()
        self.assertEqual(code, 200, reply)
        self.assertEqual(json.loads(self.content(reply)), json.loads(RIGHT))   # the redraw took the right token
        self.again()
        ev = self.events()
        self.check_protocol(ev)
        cuts = self.cuts(ev)
        self.assertEqual([(c["k"], c["refused"]) for c in cuts], [(pos % 4, x)])
        return ev

    def test_refused_at_row_1(self):
        self.cut_at(1)

    def test_refused_at_the_last_row(self):
        self.cut_at(3)

    def test_refused_at_a_later_window(self):
        self.cut_at(6)

    def test_refused_at_row_0(self):
        # an engine that does not check row 0 itself: the server cuts at k = 0, a masked redraw of row 0 alone
        ev = self.cut_at(0, skip_row0_check=True)
        keep = self.cuts(ev)[0]
        tokens_after = ev[ev.index(keep) + 1:]
        self.assertEqual(tokens_after[0]["kind"], "token")
        self.assertNotEqual(tokens_after[1]["kind"], "token")   # one token from that window

    def test_row_0_redrawn_by_the_engine(self):
        x = self.tok.greedy(b"x")[0]
        self.start(self.right(win=4, inject={"0": x}))
        code, reply = self.chat()
        self.assertEqual(code, 200, reply)
        self.assertEqual(json.loads(self.content(reply)), json.loads(RIGHT))
        ev = self.events()
        self.check_protocol(ev)
        self.assertIn("fix0", [e["kind"] for e in ev])
        self.assertEqual(self.cuts(ev), [])

    def test_stop_token_inside_a_window(self):
        # RIGHT is 25 tokens here: the end token is row 1 of the 7th window of four; nothing is sent after it
        n = len(self.tok.encode(RIGHT, parse_special=True))
        self.assertNotEqual(n % 4, 3)
        self.start(self.right(win=4))
        code, reply = self.chat()
        self.assertEqual(code, 200, reply)
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        self.again()
        ev = self.events()
        self.check_protocol(ev)
        last_win = [e for e in ev[:[i for i, e in enumerate(ev) if e["kind"] == "gen"][1]] if e["kind"] == "win"][-1]
        self.assertIn(last_win["toks"][-1], server.end_token_ids(self.tok))

    def test_a_stop_token_too_early_is_refused(self):
        end = sorted(server.end_token_ids(self.tok))[0]
        self.start(self.right(win=4, inject={"5": end}))
        code, reply = self.chat()
        self.assertEqual(code, 200, reply)
        self.assertEqual(json.loads(self.content(reply)), json.loads(RIGHT))
        self.again()
        ev = self.events()
        self.check_protocol(ev)
        self.assertEqual([(c["k"], c["refused"]) for c in self.cuts(ev)], [(1, end)])

    def test_max_tokens_inside_a_window(self):
        self.start([self.plan(RIGHT, win=4), self.plan(RIGHT + "<|im_end|>")])
        code, reply = self.chat(max_tokens=7)
        self.assertEqual(code, 502, reply)                  # a cut answer: not valid JSON
        self.again()                                        # and the engine is in step: no MASK after token 7
        ev = self.events()
        self.check_protocol(ev)
        first = ev[:[i for i, e in enumerate(ev) if e["kind"] == "gen"][1]]
        self.assertEqual(len([e for e in first if e["kind"] == "token"]), 7)
        self.assertEqual(len([e for e in first if e["kind"] == "mask"]), 2)

    def test_the_old_path_on_request(self):
        self.start(self.right(win=4))
        with mock.patch.dict(grammar.os.environ, {grammar.DRAFTS_ENV: "0"}):
            code, reply = self.chat()
        self.assertEqual(code, 200, reply)
        ev = self.events()
        self.assertTrue(ev[0]["grammar"])
        self.assertFalse(ev[0]["drafts"])
        GrammarProtocol.check_protocol(self, ev)            # one MASK per token

    def test_an_engine_without_drafts_gets_grammar_1(self):
        self.start(self.right(win=4), drafts=False)
        code, reply = self.chat()
        self.assertEqual(code, 200, reply)
        ev = self.events()
        self.assertTrue(ev[0]["grammar"])
        self.assertFalse(ev[0]["drafts"])
        GrammarProtocol.check_protocol(self, ev)


class TekkenLikeTokenizer(MergedTokenizer):
    """MergedTokenizer plus Mistral's end and thinking tokens (`</s>`, `[THINK]`, `[/THINK]`, CONTROL), as NemoChonk has."""
    SPECIALS = MergedTokenizer.SPECIALS + ["</s>", "[THINK]", "[/THINK]"]

    def __init__(self):
        super().__init__()
        self.token_types = [1] * 256 + [3] * len(server.ByteTokenizer.SPECIALS) + [4, 4] + [3, 3, 3] \
            + [1] * len(MERGES) + [5] * N_PAD


@unittest.skipUnless(HAVE, "llguidance and jsonschema are not installed")
class NemochonkGrammar(GrammarProtocol):
    """Mistral 5 NemoChonk (`strata-nemochonk --serve`, serve/nemochonk_kind.py): its GEN line carries only the keys
    it takes, plus ` grammar=1` when the engine says token_mask=1; the thinking ends at `[/THINK]`."""

    def setUp(self):
        self.tok = TekkenLikeTokenizer()

    def start(self, plans, mask=True, batch=0, drafts=None):
        real = server.Service

        def service(engine, *a, **kw):
            engine.nemochonk_engine = True
            return real(engine, *a, **kw)
        with mock.patch.object(server, "Service", service):
            super().start(plans, mask=mask, batch=batch, drafts=drafts)
        self.assertTrue(self.svc.nemochonk)

    def test_masks_hold_a_wrong_answer_to_the_schema(self):
        super().test_masks_hold_a_wrong_answer_to_the_schema()

    def test_a_right_answer_passes_through_unchanged(self):
        self.start([self.plan(RIGHT + "</s>")])
        code, reply = self.chat(temperature=0.7, seed=3)
        self.assertEqual(code, 200, reply)
        self.assertEqual(json.loads(self.content(reply)), json.loads(RIGHT))
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        self.check_protocol(self.events())

    def test_json_object(self):
        self.start([self.plan('here you go: {"a": 1}', prefer=self.prefer())])
        code, reply = self.chat(fmt={"type": "json_object"})
        self.assertEqual(code, 200, reply)
        self.assertIsInstance(json.loads(self.content(reply)), dict)
        self.check_protocol(self.events())

    def test_thinking_is_not_constrained(self):
        text = "Let me think: a person.[/THINK]" + RIGHT + "</s>"
        self.start([self.plan(text)])
        code, reply = self.chat(reasoning_effort="high")
        self.assertEqual(code, 200, reply)
        self.assertEqual(json.loads(self.content(reply)), json.loads(RIGHT))
        ev = self.events()
        self.check_protocol(ev)
        masks = [e for e in ev if e["kind"] == "mask"]
        think = len(self.tok.greedy(b"Let me think: a person.")) + 1    # ... and the [/THINK] token
        self.assertTrue(all(m["all"] for m in masks[:think]), "the thinking must not be masked")
        self.assertFalse(any(m["all"] for m in masks[think:]), "the answer must be masked")

    def test_plain_request_has_no_grammar(self):
        self.start([self.plan("Hello.</s>")])
        code, reply = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}],
                                                          "reasoning_effort": "none", "max_tokens": 20})
        self.assertEqual(code, 200, reply)
        self.assertEqual(self.content(reply), "Hello.")
        ev = self.events()
        self.assertFalse(ev[0]["grammar"])
        self.check_protocol(ev, grammar_on=False)

    def test_sampling_keys(self):
        s = grammar.GrammarSession(None, 10, {1})
        keys = server.StrataEngine.sampling_keys({"temperature": 0.5, grammar.SAMPLING_KEY: s}, nemochonk=True)
        self.assertEqual(keys, " temperature=0.5 grammar=1")
        self.assertEqual(server.StrataEngine.sampling_keys({"temperature": 0.5}, nemochonk=True), " temperature=0.5")

    # the rest of GrammarProtocol is the Qwen form (its prompt, <|im_end|>, </think>): not run again here
    test_random_walks_over_the_masks_always_validate = None
    test_json_object_and_streaming = None
    test_without_token_mask_the_old_path_runs = None
    test_batch_slots_and_tools_keep_the_old_path = None
    test_schema_in_prompt_off_leaves_the_prompt_alone_under_a_grammar = None
    test_schema_in_prompt_off_gives_the_same_prompt_as_a_plain_request = None
    test_schema_in_prompt_off_puts_the_schema_back_when_nothing_masks_the_answer = None
    test_the_environment_turns_it_off_and_the_request_wins = None
    test_schema_in_prompt_must_be_boolean = None
    test_responses_route_schema_in_prompt_off = None
    test_a_dead_end_ends_the_reply_cleanly = None
    test_responses_route = None
    test_status_says_grammar = None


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

    def test_walk_is_the_masks_rule(self):
        """walk(tokens) takes tokens while each is in the mask of its state, the same masks advance() gives one by
        one - not what the matcher would consume (llguidance takes `{` then `"` where its mask allows only `{"`)."""
        import random
        rng = random.Random(5)
        # a state where the matcher would consume a token its mask refuses (found by a walk; seed 5 finds some)
        found = 0
        for trial in range(3):
            s = self.session(PERSON)
            for step in range(40):
                mask = self.allowed(s.first_mask())
                odd = [t for t in range(self.n) if t not in mask and t not in self.stops
                       and s.m.deep_copy().try_consume_tokens([t]) == 1]
                if odd:
                    probe = self.session(PERSON)
                    probe.m = s.m.deep_copy()
                    self.assertEqual(probe.walk([odd[0]])[0], 0, self.tok.decode([odd[0]]))
                    found += 1
                ok = sorted(mask)
                t = rng.choice(ok)
                if t in self.stops or s.advance(t) is None:
                    break
        self.assertGreater(found, 0, "no state where consume and mask differ: the case is not exercised")
        for trial in range(40):
            ref, s = self.session(PERSON), self.session(PERSON)
            toks, k_want, alive = [], None, True
            for i in range(rng.randint(1, 8)):
                mask = self.allowed(ref.first_mask())
                ok = sorted(mask)
                t = rng.choice(ok) if rng.random() < 0.85 or not alive else rng.randrange(self.n)
                toks.append(t)
                if alive and t not in mask:
                    k_want, alive = i, False
                elif alive:
                    if ref.advance(t) is None:
                        break
            k, mask, ended = s.walk(toks)
            if k_want is None:
                self.assertEqual((k, mask), (len(toks), None), toks)
                self.assertEqual(s.first_mask() if not ended else None, ref.first_mask() if not ended else None)
            else:
                self.assertEqual(k, k_want, toks)
                self.assertEqual(mask, ref.first_mask())     # the state after the tokens before k
                self.assertNotIn(toks[k], self.allowed(mask))

    def test_walk_stop_tokens_and_thinking(self):
        end = min(self.stops)
        s = self.session(PERSON)
        toks = self.tok.greedy(RIGHT.encode())
        k, mask, ended = s.walk(toks[:3] + [end])           # an end before the answer is complete: refused
        self.assertEqual((k, ended), (3, False))
        self.assertNotIn(end, self.allowed(mask))
        k, mask, ended = s.walk(toks[3:] + [end, ord("x")])  # complete: the end is taken, the walk stops there
        self.assertEqual((k, mask, ended), (len(toks) - 3 + 1, None, True))
        self.assertTrue(s.done)
        gate = self.tok.encode("</think>")[0]
        s = self.session(PERSON, gate=gate)
        k, mask, ended = s.walk([ord("x"), ord("}"), gate] + toks[:2])
        self.assertEqual((k, mask, ended), (5, None, False))
        self.assertFalse(s.free)
        s = self.session(PERSON, gate=gate)
        self.assertEqual(s.walk([ord("x"), end, ord("y")]), (2, None, True))   # ended inside the thinking
        s = self.session(PERSON, gate=gate)
        k, mask, ended = s.walk([ord("x"), gate, ord("x")])  # refused right after the gate
        self.assertEqual((k, ended), (2, False))
        self.assertLess(len(self.allowed(mask)), 20)

    def test_draft_pass_lines(self):
        s = self.session(PERSON)
        s.drafts = True
        self.assertEqual(server.StrataEngine.sampling_keys({grammar.SAMPLING_KEY: s}), " grammar=2")
        toks = self.tok.greedy(RIGHT.encode())
        dp = grammar.DraftPass(s, 0)
        self.assertEqual(dp.on_win(toks[:3], 0), "KEEP 3")
        self.assertTrue(dp.after_win().startswith("MASK "))
        for i, t in enumerate(toks[:3]):
            self.assertIsNone(dp.on_token(t, i + 1))          # taken by the WIN already
        line = dp.on_win([toks[3], ord("\n"), toks[5]], 3)   # (a raw newline inside a JSON string)
        self.assertTrue(line.startswith("KEEP 1 "))
        self.assertEqual(len(line), len("KEEP 1 ") + 8 * ((self.n + 31) // 32))
        self.assertIsNone(dp.after_win())                    # the next MASK waits for the redrawn token
        self.assertIsNone(dp.on_token(toks[3], 4))
        self.assertTrue(dp.on_token(toks[4], 5).startswith("MASK "))
        self.assertTrue(dp.on_token(toks[5], 6).startswith("MASK "))   # a one-token window (no WIN)
        dp = grammar.DraftPass(self.session(PERSON), 3)      # max_new 3: no MASK after the third token
        self.assertEqual(dp.on_win(toks[:3], 0), "KEEP 3")
        self.assertIsNone(dp.after_win())
        self.assertEqual(grammar.parse_win("WIN 2 5 7"), [5, 7])
        for bad in ("WIN 3 5 7", "WIN", "WIN 1", "WIN 1 -5", "WINX 1 5"):
            self.assertIsNone(grammar.parse_win(bad), bad)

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
