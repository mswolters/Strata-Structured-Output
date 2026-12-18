"""Grammar-constrained decoding for response_format json_schema / json_object (#3758).

With an engine that can mask its sampler (INFO `token_mask=1`, the HIP builds), the server builds an llguidance
matcher over the model's own vocabulary from the request's schema and sends the engine, before every token, the set
of tokens that keep the answer valid JSON for that schema.  Everything else (an engine without masks, batch slots,
tools, a schema llguidance cannot compile, a tokenizer it cannot read) keeps the prompt-and-validate path of
serve/structured.py, unchanged.  The answer is validated after generation either way.

The wire protocol is in the first block below and nowhere else, so it is easy to adjust to the engine side
(src/program/generate.cpp):

  * the engine's INFO line says `token_mask=1` when it can mask;
  * a grammar request's GEN line carries ` grammar=1`;
  * before every sampling step the engine reads one stdin line `MASK <hex>`: the mask's raw bytes, hex-encoded,
    ceil(n_vocab / 32) little-endian uint32 words (bit v of word v/32 = token v allowed; bit 0 of a word is its least
    significant one).  The server writes the first one right after the GEN line and one after each `T <id>` it reads,
    except after a stop token or the request's last token (max_new), where the engine ends the request on its own;
  * a request the server ends (a stop string, a client that left) gets STOP as before, also while the engine waits
    for a mask.

Grammar drafts (`grammar=2`, when INFO also says `token_mask_drafts=1`; STRATA_GRAMMAR_DRAFTS=0 on the server keeps
`grammar=1`): the engine keeps its drafts (MTP, lookup).  Every row of a window is drawn WITHOUT a mask.

  * the server sends one `MASK <hex>` per WINDOW (not per token): the first right after the GEN line, the next once
    the window's last token is known (see below).  The engine checks the window's row 0 against it and draws row 0
    again with it when it refuses the token;
  * a window that would keep more than one token prints `WIN <n> <t0> <t1> ... <t(n-1)>`: the n tokens it would
    emit (the drafts' accept rule and the stop / max_new bound already applied) and waits for one answer:
      - `KEEP <n>`: every token is valid; the server then sends the next window's MASK (unless the reply ends at
        these tokens: a stop token, or max_new reached);
      - `KEEP <k> <hex>` (k < n): token k is the first the grammar refuses.  The engine keeps tokens < k, draws row k
        again from its saved logits with this mask (the state after tokens < k) and drops the rows after k.  The server
        sends the next MASK after the `T` line of that new token k;
    the window's `T` lines follow the answer as before.  A window of one token prints no WIN: the server sends the
    next MASK after its `T` line, as with grammar=1;
  * a WIN the server never answers (STRATA_GRAMMAR_MASK_TIMEOUT_S, 60 s), a malformed KEEP or a bad mask end the
    request with `ERR grammar: ...`; a STOP while the engine waits for KEEP keeps row 0 and ends the request (cancel).
  The redraw uses its own Philox counter (position | 2^60), so a seed gives the same text whatever the windows were.
  Greedy is exact (the masked argmax).  Sampled requests: a valid token is the filtered (top_k / top_p / min_p)
  UNMASKED distribution's draw, a refused one is redrawn from the filtered MASKED distribution - the masked
  distribution exactly when the filters keep every valid token with mass (temperature alone), else close to it.

Thinking is not constrained: while the model thinks every token is allowed, and the grammar starts after the token
that ends the thinking (`</think>`, one token; `[/THINK]` for NemoChonk).  A thinking model whose tokenizer has no single `</think>` token is
left on prompt-and-validate.
"""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict

# ------------------------------------------------------------------------------------------------ the wire protocol
INFO_FLAG = "token_mask"           # INFO token_mask=1: the engine reads MASK lines for a grammar request
REQUEST_KEY = " grammar=1"         # on the GEN line of a grammar request
SAMPLING_KEY = "_strata_grammar"   # where the request's GrammarSession rides in the sampling dict (never sent)


INFO_DRAFTS_FLAG = "token_mask_drafts"   # INFO token_mask_drafts=1: the engine also speaks grammar=2 (WIN / KEEP)
REQUEST_KEY_DRAFTS = " grammar=2"
DRAFTS_ENV = "STRATA_GRAMMAR_DRAFTS"     # "0": grammar=1 (one token a window) even where grammar=2 is possible


def mask_line(mask: bytes) -> str:
    """The stdin line that carries one step's mask (no newline)."""
    return "MASK " + mask.hex()


def keep_line(n: int, mask: bytes | None = None) -> str:
    """grammar=2: the answer to a WIN line (no newline): keep all n tokens, or keep n and redraw row n with `mask`."""
    return f"KEEP {int(n)}" if mask is None else f"KEEP {int(n)} {mask.hex()}"


def parse_win(line: str) -> list[int] | None:
    """`WIN <n> <t0> ... <t(n-1)>` -> the n tokens; None when the line is not that (n >= 1, n ids, all >= 0)."""
    f = line.split()
    if len(f) < 3 or f[0] != "WIN" or not all(x.isdigit() for x in f[1:]):
        return None
    ids = [int(x) for x in f[2:]]
    return ids if len(ids) == int(f[1]) else None


def engine_can_mask(engine, flag: str = INFO_FLAG) -> bool:
    """The engine reads masks, and runs this request on its one-at-a-time GEN path (batch slots and the DeepSeek
    engine's several conversations carry no MASK lines: those keep prompt-and-validate)."""
    if engine is None or getattr(engine, "split_engine", False):
        return False
    if (getattr(engine, "info", None) or {}).get(flag) != 1:
        return False
    for e in getattr(engine, "engines", None) or [engine]:        # a ReplicaEngine: every replica
        if int(getattr(e, "batch", 0) or 0) or int(getattr(e, "multi", 0) or 0):
            return False
        if (getattr(e, "info", None) or {}).get(flag) != 1:
            return False
    return True


def engine_can_draft(engine) -> bool:
    """grammar=2 for this engine: it says token_mask_drafts=1 (every replica) and STRATA_GRAMMAR_DRAFTS is not 0."""
    return os.environ.get(DRAFTS_ENV, "1").strip() != "0" and engine_can_mask(engine, INFO_DRAFTS_FLAG)


def request_key(sampling: dict) -> str:
    g = (sampling or {}).get(SAMPLING_KEY)
    if not isinstance(g, GrammarSession):
        return ""
    return REQUEST_KEY_DRAFTS if g.drafts else REQUEST_KEY


class DraftPass:
    """grammar=2: one pass's (one GEN line's) WIN / KEEP / MASK sequence for the engine reader in serve/server.py.
    `on_win(tokens, made)` -> the KEEP line, answered at once; then `after_win(made)` -> the next window's MASK line or
    None; `on_token(t, made)` for every `T` line -> a MASK line to send or None.  `made`: the pass's tokens so far
    (T lines read, this one included); `max_new` 0 = no limit."""

    def __init__(self, session, max_new: int):
        self.g = session
        self.max_new = int(max_new)
        self.passing = 0           # T lines still to come whose tokens on_win already took
        self.next_mask = None      # after_win's MASK (all tokens valid and the reply goes on)
        self.wins = self.cut = 0   # WIN lines, and those cut at a refused token (for the log / tests)

    def _limit(self, made: int) -> bool:
        return 0 < self.max_new <= made

    def on_win(self, tokens, made: int) -> str:
        self.wins += 1
        k, mask, ended = self.g.walk(tokens)
        if mask is not None:                       # row k redrawn by the engine: its T line says what it became
            self.cut += 1
            self.passing, self.next_mask = k, None
            return keep_line(k, mask)
        self.passing = len(tokens)
        self.next_mask = None if ended or self._limit(made + len(tokens)) else True
        return keep_line(len(tokens))

    def after_win(self):
        if self.next_mask is None:
            return None
        self.next_mask = None
        nxt = self.g.first_mask()
        return None if nxt is None else mask_line(nxt)

    def on_token(self, t: int, made: int):
        if self.passing > 0:                       # taken by on_win already (its MASK went with the answer)
            self.passing -= 1
            return None
        nxt = self.g.advance(t)                    # a one-token window, or the redrawn row of a cut one
        return None if nxt is None or self._limit(made) else mask_line(nxt)


def session_of(sampling: dict):
    g = (sampling or {}).get(SAMPLING_KEY)
    return g if isinstance(g, GrammarSession) else None


def observe(sampling: dict, t: int) -> None:
    """A token the server put into the reply itself (a thinking wrap-up): the matcher sees it as if generated."""
    g = session_of(sampling)
    if g is not None:
        g.advance(t)


# ------------------------------------------------------------------------------------------------ the matcher
#: llguidance's JSON options: one line, ", " and ": " between items (the form models write), no free whitespace
#: inside the JSON (a weak model can otherwise write newlines until max_tokens), a few blank characters before it.
JSON_OPTIONS = {"whitespace_flexible": False, "item_separator": ", ", "key_separator": ": "}
LEADING_WS = r"/[ \t\r\n]{1,8}/"
MATCHER_LIMITS = None              # llguidance's defaults (LLParserLimits)

_llg = None                        # the llguidance module, False when it is not installed
_lock = threading.Lock()
_tokenizers: dict = {}             # (id(tok), n_vocab, stop ids) -> (tok, LLTokenizer)
_matchers: OrderedDict = OrderedDict()   # (tokenizer key, grammar text) -> a fresh matcher to copy
_MATCHERS_KEPT = 16
_said: set = set()


def _say_once(key: str, text: str) -> None:
    if key not in _said:
        _said.add(key)
        print(f"[strata] response_format: {text}", flush=True)


def llguidance():
    """The llguidance module, imported on first use; None when it is not installed (said once)."""
    global _llg
    if _llg is None:
        try:
            import llguidance as mod
            import llguidance.numpy  # noqa: F401 - the bitmask helpers ship with it
            _llg = mod
        except ImportError:
            _llg = False
            _say_once("no-llguidance", "the Python package llguidance is not installed, so answers are prompted and "
                                       "validated, not constrained (python -m pip install llguidance)")
    return _llg or None


class _Vocab:
    """What llguidance.TokenizerWrapper reads from a tokenizer: every id's bytes (padding as b"", never allowed),
    the special ids (they never match JSON text), the end token and an encoder."""

    def __init__(self, tok, n_vocab: int, stop_ids):
        types = getattr(tok, "token_types", None) or []
        tokens, special = [], []
        n_tok = len(tok.tokens)
        for i in range(n_vocab):
            ty = types[i] if i < len(types) else 1
            if i >= n_tok or ty == 5 or tok.tokens[i] is None:      # 5: UNUSED (Qwen's [PAD...] rows)
                tokens.append(b"")
                continue
            tokens.append(tok.token_bytes(i))
            if ty in (3, 4):                                       # CONTROL, USER_DEFINED (<think>, <tool_call>)
                special.append(i)
        self.tokens = tokens
        self.special_token_ids = special
        self.eos_token_id = min(stop_ids)
        bos = (getattr(tok, "special_ids", None) or {}).get("tokenizer.ggml.bos_token_id")
        self.bos_token_id = bos if isinstance(bos, int) and 0 <= bos < n_vocab else None
        self._tok = tok

    def __call__(self, text):
        if isinstance(text, bytes):
            raise TypeError("text, not bytes")                     # TokenizerWrapper then passes str
        return self._tok.encode(text)


def vocab_size(tok, engine=None) -> int:
    """The engine's vocabulary (its logits rows, padding included): `n_vocab=` on INFO when the engine says it,
    else the tokenizer's (the packs' vocab.json lists the padding rows too: 248320 for Qwen3.6)."""
    n = (getattr(engine, "info", None) or {}).get("n_vocab") if engine is not None else None
    return int(n) if isinstance(n, int) and n > 0 else len(getattr(tok, "tokens", ()) or ())


def lltokenizer(tok, n_vocab: int, stop_ids):
    """The llguidance tokenizer for `tok` (built once: about a second for 248k tokens)."""
    llg = llguidance()
    if llg is None:
        return None
    stops = tuple(sorted(int(s) for s in stop_ids))
    key = (id(tok), n_vocab, stops)
    with _lock:
        hit = _tokenizers.get(key)
        if hit is not None and hit[0] is tok:
            return hit[1]
    if not stops or not hasattr(tok, "token_bytes") or not getattr(tok, "tokens", None):
        return None
    lt = llg.LLTokenizer(llg.TokenizerWrapper(_Vocab(tok, n_vocab, stops)), eos_token=list(stops))
    with _lock:
        _tokenizers[key] = (tok, lt)
    return lt


def schema_of(response_format) -> dict | None:
    """The JSON Schema the answer must match (json_object: any object); None for text / no format."""
    if not isinstance(response_format, dict):
        return None
    kind = response_format.get("type")
    if kind == "json_object":
        return {"type": "object"}
    if kind == "json_schema":
        spec = response_format.get("json_schema")
        if isinstance(spec, dict) and isinstance(spec.get("schema"), dict):
            return spec["schema"]
    return None


def lark_for(schema: dict) -> str:
    """The grammar: a few blank characters, then one JSON value of the schema (llguidance's %json)."""
    body = {k: v for k, v in schema.items() if k != "x-guidance"}
    body["x-guidance"] = dict(JSON_OPTIONS)
    return ("start: LEAD? answer\n"
            f"LEAD: {LEADING_WS}\n"
            "answer: %json " + json.dumps(body, ensure_ascii=False, separators=(",", ":")) + "\n")


class GrammarUnsupported(ValueError):
    """llguidance could not compile the schema (a feature it does not implement: a look-around in a pattern, an
    unknown format, ...).  The request falls back to prompt-and-validate."""


def matcher_for(lltok, schema: dict):
    llg = llguidance()
    grammar = llg.LLMatcher.grammar_from_lark(lark_for(schema))
    key = (id(lltok), grammar)
    with _lock:
        base = _matchers.get(key)
        if base is not None:
            _matchers.move_to_end(key)
    if base is None:
        base = llg.LLMatcher(lltok, grammar, log_level=0)
        if base.is_error():
            raise GrammarUnsupported(base.get_error().strip().splitlines()[0] if base.get_error() else "rejected")
        with _lock:
            _matchers[key] = base
            while len(_matchers) > _MATCHERS_KEPT:
                _matchers.popitem(last=False)
    with _lock:                                    # the kept one is never advanced: each request gets its own copy
        return base.deep_copy()


# ------------------------------------------------------------------------------------------------ one request
class GrammarSession:
    """One request's masks.  `first_mask()` is the mask for the next token (sent after the GEN line, again at the
    start of each further pass of the same reply); `advance(t)` takes a token the engine generated (or the server
    added: a thinking wrap-up) and gives the next mask, or None when no mask is to be sent (`t` ends the reply).

    `gate`: the token that ends the thinking; until it comes every token is allowed.  None: constrained from the
    first token.  A matcher that reaches a dead end (it refused a token, or allows nothing) is not an error here: the
    next masks allow only the end tokens, the reply ends, and the validation after it reports the failure."""

    def __init__(self, matcher, n_vocab: int, stop_ids, gate: int | None = None, drafts: bool = False):
        self.m = matcher
        self.drafts = bool(drafts)         # grammar=2: the engine keeps its drafts, the server checks them (walk)
        self.n_vocab = int(n_vocab)
        self.n_bytes = 4 * ((self.n_vocab + 31) // 32)
        self.stop_ids = frozenset(int(s) for s in stop_ids)
        self.gate = gate
        self.free = gate is not None       # thinking: not constrained yet
        self.done = False                  # the reply's end token was taken while constrained
        self.error = None                  # why the matcher stopped helping (a dead end), for the log
        self.steps = 0                     # masks computed while constrained
        self._all = _all_allowed(self.n_vocab)
        self._ends = _only(self.n_vocab, self.stop_ids)
        self._cache = None                 # the current state's mask (walk reads it; a token taken clears it)

    def first_mask(self) -> bytes:
        return self._mask()

    def advance(self, t: int):
        t = int(t)
        self._cache = None
        if self.free:
            if t in self.stop_ids:
                return None                # the reply ended inside its thinking (a later pass may continue it)
            if t == self.gate:
                self.free = False
            return self._mask()
        if self.done:
            return None
        if t in self.stop_ids:
            self.done = True
            return None
        if self.error is None and not self.m.consume_token(t):
            self._dead(f"the matcher refused token {t}: {self.m.get_error()}")
        return self._mask()

    def walk(self, tokens):
        """grammar=2: take a window's tokens in order while the grammar allows them -> (k, mask, ended).  mask None:
        all were taken (`ended`: the reply ends at them - a stop token, also one inside the thinking).  Else token k is
        the first the grammar refuses: tokens < k are taken, the session is in the state after them and `mask` is that
        state's mask (what the engine redraws row k with).  The thinking is not checked: every token is allowed there,
        and the grammar starts after the gate token, inside the window as well."""
        for i, t in enumerate(int(x) for x in tokens):
            if self.free:
                if t in self.stop_ids:
                    return i + 1, None, True       # the reply ended inside its thinking
                if t == self.gate:
                    self.free = False
                continue
            if self.done:                          # (an engine goes on after the end: only the end tokens)
                return i, self._ends, False
            # the MASK decides, not what the matcher would consume: llguidance's masks allow only the canonical
            # tokenization of forced text (`{"`, not `{` then `"`), its consume_token takes either (seen with
            # llguidance 1.9.1 on serve/test_grammar.py's vocabulary) - and grammar=1 draws from the mask
            mask = self._mask()
            if not (0 <= t < self.n_vocab and (mask[t >> 3] >> (t & 7)) & 1):
                return i, mask, False
            if t in self.stop_ids:                 # (a dead end's mask holds only the end tokens)
                self.done = True
                return i + 1, None, True
            self._cache = None
            if not self.m.consume_token(t):        # (not seen: a token of the mask is consumable)
                self._dead(f"the matcher refused token {t}: {self.m.get_error()}")
        return len(tokens), None, False

    def _dead(self, why: str) -> None:
        if self.error is None:
            self.error = why
            print(f"[strata] response_format grammar: {why}; ending the reply (it is still validated)", flush=True)

    def _mask(self) -> bytes:
        if self.free:
            return self._all
        if self.error is not None:
            return self._ends
        if self._cache is not None:
            return self._cache
        self.steps += 1
        if self.m.is_error():
            self._dead(self.m.get_error() or "matcher error")
            return self._ends
        mask = self.m.compute_bitmask()
        if len(mask) < self.n_bytes:
            self._dead(f"mask of {len(mask)} bytes for {self.n_vocab} tokens")
            return self._ends
        # llguidance sizes it vocab_size // 32 + 1 words: one more word than the engine's when n_vocab is a multiple
        # of 32 (measured: 31044 bytes for 248320 tokens); its bits are past the vocabulary
        mask = mask[:self.n_bytes]
        if not any(mask):
            self._dead("no token can continue the answer")
            return self._ends
        self._cache = _clip(mask, self.n_vocab)
        return self._cache

    def accepting(self) -> bool:
        return not self.free and self.error is None and self.m.is_accepting()


def _all_allowed(n_vocab: int) -> bytes:
    return _clip(b"\xff" * (4 * ((n_vocab + 31) // 32)), n_vocab)


def _only(n_vocab: int, ids) -> bytes:
    out = bytearray(4 * ((n_vocab + 31) // 32))
    for i in ids:
        if 0 <= i < n_vocab:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def _clip(mask: bytes, n_vocab: int) -> bytes:
    """The padding bits past n_vocab cleared (the engine requires them zero)."""
    tail = n_vocab & 31
    if not tail:
        return mask
    out = bytearray(mask)
    last = 4 * (n_vocab >> 5)                     # the last, partial word's first byte
    word = int.from_bytes(out[last:last + 4], "little") & ((1 << tail) - 1)
    out[last:last + 4] = word.to_bytes(4, "little")
    return bytes(out)


def think_end_id(tok, text: str = "</think>"):
    """`</think>` (or the family's own end of thinking: `[/THINK]` for NemoChonk) as one token, or None."""
    try:
        ids = tok.encode(text, parse_special=True)
    except Exception:  # noqa: BLE001 - a tokenizer without it
        return None
    return int(ids[0]) if len(ids) == 1 else None


def available(svc) -> bool:
    """This server answers json_schema / json_object with masks (for a request without tools)."""
    tok = getattr(svc, "tok", None)
    return (engine_can_mask(getattr(svc, "engine", None)) and llguidance() is not None
            and hasattr(tok, "token_bytes") and bool(getattr(tok, "tokens", None)) and bool(getattr(svc, "stop_ids", None)))


def session_for(svc, response_format, thinking: bool):
    """A GrammarSession for this request, or None: prompt-and-validate (the reason is said once in the log).
    Call after prepare_format accepted the schema (an invalid schema is its 400)."""
    schema = schema_of(response_format)
    if schema is None or not available(svc):
        return None
    tok, engine = svc.tok, svc.engine
    gate = None
    if thinking:
        gate = think_end_id(tok, svc.think_end if getattr(svc, "nemochonk", False) else "</think>")
        if gate is None:
            _say_once("no-think-end", "this tokenizer has no single </think> token, so a thinking reply is prompted "
                                      "and validated, not constrained")
            return None
    n_vocab = vocab_size(tok, engine)
    try:
        lt = lltokenizer(tok, n_vocab, svc.stop_ids)
    except Exception as e:  # noqa: BLE001 - a vocabulary llguidance cannot read: the old path
        _say_once("tokenizer", f"llguidance could not read this tokenizer ({e}); answers are prompted and validated")
        return None
    if lt is None:
        return None
    try:
        matcher = matcher_for(lt, schema)
    except (GrammarUnsupported, ValueError) as e:
        print(f"[strata] response_format: llguidance cannot constrain this schema ({e}); the answer is prompted "
              "and validated instead", flush=True)
        return None
    return GrammarSession(matcher, n_vocab, svc.stop_ids, gate=gate, drafts=engine_can_draft(engine))
