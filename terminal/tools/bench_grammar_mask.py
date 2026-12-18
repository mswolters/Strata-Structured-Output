#!/usr/bin/env python3
"""Per-token cost of grammar-constrained decoding on the server side (serve/grammar.py, #3758).

Builds the llguidance tokenizer over a real model vocabulary (a pack's tokenizer directory) or a synthetic one of the
same size, then walks a JSON answer for a typical schema token by token, timing for each step what the server does
between reading `T <id>` and writing the next line: consume_token + compute_bitmask (GrammarSession.advance) and the
hex encoding of the MASK line.

    python terminal/tools/bench_grammar_mask.py --tokenizer ~/Models/Strata/packs/<pack>/tokenizer
    python terminal/tools/bench_grammar_mask.py --synthetic 248320
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve import grammar  # noqa: E402

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 40},
        "age": {"type": "integer", "minimum": 0},
        "status": {"enum": ["active", "inactive", "banned"]},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "address": {"type": "object",
                    "properties": {"city": {"type": "string"}, "zip": {"type": "string", "pattern": "^[0-9]{5}$"}},
                    "required": ["city", "zip"], "additionalProperties": False},
    },
    "required": ["name", "age", "status", "tags", "address"],
    "additionalProperties": False,
}
ANSWER = {"name": "Ada Lovelace", "age": 36, "status": "active", "tags": ["math", "engines", "poetry"],
          "address": {"city": "London", "zip": "12345"}}


def real_tokenizer(path: Path):
    import strata_tokenizer as ST
    vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (path / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((path / "token_type.json").read_text())
    cfg = json.loads((path / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(tokens, merges, types, cfg.get("pre") or "qwen35", cfg.get("special_ids") or None)


class SyntheticTok:
    """n tokens: the 256 bytes, then printable ASCII pairs and triples, then filler words; the last one an end token."""

    def __init__(self, n: int):
        toks = [bytes([b]) for b in range(256)]
        alpha = [bytes([c]) for c in range(32, 127)]
        for a in alpha:
            for b in alpha:
                toks.append(a + b)
        i = 0
        while len(toks) < n - 1:
            toks.append(b" w%dx" % i)
            i += 1
        toks.append(b"<|end|>")
        self.tokens = [t.decode("latin-1") for t in toks]
        self._b = toks
        self.token_types = [1] * (n - 1) + [3]
        self.end = n - 1
        self.ids = {t: i for i, t in enumerate(toks)}

    def token_bytes(self, i):
        return self._b[i]

    def encode(self, text, parse_special=False):
        if parse_special and text == "<|end|>":
            return [self.end]
        b, out, i = text.encode(), [], 0
        while i < len(b):
            two = self.ids.get(b[i:i + 2])
            if two is not None and i + 1 < len(b):
                out.append(two)
                i += 2
            else:
                out.append(b[i])
                i += 1
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--synthetic", type=int, default=248320)
    ap.add_argument("--repeat", type=int, default=20)
    a = ap.parse_args()
    if a.tokenizer:
        tok = real_tokenizer(a.tokenizer.expanduser())
        stops = {tok.encode(m, parse_special=True)[0] for m in ("<|im_end|>", "<|endoftext|>")}
        what = f"real tokenizer {a.tokenizer.expanduser().resolve().parent.name}"
    else:
        tok = SyntheticTok(a.synthetic)
        stops = {tok.end}
        what = "synthetic tokenizer"
    n_vocab = len(tok.tokens)
    t0 = time.perf_counter()
    lt = grammar.lltokenizer(tok, n_vocab, stops)
    build_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    matcher = grammar.matcher_for(lt, SCHEMA)
    compile_ms = (time.perf_counter() - t0) * 1e3
    text = json.dumps(ANSWER, ensure_ascii=False, separators=(", ", ": "))
    ids = tok.encode(text)
    adv, hexs, firsts = [], [], []
    for _ in range(a.repeat):
        s = grammar.GrammarSession(matcher_for_copy(lt), n_vocab, stops)
        t0 = time.perf_counter()
        m = s.first_mask()
        firsts.append(time.perf_counter() - t0)
        for t in ids:
            assert m[t >> 3] >> (t & 7) & 1, f"token {t} not allowed"
            t0 = time.perf_counter()
            m = s.advance(t)
            t1 = time.perf_counter()
            line = grammar.mask_line(m)
            t2 = time.perf_counter()
            adv.append(t1 - t0)
            hexs.append(t2 - t1)
        assert s.accepting(), "the answer did not complete the grammar"
        assert s.advance(min(stops)) is None and s.done
    us = lambda xs: (statistics.median(xs) * 1e6, sorted(xs)[int(len(xs) * 0.95)] * 1e6, max(xs) * 1e6)  # noqa: E731
    print(f"{what}: n_vocab {n_vocab}, MASK line {len(line)} bytes, answer {len(ids)} tokens x {a.repeat} runs")
    print(f"host: {cpu_name()} / {platform.platform()} / Python {platform.python_version()}"
          f" / llguidance {grammar.llguidance().__version__}")
    print(f"LLTokenizer build {build_s:.2f} s (once per server), first matcher compile {compile_ms:.1f} ms "
          f"(then cached; a request deep-copies it)")
    print("per step, microseconds   median     p95     max")
    for name, xs in (("first_mask", firsts), ("advance (consume+mask)", adv), ("hex MASK line", hexs),
                     ("advance + hex", [x + y for x, y in zip(adv, hexs)])):
        med, p95, mx = us(xs)
        print(f"  {name:<22} {med:8.1f} {p95:8.1f} {mx:8.1f}")
    return 0


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def matcher_for_copy(lt):
    return grammar.matcher_for(lt, SCHEMA)


if __name__ == "__main__":
    raise SystemExit(main())
