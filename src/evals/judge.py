"""LLM judge for claim support, run on a different provider/model family (Groq gpt-oss-120b)
than the agent (Google Gemini), so the system is not grading its own homework.

Each claim is judged ONLY against the chunks it cites. Results are cached by
(claim text, cited ids) so re-runs only pay for new claims.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm import Groq, Usage  # noqa: E402
from tools import by_id  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "judge_cache.jsonl"
JUDGE_MODEL = "openai/gpt-oss-120b"

PROMPT = """You are a strict fact-checker for equity research notes.
Decide whether the CLAIM is supported by the SOURCE passages it cites. Use only the sources, not outside knowledge.

Labels:
- "supported": every factual part of the claim (numbers, direction, who said it, time period) is stated in or directly follows from the sources.
- "partially_supported": the core is supported but some detail (a number, period, attribution, or qualifier) is missing from the sources or overstated.
- "unsupported": the sources do not contain the claim's main point.
- "contradicted": the sources say something incompatible with the claim (wrong number, wrong direction, wrong period, or an analyst's view presented as management's).

Also report:
- "attribution_error": true if the claim presents something as company/management guidance or statement but the source speaker is an analyst or moderator.
- "issue": empty string if supported, else one short sentence naming exactly what is wrong.

Reply with JSON only: {{"label": "...", "attribution_error": false, "issue": "..."}}

SECTION OF NOTE: {section}
CLAIM: {claim}

SOURCES:
{sources}"""


def _key(claim_text, ids):
    return hashlib.sha1((claim_text + "|" + ",".join(sorted(ids))).encode()).hexdigest()[:16]


def load_cache():
    out = {}
    if CACHE.exists():
        for line in open(CACHE):
            d = json.loads(line)
            out[d["key"]] = d
    return out


MAX_PROMPT_TOKENS = 5000  # Groq free tier: 8k tokens/minute for this model, incl. reasoning + output


def trim_sources(docs, claim_text, budget_chars):
    """Keep the sentences most related to the claim (and every sentence holding one of its numbers)."""
    import re as _re
    from evals.deterministic import numbers_in, same
    claim_words = set(_re.findall(r"[a-z]{4,}", claim_text.lower()))
    claim_nums = numbers_in(claim_text)
    per_doc = max(budget_chars // max(len(docs), 1), 400)
    out = []
    for d in docs:
        sents = _re.split(r"(?<=[.!?])\s+", d["text"])
        def score(sn):
            has_num = any(same(x, y) for x in numbers_in(sn) for y in claim_nums)
            return (has_num, len(claim_words & set(_re.findall(r"[a-z]{4,}", sn.lower()))))
        ranked = sorted(range(len(sents)), key=lambda i: score(sents[i]), reverse=True)
        keep, size = set(), 0
        for i in ranked:
            if size + len(sents[i]) > per_doc and keep:
                break
            keep.add(i)
            size += len(sents[i])
        out.append(dict(d, text=" ... ".join(sents[i] for i in sorted(keep)) + " [trimmed]"))
    return out


class Pacer:
    """Groq free tier allows ~8k tokens/minute on this model; stay under it."""

    def __init__(self, tpm=6500):
        self.tpm, self.events = tpm, []

    def wait(self, est):
        est = min(est, self.tpm)
        while True:
            now = time.time()
            self.events = [(t, n) for t, n in self.events if now - t < 60]
            if sum(n for _, n in self.events) + est <= self.tpm:
                return
            time.sleep(2)

    def add(self, n):
        self.events.append((time.time(), n))


def judge_claims(items, usage: Usage, deadline: float | None = None):
    """items: list of dicts with section, text, source_ids. Returns list of verdicts (None if not judged yet)."""
    cache, ids = load_cache(), by_id()
    llm, pacer = Groq(JUDGE_MODEL, usage), Pacer()
    out = []
    for it in items:
        k = _key(it["text"], it["source_ids"])
        if k in cache:
            out.append(cache[k])
            continue
        if deadline and time.time() > deadline:
            out.append(None)
            continue
        docs = [ids[c] for c in it["source_ids"] if c in ids]
        if not docs:
            v = {"key": k, "label": "unsupported", "attribution_error": False,
                 "issue": "claim cites no existing document chunk", "judged_by": "rule"}
        else:
            def build(ds):
                src = "\n\n".join(f"[{d['chunk_id']}] " + (f"speaker: {d['speaker']} ({d['role']})\n" if d["speaker"] else f"document: {d['doc_type']}\n") + d["text"] for d in ds)
                return PROMPT.format(section=it["section"], claim=it["text"], sources=src)
            msg = build(docs)
            trimmed = False
            if len(msg) // 3 > MAX_PROMPT_TOKENS:
                msg, trimmed = build(trim_sources(docs, it["text"], (MAX_PROMPT_TOKENS - 600) * 3)), True
            est = len(msg) // 3 + 400
            pacer.wait(est)
            before = usage.input_tokens + usage.output_tokens
            raw = llm.chat([{"role": "user", "content": msg}], max_tokens=1200)
            pacer.add(usage.input_tokens + usage.output_tokens - before)
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                d = {"label": "unparseable", "attribution_error": False, "issue": raw[:200]}
            v = {"key": k, "label": d.get("label"), "attribution_error": bool(d.get("attribution_error")),
                 "issue": d.get("issue", ""), "judged_by": JUDGE_MODEL, "sources_trimmed": trimmed}
        with open(CACHE, "a") as f:
            f.write(json.dumps(v) + "\n")
        cache[k] = v
        out.append(v)
    return out
