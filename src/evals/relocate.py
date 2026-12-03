"""Second-pass check for claims the judge did NOT mark supported.

Question: is the claim false, or just cited to the wrong chunk?
Retrieve the 8 most relevant chunks for the claim from ALL of the company's documents
(both quarters) and ask the same judge again. If it is now supported, the error is a
citation error (fact is real); if not, it's a fabrication / unsupported content.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evals.judge import PROMPT, Pacer, JUDGE_MODEL  # noqa: E402
from llm import Groq, Usage  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402
from tools import _tok, corpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs" / "relocate_cache.json"


def relocate(items, usage: Usage, allow_api: bool = True):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    llm, pacer = Groq(JUDGE_MODEL, usage), Pacer()
    for it in items:
        j = it.get("judge") or {}
        if j.get("label") in (None, "supported"):
            continue
        key = j["key"]
        if key not in cache and not allow_api:
            continue
        if key not in cache:
            docs = [c for c in corpus() if c["company"] == it["company"]]
            bm = BM25Okapi([_tok(c["text"]) for c in docs])
            sc = bm.get_scores(_tok(it["text"]))
            top = [docs[i] for i in sorted(range(len(docs)), key=lambda i: -sc[i])[:8]]
            src = "\n\n".join(f"[{d['chunk_id']}] " + (f"speaker: {d['speaker']} ({d['role']})\n" if d["speaker"] else f"document: {d['doc_type']}\n") + d["text"] for d in top)
            msg = PROMPT.format(section=it["section"], claim=it["text"], sources=src)
            pacer.wait(len(msg) // 3 + 400)
            b = usage.input_tokens + usage.output_tokens
            d = json.loads(llm.chat([{"role": "user", "content": msg}], max_tokens=1200))
            pacer.add(usage.input_tokens + usage.output_tokens - b)
            cache[key] = {"label_with_retrieved_sources": d.get("label"), "issue": d.get("issue", ""),
                          "retrieved": [t["chunk_id"] for t in top]}
            CACHE.write_text(json.dumps(cache, indent=2))
        r = cache[key]
        it["relocated"] = r
        it["error_type"] = ("citation_error" if r["label_with_retrieved_sources"] == "supported"
                            else "unsupported_content")
    return items
