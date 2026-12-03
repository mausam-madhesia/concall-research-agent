"""v0 baseline: the 'chat with PDF' approach.

No tools, no retrieval. Paste every chunk of the quarter's transcript and filings
(with their chunk IDs, so citations can still be checked) into one prompt and ask
for the same structured note. This is what the agent is compared against.
"""
from __future__ import annotations

import json
import time

from agent import NAMES, SECTOR
from llm import Gemini, Usage
from schema import ResearchNote, gemini_schema, to_markdown
from tools import corpus

PROMPT = """You are an equity research analyst. Write a research note for {name} ({sector}), quarter {quarter},
as JSON matching the schema. Sections: headline, guidance, margins, qoq_changes, risks, management_tone.
Every claim must cite the chunk_id(s) that support it in source_ids, and list every number it mentions.
Keep 2-4 claims per section.

DOCUMENTS (each passage starts with its chunk_id):
{docs}"""


def run_baseline(code: str, quarter: str, model: str = "gemini-3.5-flash-lite") -> dict:
    usage = Usage()
    llm = Gemini(model, usage)
    t0 = time.time()
    chunks = [c for c in corpus() if c["company"] == code and c["quarter"] == quarter]
    docs = "\n\n".join(f"[{c['chunk_id']}] " + (f"({c['speaker']}) " if c["speaker"] else f"({c['doc_type']}) ") + c["text"]
                       for c in chunks)
    content, _ = llm.generate([{"role": "user", "parts": [{"text": PROMPT.format(
        name=NAMES[code], sector=SECTOR[code], quarter=quarter, docs=docs)}]}], response_schema=gemini_schema())
    raw = "".join(p.get("text", "") for p in content.get("parts", []))
    note = ResearchNote.model_validate_json(raw)
    return {"note": note.model_dump(), "markdown": to_markdown(note, NAMES), "trace": [],
            "evidence_ids": [c["chunk_id"] for c in chunks], "usage": usage.summary(),
            "wall_seconds": round(time.time() - t0, 1), "model": model, "agent_version": "v0"}
