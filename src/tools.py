"""The four tools the agent can call. All retrieval is BM25 over the chunks from ingest.py.

Design rule: tools return source text with chunk IDs, never a pre-digested answer.
The agent has to read the evidence and cite it, which is what the evals then check.
Arithmetic (QoQ change, bps) is done here in Python, not by the LLM.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"


def _tok(text: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?%?", text.lower())


def fix_pdf_numbers(text: str) -> str:
    """PDF tables sometimes split numbers ('8 ,453.83', '331. 12'). Found by the stage-4 evals."""
    text = re.sub(r"(\d) ,(\d)", r"\1,\2", text)
    return re.sub(r"(\d)\. (\d)", r"\1.\2", text)


@lru_cache(maxsize=1)
def corpus() -> list[dict]:
    out = []
    for line in open(CHUNKS):
        c = json.loads(line)
        c["text"] = fix_pdf_numbers(c["text"])
        out.append(c)
    return out


@lru_cache(maxsize=1)
def by_id() -> dict[str, dict]:
    return {c["chunk_id"]: c for c in corpus()}


@lru_cache(maxsize=64)
def _index(company: str, quarter: str, kind: str):
    docs = [c for c in corpus() if c["company"] == company and c["quarter"] == quarter
            and ((c["doc_type"] == "transcript") == (kind == "transcript"))]
    return docs, BM25Okapi([_tok(c["text"]) for c in docs])


def _fmt(c: dict) -> dict:
    out = {"chunk_id": c["chunk_id"], "page": c["page"], "text": c["text"]}
    if c["speaker"]:
        out["speaker"] = c["speaker"]
        out["role"] = c["role"]
    else:
        out["document"] = c["doc_type"]
    return out


def search_transcript(company: str, quarter: str, query: str, speaker_role: str = "any", k: int = 6) -> list[dict]:
    docs, bm = _index(company, quarter, "transcript")
    scores = bm.get_scores(_tok(query))
    ranked = sorted(range(len(docs)), key=lambda i: -scores[i])
    hits = [docs[i] for i in ranked if speaker_role == "any" or docs[i]["role"] == speaker_role]
    return [_fmt(c) for c in hits[:k]]


def get_metric(company: str, quarter: str, metric_query: str, k: int = 4) -> list[dict]:
    """Search the official results filings (press release / fact sheet / presentation)."""
    docs, bm = _index(company, quarter, "filing")
    scores = bm.get_scores(_tok(metric_query))
    ranked = sorted(range(len(docs)), key=lambda i: -scores[i])
    return [_fmt(docs[i]) for i in ranked[:k]]


def compare_quarters(metric: str, previous_value: float, current_value: float, unit: str,
                     previous_source_id: str = "", current_source_id: str = "") -> dict:
    """Deterministic change calculation so the LLM never does arithmetic itself.
    v2: carries the chunk IDs the two inputs came from, so a claim built on this
    calculation can cite real documents instead of the calculator."""
    out = {"metric": metric, "previous": previous_value, "current": current_value, "unit": unit,
           "absolute_change": round(current_value - previous_value, 4)}
    srcs = [s for s in (previous_source_id, current_source_id) if s]
    if srcs:
        out["source_ids"] = srcs
    if unit.strip() == "%":
        out["change_bps"] = round((current_value - previous_value) * 100, 1)
        out["note"] = "For % metrics, change is in percentage points / basis points, not % growth."
    elif previous_value:
        out["pct_change"] = round((current_value - previous_value) / abs(previous_value) * 100, 2)
    out["direction"] = "up" if current_value > previous_value else "down" if current_value < previous_value else "flat"
    return out


def get_management_remarks(company: str, quarter: str, max_chunks: int = 14) -> list[dict]:
    """Prepared remarks = management speech before the first analyst question."""
    docs = [c for c in corpus() if c["company"] == company and c["quarter"] == quarter and c["doc_type"] == "transcript"]
    docs.sort(key=lambda c: c["chunk_id"])
    out = []
    for c in docs:
        if c["role"] == "analyst":
            break
        if c["role"] == "management":
            out.append(_fmt(c))
    return out[:max_chunks]


TOOL_FUNCS = {
    "search_transcript": search_transcript,
    "get_metric": get_metric,
    "compare_quarters": compare_quarters,
    "get_management_remarks": get_management_remarks,
}

# Function declarations in the Gemini (OpenAPI subset) format.
TOOL_DECLS = [
    {"name": "search_transcript",
     "description": "Keyword search over the earnings-call transcript for one company and quarter. Returns passages with chunk_id, speaker and role (management/analyst/moderator). Use speaker_role='management' when you need what the company itself said.",
     "parameters": {"type": "object", "properties": {
         "company": {"type": "string"}, "quarter": {"type": "string", "description": "Q1FY27 or Q2FY27"},
         "query": {"type": "string"},
         "speaker_role": {"type": "string", "enum": ["any", "management", "analyst"]}},
         "required": ["company", "quarter", "query"]}},
    {"name": "get_metric",
     "description": "Search the official results filings (press release, fact sheet, presentation) for a reported number such as revenue, margin, NIM, GNPA, PAT. Returns passages with chunk_id and page.",
     "parameters": {"type": "object", "properties": {
         "company": {"type": "string"}, "quarter": {"type": "string"},
         "metric_query": {"type": "string"}}, "required": ["company", "quarter", "metric_query"]}},
    {"name": "compare_quarters",
     "description": "Compute the change between two quarters for a metric. Always use this instead of doing arithmetic yourself. For % metrics it returns basis-point change.",
     "parameters": {"type": "object", "properties": {
         "metric": {"type": "string"}, "previous_value": {"type": "number"},
         "current_value": {"type": "number"}, "unit": {"type": "string", "description": "'%' or a unit like 'INR cr'"}},
         "required": ["metric", "previous_value", "current_value", "unit"]}},
    {"name": "get_management_remarks",
     "description": "Return management's prepared opening remarks (before analyst Q&A) for a company and quarter.",
     "parameters": {"type": "object", "properties": {
         "company": {"type": "string"}, "quarter": {"type": "string"}}, "required": ["company", "quarter"]}},
]


# v2: compare_quarters must say where its inputs came from.
import copy as _copy
TOOL_DECLS_V2 = _copy.deepcopy(TOOL_DECLS)
for _d in TOOL_DECLS_V2:
    if _d["name"] == "compare_quarters":
        _d["description"] += " Pass the chunk_id each input number came from."
        _d["parameters"]["properties"]["previous_source_id"] = {"type": "string", "description": "chunk_id containing previous_value"}
        _d["parameters"]["properties"]["current_source_id"] = {"type": "string", "description": "chunk_id containing current_value"}
        _d["parameters"]["required"] += ["previous_source_id", "current_source_id"]
