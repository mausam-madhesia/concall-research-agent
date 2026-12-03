"""v2 agent. Same model and tools as v1, plus fixes for each failure the stage-4 evals found:

  F1 calculator citations  -> compare_quarters carries input chunk IDs; 'calc:' citations are
                              replaced by those document IDs after writing.
  F2 wrong-chunk citations -> after writing, code checks every number against its cited chunks
                              and repairs the citation from the gathered evidence. Numeric claims
                              whose numbers exist in no evidence chunk are dropped (and logged).
  F3 tone embellishment    -> tone must list verbatim management quotes; quotes are verified
                              in code; the rationale may only use what the quotes say.
  F4 low coverage (54%)    -> a sector checklist of standard KPIs; the harness retrieves each one
                              from the filings before the write step (not left to the model).
  F5 split PDF numbers     -> fixed at corpus load (tools.fix_pdf_numbers).

Note on F4: the checklist names standard sector KPIs. The gold set was built from the same
headline KPIs, so part of any coverage gain is the checklist doing its job on known metrics.
"""
from __future__ import annotations

import json
import re
import time

from agent import NAMES, SECTOR, research_prompt
from evals.deterministic import numbers_in, same
from llm import Gemini, Usage
from rank_bm25 import BM25Okapi
from schema import ResearchNote, gemini_schema_v2, to_markdown
from tools import TOOL_DECLS_V2, TOOL_FUNCS, _tok, by_id, get_metric

CHECKLIST = {
    "IT services": ["revenue in INR and USD", "constant currency growth YoY and QoQ", "operating margin",
                    "total contract value / large deal TCV", "AI revenue", "net profit", "attrition", "headcount / workforce",
                    "revenue growth guidance", "operating margin guidance"],
    "bank": ["net interest income", "net interest margin NIM", "profit after tax PAT standalone consolidated",
             "cost to income ratio", "credit cost", "gross NPA GNPA", "net NPA NNPA", "CASA ratio",
             "advances growth", "deposits growth", "capital adequacy ratio"],
    "FMCG": ["turnover", "underlying sales growth USG", "underlying volume growth UVG", "EBITDA", "EBITDA margin",
             "profit after tax before exceptional items", "reported profit after tax", "margin guidance"],
    "paints / consumer": ["consolidated net sales", "consolidated PBDIT margin", "decorative volume growth value growth",
                          "industrial coatings value growth", "consolidated net profit", "standalone net sales margin",
                          "volume growth guidance", "margin guidance band"],
}

EXTRA_RULES = """
Additional rules (v2):
- When you call compare_quarters, pass previous_source_id and current_source_id: the chunk_ids the two numbers came from.
- Pull each of these standard metrics from the filings with get_metric: {checklist}."""

WRITE_PROMPT_V2 = """Write the research note for {name} ({code}), quarter {quarter}, as JSON matching the schema.
Use ONLY the evidence below.

Citation rules:
- Every claim cites, in source_ids, the document chunk_id(s) whose text contains its facts. Never cite 'calc:' entries;
  for a computed change, cite the chunks of both input numbers (listed in that calc's source_ids).
- Every number in a claim's text must appear in its numbers list, and must literally appear in a cited chunk
  (or be the output of a calc whose inputs you cite).

Coverage rules:
- Report every metric from this checklist that the evidence contains, for this quarter: {checklist}.
  Section meaning: headline = the 1-2 most important results; margins = profitability, margins and (for banks)
  NIM, credit cost, asset quality, capital; qoq_changes = ONLY quarter-on-quarter (sequential) comparisons;
  year-on-year results belong in headline or margins, not qoq_changes. Use 3-6 claims in margins and qoq_changes
  so that the checklist metrics are covered; a claim may carry several numbers.
- Guidance = what management or the filing states about the future. Analyst questions are never guidance.
- Risks = business risks discussed by management or raised by analysts on the call. Never use the legal
  'forward-looking statements' / safe-harbour disclaimer as a risk.

Management tone rules:
- First fill evidence_quotes with 2-4 short VERBATIM quotes (copied exactly) from management chunks.
- The tone rationale may only summarise what those quotes say. Do not add themes that are not in the quotes.
- Cite the quote chunks in the rationale's source_ids.

EVIDENCE:
{evidence}"""


def _norm(s: str) -> str:
    """Compare quotes on words only: PDF text and model output differ in quotes/dashes/spacing."""
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def repair(note: ResearchNote, evidence: dict) -> tuple[ResearchNote, list[dict]]:
    """F1 + F2 + F3: deterministic post-write checks and fixes. Returns the note and a repair log."""
    ids = by_id()
    log = []
    calcs = {k: v for k, v in evidence.items() if k.startswith("calc:")}
    doc_ev = [k for k in evidence if k in ids]
    bm = BM25Okapi([_tok(ids[k]["text"]) for k in doc_ev]) if doc_ev else None
    calc_vals = [float(v[f]) for v in calcs.values() for f in ("absolute_change", "change_bps", "pct_change")
                 if isinstance(v.get(f), (int, float))]

    # F3: keep only quotes that really appear (verbatim) in a management chunk
    tone = note.management_tone
    # management = call transcript management turns, or the filing (press-release quotes are by the MD/CEO)
    good = [q for q in tone.evidence_quotes if q.chunk_id in ids and ids[q.chunk_id]["role"] in ("management", "filing")
            and len(_norm(q.quote).split()) >= 4 and _norm(q.quote) in _norm(ids[q.chunk_id]["text"])]
    if len(good) != len(tone.evidence_quotes):
        log.append({"fix": "F3_dropped_unverifiable_quotes", "dropped": len(tone.evidence_quotes) - len(good)})
    tone.evidence_quotes = good
    tone.rationale.source_ids = sorted({q.chunk_id for q in good} | {c for c in tone.rationale.source_ids if c in ids})

    def fix_claim(section, claim):
        # F1: calc citations -> the calc's input chunks
        new_ids = []
        for cid in claim.source_ids:
            if cid.startswith("calc:"):
                srcs = calcs.get(cid, {}).get("source_ids", [])
                new_ids += [s for s in srcs if s in ids]
                log.append({"fix": "F1_calc_citation_replaced", "section": section, "calc": cid, "with": srcs})
            elif cid in ids:
                new_ids.append(cid)
            else:
                log.append({"fix": "F2_removed_nonexistent_citation", "section": section, "id": cid})
        claim.source_ids = list(dict.fromkeys(new_ids))
        # F2: every number must be in a cited chunk; otherwise find the chunk that has it
        for n in claim.numbers:
            cited_nums = [x for c in claim.source_ids for x in numbers_in(ids[c]["text"])]
            if any(same(n.value, x) for x in cited_nums) or any(same(n.value, x) for x in calc_vals):
                continue
            holders = [k for k in doc_ev if any(same(n.value, x) for x in numbers_in(ids[k]["text"]))]
            if holders:
                scores = bm.get_scores(_tok(claim.text + " " + n.metric))
                best = max(holders, key=lambda k: scores[doc_ev.index(k)])
                claim.source_ids.append(best)
                log.append({"fix": "F2_citation_added", "section": section, "number": n.value, "added": best})
            else:
                log.append({"fix": "F2_number_not_in_evidence", "section": section, "number": n.value, "claim": claim.text})
                return None  # unverifiable number -> drop the claim rather than publish it
        if not claim.source_ids:
            log.append({"fix": "F2_dropped_uncited_claim", "section": section, "claim": claim.text})
            return None
        return claim

    for sec in ("guidance", "margins", "qoq_changes", "risks"):
        setattr(note, sec, [c for c in (fix_claim(sec, c) for c in getattr(note, sec)) if c is not None])
    fixed = fix_claim("headline", note.headline)
    if fixed is None:  # keep a headline, but mark it rather than silently dropping
        log.append({"fix": "headline_unverified"})
    return note, log


def run_agent_v2(code: str, quarter: str = "Q2FY27", model: str = "gemini-3.5-flash-lite",
                 max_steps: int = 12, verbose: bool = False) -> dict:
    usage = Usage()
    llm = Gemini(model, usage)
    t0 = time.time()
    checklist = CHECKLIST[SECTOR[code]]
    prompt = research_prompt(code, quarter) + EXTRA_RULES.format(checklist="; ".join(checklist))
    contents = [{"role": "user", "parts": [{"text": prompt}]}]
    evidence, trace = {}, []
    for step in range(max_steps):
        content, _ = llm.generate(contents, tools=TOOL_DECLS_V2)
        contents.append(content)
        calls = [p["functionCall"] for p in content.get("parts", []) if "functionCall" in p]
        if not calls:
            break
        responses = []
        for call in calls:
            name, args = call["name"], call.get("args", {})
            try:
                result = TOOL_FUNCS[name](**args)
            except Exception as e:
                result = {"error": f"{type(e).__name__}: {e}"}
            trace.append({"step": step, "tool": name, "args": args,
                          "returned": [r["chunk_id"] for r in result] if isinstance(result, list) else result})
            if isinstance(result, list):
                for r in result:
                    evidence[r["chunk_id"]] = r
            else:
                evidence[f"calc:{args.get('metric', '')}"] = result
            responses.append({"functionResponse": {"name": name, "response": {"result": result}}})
        contents.append({"role": "user", "parts": responses})

    # F4: guaranteed retrieval of every checklist metric, done by the harness, not the model
    for metric in checklist:
        for r in get_metric(code, quarter, metric, k=2):
            if r["chunk_id"] not in evidence:
                evidence[r["chunk_id"]] = r
                trace.append({"step": "checklist", "tool": "get_metric", "args": {"metric_query": metric}, "returned": [r["chunk_id"]]})

    ev_text = "\n\n".join(
        f"[{cid}] " + (f"({r.get('speaker')}, {r.get('role')}) " if r.get("speaker") else f"({r.get('document', 'calc')}) ")
        + (r["text"] if "text" in r else json.dumps(r)) for cid, r in evidence.items())
    content, _ = llm.generate([{"role": "user", "parts": [{"text": WRITE_PROMPT_V2.format(
        name=NAMES[code], code=code, quarter=quarter, checklist="; ".join(checklist), evidence=ev_text)}]}],
        response_schema=gemini_schema_v2())
    raw = "".join(p.get("text", "") for p in content.get("parts", []))
    note, log = repair(ResearchNote.model_validate_json(raw), evidence)
    return {"note": note.model_dump(), "markdown": to_markdown(note, NAMES), "trace": trace,
            "evidence_ids": [k for k in evidence if not k.startswith("calc:")], "repair_log": log,
            "usage": usage.summary(), "wall_seconds": round(time.time() - t0, 1), "model": model, "agent_version": "v2"}
