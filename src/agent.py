"""v1 agent: tool-using research loop, then a schema-constrained write-up.

Phase 1 (research): the model calls tools until it has enough evidence (max N steps).
Phase 2 (write): one call with responseSchema=ResearchNote, given only the evidence it
collected. The note can only cite chunk IDs the agent actually saw.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from llm import Gemini, Usage
from schema import ResearchNote, gemini_schema, to_markdown
from tools import TOOL_DECLS, TOOL_FUNCS

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"INFY": "Infosys", "TCS": "TCS", "HDFCBANK": "HDFC Bank", "KOTAKBANK": "Kotak Mahindra Bank",
         "HUL": "Hindustan Unilever", "ASIANPAINT": "Asian Paints"}
SECTOR = {"INFY": "IT services", "TCS": "IT services", "HDFCBANK": "bank", "KOTAKBANK": "bank",
          "HUL": "FMCG", "ASIANPAINT": "paints / consumer"}

RESEARCH_PROMPT = """You are an equity research analyst covering Indian listed companies.
Task: research {name} ({sector}) for {quarter}. {compare_line}
Company code for tools: {code}.

Use the tools to gather evidence for a research note covering:
1. Headline result of the quarter.
2. Guidance / outlook given by management (numbers if any).
3. Margins (and for banks: NIM, credit cost, asset quality).
4. Key quarter-on-quarter changes (use compare_quarters for any change you report).
5. Risks management or analysts raised.
6. Management tone.

Rules:
- Get reported numbers from get_metric (official filings){both}.
- Use search_transcript with speaker_role='management' for guidance and tone.
- Analyst questions are NOT company guidance.
- Make several focused tool calls. When you have enough evidence, reply with the single word DONE."""

WRITE_PROMPT = """Write the research note for {name} ({code}), quarter {quarter}, as JSON matching the schema.
Use ONLY the evidence below. Every claim must cite the chunk_id(s) that directly support it in source_ids.
Every number in a claim's text must also appear in its numbers list with metric, value, unit and period.
Keep 2-4 claims per section. Be specific and factual.

EVIDENCE (tool results gathered during research):
{evidence}"""


PREV = {"Q2FY27": "Q1FY27", "Q1FY27": None}


def research_prompt(code, quarter):
    prev = PREV[quarter]
    if prev:
        compare_line = f"Compare with the previous quarter {prev} (documents for both quarters are available)."
        both = " for BOTH quarters before comparing"
    else:
        compare_line = ("Only this quarter's documents are available. For quarter-on-quarter changes, use the "
                        "sequential (QoQ) changes stated in the filing or by management; do not invent prior-quarter values.")
        both = ""
    return RESEARCH_PROMPT.format(name=NAMES[code], sector=SECTOR[code], quarter=quarter, code=code,
                                  compare_line=compare_line, both=both)


def run_agent(code: str, quarter: str = "Q2FY27", model: str = "gemini-3.5-flash-lite",
              max_steps: int = 12, verbose: bool = True) -> dict:
    usage = Usage()
    llm = Gemini(model, usage)
    t0 = time.time()
    contents = [{"role": "user", "parts": [{"text": research_prompt(code, quarter)}]}]
    evidence, trace = {}, []
    for step in range(max_steps):
        content, finish = llm.generate(contents, tools=TOOL_DECLS)
        contents.append(content)
        calls = [p["functionCall"] for p in content.get("parts", []) if "functionCall" in p]
        if not calls:
            break
        responses = []
        for call in calls:
            name, args = call["name"], call.get("args", {})
            try:
                result = TOOL_FUNCS[name](**args)
            except Exception as e:  # bad args from the model are returned to it, not crashed on
                result = {"error": f"{type(e).__name__}: {e}"}
            trace.append({"step": step, "tool": name, "args": args,
                          "returned": [r["chunk_id"] for r in result] if isinstance(result, list) else result})
            if verbose:
                print(f"  step {step}: {name}({json.dumps(args)[:110]})")
            if isinstance(result, list):
                for r in result:
                    evidence[r["chunk_id"]] = r
            else:
                evidence[f"calc:{args.get('metric', '')}"] = result
            responses.append({"functionResponse": {"name": name, "response": {"result": result}}})
        contents.append({"role": "user", "parts": responses})

    ev_text = "\n\n".join(
        f"[{cid}] " + (f"({r.get('speaker')}, {r.get('role')}) " if r.get("speaker") else f"({r.get('document', 'calc')}) ")
        + (r["text"] if "text" in r else json.dumps(r))
        for cid, r in evidence.items())
    content, _ = llm.generate([{"role": "user", "parts": [{"text": WRITE_PROMPT.format(
        name=NAMES[code], code=code, quarter=quarter, evidence=ev_text)}]}], response_schema=gemini_schema())
    raw = "".join(p.get("text", "") for p in content.get("parts", []))
    note = ResearchNote.model_validate_json(raw)
    return {"note": note.model_dump(), "markdown": to_markdown(note, NAMES), "trace": trace,
            "evidence_ids": list(evidence), "usage": usage.summary(), "wall_seconds": round(time.time() - t0, 1),
            "model": model, "agent_version": "v1"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("company")
    ap.add_argument("--quarter", default="Q2FY27")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--out", default="outputs/notes_v1")
    a = ap.parse_args()
    res = run_agent(a.company, a.quarter, model=a.model)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.company}_{a.quarter}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    (out / f"{a.company}_{a.quarter}.md").write_text(res["markdown"])
    print(res["markdown"])
    print("\nusage:", res["usage"], "| wall:", res["wall_seconds"], "s")
