"""Build results tables (markdown + JSON) from the scorecards, so README numbers are generated, not typed."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "outputs" / "evals"


def load(v):
    sc = json.loads((EV / f"scorecard_{v}.json").read_text())
    items = json.loads((EV / f"claims_{v}.json").read_text())
    judged = [i for i in items if i.get("judge")]
    full = len(judged) == len(items)
    lab = Counter(i["judge"]["label"] for i in judged)
    n = len(items)
    err = Counter(i.get("error_type") for i in items if i.get("error_type"))
    return {
        "claims": n,
        "judge_complete": full,
        "supported_pct": round(100 * lab["supported"] / n, 1) if full else None,
        "hallucination_pct": round(100 * (lab["unsupported"] + lab["contradicted"]) / n, 1) if full else None,
        "any_error_pct": round(100 * (n - lab["supported"]) / n, 1) if full else None,
        "citation_errors": err["citation_error"] if full else None,
        "unsupported_content": err["unsupported_content"] if full else None,
        "grounding_pct": round(100 * sc["number_grounding_rate"], 1),
        "gold_checked": sc["gold_numbers_checked"],
        "gold_acc_pct": round(100 * sc["gold_numeric_accuracy"], 1),
        "coverage_pct": round(100 * sc["gold_coverage"], 1),
        "calc_citations": sc["claims_citing_a_calculator"],
        "usd_per_note": sc["avg_list_price_usd_per_note"],
        "median_s": sc["median_seconds_per_note"],
        "tokens_per_note": sc["avg_tokens_per_note"],
    }


def fmt(x, suffix=""):
    return "pending" if x is None else f"{x}{suffix}"


def main():
    R = {v: load(v) for v in ("v0", "v1", "v2")}
    rows = [
        ("Claims in 12 notes", "claims", ""),
        ("Claims fully supported by cited source (judge)", "supported_pct", "%"),
        ("**Hallucination rate** (unsupported + contradicted)", "hallucination_pct", "%"),
        ("Any error (incl. partially supported)", "any_error_pct", "%"),
        ("…real fact, wrong chunk cited", "citation_errors", ""),
        ("…content not found in any document", "unsupported_content", ""),
        ("Numbers found in their cited chunk", "grounding_pct", "%"),
        ("Numbers checked against gold set", "gold_checked", ""),
        ("**Numeric accuracy vs gold**", "gold_acc_pct", "%"),
        ("**Gold coverage** (of 96 key numbers)", "coverage_pct", "%"),
        ("Claims citing the calculator instead of a document", "calc_citations", ""),
        ("Cost per note at paid list prices (USD)", "usd_per_note", ""),
        ("Median seconds per note", "median_s", ""),
        ("Tokens per note", "tokens_per_note", ""),
    ]
    md = ["| Metric | v0 baseline (no tools) | v1 agent | v2 agent (fixed) |", "|---|---|---|---|"]
    for label, k, suf in rows:
        md.append(f"| {label} | " + " | ".join(fmt(R[v][k], suf) for v in ("v0", "v1", "v2")) + " |")
    (EV / "results_table.md").write_text("\n".join(md) + "\n")
    (EV / "results.json").write_text(json.dumps(R, indent=2))
    pending = not R["v2"]["judge_complete"]
    note = ("**v2 judge scores are pending**: the Groq free-tier daily token cap was reached on 3 Dec 2026 after "
            "judging v0 and v1; the judge must stay the same model for a fair comparison." if pending else "")
    tpl = (ROOT / "docs" / "README_template.md").read_text()
    (ROOT / "README.md").write_text(tpl.replace("{{RESULTS_TABLE}}", "\n".join(md)).replace("{{PENDING_NOTE}}", note))
    print("\n".join(md))


if __name__ == "__main__":
    main()
