"""Run the full eval harness for one system version and write a scorecard.

Usage: python run_eval.py v1 [--minutes 9]   (judge results are cached, so re-run to resume)
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import time
from collections import Counter
from pathlib import Path

from evals.deterministic import check_note, load_gold
from evals.judge import judge_claims
from evals.relocate import relocate
from llm import Usage

ROOT = Path(__file__).resolve().parents[1]


def evaluate(version: str, minutes: float | None = None) -> dict:
    gold = load_gold()
    files = sorted(glob.glob(str(ROOT / f"outputs/notes_{version}/*_Q*FY27.json")))
    notes, det = [], []
    for f in files:
        co, q = Path(f).stem.split("_")
        res = json.load(open(f))
        notes.append(res)
        det.append(check_note(res, co, q, gold))
    items = [dict(c, company=d["company"], quarter=d["quarter"]) for d in det for c in d["claims"]]
    usage = Usage()
    verdicts = judge_claims(items, usage, deadline=time.time() + minutes * 60 if minutes else None)
    for it, v in zip(items, verdicts):
        it["judge"] = v
    pending = sum(v is None for v in verdicts)
    try:
        relocate(items, usage, allow_api=(pending == 0))
    except RuntimeError as e:  # e.g. daily quota: keep cached results, report the rest as pending
        print("relocation incomplete:", str(e)[:120])

    judged = [it for it in items if it["judge"]]
    labels = Counter(it["judge"]["label"] for it in judged)
    n = len(judged) or 1
    nums = [num for it in items for num in it["numbers"]]
    grounding = Counter(num["grounding"] for num in nums)
    gold_checked = [num for num in nums if num["gold"]]
    gold_ok = [num for num in gold_checked if any(g["correct"] for g in num["gold"])]
    covered = {(it["company"], it["quarter"], g["gold_metric"]) for it in items for num in it["numbers"]
               for g in num["gold"] if g["correct"]}
    n_gold = sum(len(v) for k, v in gold.items() if any(Path(f).stem == f"{k[0]}_{k[1]}" for f in files))
    cite_bad = [it for it in items if it["citation_issues"]]
    report = {
        "version": version, "notes": len(notes), "claims": len(items), "claims_judged": len(judged),
        "claims_pending_judge": pending,
        "judge_labels": dict(labels),
        "hallucination_rate": round((labels["unsupported"] + labels["contradicted"]) / n, 4),
        "strict_error_rate_incl_partial": round((labels["unsupported"] + labels["contradicted"] + labels["partially_supported"]) / n, 4),
        "attribution_errors": sum(1 for it in judged if it["judge"].get("attribution_error")),
        "claims_with_citation_issues": len(cite_bad),
        "claims_citing_a_calculator": sum(1 for it in items if any(c.startswith("calc:") for c in it["source_ids"])),
        "error_types": dict(Counter(it.get("error_type") for it in items if it.get("error_type"))),
        "citation_issue_types": dict(Counter(i.split(":")[0] for it in items for i in it["citation_issues"])),
        "numbers": len(nums),
        "number_grounding": dict(grounding),
        "number_grounding_rate": round((grounding["grounded_in_cited"] + grounding["derived_by_tool"]) / max(len(nums), 1), 4),
        "gold_numbers_checked": len(gold_checked),
        "gold_numeric_accuracy": round(len(gold_ok) / max(len(gold_checked), 1), 4),
        "gold_coverage": round(len(covered) / max(n_gold, 1), 4), "gold_metrics_total": n_gold,
        "unlisted_numbers_in_text": sum(len(it["unlisted_numbers_in_text"]) for it in items),
        "avg_list_price_usd_per_note": round(st.mean(r["usage"]["list_price_usd"] for r in notes), 5),
        "avg_seconds_per_note": round(st.mean(r["wall_seconds"] for r in notes), 1),
        "median_seconds_per_note": round(st.median(r["wall_seconds"] for r in notes), 1),
        "avg_tokens_per_note": round(st.mean(r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in notes)),
        "judge_usage_this_run": usage.summary(),
    }
    out = ROOT / "outputs" / "evals"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"scorecard_{version}.json").write_text(json.dumps(report, indent=2))
    (out / f"claims_{version}.json").write_text(json.dumps(items, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("version")
    ap.add_argument("--minutes", type=float, default=9)
    a = ap.parse_args()
    print(json.dumps(evaluate(a.version, a.minutes), indent=2))
