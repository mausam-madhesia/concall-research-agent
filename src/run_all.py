"""Generate notes for all 6 companies x 2 quarters, for a given system version."""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from agent import run_agent
from agent_v2 import run_agent_v2
from baseline import run_baseline

ROOT = Path(__file__).resolve().parents[1]
COMPANIES = ["INFY", "TCS", "HDFCBANK", "KOTAKBANK", "HUL", "ASIANPAINT"]
QUARTERS = ["Q1FY27", "Q2FY27"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("version", choices=["v0", "v1", "v2"])
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    out = ROOT / "outputs" / f"notes_{a.version}"
    out.mkdir(parents=True, exist_ok=True)
    for co in COMPANIES:
        for q in QUARTERS:
            f = out / f"{co}_{q}.json"
            if a.skip_existing and f.exists():
                continue
            print(f"== {a.version} {co} {q}")
            try:
                if a.version == "v0":
                    res = run_baseline(co, q, a.model)
                elif a.version == "v1":
                    res = run_agent(co, q, model=a.model, verbose=False)
                else:
                    res = run_agent_v2(co, q, model=a.model)
            except Exception as e:
                print("   FAILED:", type(e).__name__, str(e)[:300])
                (out / f"{co}_{q}.error.txt").write_text(traceback.format_exc())
                continue
            f.write_text(json.dumps(res, indent=2, ensure_ascii=False))
            (out / f"{co}_{q}.md").write_text(res["markdown"])
            n_claims = 1 + sum(len(res["note"][s]) for s in ("guidance", "margins", "qoq_changes", "risks")) + 1
            if res.get("repair_log"):
                from collections import Counter
                print("   repairs:", dict(Counter(r["fix"] for r in res["repair_log"])))
            print(f"   ok: {n_claims} claims, {res['usage']['input_tokens']} in / {res['usage']['output_tokens']} out tokens, {res['wall_seconds']}s")


if __name__ == "__main__":
    main()
