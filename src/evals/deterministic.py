"""Deterministic (no-LLM) checks for a research note.

1. Citation checks  - does every cited chunk exist, belong to this company, and was it
                      actually retrieved? Is 'guidance' backed by management, not analysts?
2. Number grounding - does every number in the note literally appear in the text it cites
                      (or come from the compare_quarters tool)? If it appears elsewhere in
                      the company's documents but not in the cited chunk, that's a
                      citation error; if it appears nowhere, it's an ungrounded number.
3. Gold accuracy    - for numbers that map to one of the 96 gold metrics, is the value right?
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import by_id, corpus  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NUM_RE = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?")


def fix_pdf_numbers(text: str) -> str:
    """PDF tables sometimes split numbers: '8 ,453.83' or '331. 12'."""
    text = re.sub(r"(\d) ,(\d)", r"\1,\2", text)
    return re.sub(r"(\d)\. (\d)", r"\1.\2", text)


def numbers_in(text: str) -> list[float]:
    text = fix_pdf_numbers(text)
    out = []
    for m in NUM_RE.finditer(text):
        try:
            out.append(float(m.group().replace(",", "")))
        except ValueError:
            pass
    return out


def same(a: float, b: float) -> bool:
    """Equal allowing for rounding to the precision either side was written at, and sign
    (a 'decline of 10 bps' may be stored as -10 or 10)."""
    a, b = abs(a), abs(b)
    if abs(a - b) < 1e-9:
        return True
    for decimals in (0, 1, 2):
        if round(a, decimals) == round(b, decimals) and (a == round(a, decimals) or b == round(b, decimals)):
            return True
    return False


# ---------- unit normalisation (money only) ----------
def money_base(value: float, unit: str):
    """Return (currency, value_in_base) with INR in crore and USD in million, or None."""
    u = unit.lower().replace("₹", "inr ").replace("$", "usd ").replace("rs", "inr")
    cur = "INR" if "inr" in u else "USD" if "usd" in u else None
    if cur is None:
        return None
    if "lakh" in u:
        mult = 1e5 if cur == "INR" else None
    elif "cr" in u:
        mult = 1.0 if cur == "INR" else None
    elif "bn" in u or "billion" in u:
        mult = 100.0 if cur == "INR" else 1000.0
    elif "mn" in u or "million" in u:
        mult = 0.1 if cur == "INR" else 1.0
    else:
        return None
    return (cur, value * mult) if mult else None


# ---------- gold metric matching ----------
G = lambda *any_of, all_of=(), none_of=(), kind="pct": dict(any_of=any_of, all_of=all_of, none_of=none_of, kind=kind)  # noqa: E731
SEGMENTS = ("home care", "beauty", "personal care", "foods", "wellbeing", "segment", "international", "home decor",
            "bfsi", "retail", "manufacturing", "communication", "vertical", "region")
CHANGE_WORDS = ("increase", "decrease", "change", "expansion", "decline", "improvement", "contraction", "bps", "basis point", "delta")
FORWARD = ("guidance", "guided", "outlook", "expect", "band", "target", "range", "aspiration")
GOLD_RULES = {
    "revenue_usd": G("revenue", kind="USD", none_of=("ai",) + SEGMENTS),
    "revenue_inr": G("revenue", kind="INR", none_of=("ai",) + SEGMENTS),
    "cc_growth_yoy": G("constant currency", "cc", all_of=(("yoy", "year"),), none_of=SEGMENTS),
    "cc_growth_qoq": G("constant currency", "cc", all_of=(("qoq", "sequential", "quarter-on-quarter", "quarter on quarter"),), none_of=SEGMENTS),
    "operating_margin": G("operating margin", none_of=CHANGE_WORDS),
    "large_deal_tcv": G("tcv", "large deal", kind="USD"),
    "tcv": G("tcv", "contract value", kind="USD"),
    "ai_revenue_share": G("ai", none_of=("growth", "grew") + CHANGE_WORDS),
    "ai_revenue_annualized": G("ai", kind="USD"),
    "guidance_revenue_cc": G("revenue", all_of=(FORWARD,)),
    "guidance_operating_margin": G("margin", all_of=(FORWARD,)),
    "net_profit": G("net profit", "net income", "pat", "profit after tax", kind="INR"),
    "attrition_ltm": G("attrition",),
    "headcount": G("headcount", "workforce", "employees", kind="count"),
    "nii": G("net interest income", "nii", kind="INR", none_of=("growth",)),
    "nim": G("net interest margin", "nim", none_of=CHANGE_WORDS),
    "nim_total_assets": G("net interest margin", "nim", none_of=("earning",) + CHANGE_WORDS),
    "cost_to_income": G("cost-to-income", "cost to income", none_of=CHANGE_WORDS),
    "credit_cost": G("credit cost", none_of=CHANGE_WORDS),
    "pat": G("pat", "profit after tax", "net profit", kind="INR", none_of=("consolidated",)),  # HDFC gold PAT is standalone
    "pat_standalone": G("pat", "profit after tax", "net profit", "profit", kind="INR", none_of=("consolidated",)),
    "pat_consolidated": G("pat", "profit after tax", "net profit", "profit", kind="INR", none_of=("standalone", "pbdit", "ebitda", "before tax")),
    "pat_bei": G("pat", "profit after tax", "profit", kind="INR", none_of=("reported", "pbdit", "ebitda", "before tax")),
    "pat_reported": G("pat", "profit after tax", "profit", kind="INR", none_of=("before exceptional", "bei", "pbdit", "ebitda", "before tax")),
    "eop_deposits_growth_yoy": G("deposit", none_of=("average", "casa", "qoq", "sequential", "q-o-q")),
    "casa_ratio": G("casa", none_of=("growth", "grew", "average", "q-o-q", "qoq")),
    "gross_advances_growth_yoy": G("advances", "loan", none_of=("qoq", "sequential", "q-o-q") + SEGMENTS),
    "net_advances_growth_yoy": G("advances", "loan", none_of=("qoq", "sequential", "q-o-q") + SEGMENTS),
    "gnpa": G("gross npa", "gnpa", "gross non-performing", "gross non performing", none_of=("excluding", "ex-", "agri")),
    "nnpa": G("net npa", "nnpa", "net non-performing", "net non performing", none_of=("excluding", "ex-", "agri")),
    "car": G("capital adequacy", "car", none_of=("cet", "tier")),
    "turnover": G("turnover", "revenue", "sales", kind="INR", none_of=SEGMENTS),
    "usg": G("usg", "underlying sales growth", none_of=SEGMENTS),
    "uvg": G("uvg", "underlying volume growth", "volume growth", none_of=SEGMENTS),
    "ebitda": G("ebitda", kind="INR", none_of=("margin",)),
    "ebitda_margin": G("ebitda margin", none_of=SEGMENTS + CHANGE_WORDS),
    "net_sales_consolidated": G("net sales", "revenue", "sales", kind="INR", none_of=("standalone",) + SEGMENTS),
    "pbdit_margin_consolidated": G("pbdit margin", "ebitda margin", "pbdit", none_of=("standalone", "growth") + SEGMENTS + CHANGE_WORDS),
    "deco_volume_growth": G("volume", all_of=(("decorative", "deco"),)),
    "deco_value_growth": G("value", all_of=(("decorative", "deco"),), none_of=("volume",)),
    "industrial_value_growth": G("industrial",),
}


def load_gold():
    gold = {}
    for r in csv.DictReader(open(ROOT / "data/gold/gold_metrics.csv")):
        gold.setdefault((r["company"], r["quarter"]), []).append(r)
    return gold


def kind_of(unit: str) -> str:
    u = unit.lower()
    if "%" in u or "percent" in u:
        return "pct"
    if "bps" in u or "basis" in u:
        return "bps"
    if money_base(1, unit):
        return money_base(1, unit)[0]
    if any(w in u for w in ("people", "employee", "count", "headcount")):
        return "count"
    return "other"


def matches_rule(metric: str, rule: dict) -> bool:
    m = metric.lower()
    if not any(re.search(rf"(?<![a-z]){re.escape(k)}(?![a-z])", m) for k in rule["any_of"]):
        return False
    for group in rule["all_of"]:
        if not any(k in m for k in group):
            return False
    return not any(k in m for k in rule["none_of"])


def gold_check(num: dict, company: str, quarter: str, gold) -> list[dict]:
    """Compare one note number with every gold metric it plausibly refers to."""
    out = []
    period = num["period"].upper().replace(" ", "")
    other_q = [q for q in ("Q1", "Q2", "Q3", "Q4", "H1", "H2") if q in period and q != quarter[:2]]
    other_fy = [fy for fy in re.findall(r"FY'?(\d{2})", period) if fy != quarter[-2:]]
    month_q = {"JUNE": "Q1", "JUN": "Q1", "SEPTEMBER": "Q2", "SEP": "Q2", "MARCH": "Q4", "DECEMBER": "Q3"}
    other_month = [q for m, q in month_q.items() if re.search(rf"\b{m}\b", num["period"].upper().replace(",", " ")) and q != quarter[:2]]
    forward = (any(w in num["metric"].lower() for w in FORWARD) or "GUIDANCE" in period
               or "MEDIUM" in period or "LONG" in period or "TERM" in period)
    prior = any(w in num["period"].lower() for w in ("previous", "last year", "prior", "year ago", "same quarter last"))
    if prior or ((other_fy or other_month or (other_q and not forward)) and not forward):
        return out  # about another period: not comparable with this quarter's gold
    if forward and ("MEDIUM" in period or "LONG" in period or "TERM" in period):
        return out  # medium-term aspirations are not this year's guidance
    if other_q and not forward:
        return out  # about another quarter: not comparable with this quarter's gold
    k = kind_of(num["unit"])
    for g in gold.get((company, quarter), []):
        rule = GOLD_RULES.get(g["metric"])
        if not rule or not matches_rule(num["metric"], rule):
            continue
        if forward != g["metric"].startswith("guidance_"):
            continue  # guidance numbers are only compared with guidance gold, and vice versa
        if rule["kind"] == "pct" and k != "pct":
            continue
        if rule["kind"] in ("INR", "USD"):
            nb, gb = money_base(num["value"], num["unit"]), money_base(float(g["value"]), g["unit"])
            if not nb or nb[0] != rule["kind"] or not gb:
                continue
            ok = abs(nb[1] - gb[1]) <= max(0.006 * gb[1], 0.051)  # rounding tolerance (e.g. 5.145 bn vs 5,145 mn)
        elif rule["kind"] == "count":
            ok = same(num["value"], float(g["value"]))
        else:
            bounds = [float(x) for x in g["value"].split("-")] if "-" in g["value"].lstrip("-") else [float(g["value"])]
            ok = any(same(num["value"], b) for b in bounds)
        out.append({"gold_metric": g["metric"], "gold_value": g["value"], "gold_unit": g["unit"], "correct": ok})
    # A number can plausibly refer to several gold metrics (e.g. 'PAT' at Kotak = standalone or
    # consolidated). It is correct if it equals ANY of them; wrong only if it equals none.
    if any(o["correct"] for o in out):
        out = [o for o in out if o["correct"]]
    return out


def derived_values(trace: list[dict]) -> list[float]:
    vals = []
    for t in trace:
        if t["tool"] == "compare_quarters" and isinstance(t["returned"], dict):
            for k in ("absolute_change", "change_bps", "pct_change", "previous", "current"):
                if isinstance(t["returned"].get(k), (int, float)):
                    vals.append(float(t["returned"][k]))
    return vals


def check_note(res: dict, company: str, quarter: str, gold) -> dict:
    from schema import ResearchNote
    note = ResearchNote.model_validate(res["note"])
    ids = by_id()
    seen = set(res.get("evidence_ids", []))
    company_text = {cid: c["text"] for cid, c in ids.items() if c["company"] == company}
    derived = derived_values(res.get("trace", []))
    claims_out = []
    for idx, (section, claim) in enumerate(note.claims()):
        cites = claim.source_ids
        cite_issues = []
        if not cites:
            cite_issues.append("no_citation")
        doc_cites = [c for c in cites if not c.startswith("calc:")]
        if cites and not doc_cites:
            cite_issues.append("cites_only_tool_calculation")
        for cid in doc_cites:
            if cid not in ids:
                cite_issues.append(f"nonexistent:{cid}")
            elif ids[cid]["company"] != company:
                cite_issues.append(f"wrong_company:{cid}")
            elif seen and cid not in seen:
                cite_issues.append(f"not_retrieved:{cid}")
        valid = [cid for cid in cites if cid in ids]
        if section == "guidance" and valid and all(ids[c]["role"] in ("analyst", "moderator") for c in valid):
            cite_issues.append("guidance_cites_only_analysts")
        cited_text = " ".join(ids[c]["text"] for c in valid)
        cited_nums = numbers_in(cited_text)
        nums_out = []
        for n in claim.numbers:
            nd = n.model_dump()
            if any(same(n.value, x) for x in cited_nums):
                status = "grounded_in_cited"
            elif any(same(n.value, x) for x in derived):
                status = "derived_by_tool"
            elif any(same(n.value, x) for t in company_text.values() for x in numbers_in(t)):
                status = "in_docs_but_not_cited_chunk"
            else:
                status = "not_found_anywhere"
            nd["grounding"] = status
            probe = dict(nd)
            if "standalone" in claim.text.lower() and "consolidated" not in n.metric.lower():
                probe["metric"] = "standalone " + n.metric  # label inherits the claim's 'standalone' context
            nd["gold"] = gold_check(probe, company, quarter, gold)
            nums_out.append(nd)
        # numbers written in the text but missing from the structured list
        listed = [n.value for n in claim.numbers]
        unlisted = [x for x in numbers_in(claim.text) if not any(same(x, v) for v in listed)
                    and not (1990 <= x <= 2035) and x not in (1, 2, 3, 4)]
        claims_out.append({"idx": idx, "section": section, "text": claim.text, "source_ids": cites,
                           "citation_issues": cite_issues, "numbers": nums_out, "unlisted_numbers_in_text": unlisted})
    return {"company": company, "quarter": quarter, "version": res.get("agent_version"), "claims": claims_out}
