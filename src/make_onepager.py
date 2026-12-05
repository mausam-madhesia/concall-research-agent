"""1-page PDF summary, generated from outputs/evals/results.json (run report.py first)."""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs/evals/results.json").read_text())
INK, MUTED, ACCENT = colors.HexColor("#1f2933"), colors.HexColor("#52606d"), colors.HexColor("#2f6fae")

H = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=INK)
SUB = ParagraphStyle("s", fontName="Helvetica", fontSize=9, leading=11.5, textColor=MUTED)
SEC = ParagraphStyle("sec", fontName="Helvetica-Bold", fontSize=10, leading=12, textColor=ACCENT, spaceBefore=4, spaceAfter=2)
B = ParagraphStyle("b", fontName="Helvetica", fontSize=8.4, leading=10.6, textColor=INK)
CELL = ParagraphStyle("c", fontName="Helvetica", fontSize=7.8, leading=9.4, textColor=INK)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Helvetica-Bold")


def f(x, suf=""):
    return "pending*" if x is None else f"{x}{suf}"


def main():
    out = ROOT / "docs" / "one_pager.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm,
                            topMargin=11 * mm, bottomMargin=10 * mm)
    s = []
    s.append(Paragraph("Earnings-call research agent, with an eval harness", H))
    s.append(Paragraph("Mausam Madhesia · IIT Bombay · github.com/mausam-madhesia/concall-research-agent · demo: concall-agent.streamlit.app", SUB))
    s.append(Spacer(1, 4))
    s.append(Paragraph("<b>What it is.</b> An agent that reads real earnings-call transcripts and results filings of six "
                       "Indian listed companies (Infosys, TCS, HDFC Bank, Kotak Mahindra Bank, Hindustan Unilever, Asian Paints; "
                       "Q1–Q2 FY27, 30 public PDFs) and writes a structured research note in which every claim cites the passage "
                       "it came from, plus an eval harness that measures how often the note is wrong. The core of the project is "
                       "the loop: build, measure, find real failures, fix, re-measure.", B))
    s.append(Spacer(1, 3))
    s.append(Image(str(ROOT / "docs/architecture.png"), width=182 * mm, height=182 * mm * 0.44))
    s.append(Paragraph("Results (same model, same eval code; 12 notes per system)", SEC))
    rows = [("Metric", "v0 no tools", "v1 agent", "v2 after fixes"),
            ("Claims", R["v0"]["claims"], R["v1"]["claims"], R["v2"]["claims"]),
            ("Hallucination rate (judge)", f(R["v0"]["hallucination_pct"], "%"), f(R["v1"]["hallucination_pct"], "%"), f(R["v2"]["hallucination_pct"], "%")),
            ("Any error incl. partial (judge)", f(R["v0"]["any_error_pct"], "%"), f(R["v1"]["any_error_pct"], "%"), f(R["v2"]["any_error_pct"], "%")),
            ("Numbers found in cited chunk", f(R["v0"]["grounding_pct"], "%"), f(R["v1"]["grounding_pct"], "%"), f(R["v2"]["grounding_pct"], "%")),
            ("Numeric accuracy vs 96-KPI gold set", f'{R["v0"]["gold_acc_pct"]}% ({R["v0"]["gold_checked"]})', f'{R["v1"]["gold_acc_pct"]}% ({R["v1"]["gold_checked"]})', f'{R["v2"]["gold_acc_pct"]}% ({R["v2"]["gold_checked"]})'),
            ("Coverage of the 96 key numbers", f(R["v0"]["coverage_pct"], "%"), f(R["v1"]["coverage_pct"], "%"), f(R["v2"]["coverage_pct"], "%")),
            ("Cost / note at paid prices · median time", f'${R["v0"]["usd_per_note"]:.3f} · {R["v0"]["median_s"]}s', f'${R["v1"]["usd_per_note"]:.3f} · {R["v1"]["median_s"]}s', f'${R["v2"]["usd_per_note"]:.3f} · {R["v2"]["median_s"]}s')]
    t = Table([[Paragraph(str(c), CELLB if i == 0 or j == 0 else CELL) for j, c in enumerate(r)] for i, r in enumerate(rows)],
              colWidths=[64 * mm, 38 * mm, 38 * mm, 42 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd2d9")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    s.append(t)
    note = ("Judge = Groq gpt-oss-120b (different model family from the Gemini agent); 39/40 agreement with hand labels. "
            "the v0-vs-v2 error gap is significant (Fisher p = 0.034); v0-vs-v1 and v1-vs-v2 are not. Actual spend $0 (free tiers).")
    if R["v2"]["hallucination_pct"] is None:
        note += " *v2 judge scores pending: free-tier daily token cap reached on 3 Dec 2026."
    s.append(Paragraph(note, SUB))
    s.append(Paragraph("Real failures found by the evals, and the fix", SEC))
    for txt in [
        "<b>Right fact, wrong citation</b> was the most common error: 15 of the 21 flagged v0/v1 claims were true but cited a "
        "neighbouring chunk (e.g. Kotak's 'deal closes September 2027'). Fix: code re-checks every number against its cited "
        "text and repairs the citation → 100% of v2 numbers found in their cited chunk.",
        "<b>Summaries drift, numbers don't:</b> 12 of 21 flagged claims were 'management tone' summaries adding themes the source "
        "never says. Fix: tone must rest on verbatim management quotes, verified in code → flagged tone claims 12 of 24 (v0+v1) → 0 of 12 (v2).",
        "<b>Accurate but incomplete:</b> notes covered only 54% of the key KPIs. Fix: sector KPI checklist retrieved by the harness "
        "→ 84% (partly by design: the checklist and gold set share standard KPIs). Trade-off: ~2× tokens per note.",
        "<b>The eval had bugs too:</b> the first gold matcher flagged 26 correct numbers as wrong; a PDF table split '8 ,453.83'; "
        "a surname clash tagged an analyst as management. All fixed, and all versions re-scored with the same code.",
    ]:
        s.append(Paragraph("• " + txt, B))
        s.append(Spacer(1, 1.5))
    s.append(Paragraph("Limitations", SEC))
    s.append(Paragraph("12 notes per system (~100 claims each): only the v0-vs-v2 gap is significant; one free-tier agent "
                       "model; LLM judge calibrated on 40 hand labels; gold set covers headline KPIs only. "
                       "Stack: Python, Gemini API (function calling, JSON schema), Groq, BM25, Pydantic, PyMuPDF, Streamlit.", B))
    doc.build(s)
    print("wrote", out)


if __name__ == "__main__":
    main()
