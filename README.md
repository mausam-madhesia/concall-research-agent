# Earnings-call research agent, with an eval harness

An AI agent that reads Indian listed companies' earnings-call transcripts and results filings and writes a
structured research note (headline, guidance, margins, quarter-on-quarter changes, risks, management tone),
where **every claim cites the exact passage it came from**. It comes with an **eval harness** that checks every
claim and every number against its source and reports a hallucination rate, numeric accuracy and coverage.

**Live demo:** https://concall-agent.streamlit.app/ (browse every note next to its claim-by-claim checks).

The most important part is not the agent but the loop: **build → measure → find real failures → fix → re-measure.**

![architecture](docs/architecture.png)

## Why this problem

Analysts read dozens of 25-page concall transcripts every results season. An LLM can summarise them in seconds,
but a summary is only useful if you can trust each number and each "management said…" in it. Most
"chat with PDF" projects never measure that. This project treats trust as the product: every claim is traceable,
and the error rate is measured, not assumed.

## Data (all real, all public)

- **30 PDFs**: Infosys, TCS, HDFC Bank, Kotak Mahindra Bank, Hindustan Unilever and Asian Paints, Q1 and Q2 FY27
  (Apr–Sep 2026): call transcripts + results press releases / filings (+ fact sheets / presentations where published).
  Every file, URL, call date and checksum is in [`DATA_SOURCES.md`](DATA_SOURCES.md). ICICI Bank was planned but its
  results page returned server errors on 3 Dec 2026, so Kotak replaced it.
- Parsed into **1,652 chunks**, each tagged with page number and, for transcripts, the speaker and their role
  (management / analyst / moderator) so the agent can't pass an analyst's question off as company guidance.
- **Gold set: 96 headline KPIs** (revenue, margins, NIM, GNPA, USG, guidance…) taken from the filings. Each carries the
  verbatim sentence it came from, and `src/verify_gold.py` confirms all 96 quotes exist on the stated page.

## How it works

| Piece | What it does | Why |
|---|---|---|
| `search_transcript` | BM25 search over a call, filterable by speaker role | guidance and tone must come from management |
| `get_metric` | search the official filings for a reported number | numbers come from filings, not from memory |
| `compare_quarters` | QoQ change computed in Python (bps for % metrics) | LLMs are bad at arithmetic and at "0.1%" vs "10 bps" |
| `get_management_remarks` | the prepared remarks before analyst Q&A | the company's own framing of the quarter |
| Write step | one schema-constrained call (Pydantic / JSON schema) using only the gathered evidence | the note can only cite what the agent actually read |

Three systems are compared on the **same model (Gemini 3.5 Flash-Lite, free tier)** and the **same eval code**:

- **v0 baseline**: no tools; all of the quarter's chunks pasted into one prompt (the "chat with PDF" approach).
- **v1 agent**: the tool-using agent above.
- **v2 agent**: v1 plus fixes for the failures the evals found (below).

## The eval harness

1. **Deterministic checks (no LLM):** does every cited chunk exist and belong to the company? Does every number in a
   claim literally appear in the chunk it cites (or come from the calculator)? For numbers that map to a gold KPI, is
   the value right?
2. **LLM judge on a different model family** (Groq `openai/gpt-oss-120b`, judging Google's Gemini): each claim is
   shown *only* the passages it cites and labelled supported / partially supported / unsupported / contradicted.
   **Hallucination rate = (unsupported + contradicted) / claims.**
3. **Second pass for flagged claims:** search all of the company's documents for the fact. If it exists elsewhere,
   the error is a **wrong citation**; if not, the content is **unsupported**. These need different fixes.
4. **Judge calibration:** 40 claims hand-labelled (all 21 the judge flagged in v0/v1 + 19 random ones it passed):
   **39/40 agreement**. The one disagreement was a judge false alarm (TCS Q1: "strong deal wins" — the cited chunk
   says "a very strong TCV of US$9.5 billion"). No missed errors found among the 19 passed claims (a small sample).
   In v2 the judge made one more visible mistake: it flagged "down 202 bps" for Asian Paints as wrong, but the filing
   itself prints "15.6% (-202 bps)". It is counted as an error anyway, so v2's score is, if anything, slightly pessimistic.

## Results

| Metric | v0 baseline (no tools) | v1 agent | v2 agent (fixed) |
|---|---|---|---|
| Claims in 12 notes | 113 | 100 | 99 |
| Claims fully supported by cited source (judge) | 88.5% | 92.0% | 97.0% |
| **Hallucination rate** (unsupported + contradicted) | 2.7% | 3.0% | 0.0% |
| Any error (incl. partially supported) | 11.5% | 8.0% | 3.0% |
| …real fact, wrong chunk cited | 10 | 5 | 3 |
| …content not found in any document | 3 | 3 | 0 |
| Numbers found in their cited chunk | 96.8% | 99.5% | 100.0% |
| Numbers checked against gold set | 67 | 67 | 120 |
| **Numeric accuracy vs gold** | 100.0% | 100.0% | 97.5% |
| **Gold coverage** (of 96 key numbers) | 54.2% | 54.2% | 84.4% |
| Claims citing the calculator instead of a document | 0 | 4 | 0 |
| Cost per note at paid list prices (USD) | 0.01211 | 0.01433 | 0.02441 |
| Median seconds per note | 7.5 | 15.9 | 18.7 |
| Tokens per note | 27397 | 33014 | 61170 |

**In one line:** the agent did not make the model invent less on its own (v0 2.7% vs v1 3.0% hallucination); what moved the
numbers was fixing the specific failures the evals exposed. v2 has **0 of 99 claims unsupported or contradicted** (95% upper
bound about 3%) and 3.0% partly supported, vs 11.5% for the baseline: that v0 → v2 gap is statistically significant
(Fisher exact p = 0.034); v1 → v2 (p = 0.21) and v0 → v1 (p = 0.49) are not.

*Cost is at paid list prices (Gemini 3.5 Flash-Lite $0.30 / $2.50 per 1M tokens in/out; ai.google.dev/pricing,
checked 3 Dec 2026). Actual spend was $0: everything ran on free tiers.* 

## Failure cases the evals caught, and what changed

| # | Failure (real example) | Found by | Fix | After |
|---|---|---|---|---|
| 1 | **Right fact, wrong chunk.** v0 Kotak Q1: "Deutsche Bank deal expected to close September 2027" cites `KOTAKBANK-Q1FY27-T-004`; the sentence is in T-005 / T-068. 15 of 21 flagged v0/v1 claims were this type. | judge + second pass | v2 post-write step re-checks every number against its cited chunks and repairs the citation from the evidence | 9 citations repaired in v2; 100% of numbers found in their cited chunk; v2's 3 remaining flags are all real facts with a weaker citation |
| 2 | **Citing the calculator.** v1 Asian Paints Q2: "Consolidated net sales fell 5.39% QoQ" cites only `calc:…`, no document (4 v1 claims). | citation check | `compare_quarters` now records the chunk IDs of both inputs; `calc:` citations are replaced by them | 0 calculator-only citations; the same v2 claim cites Q1 and Q2 filings |
| 3 | **Tone embellishment.** 12 of 21 flagged claims were tone summaries adding themes the source never says (e.g. "near-term margin headwinds" for TCS Q2). | judge | tone must list verbatim management quotes, verified in code; rationale may only use them | flagged tone claims: 7 of 12 (v0), 5 of 12 (v1) → **0 of 12 (v2)** |
| 4 | **Low coverage.** Notes were accurate but mentioned only 54% of the 96 key numbers (e.g. Infosys note missed the CFO's H2 margin warning). | gold coverage | sector KPI checklist; the harness retrieves each KPI from the filings before writing | coverage 54% → 84% |
| 5 | **Split numbers in PDFs.** "8 ,453.83" in Asian Paints tables made a real number look invented. | number grounding | number repair at corpus load (chunk IDs unchanged) | the flagged numbers resolve to their source |

**Bugs found in the evaluation itself** (an eval you don't test is just another model):
- The first gold matcher flagged 26 numbers in v0 (and 24 in v1) as wrong, and all of them turned out to be correct (e.g. compared consolidated *sales* to consolidated
  *profit*, a segment's growth to the company's). Rules were fixed and **all versions re-scored with the same code**.
- Speaker tagging marked TCS analyst *Sandeep Shah* as management (surname clash with IR head *Nehal Shah*);
  matching now uses initial + surname.
- The judge run "froze": it was Groq's free-tier **200k tokens/day** cap; the client now fails fast with a clear message.

**Trade-offs v2 introduced (measured, not hidden):**
- ~2× tokens and cost per note vs v1 (the checklist pulls more evidence).
- The repair step dropped one claim that was actually true (HUL's ₹1,657 cr A&P spend) because the number wasn't
  in the evidence the agent had gathered: it prefers losing a true claim to publishing an unverified number.
- 3 structured labels in one HDFC note were wrong or vague even though the text was right (e.g. "Average CASA
  deposits grew 4.2%" tagged as "CASA ratio"); recorded in `outputs/evals/manual_adjudication.json`.
- The coverage gain is partly by design: the checklist names standard sector KPIs, which are also what the gold set
  contains.

## Limitations

- **Small sample:** 12 notes per system, ~100 claims each. Only the v0 → v2 error gap is statistically significant
  (p = 0.034); v0 → v1 and v1 → v2 are not.
- **One agent model.** Free-tier capacity limited this to Gemini 3.5 Flash-Lite; bigger models may behave differently.
- **The judge is an LLM.** Calibrated on 40 hand labels (by the author), not a large human-labelled set.
- **The gold set covers headline KPIs only**, not every qualitative claim; qualitative claims rely on the judge.
- Quarterly scope only (two quarters, six companies); no peer comparison or forecasting.

## What v2 → v3 would do

- Compare several agent models on the same harness (the model is one setting).
- Larger human-labelled calibration set, and inter-rater agreement between two judges.
- Claim-level "abstain" instead of dropping: show unverified claims separately rather than deleting them.
- Cheaper retrieval for the checklist (one targeted chunk per KPI) to cut v2's token cost.
- Peer comparison across companies in the same sector, and alerts when guidance changes between quarters.

## Run it

```bash
pip install -r requirements.txt
# keys in .env (never committed): GEMINI_API_KEY=...  GROQ_API_KEY=...   (both free tiers)
python src/ingest.py             # PDFs in data/raw -> chunks
python src/verify_gold.py        # 96/96 gold quotes verified
python src/run_all.py v2         # write 12 notes (v0 / v1 / v2)
python src/run_eval.py v2        # deterministic checks + judge (cached; re-run to resume)
python src/report.py             # results table + README
streamlit run app.py             # browse notes and claim-level evals
```

Source documents belong to the respective companies and are linked, not redistributed, in `DATA_SOURCES.md`.
Student project; not investment advice.
