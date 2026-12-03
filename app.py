"""Streamlit demo: browse every research note next to its claim-by-claim eval results.

Reads only saved outputs (no API calls), so it is free to host.
Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
EV = ROOT / "outputs" / "evals"
NAMES = {"INFY": "Infosys", "TCS": "TCS", "HDFCBANK": "HDFC Bank", "KOTAKBANK": "Kotak Mahindra Bank",
         "HUL": "Hindustan Unilever", "ASIANPAINT": "Asian Paints"}
VERSIONS = {"v2": "v2 agent (after fixes)", "v1": "v1 agent (tools)", "v0": "v0 baseline (no tools)"}
LABEL_ICON = {"supported": "✅", "partially_supported": "🟡", "unsupported": "❌", "contradicted": "⛔"}

st.set_page_config(page_title="Earnings-call research agent + evals", layout="wide")


@st.cache_data
def chunks():
    return {json.loads(l)["chunk_id"]: json.loads(l) for l in open(ROOT / "data/processed/chunks.jsonl")}


@st.cache_data
def claims(v):
    p = EV / f"claims_{v}.json"
    return json.loads(p.read_text()) if p.exists() else []


st.title("Earnings-call research agent, with an eval harness")
st.caption("Real Q1/Q2 FY27 transcripts and results filings for 6 Indian listed companies. Every claim in every note "
           "is checked against the text it cites. Built as a student project; not investment advice.")

tab_res, tab_note = st.tabs(["Results (before / after)", "Browse a note"])

with tab_res:
    st.markdown((EV / "results_table.md").read_text())
    st.markdown("**How to read this:** *hallucination* = the cited text does not support the claim (judged by "
                "Groq gpt-oss-120b, a different model family from the Gemini agent). *Wrong chunk cited* = a second "
                "pass found the fact elsewhere in the company's documents. *Gold* = 96 hand-verified KPIs taken "
                "from the results filings.")

with tab_note:
    c1, c2, c3 = st.columns(3)
    v = c1.selectbox("System", list(VERSIONS), format_func=VERSIONS.get)
    co = c2.selectbox("Company", list(NAMES), format_func=NAMES.get)
    q = c3.selectbox("Quarter", ["Q2FY27", "Q1FY27"])
    f = ROOT / f"outputs/notes_{v}/{co}_{q}.json"
    if not f.exists():
        st.warning("No note for this selection.")
        st.stop()
    res = json.loads(f.read_text())
    u = res["usage"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model calls", u["calls"])
    m2.metric("Tokens", f'{u["input_tokens"] + u["output_tokens"]:,}')
    m3.metric("Time", f'{res["wall_seconds"]} s')
    m4.metric("Cost at paid prices", f'${u["list_price_usd"]:.4f}')
    left, right = st.columns([1, 1])
    with left:
        st.subheader("The note")
        st.markdown(res["markdown"], unsafe_allow_html=True)
    with right:
        st.subheader("Claim-by-claim evaluation")
        rows = [c for c in claims(v) if c["company"] == co and c["quarter"] == q]
        ch = chunks()
        for c in rows:
            j = c.get("judge") or {}
            icon = LABEL_ICON.get(j.get("label"), "⏳")
            with st.expander(f"{icon} [{c['section']}] {c['text'][:110]}"):
                st.write(f"**Judge:** {j.get('label', 'pending')}" + (f" — {j['issue']}" if j.get("issue") else ""))
                if c.get("error_type"):
                    st.write(f"**Second pass:** {c['error_type'].replace('_', ' ')}")
                if c["numbers"]:
                    st.dataframe(pd.DataFrame([{"metric": n["metric"], "value": n["value"], "unit": n["unit"],
                                                "found in cited text": n["grounding"],
                                                "vs gold": ("✅" if any(g["correct"] for g in n["gold"]) else "❌") if n["gold"] else "—"}
                                               for n in c["numbers"]]), hide_index=True)
                for cid in c["source_ids"]:
                    if cid in ch:
                        s = ch[cid]
                        who = f"{s['speaker']} ({s['role']})" if s["speaker"] else s["doc_type"]
                        st.caption(f"{cid} · {who} · page {s['page']}")
                        st.text(s["text"][:1200])
    with st.expander("Agent trace (tool calls)"):
        st.json(res.get("trace", []))
