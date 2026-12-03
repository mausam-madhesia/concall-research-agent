"""Structured research note. Every claim carries source chunk IDs; every number is typed.

The structure is what makes claim-level evaluation possible: the eval harness
iterates over claims and numbers instead of trying to parse free text.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class NumberRef(BaseModel):
    metric: str = Field(description="what the number measures, e.g. 'operating margin'")
    value: float
    unit: str = Field(description="'%', 'bps', 'INR cr', 'INR bn', 'USD mn', 'USD bn', 'people', etc.")
    period: str = Field(description="e.g. 'Q2FY27', 'Q1FY27', 'FY27 guidance'")


class Claim(BaseModel):
    text: str
    numbers: list[NumberRef] = []
    source_ids: list[str] = Field(description="chunk_ids that directly support this claim")


class Quote(BaseModel):
    chunk_id: str
    quote: str = Field(description="verbatim words copied from that chunk, spoken by management")


class Tone(BaseModel):
    label: Literal["positive", "cautiously positive", "neutral", "cautious", "negative"]
    rationale: Claim
    evidence_quotes: list[Quote] = []  # v2: tone must rest on verbatim management quotes


class ResearchNote(BaseModel):
    company: str
    quarter: str
    headline: Claim
    guidance: list[Claim]
    margins: list[Claim]
    qoq_changes: list[Claim]
    risks: list[Claim]
    management_tone: Tone

    def claims(self) -> list[tuple[str, Claim]]:
        out = [("headline", self.headline)]
        for sec in ("guidance", "margins", "qoq_changes", "risks"):
            out += [(sec, c) for c in getattr(self, sec)]
        out.append(("management_tone", self.management_tone.rationale))
        return out


def gemini_schema() -> dict:
    """ResearchNote as a Gemini responseSchema (OpenAPI subset, no $refs)."""
    num = {"type": "object", "properties": {
        "metric": {"type": "string"}, "value": {"type": "number"}, "unit": {"type": "string"},
        "period": {"type": "string"}}, "required": ["metric", "value", "unit", "period"]}
    claim = {"type": "object", "properties": {
        "text": {"type": "string"}, "numbers": {"type": "array", "items": num},
        "source_ids": {"type": "array", "items": {"type": "string"}}},
        "required": ["text", "numbers", "source_ids"]}
    arr = {"type": "array", "items": claim}
    return {"type": "object", "properties": {
        "company": {"type": "string"}, "quarter": {"type": "string"},
        "headline": claim, "guidance": arr, "margins": arr, "qoq_changes": arr, "risks": arr,
        "management_tone": {"type": "object", "properties": {
            "label": {"type": "string", "enum": ["positive", "cautiously positive", "neutral", "cautious", "negative"]},
            "rationale": claim}, "required": ["label", "rationale"]}},
        "required": ["company", "quarter", "headline", "guidance", "margins", "qoq_changes", "risks", "management_tone"]}


def gemini_schema_v2() -> dict:
    s = gemini_schema()
    tone = s["properties"]["management_tone"]
    tone["properties"]["evidence_quotes"] = {"type": "array", "items": {"type": "object", "properties": {
        "chunk_id": {"type": "string"}, "quote": {"type": "string"}}, "required": ["chunk_id", "quote"]}}
    tone["required"] = ["label", "evidence_quotes", "rationale"]
    return s


def to_markdown(note: ResearchNote, names: dict[str, str] | None = None) -> str:
    def fmt(c: Claim):
        return f"- {c.text}  \n  <sub>sources: {', '.join(c.source_ids) or 'none'}</sub>"
    name = (names or {}).get(note.company, note.company)
    parts = [f"# {name} — {note.quarter} research note", "", f"**Headline.** {note.headline.text}",
             f"<sub>sources: {', '.join(note.headline.source_ids)}</sub>", ""]
    for title, sec in [("Guidance", note.guidance), ("Margins", note.margins),
                       ("Quarter-on-quarter changes", note.qoq_changes), ("Risks", note.risks)]:
        parts += [f"## {title}"] + [fmt(c) for c in sec] + [""]
    parts += ["## Management tone", f"**{note.management_tone.label}** — {note.management_tone.rationale.text}",
              f"<sub>sources: {', '.join(note.management_tone.rationale.source_ids)}</sub>"]
    for q in note.management_tone.evidence_quotes:
        parts.append(f"> \"{q.quote}\" <sub>({q.chunk_id})</sub>")
    return "\n".join(parts)
