"""Stage 1: turn raw PDFs into page-tagged, speaker-tagged chunks with stable IDs.

Every chunk keeps: which document, which page, who spoke (for transcripts),
and whether that speaker is management, an analyst, or the moderator.
That speaker tag is what later stops the agent from passing off an analyst's
question as company guidance.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Management on each call, copied from the cover page of the transcripts.
# Matching is on surname so "Mr. R.J. Jeyamurugan" and "R J Jeyamurugan" both hit.
MANAGEMENT = {
    "INFY": ["Nandan Nilekani", "Salil Parekh", "Jayesh Sanghrajka", "Sandeep Mahindroo"],
    "TCS": ["K Krithivasan", "Aarthi Subramanian", "Samir Seksaria", "Sudeep Kunnumal", "Nehal Shah"],
    "HDFCBANK": ["Sashidhar Jagdishan", "Kaizad Bharucha", "Srinivasan Vaidyanathan", "Anup Bagchi"],
    "KOTAKBANK": ["Ashok Vaswani", "Jaideep Hansraj", "Paritosh Kashyap", "Anup Kumar Saha", "Devang Gheewalla"],
    "HUL": ["Priya Nair", "Niranjan Gupta", "Yogesh Mulgaonkar"],
    "ASIANPAINT": ["Amit Syngle", "R J Jeyamurugan", "Parag Rane", "Lakshya Sharma"],
}

LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
             "Ư": "ff", "": "-", "’": "'", "‘": "'", "“": '"', "”": '"'}

MAX_WORDS = 180  # chunk size: small enough to cite precisely, big enough to keep context


@dataclass
class Chunk:
    chunk_id: str
    company: str
    quarter: str
    doc_type: str      # transcript | results_press_release | results_filing | fact_sheet | results_presentation
    source_file: str
    page: int
    speaker: str | None
    role: str          # management | analyst | moderator | filing
    text: str


def clean(text: str) -> str:
    for k, v in LIGATURES.items():
        text = text.replace(k, v)
    text = re.sub(r"External Document © \d{4} Infosys Limited", "", text)
    text = re.sub(r"Page \d+ of \d+", "", text)
    text = re.sub(r"This is a Public document\.", "", text)
    return text


def name_key(name: str) -> tuple[str, str]:
    """(first initial, surname). Surname alone is not enough: TCS IR head Nehal Shah
    and analyst Sandeep Shah share a surname."""
    parts = [p for p in re.split(r"[\s\.]+", name) if p]
    if not parts:
        return ("", "")
    return (parts[0][0].lower(), re.sub(r"[^a-z]", "", parts[-1].lower()))


def role_of(company: str, speaker: str) -> str:
    s = speaker.lower()
    if "moderator" in s or "operator" in s:
        return "moderator"
    if name_key(speaker) in {name_key(m) for m in MANAGEMENT[company]}:
        return "management"
    return "analyst"


SPEAKER_COLON = re.compile(r"^(?:Mr\.|Ms\.|Mrs\.|Dr\.)?\s*([A-Z][A-Za-z\.\-' ]{1,40}?)\s*:\s*(.*)$")


def known_names(company: str, full_text: str) -> set[str]:
    """Names that may appear on their own line as a speaker label (Infosys style)."""
    names = set(MANAGEMENT[company]) | {"Moderator"}
    m = re.search(r"ANALYSTS\s*\n(.*?)(?:\n\s*Moderator|\Z)", full_text, re.S)
    if m:
        lines = [l.strip() for l in m.group(1).splitlines() if l.strip()]
        names |= {l for l in lines[0::2] if 1 < len(l.split()) <= 4 and l[0].isupper()}
    return names


def speaker_turns(company: str, pages: list[str]):
    """Yield (page_no, speaker, text_of_turn) for a transcript."""
    full = "\n".join(pages)
    standalone = known_names(company, full)
    speaker, buf, start_page = None, [], 1
    for pno, page in enumerate(pages, start=1):
        for raw_line in page.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            new_speaker, rest = None, ""
            m = SPEAKER_COLON.match(line)
            if (m and len(m.group(1).split()) <= 5 and not re.search(r"\d", m.group(1))
                    and all(w[0].isupper() for w in m.group(1).split())):  # names are Title Case
                cand = m.group(1).strip()
                # avoid false hits like "Disclaimer: ..." or "Note: ..."
                if cand.lower() not in {"disclaimer", "note", "date", "management", "speakers", "safe harbour"}:
                    new_speaker, rest = cand, m.group(2)
            elif line in standalone:
                new_speaker = line
            if new_speaker:
                if speaker and buf:
                    yield start_page, speaker, " ".join(buf)
                speaker, buf, start_page = new_speaker, ([rest] if rest else []), pno
            elif speaker:
                buf.append(line)
    if speaker and buf:
        yield start_page, speaker, " ".join(buf)


def split_words(text: str, max_words: int = MAX_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()] if words else []
    # split on sentence boundaries where possible
    sents = re.split(r"(?<=[\.\?\!])\s+", text)
    out, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def read_pages(path: Path) -> list[str]:
    doc = pymupdf.open(path)
    return [clean(p.get_text()) for p in doc]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pages").mkdir(exist_ok=True)
    manifest = list(csv.DictReader(open(ROOT / "data" / "sources_manifest.csv")))
    chunks: list[Chunk] = []
    doc_index = []
    for row in manifest:
        path = RAW / row["file"]
        if not path.exists():
            print("MISSING", row["file"])
            continue
        co, q = row["file"].split("_")[:2]
        pages = read_pages(path)
        (OUT / "pages" / (path.stem + ".json")).write_text(json.dumps(pages, ensure_ascii=False))
        doc_index.append({**row, "company_code": co, "pages": len(pages)})
        if row["doc_type"] == "transcript":
            n = 0
            for pno, spk, text in speaker_turns(co, pages):
                for part in split_words(text):
                    n += 1
                    chunks.append(Chunk(f"{co}-{q}-T-{n:03d}", co, q, "transcript", row["file"], pno,
                                        spk, role_of(co, spk), part))
        else:
            tag = {"results_press_release": "R", "results_filing": "R", "fact_sheet": "F",
                   "results_presentation": "P"}[row["doc_type"]]
            for pno, page in enumerate(pages, start=1):
                flat = re.sub(r"[ \t]+", " ", page).strip()
                for i, part in enumerate(split_words(flat, 220), start=1):
                    chunks.append(Chunk(f"{co}-{q}-{tag}-p{pno:02d}-{i}", co, q, row["doc_type"],
                                        row["file"], pno, None, "filing", part))
    with open(OUT / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    (OUT / "doc_index.json").write_text(json.dumps(doc_index, indent=2))
    print(f"{len(doc_index)} documents, {len(chunks)} chunks")


if __name__ == "__main__":
    main()
