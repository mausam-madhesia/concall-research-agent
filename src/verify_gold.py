"""Every gold number must be backed by a verbatim quote that really exists on the stated page.
This guards the gold set itself against typos or invented values."""
import csv, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def norm(s):
    return re.sub(r"\s+", " ", s).strip()

def main():
    rows = list(csv.DictReader(open(ROOT / "data/gold/gold_metrics.csv")))
    bad = 0
    for r in rows:
        pages = json.load(open(ROOT / "data/processed/pages" / (Path(r["source_file"]).stem + ".json")))
        page = norm(pages[int(r["page"]) - 1])
        ev = norm(r["evidence"])
        num_ok = any(v.replace(",", "") in page.replace(",", "") for v in re.split(r"-", r["value"]))
        if ev not in page or not num_ok:
            bad += 1
            print("FAIL", r["company"], r["quarter"], r["metric"], "| evidence found:", ev in page, "| number found:", num_ok)
    print(f"{len(rows) - bad}/{len(rows)} gold metrics verified against source pages")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
