"""
STEP 1 (local version) - read the communique PDFs you downloaded yourself
  ->  data/processed/documents.csv   (same format the web scraper would produce)

Why: the scraper needs web pages, but you already have the PDFs. Reading local files is
simpler and more reliable (no network, no HTML to decode), and it's fully reproducible.

Setup:  put ALL the PDFs in  data/raw/pdfs/
Run:    python src/ingestion/ingest_local.py
"""
import hashlib
import re
import unicodedata

import pandas as pd
import pdfplumber

from config import PROC_DIR, ROOT

PDF_DIR = ROOT / "data" / "raw" / "pdfs"

FR_MONTHS = {
    "janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11,
    "décembre": 12, "decembre": 12,
}
DATE_RE = re.compile(r"(\d{1,2})(?:er)?\s+(" + "|".join(FR_MONTHS) + r")\s+(\d{4})", re.IGNORECASE)
# Communiques start with "Rabat, le 23 juin 2026": the most reliable place to read the date.
RABAT_RE = re.compile(r"Rabat\s*,?\s*le\s+" + DATE_RE.pattern, re.IGNORECASE)


def find_date(text):
    head = text[:1500]                       # the date is always near the top
    m = RABAT_RE.search(head) or DATE_RE.search(head)
    if not m:
        return pd.NaT
    day, month, year = m.groups()
    return pd.Timestamp(int(year), FR_MONTHS[month.lower()], int(day))


def read_pdf(path):
    with pdfplumber.open(path) as pdf:
        text = "\n".join((page.extract_text() or "") for page in pdf.pages)
    return unicodedata.normalize("NFC", text)


def main():
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDF found in {PDF_DIR}. Copy your files there first.")

    rows = []
    for p in pdfs:
        try:
            text = read_pdf(p)
        except Exception as e:
            print(f"[failed] {p.name}: {e}")
            continue
        rows.append({
            "doc_id": hashlib.md5(p.name.encode()).hexdigest()[:10],
            "type": "communique",
            "date": find_date(text),
            "title": p.stem,
            "url": p.name,
            "ext": "pdf",
            "texte_brut": text,
        })

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df["n_chars"] = df["texte_brut"].str.len()
    print(df[["date", "title", "n_chars"]].to_string())
    print(f"\n{len(df)} PDFs read | missing date: {df['date'].isna().sum()}")
    if (df["n_chars"] < 500).any():
        print("WARNING: some PDFs have almost no text (scanned images?), they need OCR.")
    df.drop(columns=["n_chars"]).to_csv(PROC_DIR / "documents.csv", index=False)


if __name__ == "__main__":
    main()