"""
STEP 3 - Clean the texts + build the decisions table
  -> data/processed/documents_clean.csv  and  data/processed/decisions_clean.csv

What you learn here: text normalisation with regex, language detection, and why you
validate data BEFORE modelling.

BEFORE running: fill data/decisions.csv by hand from BAM's history of the policy rate:
    date,taux_avant,taux_apres
    YYYY-MM-DD,x.xx,x.xx
(one row per Board meeting, rates in %, date = date of the communique).
The script creates an empty template the first time you run it.

Run:  python 03_clean.py
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from langdetect import DetectorFactory, detect

from src.ingestion.config import DECISIONS_CSV, PROC_DIR

DetectorFactory.seed = 0   # langdetect is random by default -> make it reproducible


def clean_text(t):
    t = unicodedata.normalize("NFC", t)
    t = t.replace("\u00a0", " ")
    t = re.sub(r"-\n(\w)", r"\1", t)                                        # "inflat-\nion" -> "inflation"
    t = re.sub(r"(?mi)^\s*(page\s*)?\d+\s*(/\s*\d+)?\s*$", "", t)           # lines that are only a page number
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def detect_lang(t):
    try:
        return detect(t[:1500])
    except Exception:
        return "unk"


def main():
    # ---- documents ----
    df = pd.read_csv(PROC_DIR / "documents.csv", parse_dates=["date"])
    n0 = len(df)
    df["texte_nettoye"] = df["texte_brut"].fillna("").map(clean_text)
    df["langue"] = df["texte_nettoye"].map(detect_lang)
    print(df["langue"].value_counts().to_string())

    keep = (df["langue"] == "fr") & (df["texte_nettoye"].str.len() >= 200) & df["date"].notna()
    df = df[keep].drop(columns=["texte_brut"]).sort_values("date").reset_index(drop=True)
    print(f"documents: {n0} -> {len(df)} after filtering (fr, >=200 chars, dated)")
    df.to_csv(PROC_DIR / "documents_clean.csv", index=False)

    # ---- decisions ----
    if not DECISIONS_CSV.exists():
        pd.DataFrame(columns=["date", "taux_avant", "taux_apres"]).to_csv(DECISIONS_CSV, index=False)
        raise SystemExit(f"Created an empty template at {DECISIONS_CSV}. Fill it, then re-run.")
    dec = pd.read_csv(DECISIONS_CSV, parse_dates=["date"]).sort_values("date")
    dec["delta_bps"] = ((dec["taux_apres"] - dec["taux_avant"]) * 100).round(1)
    dec["sens"] = np.sign(dec["delta_bps"]).map({1.0: "hausse", 0.0: "stable", -1.0: "baisse"})
    print(dec["sens"].value_counts().to_string())
    dec.to_csv(PROC_DIR / "decisions_clean.csv", index=False)


if __name__ == "__main__":
    main()