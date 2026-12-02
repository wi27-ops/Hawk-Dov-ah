"""
STEP 4 - Hawkish / dovish scoring  ->  data/processed/scores.csv

Three scorers, from simple to heavy. Comparing them IS the research question.
  A) score_lex : French lexicon (regex counts). Fast, transparent, your baseline.
  B) score_zs  : zero-shot multilingual NLI model (no training data needed).
  C) score_fb  : translate FR->EN, then FinBERT. CAREFUL: FinBERT measures TONE
                 (positive/negative), which is not the same as monetary STANCE
                 (hawkish/dovish). Discuss that limit in your write-up.

Convention for every score: > 0 = hawkish (tightening bias), < 0 = dovish (easing bias).

Run:
  python 04_scoring.py                          # lexicon only (instant)
  python 04_scoring.py --models --max-sent 60   # + transformers (slow on CPU, so sentences are subsampled)

Exercise for you: the lexicon below is a STARTER. Improve it by looking at the most frequent
words/bigrams in communiques that preceded hikes vs cuts (CountVectorizer), then re-run.
"""
import argparse
import re
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd

from src.ingestion.config import PROC_DIR

# ---------------- A) Lexicon (patterns applied to lowercase, accent-free text) ----------------
HAWK = [
    r"resserrement", r"durcissement", r"hausse du taux", r"relev\w+ (?:du|le) taux",
    r"pressions? inflationnistes?", r"inflation (?:elevee|soutenue|persistante)",
    r"risques? haussiers?", r"surchauffe", r"normalisation",
]
DOVE = [
    r"assouplissement", r"accommodant", r"baisse du taux", r"abaiss\w+ (?:du|le) taux",
    r"soutien", r"soutenir", r"stimul\w+", r"relance", r"ralentissement",
    r"inflation (?:moderee|maitrisee|contenue|faible)", r"risques? baissiers?",
]


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def score_lexicon(text):
    t = strip_accents(text.lower())
    h = sum(len(re.findall(p, t)) for p in HAWK)
    d = sum(len(re.findall(p, t)) for p in DOVE)
    return (h - d) / (h + d) if (h + d) > 0 else 0.0   # in [-1, 1]


# ---------------- helpers ----------------
def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [p.strip() for p in parts if len(p.split()) >= 6]


def subsample(items, k):
    if k <= 0 or len(items) <= k:
        return items
    idx = np.linspace(0, len(items) - 1, k).astype(int)   # evenly spread, keeps document structure
    return [items[i] for i in idx]


# ---------------- B) Zero-shot NLI ----------------
ZS_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
ZS_LABELS = [
    "un resserrement de la politique monétaire",
    "un assouplissement de la politique monétaire",
    "une politique monétaire neutre",
]


@lru_cache(maxsize=None)
def get_zs():
    from transformers import pipeline
    return pipeline("zero-shot-classification", model=ZS_MODEL)


def score_zeroshot(sentences):
    if not sentences:
        return np.nan
    out = get_zs()(sentences, candidate_labels=ZS_LABELS,
                   hypothesis_template="Ce passage indique {}.", batch_size=16)
    if isinstance(out, dict):
        out = [out]
    vals = []
    for o in out:
        sc = dict(zip(o["labels"], o["scores"]))
        vals.append(sc[ZS_LABELS[0]] - sc[ZS_LABELS[1]])   # P(hawkish) - P(dovish)
    return float(np.mean(vals))


# ---------------- C) Translate + FinBERT ----------------
@lru_cache(maxsize=None)
def get_translator():
    from transformers import pipeline
    return pipeline("translation", model="Helsinki-NLP/opus-mt-fr-en")


@lru_cache(maxsize=None)
def get_finbert():
    from transformers import pipeline
    return pipeline("text-classification", model="ProsusAI/finbert", top_k=None)


def score_finbert(sentences):
    if not sentences:
        return np.nan
    en = [o["translation_text"] for o in get_translator()(sentences, batch_size=16, max_length=256)]
    out = get_finbert()(en, batch_size=16, truncation=True, max_length=512)
    vals = []
    for o in out:
        sc = {d["label"].lower(): d["score"] for d in o}
        vals.append(sc.get("positive", 0.0) - sc.get("negative", 0.0))
    return float(np.mean(vals))
    # Sign caveat: "positive tone" is NOT automatically hawkish. Check the sign against the
    # decisions in 05 (Spearman) and flip it if needed, then explain why in your report.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true", help="also run the transformer scorers")
    ap.add_argument("--max-sent", type=int, default=60, help="max sentences per doc for transformers (0 = all)")
    args = ap.parse_args()

    df = pd.read_csv(PROC_DIR / "documents_clean.csv", parse_dates=["date"])
    df["score_lex"] = df["texte_nettoye"].map(score_lexicon)

    if args.models:
        zs, fb = [], []
        for i, text in enumerate(df["texte_nettoye"], 1):
            sents = subsample(split_sentences(text), args.max_sent)
            zs.append(score_zeroshot(sents))
            fb.append(score_finbert(sents))
            print(f"scored {i}/{len(df)}")
        df["score_zs"], df["score_fb"] = zs, fb

    cols = ["doc_id", "type", "date", "title", "url"] + [c for c in df.columns if c.startswith("score_")]
    df[cols].to_csv(PROC_DIR / "scores.csv", index=False)
    print(df[[c for c in df.columns if c.startswith("score_")]].describe().T)


if __name__ == "__main__":
    main()