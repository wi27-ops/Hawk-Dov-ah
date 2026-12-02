import re
import pandas as pd
from config import PROC_DIR

df = pd.read_csv(PROC_DIR / "documents.csv", parse_dates=["date"])
df = df.drop_duplicates("texte_brut").sort_values("date")
VERBS = r"maintenir|relever|réduire|reduire|baisser|abaisser|augmenter|porter|ramener|garder"
for _, r in df.iterrows():
    text = re.sub(r"\s+", " ", r["texte_brut"])
    sents = re.split(r"(?<=[.!?])\s+", text)
    hits = [s for s in sents if "taux directeur" in s.lower() and re.search(VERBS, s.lower())]
    if hits:
        s = hits[0]
        rates = re.findall(r"\d+(?:,\d+)?\s*%", s)
        print(r["date"].date(), "| rates:", rates, "| ...", s[-110:])
    else:
        print(r["date"].date(), "| NOT FOUND, read the PDF")