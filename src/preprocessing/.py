"""Nettoyage du texte des communiqués (extraits de PDF)."""
import re
import unicodedata


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")                      # trait d'union conditionnel
    text = re.sub(r"-\s*\n\s*", "", text)                  # mots coupés en fin de ligne
    text = re.sub(r"(?im)^\s*page\s+\d+(\s*(/|sur)\s*\d+)?\s*$", " ", text)  # n° de page
    text = re.sub(r"\s*\n\s*", " ", text)                  # sauts de ligne -> espace
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def normalize_for_matching(text: str) -> str:
    """Minuscules, sans accents, apostrophes droites : pour le matching lexique."""
    t = clean_text(text).lower().replace("’", "'")
    return strip_accents(t)


_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-ZÀ-ÖØ-Þ])")


def split_sentences(text: str, min_len: int = 20) -> list[str]:
    sents = [s.strip() for s in _SENT_SPLIT.split(clean_text(text))]
    return [s for s in sents if len(s) >= min_len]