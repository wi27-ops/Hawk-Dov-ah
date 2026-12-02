"""Score hawkish/dovish par lexique (français). Version de départ à affiner."""
import re

import pandas as pd

from .preprocessing import normalize_for_matching

# Regex écrites SANS accents (le texte est normalisé avant matching).
HAWKISH = [
    r"pressions? inflationnistes?",
    r"resserrement",
    r"durcissement",
    r"(relever|relevement|hausse) (le |du |des |de )?taux",
    r"surchauffe",
    r"vigilance|vigilant",
    r"acceleration (de l')?inflation",
    r"inflation (elevee|persistante|soutenue)",
    r"rencherissement",
    r"hausse (de l'inflation|des prix)",
    r"risques? haussiers?",          # ambigu : à vérifier selon le contexte
]

DOVISH = [
    r"assouplissement",
    r"accommodant(e)?",
    r"(baisse|reduction|diminution) (du|des) taux",
    r"ralentissement",
    r"(faible|faiblesse de la) (croissance|demande|activite)",
    r"risques? baissiers?",
    r"moderation (de l'|des )?(inflation|prix)",
    r"inflation (moderee|maitrisee|contenue|faible)",
    r"(soutien (a|de) l'|soutenir l')(activite|economie|croissance)",
    r"recul (de l'|des )?(inflation|prix)",
    r"deceleration|detente",
    r"incertitudes? (elevees?|accrues?)",  # ambigu
]

_H = [(p, re.compile(r"\b" + p)) for p in HAWKISH]
_D = [(p, re.compile(r"\b" + p)) for p in DOVISH]


def score_text(text: str) -> dict:
    t = normalize_for_matching(text)
    hits_h = {p: n for p, rx in _H if (n := len(rx.findall(t)))}
    hits_d = {p: n for p, rx in _D if (n := len(rx.findall(t)))}
    nh, nd = sum(hits_h.values()), sum(hits_d.values())
    n_words = max(len(t.split()), 1)
    return {
        "n_words": n_words,
        "n_hawk": nh,
        "n_dove": nd,
        "lex_score": (nh - nd) / (nh + nd) if (nh + nd) else 0.0,   # dans [-1, 1]
        "lex_density": (nh - nd) / n_words * 1000,                   # net pour 1000 mots
        "hits_hawk": hits_h,
        "hits_dove": hits_d,
    }


def score_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les colonnes de score + le changement de ton (delta) entre réunions."""
    scores = pd.DataFrame([score_text(t) for t in df["text"]], index=df.index)
    out = pd.concat([df, scores], axis=1).sort_values("date").reset_index(drop=True)
    out["delta_lex"] = out["lex_score"].diff()
    out["delta_density"] = out["lex_density"].diff()
    return out