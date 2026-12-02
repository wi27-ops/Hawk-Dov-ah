"""Chargement du corpus local de communiqués (Bank Al-Maghrib)."""
import warnings
from pathlib import Path

import pandas as pd

try:
    import pdfplumber
except ImportError:  # pdfplumber seulement nécessaire si tu as des PDF
    pdfplumber = None


def _read_txt(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Encodage illisible : {path.name}")


def _read_pdf(path: Path) -> str:
    if pdfplumber is None:
        raise ImportError("pip install pdfplumber pour lire les PDF")
    with pdfplumber.open(path) as pdf:
        pages = [(page.extract_text() or "") for page in pdf.pages]
    return "\n".join(pages)


def load_corpus(folder: str | Path) -> pd.DataFrame:
    """Lit tous les .txt/.pdf d'un dossier, nommés YYYY-MM-DD.ext.

    Retourne un DataFrame trié par date avec les colonnes :
    date, text, source_file, n_chars.
    Les fichiers invalides sont signalés par un warning, jamais ignorés en silence.
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Dossier introuvable : {folder}")

    rows = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() not in {".txt", ".pdf"}:
            continue

        date = pd.to_datetime(path.stem, format="%Y-%m-%d", errors="coerce")
        if pd.isna(date):
            warnings.warn(f"Nom de fichier invalide (attendu YYYY-MM-DD) : {path.name}")
            continue

        try:
            text = _read_pdf(path) if path.suffix.lower() == ".pdf" else _read_txt(path)
        except Exception as e:
            warnings.warn(f"Lecture impossible pour {path.name} : {e}")
            continue

        text = text.strip()
        if not text:
            warnings.warn(f"Fichier vide : {path.name}")
            continue

        rows.append(
            {"date": date, "text": text, "source_file": path.name, "n_chars": len(text)}
        )

    df = pd.DataFrame(rows, columns=["date", "text", "source_file", "n_chars"])
    df = df.sort_values("date").reset_index(drop=True)

    dupes = df["date"].duplicated().sum()
    if dupes:
        warnings.warn(f"{dupes} date(s) en double (ex. .txt et .pdf pour la même réunion)")
    return df


def load_meta(path: str | Path = "data/raw/meta_dates.csv") -> pd.DataFrame:
    """Charge le CSV de métadonnées : date, decision, taux_directeur, variation_bps."""
    meta = pd.read_csv(path, parse_dates=["date"])
    return meta.sort_values("date").reset_index(drop=True)


def build_dataset(
    corpus_dir: str | Path = "data/raw/bam",
    meta_path: str | Path = "data/raw/meta_dates.csv",
) -> pd.DataFrame:
    """Corpus + métadonnées fusionnés sur la date (left join sur le corpus)."""
    corpus = load_corpus(corpus_dir)
    meta = load_meta(meta_path)
    df = corpus.merge(meta, on="date", how="left")
    missing = df["decision"].isna().sum()
    if missing:
        warnings.warn(f"{missing} communiqué(s) sans ligne dans meta_dates.csv")
    return df


if __name__ == "__main__":
    df = build_dataset()
    print(df.drop(columns="text").to_string())