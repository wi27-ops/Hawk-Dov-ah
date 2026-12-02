"""
Central config. Every other script imports from here, so you change things in ONE place.
Lesson: never hardcode paths/URLs/parameters inside the logic.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "data" / "raw"          # untouched downloads (PDF/HTML) -> never re-scrape
PROC_DIR = ROOT / "data" / "processed"   # cleaned tables (CSV)
OUT_DIR = ROOT / "outputs"               # figures + result tables
for _d in (RAW_DIR, PROC_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Hand-built tables (you fill these)
DECISIONS_CSV = ROOT / "data" / "decisions.csv"   # date, taux_avant, taux_apres
MASI_CSV = ROOT / "data" / "masi.csv"             # export from Investing.com / Bourse de Casablanca

BASE_URL = "https://www.bkam.ma"

# TODO: open bkam.ma by hand, find the pages that LIST the documents, paste the URLs here.
# One entry per document type. A type can have several pages (pagination, one page per year...).
LISTING_PAGES = {
    "communique": [],
    "rapport": [],
    "discours": [],
}

HEADERS = {"User-Agent": "Mozilla/5.0 (academic research project; contact: your-email@example.com)"}
REQUEST_DELAY_S = 2.0   # be polite: pause between requests

# Event study (in TRADING days relative to the event day, day 0 = first trading day >= decision date)
ESTIMATION_WINDOW = (-120, -11)
EVENT_WINDOWS = {"CAR[-1,+1]": (-1, 1), "CAR[0,+5]": (0, 5)}