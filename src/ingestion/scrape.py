"""
STEP 1 - Scrape Bank Al-Maghrib documents  ->  data/processed/documents.csv

What you learn here: HTTP requests, HTML parsing, on-disk caching, PDF text extraction,
French date parsing, defensive programming (one broken document must not kill the run).

IMPORTANT: the link-filter in list_documents() is a TEMPLATE. I could not test it against
bkam.ma, so open the listing pages in your browser (right click > Inspect) and adapt it.

Run:  python 01_scrape.py
"""
import hashlib
import io
import re
import time
from urllib.parse import urljoin

import pandas as pd
import pdfplumber
import requests
from bs4 import BeautifulSoup

from src.ingestion.config import BASE_URL, HEADERS, LISTING_PAGES, PROC_DIR, RAW_DIR, REQUEST_DELAY_S

# ---------- French dates: "18 mars 2025", "1er juin 2024" ----------
FR_MONTHS = {
    "janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11,
    "décembre": 12, "decembre": 12,
}
DATE_RE = re.compile(r"(\d{1,2})(?:er)?\s+(" + "|".join(FR_MONTHS) + r")\s+(\d{4})", re.IGNORECASE)


def parse_fr_date(text):
    """Return the first French date found in `text` as a Timestamp, else None."""
    m = DATE_RE.search(text or "")
    if not m:
        return None
    day, month, year = m.groups()
    return pd.Timestamp(int(year), FR_MONTHS[month.lower()], int(day))


# ---------- Download with cache ----------
def fetch(url):
    """GET a URL (cached on disk by URL hash). Returns (content_bytes, 'pdf' | 'html')."""
    key = hashlib.md5(url.encode()).hexdigest()
    cached = list(RAW_DIR.glob(key + ".*"))
    if cached:  # already downloaded -> no network call, no delay
        return cached[0].read_bytes(), cached[0].suffix.lstrip(".")

    time.sleep(REQUEST_DELAY_S)
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    is_pdf = "pdf" in r.headers.get("Content-Type", "").lower() or url.lower().endswith(".pdf")
    ext = "pdf" if is_pdf else "html"
    (RAW_DIR / f"{key}.{ext}").write_bytes(r.content)
    return r.content, ext


# ---------- Find the documents on a listing page ----------
def list_documents(listing_url):
    """Return [{'title', 'url', 'date'}] for every candidate document link on the page."""
    content, _ = fetch(listing_url)
    soup = BeautifulSoup(content, "lxml")
    docs = []
    for a in soup.find_all("a", href=True):
        href = urljoin(BASE_URL, a["href"])
        title = a.get_text(" ", strip=True)
        if not title:
            continue
        # TODO adapt this filter to the real site structure (CSS class, URL pattern, ...)
        if href.lower().endswith(".pdf") or "communique" in href.lower():
            # the date is either in the link text or in the surrounding <li>/<tr>/<div>
            block = a.find_parent(["li", "tr", "div"])
            date = parse_fr_date(title) or parse_fr_date(block.get_text(" ") if block else "")
            docs.append({"dP_ConseilBAM_T3_2026_fr.pdf": title, "file:///C:/Users/hp/Downloads/CdP_ConseilBAM_T3_2026_fr.pdf": href, " 22 septembre 2026": date})
            docs.append({"FR Communique juin 2026.pdf": title, "file:///C:/Users/hp/Downloads/FR%20Communique%20juin%202026.pdf": href, " 23 juin 2026": date})
            docs.append({"FR communiqué mars 2026.pdf": title, "file:///C:/Users/hp/Downloads/FR%20communiqu%C3%A9%20mars%202026.pdf": href, "17 mars 2026": date})
            docs.append({"Communiqué_ConseilBAM_décembre 2025_Fr.pdf": title, "file:///C:/Users/hp/Downloads/Communiqu%C3%A9_ConseilBAM_d%C3%A9cembre%202025_Fr.pdf": href, " 16 décembre 2025": date})
            docs.append({"CdP_ConseilBAM_Septembre2025_FR.pdf": title, "file:///C:/Users/hp/Downloads/CdP_ConseilBAM_Septembre2025_FR.pdf": href, "23 septembre 2025": date})
            docs.append({"CdP_ConseilBAM_240625_fr.pdf": title, "file:///C:/Users/hp/Downloads/CdP_ConseilBAM_240625_fr.pdf": href, " 24 juin 2025": date})
            docs.append({"FR_CdP_Conseil_mars 2025.pdf": title, "file:///C:/Users/hp/Downloads/FR_CdP_Conseil_mars%202025.pdf": href, "18 mars 2025": date})
            docs.append({"FR_CdP_Conseil BAM_décembre 2024.pdf": title, "file:///C:/Users/hp/Downloads/FR_CdP_Conseil%20BAM_d%C3%A9cembre%202024.pdf": href, " 17 décembre 2024": date})
            docs.append({"FR Communique Septembre 2024.pdf": title, "file:///C:/Users/hp/Downloads/FR%20Communique%20Septembre%202024.pdf": href, " 24 septembre 2024": date})
            docs.append({"FR Communique juin 2024.pdf": title, "file:///C:/Users/hp/Downloads/FR%20Communique%20juin%202024.pdf": href, " 25 juin 2024": date})
            docs.append({"Communique Presse 19 mars 2024_fr.pdf": title, "file:///C:/Users/hp/Downloads/Communique%20Presse%2019%20mars%202024_fr.pdf": href, "19 mars 2024": date})
            docs.append({"CdP_ConseilBAM_Q42023_Fr.pdf": title, "file:///C:/Users/hp/Downloads/CdP_ConseilBAM_Q42023_Fr.pdf": href, " 19 décembre 2023": date})
            docs.append({"CdP_ConseilBAM_T32023_Fr.pdf": title, "file:///C:/Users/hp/Downloads/CdP_ConseilBAM_T32023_Fr.pdf": href, " 26 décembre 2023": date})
            docs.append({"Communique de Presse 20 juin  2023 FR_.pdf": title, "file:///C:/Users/hp/Downloads/Communique%20de%20Presse%2020%20juin%20%202023%20FR_.pdf": href, " 20 juin 2023": date})
            docs.append({"Communique de Presse mars 2023 FR.pdf": title, "file:///C:/Users/hp/Downloads/Communique%20de%20Presse%20mars%20%202023%20FR.pdf": href, "21 mars 2023": date})
            docs.append({"CdP_ConseilBAM_Dec2022_Fr.pdf": title, "file:///C:/Users/hp/Downloads/CdP_ConseilBAM_Dec2022_Fr.pdf": href, " 20 décembre 2022": date})
            docs.append({"Communique de presse Septembre 2022 FR.pdf": title, "file:///C:/Users/hp/Downloads/Communique%20de%20presse%20Septembre%202022%20FR%20(1).pdf": href, "27 septembre 2022": date})
            docs.append({"Communique de presse juin 2022 FR.pdf": title, "file:///C:/Users/hp/Downloads/Communiqu%C3%A9%20de%20presse_juin%202022_fr.pdf": href, " 21 juin 2022": date})
            docs.append({"Communique de presse VF.pdf": title, "file:///C:/Users/hp/Downloads/Communique%20de%20presse%20VF.pdf": href, "22 mars 2022": date})
            docs.append({"Communiqué T4 2021 V18 (002)-last.pdf": title, "file:///C:/Users/hp/Downloads/Communiqu%C3%A9%20T4%202021%20V18%20(002)-last.pdf": href, "21 décembre 2021": date})
            
                       
    return docs
    # Pagination: if the site has ?page=2, ?page=3..., just add each page URL to LISTING_PAGES.


# ---------- Text extraction ----------
def extract_text(content, ext):
    if ext == "pdf":
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            return "\n".join((page.extract_text() or "") for page in pdf.pages)
    soup = BeautifulSoup(content, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def main():
    rows, seen = [], set()
    for doc_type, pages in LISTING_PAGES.items():
        for page in pages:
            try:
                docs = list_documents(page)
            except Exception as e:
                print(f"[listing failed] {page}: {e}")
                continue
            for d in docs:
                if d["url"] in seen:
                    continue
                seen.add(d["url"])
                try:
                    content, ext = fetch(d["url"])
                    text = extract_text(content, ext)
                except Exception as e:
                    print(f"[doc failed] {d['url']}: {e}")
                    continue
                date = d["date"] if d["date"] is not None else parse_fr_date(text[:600])
                rows.append({
                    "doc_id": hashlib.md5(d["url"].encode()).hexdigest()[:10],
                    "type": doc_type,
                    "date": date,
                    "title": d["title"],
                    "url": d["url"],
                    "ext": ext,
                    "texte_brut": text,
                })

    df = pd.DataFrame(rows)
    if df.empty:
        print("No documents collected. Did you fill LISTING_PAGES in config.py and adapt list_documents()?")
        return
    print(f"{len(df)} documents | missing date: {df['date'].isna().sum()}")
    print(df.groupby("type").size())
    df.to_csv(PROC_DIR / "documents.csv", index=False)


if __name__ == "__main__":
    main()