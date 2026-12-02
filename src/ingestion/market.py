"""
STEP 2 - Market data  ->  data/processed/market.csv   (prices + daily log returns)

What you learn here: loading messy CSV exports, aligning two time series on dates,
log returns (why log? they add up across days, which is exactly what a CAR needs).

Inputs:
  - data/masi.csv : export of the MASI history (Investing.com style: Date, Price, ...).
                    Adjust the date format below if your export differs.
  - EUR/MAD       : downloaded with yfinance (ticker EURMAD=X = MAD per 1 EUR,
                    so a POSITIVE return = the dirham weakens vs the euro).

Careful: the dirham is managed against a EUR/USD basket inside a fluctuation band, so
EUR/MAD moves very little. Don't be surprised if the FX event study shows nothing.
Rates (BDT yields / MONIA) are usually more informative, see the README for the extension.

Run:  python 02_market.py
"""
import numpy as np
import pandas as pd
import yfinance as yf

from src.ingestion.config import MASI_CSV, PROC_DIR


def load_price_csv(path):
    df = pd.read_csv(path, thousands=",")          # "12,345.67" -> 12345.67
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")        # add format="%m/%d/%Y" if parsing looks wrong
    col = "price" if "price" in df.columns else "close"
    return df.set_index("date")[col].astype(float).sort_index().rename("masi")


def get_eurmad(start="2015-01-01"):

    df = yf.download("EURMAD=X", start=start, auto_adjust=True, progress=False)
    s = df["Close"]
    if isinstance(s, pd.DataFrame):                # recent yfinance versions return a MultiIndex
        s = s.iloc[:, 0]
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s.rename("eurmad")


def main():
    if not MASI_CSV.exists():
        raise SystemExit(f"Put your MASI export at {MASI_CSV} (columns: Date, Price).")
    masi = load_price_csv(MASI_CSV)
    eurmad = get_eurmad(start=str(masi.index.min().date()))

    # Outer join keeps every date from both series (the two calendars differ: holidays...).
    mkt = pd.concat([masi, eurmad], axis=1).sort_index()
    # Returns computed on each series' OWN trading days (don't forward-fill prices here).
    mkt["r_masi"] = np.log(mkt["masi"].dropna()).diff().reindex(mkt.index)
    mkt["r_eurmad"] = np.log(mkt["eurmad"].dropna()).diff().reindex(mkt.index)
    mkt.to_csv(PROC_DIR / "market.csv")
    print(mkt.describe().T[["count", "mean", "std", "min", "max"]])


if __name__ == "__main__":
    main()