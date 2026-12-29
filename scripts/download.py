"""Download free daily OHLCV (Yahoo via yfinance) + earnings dates + S&P 500 members + FRED series.
Writes gzip CSVs under data/. Run by GitHub Actions; no secrets needed."""
import os, io, sys, time, json, datetime as dt
import pandas as pd, yfinance as yf, requests
sys.path.insert(0, os.path.dirname(__file__))
from universe import SWING, ETFS, INDEXES

WHAT0 = os.environ.get("WHAT", "all") or "daily"
START = os.environ.get("START") or ((dt.date.today() - dt.timedelta(days=600)).isoformat() if WHAT0 == "daily" else "2012-01-01")
OUT = "data"
os.makedirs(f"{OUT}/daily", exist_ok=True)
os.makedirs(f"{OUT}/earnings", exist_ok=True)
os.makedirs(f"{OUT}/macro", exist_ok=True)
log = []

def sp500_members():
    html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                        headers={"User-Agent": "Mozilla/5.0 research-script"}, timeout=60).text
    tables = pd.read_html(io.StringIO(html))
    cur = tables[0]
    cur.to_csv(f"{OUT}/sp500_current.csv", index=False)
    try:
        tables[1].to_csv(f"{OUT}/sp500_changes.csv", index=False)
    except Exception as e:
        log.append(f"changes table: {e}")
    return [s.replace(".", "-") for s in cur["Symbol"].astype(str)]

def save_daily(tickers, chunk=50):
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i+chunk]
        for attempt in range(3):
            try:
                df = yf.download(batch, start=START, auto_adjust=True, group_by="ticker",
                                 progress=False, threads=True)
                break
            except Exception as e:
                log.append(f"batch {i} attempt {attempt}: {e}"); time.sleep(10); df = None
        if df is None: continue
        for t in batch:
            try:
                d = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                d = d.dropna(how="all")
                if len(d) == 0: log.append(f"empty {t}"); continue
                d = d[["Open","High","Low","Close","Volume"]].round(4)
                d.index.name = "Date"
                d.to_csv(f"{OUT}/daily/{t.replace('^','_')}.csv.gz", compression="gzip")
            except Exception as e:
                log.append(f"save {t}: {e}")
        time.sleep(2)

def save_earnings(tickers):
    for t in tickers:
        try:
            e = yf.Ticker(t).get_earnings_dates(limit=60)
            if e is not None and len(e):
                e.to_csv(f"{OUT}/earnings/{t}.csv")
        except Exception as ex:
            log.append(f"earnings {t}: {ex}")
        time.sleep(0.5)

def save_fred(ids):
    for s in ids:
        try:
            r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", timeout=60)
            open(f"{OUT}/macro/{s}.csv", "w").write(r.text)
        except Exception as ex:
            log.append(f"fred {s}: {ex}")

def save_pages():
    pages = {"fomc_current.html": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"}
    for y in range(2012, 2021):
        pages[f"fomc_{y}.html"] = f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm"
    for name, url in pages.items():
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 research-script"}, timeout=60)
            open(f"{OUT}/macro/{name}", "w").write(r.text)
        except Exception as ex:
            log.append(f"page {name}: {ex}")

if __name__ == "__main__":
    what = WHAT0
    members = []
    if what in ("all", "sp500", "daily"):
        try: members = sp500_members()
        except Exception as e: log.append(f"sp500 list: {e}")
    core = sorted(set(SWING + ETFS + INDEXES))
    if what in ("all", "core", "daily"): save_daily(core)
    if what in ("all", "sp500", "daily"): save_daily(sorted(set(members) - set(core)))
    if what in ("all", "earnings", "daily"): save_earnings(SWING)
    if what in ("all", "macro"):
        save_fred(["DGS2","DGS10","FEDFUNDS","DFF","T10Y2Y","CPIAUCSL","UNRATE","BAMLH0A0HYM2"])
        save_pages()
    json.dump({"run_utc": dt.datetime.utcnow().isoformat(), "start": START, "what": what,
               "files_daily": len(os.listdir(f"{OUT}/daily")), "log": log},
              open(f"{OUT}/_last_run.json", "w"), indent=1)
    print("\n".join(log[-50:]))
