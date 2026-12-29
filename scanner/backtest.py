"""Backtest candidate swing-breakout setups on daily data.
Usage: python backtest.py  -> writes results/*.csv and results/summary.json"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from features import load, base_features, add_relative, setups, sma, DATA
sys.path.insert(0, os.path.join(DATA, "..", "scripts"))
from universe import SWING

OUT = os.path.join(os.path.dirname(__file__), "..", "results"); os.makedirs(OUT, exist_ok=True)
SPLIT = pd.Timestamp("2020-01-01")       # train < 2020, test >= 2020 (includes 2022 bear market)
START = pd.Timestamp("2013-01-01")       # first year used to warm up 200/252-day indicators

SECTOR = {**{t:"XLK" for t in "AAPL MSFT ORCL ADBE CRM NOW INTU DELL ANET".split()},
          **{t:"SMH" for t in "NVDA AMD AVGO MU SMCI TSM ASML LRCX AMAT KLAC MRVL ARM QCOM INTC ON MPWR VRT".split()},
          **{t:"CIBR" for t in "CRWD PANW ZS NET FTNT S OKTA CYBR CHKP".split()},
          **{t:"IGV" for t in "PLTR SNOW DDOG MDB TEAM SHOP HUBS TTD WDAY DOCU ZM APP".split()},
          **{t:"XLC" for t in "META GOOGL NFLX ROKU SNAP PINS SPOT DIS".split()},
          **{t:"XLY" for t in "AMZN TSLA UBER ABNB BABA PDD JD RIVN LCID NIO PTON CVNA NKE SBUX CMG LULU".split()},
          **{t:"XLF" for t in "COIN MSTR HOOD PYPL XYZ AFRM UPST SOFI JPM GS".split()},
          **{t:"TAN" for t in "PLUG ENPH FSLR".split()},
          **{t:"XLV" for t in "LLY NVO UNH TDOC".split()},
          **{t:"XLI" for t in "BA CAT GE DE RKLB".split()},
          **{t:"XLE" for t in "XOM CVX".split()},
          **{t:"XLP" for t in "COST WMT".split()},
          "IONQ":"XLK"}
SECTOR_ETFS = sorted(set(SECTOR.values()))

def breadth():
    """% of current S&P 500 members above their 50/200-day SMA, new 52w highs - lows, A/D line.
    Uses TODAY's member list (survivorship bias: past losers that left the index are missing)."""
    m = pd.read_csv(f"{DATA}/sp500_current.csv")["Symbol"].astype(str).str.replace(".", "-", regex=False)
    above50, above200, nh, nl, adv, dec = [], [], [], [], [], []
    for t in m:
        d = load(t)
        if d is None or len(d) < 260: continue
        c = d.Close
        above50.append((c > sma(c, 50)).where(sma(c, 50).notna()).rename(t))
        above200.append((c > sma(c, 200)).where(sma(c, 200).notna()).rename(t))
        nh.append((d.High >= d.High.rolling(252).max()).rename(t))
        nl.append((d.Low <= d.Low.rolling(252).min()).rename(t))
        r = c.pct_change()
        adv.append((r > 0).rename(t)); dec.append((r < 0).rename(t))
    cat = lambda L: pd.concat(L, axis=1).astype(float)
    b = pd.DataFrame({"pct_above50": cat(above50).mean(axis=1), "pct_above200": cat(above200).mean(axis=1),
                      "nh_nl": cat(nh).sum(axis=1) - cat(nl).sum(axis=1),
                      "ad_net": cat(adv).sum(axis=1) - cat(dec).sum(axis=1)})
    b["ad_line"] = b.ad_net.cumsum()
    b["ad_line_above_sma50"] = b.ad_line > sma(b.ad_line, 50)
    a = cat(adv).astype(float).sum(axis=1); de = cat(dec).astype(float).sum(axis=1)
    b["zweig_ema10"] = (a / (a + de).replace(0, np.nan)).ewm(span=10, adjust=False).mean()
    b["n_members"] = cat(above50).notna().sum(axis=1)
    return b

def market():
    spy, qqq, vix = load("SPY"), load("QQQ"), load("^VIX")
    m = pd.DataFrame(index=spy.index)
    for nm, d in (("spy", spy), ("qqq", qqq)):
        m[f"{nm}_above200"] = d.Close > sma(d.Close, 200)
        m[f"{nm}_above50"] = d.Close > sma(d.Close, 50)
        m[f"{nm}_sma200_up"] = sma(d.Close, 200) > sma(d.Close, 200).shift(21)
        m[f"{nm}_ret21"] = d.Close / d.Close.shift(21) - 1
    m["vix"] = vix.Close.reindex(m.index).ffill()
    tnx = load("^TNX"); m["tnx"] = tnx.Close.reindex(m.index).ffill()
    m["tnx_chg21"] = m.tnx - m.tnx.shift(21)
    return m

def sector_rs():
    """Sector ETF RS (63-day return vs SPY) rank among sector ETFs (1 = strongest)."""
    spy = load("SPY").Close
    r = {}
    for e in SECTOR_ETFS + ["XLB","XLU","XLRE","XLP","XLE","XBI","ITA"]:
        d = load(e)
        if d is None: continue
        c = d.Close.reindex(spy.index).ffill()
        r[e] = (c / c.shift(63)) / (spy / spy.shift(63)) - 1
    R = pd.DataFrame(r)
    return R, R.rank(axis=1, ascending=False, pct=True)   # pct rank: small = strong

def earnings_dates():
    out = {}
    p = f"{DATA}/earnings"
    if not os.path.isdir(p): return out
    for fn in os.listdir(p):
        try:
            e = pd.read_csv(f"{p}/{fn}")
            col = e.columns[0]
            dts = pd.to_datetime(e[col].astype(str).str[:10], errors="coerce").dropna()
            out[fn[:-4]] = np.array(sorted(dts.unique()), dtype="datetime64[ns]")
        except Exception: pass
    return out

def simulate_trade(d, i, stop_cap=0.08, max_hold=60):
    """Entry next open after signal bar i. Stop = max(signal-day low, entry*(1-cap)) (if low >= entry, entry-1ATR).
    Exit: stop hit (at stop or open if gapped through), or first close below SMA20 (exit next open), or max_hold."""
    o, h, l, c = d.Open.values, d.High.values, d.Low.values, d.Close.values
    s20 = d["_sma20"].values; a14 = d["_atr"].values
    if i + 1 >= len(d): return None
    entry = o[i+1]
    stop = l[i] if l[i] < entry else entry - a14[i]
    stop = max(stop, entry * (1 - stop_cap))
    risk = entry - stop
    for j in range(i+1, min(i+1+max_hold, len(d))):
        if o[j] <= stop and j > i+1: return (o[j]/entry-1, j-i, "stop_gap", risk/entry)
        if l[j] <= stop: return (stop/entry-1, j-i, "stop", risk/entry)
        if c[j] < s20[j] and j+1 < len(d): return (o[j+1]/entry-1, j+1-i, "sma20", risk/entry)
    j = min(i+max_hold, len(d)-1)
    if j <= i + 1: return None
    return (c[j]/entry-1, j-i, "time", risk/entry)

def run():
    spy = load("SPY")
    B = breadth(); M = market(); SR, SRrank = sector_rs(); E = earnings_dates()
    rows, base_rows = [], []
    feats = {}
    for t in SWING:
        d = load(t)
        if d is None or len(d) < 300: continue
        f = add_relative(base_features(d), spy)
        feats[t] = (d, f)
    # cross-sectional RS percentile within the swing universe
    rs = pd.DataFrame({t: f.rs_raw for t, (d, f) in feats.items()})
    rs_pct = rs.rank(axis=1, pct=True)
    for t, (d, f) in feats.items():
        f["rs_pctile"] = rs_pct[t].reindex(f.index)
        S = setups(f)
        d = d.copy(); d["_sma20"] = f.sma20; d["_atr"] = f.atr14
        idx = {dt: k for k, dt in enumerate(d.index)}
        ed = E.get(t, np.array([], dtype="datetime64[ns]"))
        sec = SECTOR.get(t)
        liquid = (f.dollar_vol50 >= 50e6)               # avg $ volume >= $50M/day
        for name in S.columns:
            sig = S[name] & liquid & (f.index >= START)
            sig = sig & ~sig.shift(1, fill_value=False).rolling(10, min_periods=1).max().astype(bool)  # one per 10 days
            for dt in f.index[sig.fillna(False).values]:
                i = idx[dt]; r = f.loc[dt]
                tr = simulate_trade(d, i)
                if tr is None or pd.isna(r.fwd20): 
                    if tr is None: continue
                nxt_e = ed[ed > np.datetime64(dt)]
                days_to_e = int(np.busday_count(dt.date(), pd.Timestamp(nxt_e[0]).date())) if len(nxt_e) else np.nan
                last_e = ed[ed <= np.datetime64(dt)]
                days_since_e = int(np.busday_count(pd.Timestamp(last_e[-1]).date(), dt.date())) if len(last_e) else np.nan
                rec = dict(setup=name, ticker=t, date=dt, close=r.close, entry=r.entry,
                           fwd5=r.fwd5, fwd10=r.fwd10, fwd20=r.fwd20, fwd60=r.fwd60, mae20=r.mae20, mfe20=r.mfe20,
                           trade_ret=tr[0], hold=tr[1], exit=tr[2], risk_pct=tr[3],
                           rs_pctile=r.rs_pctile, mansfield=r.mansfield, rs_line_newhigh=r.rs_line_newhigh,
                           pct_off_hi52=r.pct_off_hi52, vol_ratio=r.vol_ratio, vol_dryup=r.vol_dryup,
                           atr_pct=r.atr_pct, adr20=r.adr20, bbw_pctile=r.bbw_pctile, atr_contract=r.atr_contract,
                           nr7=r.nr7, trend_template=r.trend_template, vcp=r.vcp, ret21=r.ret21, ret63=r.ret63,
                           close_pos=r.close_pos, range20=r.range20, dollar_vol50=r.dollar_vol50,
                           above_sma50=r.close > r.sma50, ext_sma20=r.close / r.sma20 - 1,
                           days_to_earn=days_to_e, days_since_earn=days_since_e,
                           sector=sec, sector_rs=SR[sec].get(dt, np.nan) if sec in SR else np.nan,
                           sector_rank=SRrank[sec].get(dt, np.nan) if sec in SRrank else np.nan)
                for k in M.columns: rec[k] = M[k].get(dt, np.nan)
                for k in B.columns: rec[k] = B[k].get(dt, np.nan)
                rows.append(rec)
        # baseline: every liquid day for the same stock (unconditional), sampled weekly
        bl = f[liquid & (f.index >= START)].iloc[::5]
        base_rows.append(pd.DataFrame({"ticker": t, "date": bl.index, "fwd10": bl.fwd10.values, "fwd20": bl.fwd20.values,
                                       "fwd60": bl.fwd60.values, "mae20": bl.mae20.values}))
    sig = pd.DataFrame(rows); base = pd.concat(base_rows)
    sig.to_csv(f"{OUT}/signals.csv.gz", index=False, compression="gzip")
    base.to_csv(f"{OUT}/baseline.csv.gz", index=False, compression="gzip")
    B.to_csv(f"{OUT}/breadth.csv.gz", compression="gzip")
    print(len(sig), "signals;", len(base), "baseline rows")
    return sig, base

if __name__ == "__main__":
    run()
