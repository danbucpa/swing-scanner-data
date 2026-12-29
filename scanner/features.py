"""Indicator + signal engine for the swing-breakout scanner (daily bars, end-of-day).
All features at day t use data up to and including day t's close only (no look-ahead).
Entries are at the NEXT day's open."""
import os, glob, numpy as np, pandas as pd

DATA = os.environ.get("SWING_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))

def load(t):
    p = f"{DATA}/daily/{t.replace('^','_')}.csv.gz"
    if not os.path.exists(p): return None
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    d = d[~d.index.duplicated()].sort_index()
    d = d[(d.Close > 0) & d.Close.notna()]
    return d

def sma(s, n): return s.rolling(n, min_periods=n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False, min_periods=n).mean()

def atr(d, n=14):
    pc = d.Close.shift()
    tr = pd.concat([d.High - d.Low, (d.High - pc).abs(), (d.Low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()

def base_features(d):
    """Per-stock features (no cross-section)."""
    f = pd.DataFrame(index=d.index)
    c, h, l, v, o = d.Close, d.High, d.Low, d.Volume, d.Open
    f["close"] = c
    for n in (10, 20, 50, 150, 200): f[f"sma{n}"] = sma(c, n)
    f["ema21"] = ema(c, 21)
    f["sma200_up"] = f.sma200 > f.sma200.shift(21)          # rising over ~1 month
    f["sma50_up"] = f.sma50 > f.sma50.shift(10)
    f["hi52"] = h.rolling(252, min_periods=200).max()
    f["lo52"] = l.rolling(252, min_periods=200).min()
    f["pct_off_hi52"] = c / f.hi52 - 1
    f["pct_above_lo52"] = c / f.lo52 - 1
    f["trend_template"] = ((c > f.sma150) & (c > f.sma200) & (f.sma150 > f.sma200) & f.sma200_up &
                           (f.sma50 > f.sma150) & (c > f.sma50) & (f.pct_above_lo52 >= 0.30) &
                           (f.pct_off_hi52 >= -0.25))
    f["stage2_simple"] = (c > f.sma50) & (f.sma50 > f.sma200) & f.sma200_up
    f["atr14"] = atr(d, 14)
    f["atr_pct"] = f.atr14 / c
    f["adr20"] = ((h / l) - 1).rolling(20).mean()          # Qullamaggie-style ADR%
    f["dollar_vol50"] = (c * v).rolling(50).mean()
    f["vol50"] = v.rolling(50).mean()
    f["vol_ratio"] = v / f.vol50.shift(1)                  # today vs prior 50-day avg
    f["vol_dryup"] = v.rolling(10).mean() / f.vol50         # <1 = volume drying up
    for n in (21, 63, 126, 252): f[f"ret{n}"] = c / c.shift(n) - 1
    f["rs_raw"] = 0.4*f.ret63 + 0.2*f.ret126.fillna(0) + 0.2*(c/c.shift(189)-1).fillna(0) + 0.2*f.ret252.fillna(0)
    # consolidation / box: range of prior N days (excluding today)
    for n in (10, 20, 40):
        hh = h.shift(1).rolling(n).max(); ll = l.shift(1).rolling(n).min()
        f[f"hh{n}"] = hh; f[f"ll{n}"] = ll; f[f"range{n}"] = hh / ll - 1
    f["hh50"] = h.shift(1).rolling(50).max()
    # volatility contraction: Bollinger bandwidth percentile over 126d, ATR contraction
    sd = c.rolling(20).std(); bw = 4 * sd / f.sma20
    f["bbw"] = bw
    f["bbw_pctile"] = bw.rolling(126, min_periods=100).rank(pct=True)
    f["atr_contract"] = atr(d, 5) / atr(d, 50)               # <1 = tighter than usual
    rng = h - l
    f["nr7"] = rng.shift(1) <= rng.shift(1).rolling(7).min()  # prior day was NR7
    f["gap"] = o / c.shift(1) - 1
    f["day_ret"] = c / c.shift(1) - 1
    f["close_pos"] = (c - l) / (h - l).replace(0, np.nan)    # where it closed in the day's range
    # simple VCP proxy: successive 20-day ranges shrinking over 60 days + volume dry-up
    r1 = (h.shift(41).rolling(20).max() / l.shift(41).rolling(20).min() - 1)
    r2 = (h.shift(21).rolling(20).max() / l.shift(21).rolling(20).min() - 1)
    r3 = (h.shift(1).rolling(20).max() / l.shift(1).rolling(20).min() - 1)
    f["vcp"] = (r3 < r2) & (r2 < r1) & (r3 <= 0.12) & (f.vol_dryup.shift(1) < 0.9)
    # Weinstein / Mansfield RS needs benchmark: filled later
    # forward outcomes (from next open)
    nxt_open = o.shift(-1)
    f["entry"] = nxt_open
    for n in (5, 10, 20, 60):
        f[f"fwd{n}"] = c.shift(-n) / nxt_open - 1
    lowmin = l[::-1].rolling(20, min_periods=1).min()[::-1].shift(-1)   # min low over next 20 bars (from t+1)
    highmax = h[::-1].rolling(20, min_periods=1).max()[::-1].shift(-1)
    f["mae20"] = lowmin / nxt_open - 1
    f["mfe20"] = highmax / nxt_open - 1
    return f

def add_relative(f, bench):
    """Mansfield-style RS vs benchmark (SPY) and 52w-high of ratio."""
    b = bench.Close.reindex(f.index).ffill()
    ratio = f.close / b
    f["rs_line"] = ratio
    f["mansfield"] = ratio / sma(ratio, 252) - 1
    f["rs_line_newhigh"] = ratio >= ratio.rolling(252, min_periods=200).max()
    return f

# ---------- candidate setups (all evaluated at day t close; buy t+1 open) ----------
def setups(f):
    s = pd.DataFrame(index=f.index)
    vol_ok = f.vol_ratio >= 1.4
    # A) O'Neil/Minervini style: trend template + breakout above prior 50-day high on volume
    s["A_base_breakout"] = f.trend_template & (f.close > f.hh50) & vol_ok
    # B) VCP: contraction pattern then breakout over 20-day high on volume, in trend template
    s["B_vcp_breakout"] = f.trend_template & f.vcp & (f.close > f.hh20) & vol_ok
    # C) Qullamaggie: strong prior move, tight 10-40d consolidation above rising SMA20, breakout over 20d high
    s["C_momentum_consol"] = ((f.ret63 >= 0.30) & (f.range20 <= 0.15) & (f.close > f.sma20) &
                              (f.sma20 > f.sma20.shift(5)) & (f.close > f.hh20) & (f.vol_ratio >= 1.2))
    # D) Box / flat base breakout: 40-day range <= 15%, breakout above top on volume, above SMA200
    s["D_box_breakout"] = (f.range40 <= 0.15) & (f.close > f.hh40) & vol_ok & (f.close > f.sma200)
    # E) Episodic pivot: gap >= 8% and volume >= 3x, closes in upper half, not extended (ret63 < 40%)
    s["E_episodic_pivot"] = (f.gap >= 0.08) & (f.vol_ratio >= 3) & (f.close_pos >= 0.5) & (f.ret63.shift(1) < 0.40)
    # F) Squeeze breakout: BB bandwidth in lowest 15% of 6 months yesterday, close > upper band-ish (20d high), above SMA50
    s["F_squeeze_breakout"] = (f.bbw_pctile.shift(1) <= 0.15) & (f.close > f.hh20) & (f.close > f.sma50) & (f.vol_ratio >= 1.2)
    # G) Pullback in uptrend (control): stage2, touched EMA21 yesterday, today closes above yesterday high
    s["G_pullback_21ema"] = (f.stage2_simple & (f.close.shift(1) <= f.ema21.shift(1) * 1.01) &
                             (f.close > f.close.shift(1)) & (f.close > f.ema21))
    return s
