"""Long straddle / strangle signal tool + paper-trade log (forward test 2027).
Only signals and logs. It never places orders.

Runs after the US close (GitHub Actions, workflow "Straddle scan"). Data: Yahoo via yfinance
(option chains with bid/ask/IV/open interest, daily prices, earnings dates).

Strategies (v1 rules, to tune after the forward test; see rules.json):
  E  = pre-earnings run-up: buy an ATM straddle 7-12 calendar days before earnings, expiry
       at least 5 days after earnings; sell the day BEFORE the report (never hold through).
  L  = index low-vol strangle (test group): QQQ/SPY 25-delta strangle ~60 DTE when VIX/VIX3M < 0.85.
  C  = index cheap-vol straddle (test group): QQQ/SPY ATM ~90 DTE when the vol index is in its
       lowest 10% of the past year.
  K  = control: first trading day of each month, QQQ ATM ~45 DTE straddle, exit at half time.
Paper fills: entry = mid + 25% of the spread, exit = mid - 25% of the spread (both legs).
Paper size: each trade's premium <= 1% of a $100,000 paper sleeve; max 4 open; max 4% at risk.

Outputs in results/straddle/: latest.md (Chinese), latest.json, positions.csv, trades.csv,
signals.csv (every candidate and why it passed/failed), iv_history.csv (builds our own IV rank).
"""
import os, sys, json, time, math, datetime as dt
import numpy as np, pandas as pd, yfinance as yf
from math import log, sqrt, exp, erf

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "straddle"); os.makedirs(OUT, exist_ok=True)
DRY = os.environ.get("DRY_RUN", "0") == "1"
RULES = json.load(open(os.path.join(os.path.dirname(__file__), "straddle_rules.json")))
TODAY = pd.Timestamp(dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date())
SLEEVE = RULES["paper_sleeve"]; log = []

def N(x): return 0.5 * (1 + erf(x / sqrt(2)))
def bs_delta(S, K, T, s, call, r=0.04):
    if T <= 0 or s <= 0: return 1.0 if (call and S > K) else 0.0
    d1 = (log(S / K) + (r + 0.5 * s * s) * T) / (s * sqrt(T))
    return N(d1) if call else N(d1) - 1

def retry(f, *a, n=3, **k):
    for i in range(n):
        try: return f(*a, **k)
        except Exception as e:
            if i == n - 1: raise
            time.sleep(3 + 3 * i)

def px(row, side):
    b, a, l = float(row.get("bid") or 0), float(row.get("ask") or 0), float(row.get("lastPrice") or 0)
    if b > 0 and a > 0 and a >= b:
        mid = (a + b) / 2; spr = a - b
        return dict(mid=mid, spr=spr, fill=mid + 0.25 * spr if side == "buy" else mid - 0.25 * spr, ok=True)
    return dict(mid=l, spr=float("nan"), fill=l, ok=False)

def pick_expiry(tk, min_date, target_dte=None):
    exps = [pd.Timestamp(e) for e in tk.options]
    exps = [e for e in exps if e >= min_date]
    if not exps: return None
    if target_dte is None: return exps[0]
    tgt = TODAY + pd.Timedelta(days=target_dte)
    return min(exps, key=lambda e: abs((e - tgt).days))

def chain(tk, exp):
    oc = retry(tk.option_chain, exp.strftime("%Y-%m-%d"))
    return oc.calls, oc.puts

def leg_rows(calls, puts, S, T, kind):
    if kind == "straddle":
        k = calls.strike.iloc[(calls.strike - S).abs().argsort().iloc[0]]
        c = calls[calls.strike == k].iloc[0]; p = puts[puts.strike == k]
        if p.empty: return None
        return c, p.iloc[0]
    d = RULES["strangle_delta"]
    cc = calls[calls.strike > S].copy(); pp = puts[puts.strike < S].copy()
    if cc.empty or pp.empty: return None
    cc["d"] = [bs_delta(S, k, T, iv or 0.5, True) for k, iv in zip(cc.strike, cc.impliedVolatility)]
    pp["d"] = [abs(bs_delta(S, k, T, iv or 0.5, False)) for k, iv in zip(pp.strike, pp.impliedVolatility)]
    return cc.iloc[(cc.d - d).abs().argsort().iloc[0]], pp.iloc[(pp.d - d).abs().argsort().iloc[0]]

def quote(c, p, side):
    a, b = px(c, side), px(p, side)
    mid = a["mid"] + b["mid"]; spr = (a["spr"] + b["spr"]) if a["ok"] and b["ok"] else float("nan")
    return dict(mid=mid, fill=a["fill"] + b["fill"], spr_pct=spr / mid if mid > 0 else float("nan"),
                ok=a["ok"] and b["ok"], oi=int(min(c.get("openInterest") or 0, p.get("openInterest") or 0)),
                iv=float(np.nanmean([c.get("impliedVolatility") or np.nan, p.get("impliedVolatility") or np.nan])))

def next_earnings(tk):
    try:
        e = retry(tk.get_earnings_dates, limit=12)
    except Exception: return None, None, []
    if e is None or len(e) == 0: return None, None, []
    idx = pd.to_datetime(e.index)
    fut = sorted([d for d in idx if d.tz_convert("America/New_York").normalize().tz_localize(None) >= TODAY])
    past = sorted([d for d in idx if d.tz_convert("America/New_York").normalize().tz_localize(None) < TODAY])
    if not fut: return None, None, past
    d = fut[0].tz_convert("America/New_York")
    return d.normalize().tz_localize(None), ("AMC" if d.hour >= 12 else "BMO"), past

def last_trading_day_before(report_day, timing):
    # exit at the close of the last trading day before the price reacts
    d = report_day if timing == "AMC" else report_day - pd.Timedelta(days=1)
    while d.weekday() >= 5: d -= pd.Timedelta(days=1)
    return d

def hist_earn_move(hist, past):
    mv = []
    c = hist.Close; idx = c.index.tz_localize(None) if c.index.tz is not None else c.index
    c.index = idx
    for d in past[-8:]:
        dd = d.tz_convert("America/New_York"); day = dd.normalize().tz_localize(None)
        pos = idx.searchsorted(day)
        if pos >= len(idx): continue
        if idx[pos] == day and dd.hour >= 12: pos += 1
        if 0 < pos < len(idx): mv.append(abs(c.iloc[pos] / c.iloc[pos - 1] - 1))
    return float(np.mean(mv)) if mv else float("nan")

def load_csv(name, cols):
    f = os.path.join(OUT, name)
    return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=cols)

POS_COLS = ["id", "strategy", "ticker", "kind", "expiry", "call_strike", "put_strike", "contracts", "entry_date",
            "entry_fill", "entry_mid", "spot_entry", "iv_entry", "exit_rule_date", "target", "stop", "last_mid",
            "last_date", "note"]
TR_COLS = POS_COLS + ["exit_date", "exit_fill", "exit_reason", "ret", "pnl"]

def market_open_today():
    try:
        h = retry(yf.Ticker("SPY").history, period="5d")
        last = pd.Timestamp(h.index[-1]).tz_localize(None).normalize()
        return last == TODAY
    except Exception:
        return True

def main():
    if not DRY and not market_open_today():
        print("No trading today (holiday or weekend data); nothing recorded."); return
    pos = load_csv("positions.csv", POS_COLS); trades = load_csv("trades.csv", TR_COLS)
    ivh = load_csv("iv_history.csv", ["date", "ticker", "spot", "atm_iv_30d", "hv20", "hv252"])
    signals, buys, sells = [], [], []
    vol = {}
    for t, v in [("^VIX", "vix"), ("^VIX3M", "vix3m"), ("^VXN", "vxn")]:
        try: vol[v] = retry(yf.Ticker(t).history, period="2y").Close
        except Exception as e: log.append(f"{t}: {e}")

    # ---------- 1. mark and exit open positions ----------
    keep = []
    for _, p in pos.iterrows():
        tk = yf.Ticker(p.ticker)
        try:
            exp = pd.Timestamp(p.expiry); calls, puts = chain(tk, exp)
            c = calls[calls.strike == p.call_strike].iloc[0]; pu = puts[puts.strike == p.put_strike].iloc[0]
            q = quote(c, pu, "sell")
        except Exception as e:
            log.append(f"mark {p.ticker}: {e}"); keep.append(p); continue
        ret = q["fill"] / p.entry_fill - 1
        p = p.copy(); p["last_mid"] = round(q["mid"], 3); p["last_date"] = str(TODAY.date())
        reason = None
        if ret >= p.target: reason = "止盈 target"
        elif ret <= -p.stop: reason = "止损 stop"
        elif TODAY >= pd.Timestamp(p.exit_rule_date): reason = "时间到 time exit"
        if reason:
            r = p.to_dict(); r.update(exit_date=str(TODAY.date()), exit_fill=round(q["fill"], 3), exit_reason=reason,
                                      ret=round(ret, 4), pnl=round((q["fill"] - p.entry_fill) * 100 * p.contracts, 2))
            sells.append(r); trades = pd.concat([trades, pd.DataFrame([r])], ignore_index=True)
        else:
            keep.append(p)
    pos = pd.DataFrame(keep, columns=POS_COLS)

    # ---------- 2. scan for new entries ----------
    open_risk = float((pos.entry_fill * 100 * pos.contracts).sum()) if len(pos) else 0.0
    def can_open(ticker, strat):
        if len(pos) + len(buys) >= RULES["max_open"]: return "已满 max_open"
        if ((pos.ticker == ticker) & (pos.strategy == strat)).any() or any(b["ticker"] == ticker and b["strategy"] == strat for b in buys):
            return "已有同类持仓"
        risk = open_risk + sum(b["entry_fill"] * 100 * b["contracts"] for b in buys)
        if risk > RULES["max_total_risk"] * SLEEVE: return "总风险已满"
        return None

    def open_trade(strat, t, kind, exp, c, p, q, S, exit_date, target, stop, note):
        budget = RULES["risk_per_trade"] * SLEEVE
        n = max(1, int(budget // (q["fill"] * 100)))  # paper: at least 1 contract; judge results by % return
        over = q["fill"] * 100 > budget
        why = can_open(t, strat)
        if why: return why
        b = dict(id=f"{strat}-{t}-{TODAY.date()}", strategy=strat, ticker=t, kind=kind, expiry=str(exp.date()),
                 call_strike=float(c.strike), put_strike=float(p.strike), contracts=n, entry_date=str(TODAY.date()),
                 entry_fill=round(q["fill"], 3), entry_mid=round(q["mid"], 3), spot_entry=round(S, 2), iv_entry=round(q["iv"], 3),
                 exit_rule_date=str(exit_date.date()), target=target, stop=stop, last_mid=round(q["mid"], 3),
                 last_date=str(TODAY.date()), note=note + ("；1 张已超过 1% 预算" if over else ""))
        buys.append(b); return None

    for t in RULES["universe"]:
        tk = yf.Ticker(t)
        try:
            hist = retry(tk.history, period="2y")
            if hist is None or len(hist) < 60: log.append(f"{t}: no history"); continue
            S = float(hist.Close.iloc[-1]); lr = np.log(hist.Close).diff()
            hv20 = float(lr.tail(20).std() * sqrt(252)); hv252 = float(lr.tail(252).std() * sqrt(252))
            e30 = pick_expiry(tk, TODAY + pd.Timedelta(days=7), 30)
            calls, puts = chain(tk, e30); T30 = max((e30 - TODAY).days, 1) / 365
            lg = leg_rows(calls, puts, S, T30, "straddle"); atm = quote(*lg, "buy") if lg else None
            ivh = pd.concat([ivh, pd.DataFrame([dict(date=str(TODAY.date()), ticker=t, spot=round(S, 3),
                             atm_iv_30d=round(atm["iv"], 4) if atm else None, hv20=round(hv20, 4), hv252=round(hv252, 4))])], ignore_index=True)
        except Exception as e:
            log.append(f"{t}: {e}"); continue
        mine = ivh[(ivh.ticker == t)].dropna(subset=["atm_iv_30d"])
        iv_rank_own = float((mine.atm_iv_30d.iloc[:-1] < mine.atm_iv_30d.iloc[-1]).mean()) if len(mine) > 60 else None

        # ---- E: pre-earnings run-up ----
        if t not in RULES["index_tickers"]:
            ed, timing, past = next_earnings(tk)
            sig = dict(date=str(TODAY.date()), strategy="E", ticker=t, spot=round(S, 2), earnings=str(ed.date()) if ed is not None else None,
                       timing=timing, hv20=round(hv20, 3), atm_iv_30d=round(atm["iv"], 3) if atm else None)
            if ed is None: sig["result"] = "无财报日期"
            else:
                dte_e = (ed - TODAY).days; sig["days_to_earnings"] = dte_e
                lo, hi = RULES["E"]["enter_days_before"]
                if not (lo <= dte_e <= hi): sig["result"] = f"不在进场窗口 ({lo}-{hi} 天前)"
                else:
                    try:
                        exp = pick_expiry(tk, ed + pd.Timedelta(days=RULES["E"]["min_days_expiry_after_earnings"]))
                        calls, puts = chain(tk, exp); T = max((exp - TODAY).days, 1) / 365
                        c, p = leg_rows(calls, puts, S, T, RULES["E"]["kind"]); q = quote(c, p, "buy")
                        hm = hist_earn_move(hist.copy(), past)
                        implied_move = q["mid"] / S
                        sig.update(expiry=str(exp.date()), strike=float(c.strike), straddle_mid=round(q["mid"], 3),
                                   implied_move=round(implied_move, 4), hist_avg_move=round(hm, 4) if hm == hm else None,
                                   spread_pct=round(q["spr_pct"], 4) if q["spr_pct"] == q["spr_pct"] else None, oi=q["oi"])
                        fails = []
                        if not q["ok"]: fails.append("没有有效 bid/ask")
                        elif q["spr_pct"] > RULES["E"]["max_spread_pct"]: fails.append("价差太大")
                        if q["oi"] < RULES["E"]["min_open_interest"]: fails.append("持仓量太少")
                        fair = sqrt((0.8 * hv20 * sqrt(T)) ** 2 + hm ** 2) if hm == hm else None
                        if fair: sig["fair_move_est"] = round(fair, 4)
                        if fair and implied_move > RULES["E"]["max_implied_vs_hist"] * fair:
                            fails.append("已经太贵 (implied move 远高于历史)")
                        if fails: sig["result"] = "；".join(fails)
                        else:
                            exit_d = last_trading_day_before(ed, timing)
                            why = open_trade("E", t, RULES["E"]["kind"], exp, c, p, q, S, exit_d,
                                             RULES["E"]["target"], RULES["E"]["stop"], f"财报 {ed.date()} {timing}")
                            sig["result"] = "买入 BUY" if why is None else f"符合但未开: {why}"
                    except Exception as e:
                        sig["result"] = f"error {e}"
            signals.append(sig)

        # ---- index strategies L, C, K ----
        if t in RULES["index_tickers"]:
            vi = vol.get("vxn" if t == "QQQ" else "vix")
            ts = None
            if "vix" in vol and "vix3m" in vol:
                a = vol["vix"].iloc[-1]; b = vol["vix3m"].iloc[-1]; ts = float(a / b)
            pct = float((vi.tail(253).iloc[:-1] < vi.iloc[-1]).mean()) if vi is not None else None
            for strat in ("L", "C", "K"):
                R = RULES[strat]; sig = dict(date=str(TODAY.date()), strategy=strat, ticker=t, spot=round(S, 2),
                                            vix_vix3m=round(ts, 3) if ts else None, vol_pct_1y=round(pct, 3) if pct is not None else None)
                if t not in R["tickers"]: continue
                if strat == "L": ok = ts is not None and ts < R["max_vix_vix3m"]
                elif strat == "C": ok = pct is not None and pct < R["max_vol_pct"]
                else:
                    ym = str(TODAY.date())[:7]
                    done = pd.concat([pos, trades], ignore_index=True)
                    done = done[(done.strategy == "K") & (done.entry_date.astype(str).str[:7] == ym)] if len(done) else done
                    ok = len(done) == 0 and not any(b["strategy"] == "K" for b in buys)
                if not ok: sig["result"] = "条件不符"; signals.append(sig); continue
                try:
                    exp = pick_expiry(tk, TODAY + pd.Timedelta(days=R["dte"] - 15), R["dte"])
                    calls, puts = chain(tk, exp); T = max((exp - TODAY).days, 1) / 365
                    c, p = leg_rows(calls, puts, S, T, R["kind"]); q = quote(c, p, "buy")
                    exit_d = TODAY + pd.Timedelta(days=int((exp - TODAY).days * R["time_exit_frac"]))
                    why = open_trade(strat, t, R["kind"], exp, c, p, q, S, exit_d, R["target"], R["stop"], R["name"])
                    sig.update(expiry=str(exp.date()), straddle_mid=round(q["mid"], 3), result="买入 BUY" if why is None else f"符合但未开: {why}")
                except Exception as e:
                    sig["result"] = f"error {e}"
                signals.append(sig)
        time.sleep(1)

    # ---------- 3. write ----------
    if not DRY:
        pos = pd.concat([pos, pd.DataFrame(buys, columns=POS_COLS)], ignore_index=True)
        pos.to_csv(os.path.join(OUT, "positions.csv"), index=False)
        trades.to_csv(os.path.join(OUT, "trades.csv"), index=False)
        ivh.drop_duplicates(["date", "ticker"], keep="last").to_csv(os.path.join(OUT, "iv_history.csv"), index=False)
        sg = load_csv("signals.csv", []); sg = pd.concat([sg, pd.DataFrame(signals)], ignore_index=True)
        sg.to_csv(os.path.join(OUT, "signals.csv"), index=False)
    else:
        pd.DataFrame(signals).to_csv(os.path.join(OUT, "signals_dry.csv"), index=False)
    summary = {}
    if len(trades):
        for s, g in trades.groupby("strategy"):
            summary[s] = dict(n=int(len(g)), win=round(float((g.ret > 0).mean()), 3), avg_ret=round(float(g.ret.mean()), 4),
                              pnl=round(float(g.pnl.sum()), 2))
    latest = dict(date=str(TODAY.date()), dry_run=DRY, has_alert=bool(buys or sells), buys=buys, sells=sells,
                  open_positions=pos.to_dict("records"), summary=summary, log=log[-40:])
    json.dump(latest, open(os.path.join(OUT, "latest.json" if not DRY else "latest_dry.json"), "w"), indent=1, default=str)
    L = [f"# Straddle 信号 {TODAY.date()}" + ("（试运行，不记账）" if DRY else ""), ""]
    if not buys and not sells: L.append("今天没有买入或卖出信号。")
    for b in buys:
        L.append(f"- 买入 {b['ticker']} {b['kind']}（策略 {b['strategy']}）：到期 {b['expiry']}，call {b['call_strike']} / put {b['put_strike']}，"
                 f"模拟价 ${b['entry_fill']}，{b['contracts']} 张；计划 {b['exit_rule_date']} 前卖出" + ("" if b['target'] > 9 else f"，止盈 +{int(b['target']*100)}%，止损 -{int(b['stop']*100)}%") + f"。{b['note']}")
    for s in sells:
        L.append(f"- 卖出 {s['ticker']} {s['kind']}（策略 {s['strategy']}）：{s['exit_reason']}，回报 {s['ret']*100:+.1f}%，盈亏 ${s['pnl']}")
    L += ["", f"持仓 {len(pos)} 个。"]
    for s, v in summary.items():
        L.append(f"- 策略 {s}：{v['n']} 笔，胜率 {v['win']*100:.0f}%，平均 {v['avg_ret']*100:+.1f}%，累计 ${v['pnl']}")
    near = [s for s in signals if s.get("strategy") == "E" and s.get("days_to_earnings") is not None and 0 <= s["days_to_earnings"] <= 20]
    if near:
        L += ["", "接下来 20 天有财报的标的："]
        for s in sorted(near, key=lambda x: x["days_to_earnings"]):
            L.append(f"- {s['ticker']}：{s['earnings']} {s.get('timing') or ''}，{s['days_to_earnings']} 天后；{s.get('result')}")
    open(os.path.join(OUT, "latest.md" if not DRY else "latest_dry.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L)); print("\n".join(log[-40:]))

if __name__ == "__main__":
    main()
