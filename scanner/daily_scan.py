"""Daily after-close scan for BOTH tools. Writes:
  results/latest.json, results/latest.md (short Chinese alert text), results/daily/YYYY-MM-DD.json
  results/forward_test_log.csv (every swing TRIGGER / EP, with all indicator values)
  results/qqq_log.csv (QQQ checks every day)
  results/snapshots/YYYY-MM.csv (all universe indicators, every day)
Rules: swing = breakout family + RS pct >= 80 + volume >= 2x (+ earnings flag); QQQ = rule C of the QQQ timing filter."""
import os, sys, json, datetime as dt, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from features import load, base_features, add_relative, setups, sma
from backtest import SWING, SECTOR, breadth, market, sector_rs, earnings_dates

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results"); os.makedirs(f"{OUT}/daily", exist_ok=True); os.makedirs(f"{OUT}/snapshots", exist_ok=True)
FAMILY = ["A_base_breakout", "B_vcp_breakout", "C_momentum_consol", "D_box_breakout", "F_squeeze_breakout"]
TEST_START = pd.Timestamp("2027-01-04")
SN = {"A_base_breakout": "趋势+50日新高突破", "B_vcp_breakout": "VCP 收缩后突破", "C_momentum_consol": "动量整理突破",
      "D_box_breakout": "箱体突破", "F_squeeze_breakout": "布林收缩突破"}

def r2(v, n=3):
    try: return None if v is None or pd.isna(v) else round(float(v), n)
    except Exception: return v

def qqq_checks(asof):
    q = load("QQQ"); q = q[q.index <= asof]; v = load("^VXN"); v = v[v.index <= asof]
    c = q.Close; ret = c.pct_change(); s200 = sma(c, 200); s20 = sma(c, 20); sd = c.rolling(20).std(ddof=0)
    up, lo = s20 + 2 * sd, s20 - 2 * sd
    vxn = v.Close.reindex(q.index).ffill()
    today = q.index[-1]
    drop1 = bool(ret.iloc[-1] <= -0.01)
    outside = "above" if c.iloc[-1] > up.iloc[-1] else "below" if c.iloc[-1] < lo.iloc[-1] else None
    # Rule C: a >=1% drop while above SMA200 "arms" the signal; within 10 trading days, entry when VXN <= 0.9 x peak VXN since the arming day
    armed, entry = [], None
    n = len(q)
    for k in range(max(0, n - 11), n):
        qual = lambda i: bool(ret.iloc[i] <= -0.01 and c.iloc[i] > s200.iloc[i])
        if qual(k) and not any(qual(i) for i in range(max(0, k - 10), k)):   # episode start (same declustering as the QQQ backtest: >10 days since last)
            pk = vxn.iloc[k]; fired = None
            for j in range(k, min(n, k + 11)):
                pk = max(pk, vxn.iloc[j])
                if j > k and vxn.iloc[j] <= 0.9 * pk: fired = j; break
            if fired is None and n - 1 - k <= 10: armed.append(str(q.index[k].date()))
            if fired == n - 1: entry = str(q.index[k].date())
    return dict(date=str(today.date()), close=r2(c.iloc[-1], 2), day_change=r2(ret.iloc[-1], 4),
                sma200=r2(s200.iloc[-1], 2), above_sma200=bool(c.iloc[-1] > s200.iloc[-1]),
                bb_upper=r2(up.iloc[-1], 2), bb_lower=r2(lo.iloc[-1], 2), outside_bb=outside, vxn=r2(vxn.iloc[-1], 2),
                drop_1pct=drop1, leaps_armed_since=armed, leaps_entry_signal=entry is not None, leaps_entry_armed_on=entry,
                pct_from_52w_high=r2(c.iloc[-1] / c.iloc[-252:].max() - 1, 4))

def swing_scan(asof, B, M, SR, SRrank, E):
    spy = load("SPY"); spy = spy[spy.index <= asof]
    feats, raw = {}, {}
    for t in SWING:
        d = load(t)
        if d is None: continue
        d = d[d.index <= asof]
        if len(d) < 300 or d.index[-1] != asof: continue
        feats[t] = add_relative(base_features(d), spy); raw[t] = d
    rs = pd.DataFrame({t: f.rs_raw for t, f in feats.items()}).rank(axis=1, pct=True)
    trig, ep, watch, snap = [], [], [], []
    for t, f in feats.items():
        f["rs_pctile"] = rs[t]; r = f.iloc[-1]; S = setups(f).iloc[-1]
        ed = E.get(t, np.array([], dtype="datetime64[ns]")); nxt = ed[ed > np.datetime64(asof)]
        dte = int(np.busday_count(asof.date(), pd.Timestamp(nxt[0]).date())) if len(nxt) else None
        sec = SECTOR.get(t); low = float(raw[t].Low.iloc[-1])
        row = dict(ticker=t, date=str(asof.date()), close=r2(r.close, 2), setups=[k for k in FAMILY if S[k]],
                   rs_pctile=r2(r.rs_pctile, 2), mansfield=r2(r.mansfield), rs_line_newhigh=bool(r.rs_line_newhigh) if pd.notna(r.rs_line_newhigh) else None,
                   vol_ratio=r2(r.vol_ratio, 2), vol_dryup=r2(r.vol_dryup, 2), pct_off_hi52=r2(r.pct_off_hi52), ret21=r2(r.ret21), ret63=r2(r.ret63),
                   adr20=r2(r.adr20), atr_pct=r2(r.atr_pct), range20=r2(r.range20), bbw_pctile=r2(r.bbw_pctile, 2), atr_contract=r2(r.atr_contract),
                   nr7=bool(r.nr7), close_pos=r2(r.close_pos, 2), trend_template=bool(r.trend_template), vcp=bool(r.vcp), ext_sma20=r2(r.ext_sma20 if "ext_sma20" in r else r.close / r.sma20 - 1),
                   dollar_vol50_m=r2(r.dollar_vol50 / 1e6, 1), pivot=r2(r.hh50, 2), stop=r2(max(r.close * 0.92, low), 2),
                   days_to_earn=dte, sector=sec, sector_rank=r2(SRrank[sec].get(asof, np.nan), 2) if sec in SRrank else None,
                   gap=r2(r.gap), ep_setup=bool(S["E_episodic_pivot"]))
        row["risk_pct"] = r2(row["stop"] / r.close - 1)
        snap.append(row)
        if r.dollar_vol50 < 50e6: continue
        if row["setups"] and r.rs_pctile >= 0.8 and r.vol_ratio >= 2:
            row["earnings_warning"] = dte is not None and dte <= 5; trig.append(row)
        elif S["E_episodic_pivot"]:
            ep.append(row)
        elif r.trend_template and r.rs_pctile >= 0.8 and r.close >= 0.95 * r.hh50 and (r.range20 <= 0.15 or r.vol_dryup < 0.9):
            row["to_pivot_pct"] = r2(r.hh50 / r.close - 1); watch.append(row)
    watch.sort(key=lambda x: x["to_pivot_pct"]); trig.sort(key=lambda x: -x["rs_pctile"])
    return trig, ep, watch[:15], snap

def md(res):
    q, L = res["qqq"], []
    L.append(f"**扫描日期：{res['asof']}**（{'有提醒' if res['has_alert'] else '没有提醒'}；数据生成于 {res['generated_utc']} UTC）")
    if res["triggers"]:
        L.append("\n**波段触发**（突破 + RS 前 20% + 放量 2 倍）：")
        for x in res["triggers"]:
            w = "，⚠️ 5 天内有财报，规则不进场" if x.get("earnings_warning") else ""
            L.append(f"- {x['ticker']}：{'、'.join(SN[s] for s in x['setups'])}，收盘 {x['close']}，成交量 {x['vol_ratio']} 倍，RS {int(x['rs_pctile']*100)}，止损 {x['stop']}（{x['risk_pct']*100:.1f}%）{w}")
    if res["episodic_pivots"]:
        L.append("\n**EP 观察**（跳空 ≥ 8% 且放量 3 倍）：")
        for x in res["episodic_pivots"]: L.append(f"- {x['ticker']}：跳空 {x['gap']*100:.1f}%，成交量 {x['vol_ratio']} 倍，收盘 {x['close']}")
    qa = []
    if q["drop_1pct"]: qa.append(f"QQQ 今天跌 {q['day_change']*100:.1f}%")
    if q["outside_bb"]: qa.append(f"QQQ 收在布林带{'上轨上方' if q['outside_bb']=='above' else '下轨下方'}")
    if q["leaps_entry_signal"]: qa.append(f"QQQ LEAPS 进场信号（{q['leaps_entry_armed_on']} 跌 1% 后 VXN 回落 10%；只在 3 个 LEAPS 仓位有空位时买，LEAPS 合计不超过账户 10%）")
    if qa: L.append("\n**QQQ：**" + "；".join(qa) + "。")
    L.append(f"\nQQQ 收盘 {q['close']}（{q['day_change']*100:+.1f}%），{'在 200 日线上方' if q['above_sma200'] else '在 200 日线下方'}，VXN {q['vxn']}。")
    if res["watch"]:
        near = [x for x in res["watch"] if x["to_pivot_pct"] >= 0][:6]; over = [x for x in res["watch"] if x["to_pivot_pct"] < 0][:6]
        if near: L.append("快要突破：" + "、".join(f"{x['ticker']}（离突破位 {x['to_pivot_pct']*100:.1f}%）" for x in near) + "。")
        if over: L.append("已过突破位但成交量不够 2 倍：" + "、".join(f"{x['ticker']}（量 {x['vol_ratio']} 倍）" for x in over) + "。")
    return "\n".join(L)

def run(asof=None):
    spy = load("SPY")
    asof = pd.Timestamp(asof) if asof else spy.index[-1]
    B = breadth(); M = market(); SR, SRrank = sector_rs(); E = earnings_dates()
    trig, ep, watch, snap = swing_scan(asof, B, M, SR, SRrank, E)
    q = qqq_checks(asof)
    ctx = {k: (None if pd.isna(v) else (bool(v) if isinstance(v, (bool, np.bool_)) else round(float(v), 3)))
           for k, v in {**M.loc[:asof].iloc[-1].to_dict(), **B.loc[:asof].iloc[-1].to_dict()}.items()}
    has = bool(trig or ep or q["drop_1pct"] or q["outside_bb"] or q["leaps_entry_signal"])
    res = dict(asof=str(asof.date()), generated_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
               in_forward_test=bool(asof >= TEST_START), has_alert=has, market=ctx, qqq=q,
               triggers=trig, episodic_pivots=ep, watch=watch)
    res["alert_text_zh"] = md(res)
    js = json.dumps(res, ensure_ascii=False, indent=1, default=str)
    open(f"{OUT}/daily/{asof.date()}.json", "w").write(js); open(f"{OUT}/latest.json", "w").write(js)
    open(f"{OUT}/latest.md", "w").write(res["alert_text_zh"] + "\n")
    # logs (idempotent per date)
    def append(path, rows):
        new = pd.DataFrame(rows)
        if os.path.exists(path):
            old = pd.read_csv(path); old = old[old["date"].astype(str) != str(asof.date())]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(path, index=False)
    flat = lambda x: {**x, "setups": "|".join(x["setups"])}
    if trig or ep:
        append(f"{OUT}/forward_test_log.csv", [{**flat(x), "signal_class": "TRIGGER" if x in trig else "EP",
               "in_forward_test": res["in_forward_test"], **{f"mkt_{k}": v for k, v in ctx.items()}} for x in trig + ep])
    append(f"{OUT}/qqq_log.csv", [{**{k: (v if not isinstance(v, list) else "|".join(v)) for k, v in q.items()}, **{f"mkt_{k}": v for k, v in ctx.items()}}])
    append(f"{OUT}/snapshots/{asof.strftime('%Y-%m')}.csv", [flat(x) for x in snap])
    return res

if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else None)
    print(r["alert_text_zh"])
