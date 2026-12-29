"""Fill in outcomes for forward-test signals (20/60-day returns, worst drawdown, rule-exit result)
and write a monthly scorecard. Run after each close (or weekly)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from features import load, base_features
from backtest import simulate_trade
S = os.path.join(os.path.dirname(__file__), "..", "results")
LOG = f"{S}/forward_test_log.csv"

def main():
    if not os.path.exists(LOG): print("no log yet"); return
    L = pd.read_csv(LOG, parse_dates=["date"])
    for k, r in L.iterrows():
        d = load(r.ticker); f = base_features(d); d = d.copy(); d["_sma20"] = f.sma20; d["_atr"] = f.atr14
        if r.date not in d.index: continue
        i = d.index.get_loc(r.date); n_after = len(d) - 1 - i
        L.loc[k, "entry_next_open"] = d.Open.iloc[i + 1] if n_after >= 1 else np.nan
        for n in (20, 60):
            L.loc[k, f"fwd{n}"] = f[f"fwd{n}"].iloc[i] if n_after >= n else np.nan
        L.loc[k, "mae20"] = f.mae20.iloc[i] if n_after >= 20 else np.nan
        tr = simulate_trade(d, i)
        done = tr is not None and (tr[2] != "time" or n_after >= 60)
        L.loc[k, "rule_trade_ret"] = tr[0] if done else np.nan
        L.loc[k, "rule_exit"] = tr[2] if done else "open"
    L.to_csv(LOG, index=False)
    g = L.groupby(L.date.dt.to_period("M"))
    sc = pd.DataFrame({"signals": g.size(), "closed": g.rule_trade_ret.count(), "avg_trade": g.rule_trade_ret.mean(),
                       "win_rate": g.rule_trade_ret.apply(lambda x: (x > 0).mean() if x.count() else np.nan),
                       "avg_fwd20": g.fwd20.mean(), "worst": g.rule_trade_ret.min()})
    sc.to_csv(f"{S}/monthly_scorecard.csv"); print(sc)

if __name__ == "__main__":
    main()
