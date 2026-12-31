# swing-scanner-data (private)
Research data for the swing-breakout scanner and the QQQ timing filter.
- Free sources only: Yahoo Finance via yfinance (daily OHLCV, split/dividend adjusted; earnings dates), FRED (rates), federalreserve.gov (FOMC calendar), Wikipedia (current S&P 500 list).
- Run: Actions → "Download daily data" → Run workflow.
- No secrets, no personal data. Safe to delete the whole repo anytime (Settings → Danger Zone → Delete).

## Daily scan (automatic)
- Runs Mon–Fri 21:20 UTC (after the US close). Downloads fresh data into the runner only; commits `results/`.
- `results/latest.md` = short Chinese alert text; `results/latest.json` = full detail (`has_alert`, swing `triggers`, `episodic_pivots`, `watch`, `qqq` checks, market context).
- `results/daily/YYYY-MM-DD.json` history; `results/forward_test_log.csv` every swing signal with all indicators (forward test starts 2027-01-04); `results/qqq_log.csv` QQQ checks daily; `results/snapshots/YYYY-MM.csv` all universe indicators daily.
- To stop: Actions → "Download daily data" → ⋯ → Disable workflow. To delete everything: Settings → Danger Zone → Delete this repository.

## Straddle scan (automatic, signals only)
- Workflow "Straddle scan" runs Mon–Fri ~35 min after the close. It never places orders.
- Rules: `scanner/straddle_rules.json` (strategy E = buy ATM straddle 7–12 days before earnings, sell the day before the report; L, C = index test groups; K = monthly control).
- Results in `results/straddle/`: `latest.md` (Chinese signal text), `latest.json`, `positions.csv`, `trades.csv`, `signals.csv`, `iv_history.csv`.
- Paper fills: mid ± 1/4 of the bid-ask spread. Paper log starts with the first scheduled run.
- To stop: Actions → "Straddle scan" → ⋯ → Disable workflow.
