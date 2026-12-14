# Live signals

`daily_signals.py` runs the Part 2 rule every trading day and posts the result to Telegram:
blocks of 21 trading days, hedge ratio and OU parameters re-estimated on the previous 252 days,
z-score entry 2.0 / exit 0.5 / stop 3.5, positions closed at the end of each block.
Pairs are picked at the start of each block from within-sector Engle-Granger tests (p < 0.05 both ways,
half-life 2-60 days, top 10).

The script keeps no state. Blocks are counted from a fixed anchor date (`ANCHOR`), so each run rebuilds
the current block and replays the rule to get today's position.

Scheduled by `.github/workflows/daily-signals.yml` (07:30 Astana, Tue-Sat). Needs two repository secrets:
`TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`. Without them it only prints.

Local run on the cached data:

```
python live/daily_signals.py --prices data/prices.csv --asof 2025-12-31 --dry-run
```

Signals are computed on the close and can only be executed at the next session, which is the `lag=2`
case in the backtest. Treat them as a research log, not trading advice.
