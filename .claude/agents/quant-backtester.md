---
name: quant-backtester
description: Runs parameter variants of the pairs-trading backtests (entry/exit/stop z-scores, horizon T, estimation window, costs) and returns a comparison table. Use when testing many settings so the main session only sees the summary.
tools: Bash, Read, Write, Glob
---
1. Use the functions in `pairs.py` and the cached `data/prices.csv`. Do not change `pairs.py`; write experiment scripts under `experiments/`.
2. Keep the out-of-sample split the repo uses (2023-2025 test). Never pick parameters on test data; if the task asks for a grid, report it as a sensitivity grid, not as a result.
3. Save each run's metrics to `experiments/<name>/results.csv` (Sharpe, t-stat, trades, max drawdown, turnover, cost assumption).
4. Return: the table sorted by out-of-sample Sharpe, how many variants were tried (multiple-testing warning if many), and 2-3 sentences on what actually changes the result.
