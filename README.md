# Pairs trading: cointegration screen and OU estimates

RA work for Prof. Yerkin Kitapbayev (Khalifa University), Dec 2026. Finds cointegrated pairs among US large caps,
fits an Ornstein-Uhlenbeck process to each spread and tests z-score trading rules out of sample.

| Part | Notebook | What |
|---|---|---|
| 1 | `part1_cointegration_ou.ipynb` | Pair screen, OU estimates, static backtest. Write-up: `results/writeup.pdf` |
| 2 | `part2_finite_horizon.ipynb` | Short horizon T with rolling re-estimation, constant threshold grid. Write-up: `results/part2/part2_writeup.pdf` |

## Run

```
pip install -r requirements.txt
./run_all.sh
```

Runs both notebooks and builds the write-ups. Everything else is in `pairs.py`.

## Data

Daily adjusted close for 69 stocks in 9 sectors, 2018-2025, from Yahoo Finance, saved in `data/prices.csv`.
Delete the file to re-download it with yfinance.

## Part 1

- Formation 2018-2022: Engle-Granger on all 297 within-sector pairs (both orderings, larger p-value kept),
  Bonferroni and Benjamini-Hochberg adjustment, Johansen trace test as a check.
- OU parameters of `log A - beta log B` from the AR(1) discretisation, plus the Leung-Li (2015) hedge ratio.
- Test 2023-2025 with frozen parameters: enter at |z| > 2, exit at 0, stop at 3.5, fills at the signal close, 10 bp per leg.
- Rolling version: pick pairs on the last 12 months, trade the next 6.

None of the 297 pairs survives FDR at 5% (22 pass at raw 5%). The 8 best candidates have half-lives of 15-30 days.
Out of sample the static rule has Sharpe -0.32 on 18 trades; the rolling version is around zero.

## Part 2

- Same 8 pairs. 2023-2025 is cut into blocks of T = 1 week or 1 month; before each block beta and the OU parameters
  are re-estimated on the previous 6 or 12 months, and everything is closed at the end of the block
  (`pairs.block_backtest`). Each block is one realization: ~150 weekly or ~35 monthly per pair.
- Constant threshold grid: entry 1.0-2.5, exit 0 or 0.5, stop 3.5 or none, 12-month estimation window.

With a 12-month window, T = 1 month gives Sharpe 0.71 (t-stat 1.26 on 95 traded realizations) and T = 1 week 0.35,
against -0.32 for the static version. A 6-month window is around zero. In the grid entry 1.0 always loses to costs,
the best setting is entry 2, exit 0.5, stop 3.5, T = 1 month (Sharpe 0.74), but that is the best of 32 on one sample.

## Limitations

Survivorship bias (current large caps), constant hedge ratio within a block, thresholds picked in-sample in Part 2,
no borrow costs or market impact.

## Next

Optimal entry and exit boundaries for a finite-horizon OU spread (Kitapbayev and Leung) on the same blocks,
compared with the constant thresholds.
