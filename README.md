# Pairs trading: cointegration screen and OU estimates

RA task for Prof. Yerkin Kitapbayev (Khalifa University), Dec 2026. Finds cointegrated pairs among US large caps,
fits an Ornstein-Uhlenbeck process to each spread and checks a simple z-score rule out of sample.

## Run

```
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` executes `pairs_trading.ipynb` and builds `results/writeup.pdf`. Everything else is in `pairs.py`.

## Data

Daily adjusted close for 69 stocks in 9 sectors, 2018-2025, from Yahoo Finance, saved in `data/prices.csv`.
Delete the file to re-download it with yfinance.

## What it does

- Formation 2018-2022: Engle-Granger on all 297 within-sector pairs (both orderings, larger p-value kept),
  Bonferroni and Benjamini-Hochberg adjustment, Johansen trace test as a check.
- OU parameters of `log A - beta log B` from the AR(1) discretisation, plus the Leung-Li (2015) hedge ratio.
- Test 2023-2025 with frozen parameters: enter at |z| > 2, exit at 0, stop at 3.5, fills at the signal close, 10 bp per leg.
- Rolling version: pick pairs on the last 12 months, trade the next 6.
- Finite horizon: cut 2023-2025 into blocks of T = 1 week or 1 month, re-estimate beta and OU on the previous
  6 or 12 months before each block, close everything at the end of the block (`pairs.block_backtest`).

## Results

None of the 297 pairs survives FDR at 5% (22 pass at raw 5%). The 8 best candidates have half-lives of 15-30 days.
Out of sample the static rule has Sharpe -0.32 on 18 trades; the rolling version is around zero.
With a finite horizon and re-estimation before each block it improves: T = 1 month with a 12-month window
gives Sharpe 0.71 (t-stat 1.3 on 95 traded realizations), T = 1 week gives 0.35. Details in `results/`.

## Limitations

Survivorship bias (current large caps), constant hedge ratio, ad hoc thresholds, no borrow costs or market impact.
