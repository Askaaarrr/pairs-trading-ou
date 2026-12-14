# Pairs trading with cointegration and Ornstein-Uhlenbeck spreads

Research assistant work for Prof. Yerkin Kitapbayev (Khalifa University), December 2026.

I screen US large caps for cointegrated pairs, fit an Ornstein-Uhlenbeck (OU) process to each spread and test
z-score trading rules out of sample, first with frozen parameters and then on short horizons with rolling
re-estimation. The next step is to replace the constant thresholds with the optimal finite-horizon boundaries from
Kitapbayev and Leung.

![Finite-horizon vs static backtest](results/part2/finite_horizon.png)

## Results at a glance

Out of sample 2023-2025, after 10 bp per leg.

| Setup | Estimation | Sharpe | t-stat | Trades / traded blocks |
|---|---|---:|---:|---:|
| Static, parameters frozen on 2018-2022 | 5 years | -0.32 | | 18 trades |
| Rolling: pick on last 12m, trade next 6m | 12 months | 0.35 | | |
| Finite horizon T = 1 week | 12 months | 0.35 | 0.61 | 143 |
| Finite horizon T = 1 month | 12 months | **0.71** | 1.26 | 95 |
| Finite horizon T = 1 month | 6 months | -0.04 | -0.06 | 133 |
| Best of 32 constant thresholds (entry 2, exit 0.5, stop 3.5, T = 1 month) | 12 months | 0.74 | 1.32 | 95 |

What I take from this:

- No pair survives multiple-testing correction. Of 297 within-sector pairs, 22 pass Engle-Granger at a raw 5%,
  none pass Benjamini-Hochberg or Bonferroni. Picking "the best 8" out of 297 is mostly picking noise.
- Freezing a hedge ratio for three years does not work. Several spreads drift far outside the 2018-2022 band
  (chart below), so the static rule loses money.
- Short horizons with re-estimation help. A one-month block with a 12-month window turns Sharpe positive,
  but a t-stat of 1.26 is not significant and the best threshold is chosen in-sample.

![Spreads in formation and test periods](results/spreads.png)

## Method

**Universe.** Daily adjusted close for 69 stocks in 9 sectors (utilities, oil and gas, banks, payments, staples,
retail and others), 2018-2025, Yahoo Finance. Only within-sector pairs are tested.

**Screen (formation 2018-2022).** Engle-Granger in both orderings, the larger p-value is kept. Benjamini-Hochberg
and Bonferroni adjustment across all 297 pairs. Johansen trace test as a cross-check.

**OU fit.** The spread is $X_t = \log A_t - \beta \log B_t$, modelled as

$$dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t$$

and estimated through its exact AR(1) discretisation $X_{t+1} = a + b X_t + \varepsilon_t$ with
$\theta = -\ln b / \Delta t$, $\mu = a/(1-b)$ and half-life $\ln 2 / \theta$. I also compute the Leung-Li (2015)
hedge ratio that maximises the OU likelihood.

**Trading rule.** Enter when $|z| > 2$, exit at $z = 0$, stop out at $|z| > 3.5$, fill at the signal close,
10 bp per leg, equal weight across pairs.

**Finite horizon (Part 2).** The test period is cut into blocks of T = 5 or 21 trading days. Before each block,
$\beta$ and the OU parameters are re-estimated on the previous 126 or 252 days, and every position is closed at the
end of the block. Each block is one realization of a finite-horizon problem, which is the setup of the
Kitapbayev and Leung optimal stopping papers.

### The 8 candidate pairs

| Pair | Sector | EG p-value | BH-adjusted | Beta | Half-life (days) |
|---|---|---:|---:|---:|---:|
| PEG / DTE | Utilities | 0.0002 | 0.050 | 0.82 | 15 |
| APA / EOG | Oil and gas | 0.0008 | 0.113 | 1.21 | 30 |
| BAC / PNC | Banks | 0.0015 | 0.148 | 0.93 | 21 |
| MA / V | Payments | 0.0026 | 0.192 | 1.21 | 15 |
| MDLZ / PG | Staples | 0.0050 | 0.271 | 0.70 | 24 |
| WMT / DG | Retail | 0.0061 | 0.271 | 0.58 | 23 |
| PEP / HSY | Staples | 0.0064 | 0.271 | 0.65 | 17 |
| ES / WEC | Utilities | 0.0106 | 0.349 | 0.91 | 25 |

![Static out-of-sample equity by pair](results/equity.png)

## Repository

| Path | What |
|---|---|
| `pairs.py` | All logic: data loading, EG and Johansen tests, OU fit, backtests, `block_backtest` for Part 2 |
| `part1_cointegration_ou.ipynb` | Screen, OU estimates, static and rolling backtests |
| `part2_finite_horizon.ipynb` | Finite horizon blocks and the threshold grid |
| `results/` | CSV outputs, charts, `writeup.pdf` (Part 1) and `part2/part2_writeup.pdf` (Part 2) |
| `data/prices.csv` | Price panel used for every number above |
| `live/`, `.github/workflows/daily-signals.yml` | Daily signal job (see Live signals) |

## Run

```
pip install -r requirements.txt
./run_all.sh
```

This executes both notebooks and rebuilds the two write-ups. Delete `data/prices.csv` to download fresh prices
with yfinance (EQR and AVB had no Yahoo data at the time, so the panel has 69 of 71 tickers).

## Live signals

Every trading day a GitHub Actions job re-runs the Part 2 rule on fresh Yahoo prices (21-day blocks, 252-day
estimation, z entry 2.0 / exit 0.5 / stop 3.5, within-sector pairs with EG p < 0.05 and half-life 2-60 days) and
posts open, close and stop signals to Telegram at 07:30 Astana time. Code and setup: [`live/README.md`](live/README.md).

## Limitations

- Survivorship bias: the universe is today's large caps.
- Hedge ratio is constant inside each block.
- Thresholds in the Part 2 grid are picked on the same sample they are evaluated on.
- No borrow costs, short constraints or market impact.

## Next

Optimal entry and exit boundaries for a finite-horizon OU spread (Kitapbayev and Leung) on the same blocks,
compared against the constant-threshold results above.

## References

- Leung, T. and Li, X. (2015). Optimal mean reversion trading with transaction costs and stop-loss exit.
  *International Journal of Theoretical and Applied Finance*. arXiv:1411.5062
- Kitapbayev, Y. and Leung, T. (2017). Optimal mean-reverting spread trading: nonlinear integral equation approach.
  *Annals of Finance*. arXiv:1701.00875
- Leung, T. and Kitapbayev, Y. (2018). Mean reversion trading with sequential deadlines and transaction costs.
  *International Journal of Theoretical and Applied Finance*. arXiv:1707.03498
