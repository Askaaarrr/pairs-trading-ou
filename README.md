# Pairs trading on US equities: cointegration and OU estimation

Research assistant task for Prof. Yerkin Kitapbayev (Khalifa University), December 2026.

## What it does
1. Downloads daily adjusted close prices for 69 US large caps in 9 sectors, 2018-2025, from Yahoo Finance.
2. Formation period 2018-2022: Engle-Granger test on every within-sector pair (291 pairs), in both directions.
   p-values are adjusted for multiple testing (Bonferroni and Benjamini-Hochberg), Johansen trace test is a cross-check.
3. For the selected pairs, fits an Ornstein-Uhlenbeck process to the spread `log A - beta log B`
   through its exact AR(1) discretisation (theta, mu, sigma, half-life). Also reports the Leung and Li (2015)
   likelihood-maximising hedge ratio.
4. Out-of-sample backtest 2023-2025 with frozen parameters: enter at |z| > 2, exit at z = 0, stop at |z| > 3.5,
   one-day execution lag, 10 bp per leg per side. Sensitivity to entry level and costs.

## Files
| File | Content |
|---|---|
| `pairs_trading.ipynb` | Main notebook, step by step |
| `pairs.py` | Functions: data, cointegration screen, OU fit, backtest, performance |
| `build_report.py` | Builds the PDF write-up from `results/` |
| `build_notebook.py` | Regenerates the notebook from source |
| `results/` | Tables (CSV), charts (PNG), `writeup.pdf` |
| `data/prices.csv` | Cached prices (created on first run) |

## Run
```bash
./run_all.sh
```
or open `pairs_trading.ipynb` and run all cells. Delete `data/prices.csv` to download fresh data.

## Results (formation 2018-2022, test 2023-2025)
- 297 within-sector pairs tested. 22 have raw Engle-Granger p < 0.05 (about 15 expected by chance), none survive FDR at 5%.
- Eight best candidates have OU half-lives of 15 to 30 trading days (table in `results/selected_pairs.csv`).
- The static z-score rule loses money out of sample: Sharpe -0.32, 18 trades, max drawdown -4.5%. Several spreads drift far
  outside their 2018-2022 range after 2023 (`results/spreads.png`).
- Rolling 12-month formation / 6-month trading: Sharpe -0.05 over 2019-2025, 0.35 over 2023-2025.

Full write-up: `results/writeup.pdf`.

## Limitations
Survivorship bias (current large caps), one fixed formation window, ad hoc thresholds, no borrow fees or market impact.

## Next step
Optimal entry and exit boundaries for an OU spread with a finite horizon and transaction costs
(Kitapbayev and Leung 2017; Leung and Kitapbayev 2018) in place of the fixed z-score thresholds.

## References
- Engle, R. and Granger, C. (1987). Co-integration and error correction. Econometrica.
- Leung, T. and Li, X. (2015). Optimal mean reversion trading with transaction costs and stop-loss exit. IJTAF.
- Kitapbayev, Y. and Leung, T. (2017). Optimal mean-reverting spread trading: nonlinear integral equation approach. Annals of Finance.
- Leung, T. and Kitapbayev, Y. (2018). Mean reversion trading with sequential deadlines and transaction costs. IJTAF.
