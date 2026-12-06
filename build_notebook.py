"""Builds pairs_trading.ipynb from the cells below (keeps the notebook diff-friendly)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Pairs trading on US equities: cointegration screen and OU estimation

Author: Askar Shilderkhan. Task from Prof. Yerkin Kitapbayev (Khalifa University), December 2026.

Steps:
1. Daily adjusted close prices for 69 US large caps in 9 sectors, 2018 to 2025 (Yahoo Finance).
2. Formation period 2018-2022: Engle-Granger test on every within-sector pair, multiple-testing correction, Johansen as a cross-check.
3. Fit an Ornstein-Uhlenbeck process to the spread of each selected pair (AR(1) exact discretisation, which equals the Gaussian MLE).
4. Out-of-sample test 2023-2025 with a simple z-score rule and transaction costs. Parameters are frozen at the end of 2022.
""")

code("""
import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pairs as P

FORM = ("2018-01-01", "2022-12-31")   # formation (in-sample)
TEST = ("2023-01-01", "2025-12-31")   # trading (out-of-sample)
ENTRY, EXIT, STOP, COST_BP = 2.0, 0.0, 3.5, 10
os.makedirs("results", exist_ok=True)
pd.set_option("display.float_format", "{:.4f}".format)
""")

md("""
## 1. Data
Adjusted close already includes dividends and splits. I only test pairs inside a sector: two banks or two utilities share the same
economic drivers, so a long-run relation has a reason to exist. Across all 2,346 possible pairs, many would pass by chance.
Tickers with more than 1% missing days are dropped.
""")

code("""
px = P.clean_prices(P.load_prices())
sectors = {k: [t for t in v if t in px.columns] for k, v in P.SECTORS.items()}
print(px.shape, px.index.min().date(), px.index.max().date())
logp = np.log(px)
form, test = logp.loc[FORM[0]:FORM[1]], logp.loc[TEST[0]:TEST[1]]
print("formation days:", len(form), " test days:", len(test))
""")

md("""
## 2. Cointegration screen (formation period only)
For each pair I run Engle-Granger in both directions (A on B and B on A) and keep the larger p-value, so a pair must pass both ways.
With about 300 tests at 5%, roughly 15 pairs would pass by luck, so I report Bonferroni and Benjamini-Hochberg (FDR) adjusted p-values.
Johansen trace test (95%) is a second check that does not depend on which stock is the dependent variable.
""")

code("""
screen = P.screen_pairs(form, sectors)
screen.to_csv("results/screen_all_pairs.csv", index=False)
print("pairs tested:", len(screen))
print("raw p < 0.05:", (screen.p_eg < 0.05).sum(),
      "| FDR < 0.05:", (screen.p_fdr < 0.05).sum(),
      "| Bonferroni < 0.05:", (screen.p_bonf < 0.05).sum(),
      "| Johansen 95%:", screen.johansen_95.sum())
screen.head(15)
""")

md("""
## 3. Hedge ratio and OU parameters
Spread: $s_t = \\log A_t - \\beta \\log B_t$, with $\\beta$ from OLS in the formation period.
OU model: $ds_t = \\theta(\\mu - s_t)dt + \\sigma dW_t$. The exact discretisation is an AR(1):
$s_{t+1} = a + b s_t + \\varepsilon_t$, so $\\theta = -\\ln b / \\Delta t$, $\\mu = a/(1-b)$,
$\\sigma^2 = \\mathrm{Var}(\\varepsilon)\\,2\\theta/(1-b^2)$, half-life $= \\ln 2/\\theta$. $\\Delta t = 1/252$.

I also report the Leung and Li (2015) ratio: hold \\$1 of A, short \\$B of B, and choose B to maximise the OU likelihood.
This is how Kitapbayev and Leung set up the spread in their optimal stopping papers, so it is useful for step 2.
""")

code("""
rows = []
for r in screen.itertuples():
    al, be = P.hedge_ratio(form[r.A], form[r.B])
    s = form[r.A] - be * form[r.B]
    ou = P.fit_ou_ar1(s)
    rows.append(dict(sector=r.sector, A=r.A, B=r.B, p_eg=r.p_eg, p_fdr=r.p_fdr, p_bonf=r.p_bonf,
                     johansen_95=r.johansen_95, beta=be, **ou))
cand = pd.DataFrame(rows)

# selection: FDR 5%, Johansen agrees, half-life between 5 and 120 trading days, at most 2 pairs per sector, top 8
ok = (cand.p_fdr < 0.05) & cand.johansen_95 & cand.half_life_d.between(5, 120)
sel = cand[ok].sort_values("p_eg").groupby("sector").head(2).head(8)
fallback = len(sel) < 5
if fallback:   # too few survive the correction: take best raw p-values and say so in the write-up
    ok = (cand.p_eg < 0.05) & cand.half_life_d.between(5, 120)
    sel = cand[ok].sort_values("p_eg").groupby("sector").head(2).head(8)
sel = sel.reset_index(drop=True)

ll = [P.leung_li_ratio(px.loc[FORM[0]:FORM[1], r.A], px.loc[FORM[0]:FORM[1], r.B])[0] for r in sel.itertuples()]
sel["leung_li_B"] = ll
sel["pair"] = sel.A + "/" + sel.B
print("fallback to raw p-values:", fallback)
sel.to_csv("results/selected_pairs.csv", index=False)
sel[["sector","pair","p_eg","p_fdr","johansen_95","beta","theta","mu","sigma","sigma_eq","half_life_d","leung_li_B"]]
""")

md("""
## 4. Spread charts
z-score uses formation $\\mu$ and the stationary OU standard deviation $\\sigma/\\sqrt{2\\theta}$. Grey area is the formation period.
If the spread drifts away after 2022, the relation broke out of sample, which is the main risk of this strategy.
""")

code("""
def plot_spread(r, ax):
    s = logp[r.A] - r.beta * logp[r.B]
    z = (s - r.mu) / r.sigma_eq
    ax.plot(z.index, z, lw=0.8, color="black")
    for lvl, ls in [(ENTRY, "--"), (-ENTRY, "--"), (STOP, ":"), (-STOP, ":"), (0, "-")]:
        ax.axhline(lvl, ls=ls, lw=0.8, color="tab:red" if abs(lvl) == STOP else "tab:blue")
    ax.axvspan(pd.Timestamp(FORM[0]), pd.Timestamp(FORM[1]), color="0.9")
    ax.set_title(f"{r.A}/{r.B} ({r.sector}), beta={r.beta:.2f}, half-life={r.half_life_d:.0f}d", fontsize=10)
    ax.set_ylabel("z-score")

n_plot = min(3, len(sel))
fig, axes = plt.subplots(n_plot, 1, figsize=(9, 2.6 * n_plot), sharex=True)
axes = np.atleast_1d(axes)
for ax, r in zip(axes, sel.head(n_plot).itertuples()):
    plot_spread(r, ax)
fig.tight_layout(); fig.savefig("results/spreads.png", dpi=160); plt.show()
""")

md(f"""
## 5. Out-of-sample backtest (2023-2025)
Rule: short the spread when z > 2, long when z < -2, close at z = 0, stop out at |z| > 3.5.
After a stop there is no new trade in that direction until the spread returns to the mean.
Signal at today's close is traded at the next close (no look-ahead). Costs: 10 bp per leg per side.
Returns are on gross exposure (1 + |beta|). The portfolio gives equal capital to each pair.
""")

code("""
pa_test = px.loc[TEST[0]:TEST[1]]
bt, stats = {}, []
for r in sel.itertuples():
    d = P.backtest_pair(pa_test[r.A], pa_test[r.B], r.beta, r.mu, r.sigma_eq, ENTRY, EXIT, STOP, COST_BP)
    bt[r.pair] = d
    n, hold = P.trade_stats(d.pos)
    stats.append(dict(pair=r.pair, trades=n, avg_hold_d=hold, **P.perf(d.ret)))
stats = pd.DataFrame(stats)
port = pd.DataFrame({k: v.ret for k, v in bt.items()}).mean(axis=1)
port_stats = P.perf(port); port_stats["trades"] = int(stats.trades.sum())
stats.to_csv("results/backtest_pairs.csv", index=False)
print("Portfolio:", {k: round(v, 4) for k, v in port_stats.items()})
stats
""")

code("""
sens = []
for c in [0, 5, 10, 20]:
    for e in [1.5, 2.0, 2.5]:
        rets = [P.backtest_pair(pa_test[r.A], pa_test[r.B], r.beta, r.mu, r.sigma_eq, e, EXIT, STOP, c).ret for r in sel.itertuples()]
        p = P.perf(pd.concat(rets, axis=1).mean(axis=1))
        sens.append(dict(cost_bp=c, entry=e, sharpe=p["sharpe"], ann_ret=p["ann_ret"], max_dd=p["max_dd"]))
sens = pd.DataFrame(sens)
sens.to_csv("results/sensitivity.csv", index=False)
sens.pivot(index="entry", columns="cost_bp", values="sharpe")
""")

code("""
fig, ax = plt.subplots(figsize=(9, 3))
(1 + port).cumprod().plot(ax=ax, color="black", lw=1.2, label="equal-weight portfolio")
for k, v in bt.items():
    (1 + v.ret).cumprod().plot(ax=ax, lw=0.6, alpha=0.5, label=k)
ax.set_title("Out-of-sample equity, 2023-2025, after costs"); ax.legend(fontsize=7, ncol=3)
fig.tight_layout(); fig.savefig("results/equity.png", dpi=160); plt.show()

json.dump(dict(port=port_stats, fallback=bool(fallback), n_tested=int(len(screen)),
               n_raw=int((screen.p_eg < 0.05).sum()), n_fdr=int((screen.p_fdr < 0.05).sum()),
               n_bonf=int((screen.p_bonf < 0.05).sum()), n_joh=int(screen.johansen_95.sum()),
               n_tickers=int(px.shape[1]), start=str(px.index.min().date()), end=str(px.index.max().date())),
          open("results/summary.json", "w"), indent=2, default=float)
""")

md("""
## 6. Robustness: rolling formation window
One fixed 2018-2022 window is a strong assumption. Here pairs are re-selected every 6 months on the previous 12 months
(the Gatev, Goetzmann and Rouwenhorst 2006 scheme), with the same trading rule. Selection uses raw p < 0.05, top 10 pairs,
half-life 2 to 60 days. Each window only sees data available at its start.
""")

code("""
roll, roll_log = P.rolling_backtest(px, sectors, entry=ENTRY, exit=EXIT, stop=STOP, cost_bp=COST_BP)
roll_stats = P.perf(roll)
roll_test = P.perf(roll.loc[TEST[0]:])
print("Rolling 2019-2025:", {k: round(v, 4) for k, v in roll_stats.items()})
print("Rolling 2023-2025:", {k: round(v, 4) for k, v in roll_test.items()})
json.dump(dict(all=roll_stats, test=roll_test), open("results/rolling.json", "w"), indent=2, default=float)
roll_log.T
""")

md("""
## 7. Limitations and next steps
- Survivorship bias: the universe is today's large caps, so firms that were delisted or merged before 2025 are missing.
- One fixed formation window. Relations change (2020 shock, 2022 rate hikes for banks), so a rolling re-estimation is a natural extension.
- Thresholds (2 / 0 / 3.5) are ad hoc. Step 2 is to replace them with optimal entry and exit boundaries from the optimal stopping
  approach (Kitapbayev and Leung 2017, Leung and Kitapbayev 2018), which depend on theta, mu, sigma, the deadline and costs.
- No short-borrow fees, no market impact. Costs of 10 bp per leg are realistic for these liquid names but not conservative.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "pairs_trading.ipynb")
print("written pairs_trading.ipynb with", len(cells), "cells")
