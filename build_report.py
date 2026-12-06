"""Builds results/writeup.pdf (2-3 pages) from the files the notebook writes to results/."""
import json

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

S = json.load(open("results/summary.json"))
sel = pd.read_csv("results/selected_pairs.csv")
bt = pd.read_csv("results/backtest_pairs.csv")
sens = pd.read_csv("results/sensitivity.csv")
port = S["port"]
R = json.load(open("results/rolling.json"))

st = getSampleStyleSheet()
body = ParagraphStyle("b", parent=st["BodyText"], fontName="Times-Roman", fontSize=10, leading=13)
h = ParagraphStyle("h", parent=st["Heading2"], fontName="Times-Bold", fontSize=12, spaceBefore=8, spaceAfter=4)
title = ParagraphStyle("t", parent=st["Title"], fontName="Times-Bold", fontSize=15, spaceAfter=2)
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=10.5, textColor=colors.HexColor("#444444"))
P = lambda t, s=body: Paragraph(t, s)


def table(df, widths=None):
    data = [list(df.columns)] + df.values.tolist()
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Times-Roman", 8.5),
        ("FONT", (0, 0), (-1, 0), "Times-Bold", 8.5),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    return t


fmt_p = lambda x: f"{x:.1e}" if x < 1e-3 else f"{x:.3f}"
t1 = pd.DataFrame({
    "Pair": sel.pair, "Sector": sel.sector,
    "EG p": sel.p_eg.map(fmt_p), "FDR p": sel.p_fdr.map(fmt_p),
    "Johansen": sel.johansen_95.map({True: "yes", False: "no"}),
    "beta": sel.beta.map("{:.2f}".format), "theta": sel.theta.map("{:.1f}".format),
    "mu": sel.mu.map("{:.3f}".format), "sigma": sel.sigma.map("{:.3f}".format),
    "half-life (d)": sel.half_life_d.map("{:.0f}".format), "L-L B": sel.leung_li_B.map("{:.2f}".format),
})
t2 = pd.DataFrame({
    "Pair": bt.pair, "Trades": bt.trades, "Avg hold (d)": bt.avg_hold_d.map(lambda x: f"{x:.0f}" if x == x else "-"),
    "Ann. return": bt.ann_ret.map("{:.1%}".format), "Ann. vol": bt.ann_vol.map("{:.1%}".format),
    "Sharpe": bt.sharpe.map(lambda x: f"{x:.2f}" if x == x else "-"), "Max DD": bt.max_dd.map("{:.1%}".format),
})
t2.loc[len(t2)] = ["Portfolio (EW)", port["trades"], "", f"{port['ann_ret']:.1%}", f"{port['ann_vol']:.1%}",
                   f"{port['sharpe']:.2f}", f"{port['max_dd']:.1%}"]
t3 = sens.pivot(index="entry", columns="cost_bp", values="sharpe").round(2)
t3.columns = [f"{c} bp" for c in t3.columns]
t3 = t3.reset_index().rename(columns={"entry": "Entry |z|"})

sel_rule = ("raw Engle-Granger p below 5% (too few pairs survived the FDR correction, so this list is exploratory)"
            if S["fallback"] else "FDR-adjusted p below 5%, Johansen trace test agrees at 95%")

story = [
    P("Cointegrated pairs in US equities: screen, OU estimates and a first backtest", title),
    P("Askar Shilderkhan, Nazarbayev University. Prepared for Prof. Yerkin Kitapbayev, December 2026.", small),
    Spacer(1, 6),
    P("1. Data", h),
    P(f"Daily adjusted close prices from Yahoo Finance for {S['n_tickers']} US large caps in 9 sectors (banks, oil and gas, "
      f"utilities, retail, staples, insurance, railroads, REITs, payments), {S['start']} to {S['end']}. I test only pairs inside "
      f"a sector, which gives {S['n_tested']} candidate pairs. Formation period: 2018-2022. Trading period: 2023-2025, with all "
      f"parameters frozen at the end of 2022."),
    P("2. Method", h),
    P("Cointegration. Engle-Granger test on log prices in both directions; a pair passes only if both orderings reject, so the "
      "reported p-value is the larger of the two. Because about 300 tests are run, I adjust p-values with Bonferroni and "
      "Benjamini-Hochberg (FDR) and use the Johansen trace test as a cross-check."),
    P(f"Out of {S['n_tested']} pairs, {S['n_raw']} have raw p below 5%, {S['n_fdr']} pass FDR, {S['n_bonf']} pass Bonferroni, "
      f"and {S['n_joh']} pass Johansen at 95%. Selection rule: {sel_rule}, half-life between 5 and 120 trading days, "
      f"at most two pairs per sector, best eight by p-value. Under the null of no cointegration about {0.05*S['n_tested']:.0f} "
      f"pairs would pass at 5% by chance, so {S['n_raw']} raw rejections is weak evidence, and no pair survives FDR. "
      f"The best one, PEG/DTE, has FDR p = 0.050. The selected pairs should be read as the strongest candidates, not as proven cointegrated."),
    P("OU estimation. Spread s = log A - beta log B with beta from OLS in the formation period. The exact discretisation of "
      "dX = theta(mu - X)dt + sigma dW is an AR(1), X(t+1) = a + b X(t) + e, so theta = -ln(b)/dt, mu = a/(1-b), "
      "sigma^2 = Var(e) 2 theta/(1-b^2), half-life = ln 2/theta, with dt = 1/252. OLS on the AR(1) equals the conditional "
      "Gaussian MLE. I checked the estimator on a simulated OU path (theta = 10, mu = 0.5, sigma = 0.3, 200k steps) and "
      "recovered 10.16, 0.499 and 0.300. The column L-L B is the Leung and Li (2015) ratio: hold $1 of A and short $B of B, "
      "with B chosen to maximise the OU likelihood."),
    P("Trading rule. z = (s - mu)/(sigma/sqrt(2 theta)), using formation parameters. Short the spread at z > 2, long at z < -2, "
      "close at z = 0, stop at |z| > 3.5. The signal at the close is traded at the next close. Costs are 10 bp per leg per "
      "side. Returns are on gross exposure (1 + |beta|), equal capital per pair."),
    P("3. Selected pairs and OU parameters (formation 2018-2022)", h),
    table(t1),
    Spacer(1, 6),
    Image("results/spreads.png", width=16 * cm, height=16 * cm * 0.87 * min(3, len(sel)) / 3),
    P("Spread z-scores. Grey area: formation period. Dashed: entry at |z| = 2. Dotted red: stop at 3.5.", small),
    P("4. Out-of-sample backtest, 2023-2025, after costs", h),
    table(t2),
    Spacer(1, 6),
    Image("results/equity.png", width=16 * cm, height=5.3 * cm),
    P("Sharpe ratio of the equal-weight portfolio by entry threshold and cost per leg:", body),
    table(t3),
    P("Result. The static rule loses money out of sample: Sharpe " + f"{port['sharpe']:.2f}" + ", only " + str(port["trades"]) +
      " trades in three years. The charts show why. Spreads that looked stationary in 2018-2022 drift away after 2022 "
      "(PEG/DTE reaches z = 12, APA/EOG falls to z = -7), so most trades end at the stop or stay open for months. "
      "Lower entry thresholds and zero costs do not fix this, which points to the model, not to the parameters."),
    P("Rolling check. Re-selecting pairs every 6 months on the previous 12 months (Gatev, Goetzmann and Rouwenhorst, 2006) gives "
      f"a Sharpe of {R['all']['sharpe']:.2f} over 2019-2025 and {R['test']['sharpe']:.2f} over 2023-2025, with annual "
      f"returns below 1%. Shorter windows help a little but do not create a clear edge in these liquid large caps."),
    P("5. Limitations", h),
    P("The universe is today's large caps, so it has survivorship bias. One fixed formation window ignores regime changes such "
      "as 2020 and the 2022 rate cycle; a rolling re-estimation would be more honest. The thresholds 2 / 0 / 3.5 are ad hoc. "
      "Borrow fees and market impact are ignored."),
    P("6. Next step", h),
    P("Replace the fixed thresholds with optimal entry and exit boundaries for an OU spread with a finite deadline and "
      "transaction costs, following Kitapbayev and Leung (2017, Annals of Finance) and Leung and Kitapbayev (2018), using the "
      "theta, mu and sigma estimated above, and compare the out-of-sample results with the simple rule."),
]

SimpleDocTemplate("results/writeup.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                  title="Pairs trading: cointegration and OU estimates", author="Askar Shilderkhan").build(story)
print("results/writeup.pdf written")
