# Builds results/part2/part2_writeup.pdf from what part2_finite_horizon.ipynb writes.
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

fh = pd.read_csv("results/part2/finite_horizon.csv")
grid = pd.read_csv("results/part2/threshold_grid.csv")

st = getSampleStyleSheet()
body = ParagraphStyle("b", parent=st["BodyText"], fontName="Times-Roman", fontSize=10, leading=13)
h = ParagraphStyle("h", parent=st["Heading2"], fontName="Times-Bold", fontSize=12, spaceBefore=8, spaceAfter=4)
title = ParagraphStyle("t", parent=st["Title"], fontName="Times-Bold", fontSize=15, spaceAfter=2)
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=10.5, textColor=colors.HexColor("#444444"))
P = lambda t, s=body: Paragraph(t, s)


def table(df):
    t = Table([list(df.columns)] + df.values.tolist(), hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Times-Roman", 8.5), ("FONT", (0, 0), (-1, 0), "Times-Bold", 8.5),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


f = lambda x, p="{:.2f}": "" if pd.isna(x) else p.format(x)
t1 = pd.DataFrame({
    "T": fh["T"].map(lambda x: {"5": "1 week", "21": "1 month"}.get(str(x), "static")),
    "Estimation window": fh.est_window.map(lambda x: {"126": "6 months", "252": "12 months"}.get(str(x), "2018-2022")),
    "Realizations": fh.realizations.map(lambda x: f(x, "{:.0f}")),
    "With trades": fh.with_trades.map(lambda x: f(x, "{:.0f}")),
    "Hit rate": fh.hit_rate.map(lambda x: f(x, "{:.0%}")),
    "Mean (bp)": fh.mean_ret_bp.map(lambda x: f(x, "{:.1f}")),
    "t-stat": fh.t_stat.map(f),
    "Sharpe": fh.sharpe.map(f),
    "Ann. return": fh.ann_ret.map(lambda x: f(x, "{:.1%}")),
    "Max DD": fh.max_dd.map(lambda x: f(x, "{:.1%}")),
})
grid["stop"] = grid["stop"].map(lambda x: "none" if np.isinf(x) else f"{x:.1f}")
pv = grid.pivot_table(index=["entry", "exit"], columns=["T", "stop"], values="sharpe").round(2).reset_index()
pv.columns = ["Entry", "Exit"] + [f"T={'1w' if T == 5 else '1m'}, stop {s}" for T, s in pv.columns[2:]]
best = grid.sort_values("sharpe", ascending=False).iloc[0]

story = [
    P("Part 2. Finite horizon and constant thresholds", title),
    P("Askar Shilderkhan, Nazarbayev University. For Prof. Yerkin Kitapbayev, December 2026. "
      "Code: github.com/Askaaarrr/pairs-trading-ou, notebook part2_finite_horizon.ipynb.", small),
    Spacer(1, 6),
    P("Setup", h),
    P("In Part 1 the parameters were estimated once on 2018-2022 and each pair was traded as one long run over 2023-2025, "
      "so there was one realization per pair. Here the test period is cut into consecutive blocks of T trading days, "
      "T = 5 (one week) or 21 (one month). Before each block I re-estimate the hedge ratio and the OU parameters "
      "on the previous 126 or 252 trading days, run the same z-score rule inside the block, and close any open position on "
      "the last day of the block. Each block is one realization: about 150 weekly or 35 monthly per pair. "
      "Pairs, costs (10 bp per leg per side) and the rule (entry |z| > 2, exit at 0, stop at 3.5) are the same as in Part 1."),
    P("Results, 8 pairs, 2023-2025, after costs", h),
    table(t1),
    P("Hit rate, mean and t-stat are over blocks where the rule traded. Sharpe and drawdown are for the equal-weight portfolio of the 8 pairs.", small),
    Spacer(1, 4),
    Image("results/part2/finite_horizon.png", width=16 * cm, height=5.3 * cm),
    P("Re-estimating before each block helps a lot with a 12-month window: Sharpe goes from -0.32 to 0.71 for one month and "
      "0.35 for one week. A 6-month window gives noisy estimates of beta and theta and the result is around zero for both T. "
      "The effect is not statistically strong yet (t-stat 1.26 in the best case) and returns are small, about 1% a year."),
    P("Constant thresholds (12-month window)", h),
    table(pv),
    P(f"Entry at 1.0 loses money in every case, mostly to costs. Entry at 2.5 trades too rarely. The best setting is "
      f"T = 1 month, entry {best.entry:.1f}, exit {best.exit:.1f}, stop {best['stop']} (Sharpe {best.sharpe:.2f}, "
      f"t-stat {best.t_stat:.2f}). This is the best of {len(grid)} settings on one sample, so it overstates what to expect "
      "out of sample. The useful part is that the right threshold clearly moves with T and costs, which is what the "
      "optimal stopping boundaries should pin down."),
    KeepTogether([P("Note on execution timing", h), P("In Part 1 I wrote that trades are filled at the next close. In the code a position is filled at the close on which "
      "the signal appears (the signal uses prices up to that close only). With a one-day delay the static Sharpe is -0.58 "
      "instead of -0.32 and the best block case 0.56 instead of 0.71, so the conclusions do not change.")]),
    P("Next step", h),
    P("Compute the optimal entry and exit boundaries for a finite-horizon OU spread from the parameters estimated before "
      "each block, following Kitapbayev and Leung, and compare them with the constant thresholds on the same blocks."),
]
SimpleDocTemplate("results/part2/part2_writeup.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.6 * cm, bottomMargin=1.6 * cm, title="Part 2. Finite horizon and constant thresholds",
                  author="Askar Shilderkhan").build(story)
print("results/part2/part2_writeup.pdf written")
