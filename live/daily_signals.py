"""Daily pairs-trading signals, sent to Telegram.

Runs the finite-horizon rule that did best in the research (Part 2):
blocks of T=21 trading days, beta and OU parameters re-estimated on the previous
252 days before each block, z-score thresholds entry 2.0 / exit 0.5 / stop 3.5,
anything still open is closed on the last day of the block.

The script is stateless. Block boundaries are counted from a fixed anchor date, so
every run rebuilds the same pairs and parameters for the current block and replays
the rule over the block's days to get yesterday's and today's position.

Usage:
    python live/daily_signals.py                      # live: Yahoo data, send if secrets set
    python live/daily_signals.py --prices data/prices.csv --asof 2025-12-31 --dry-run
"""
import argparse
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pairs import SECTORS, clean_prices, fit_ou_ar1, hedge_ratio, screen_pairs, signals  # noqa: E402

T = 21               # block length, trading days
EST = 252            # estimation window, trading days
ENTRY, EXIT, STOP = 2.0, 0.5, 3.5
P_MAX = 0.05         # Engle-Granger p-value cut (both orderings)
HL_RANGE = (2, 60)   # half-life filter, days
MAX_PAIRS = 10
ANCHOR = "2025-01-02"  # first block starts on the first trading day on/after this date


def fetch_prices(start):
    import yfinance as yf
    tickers = sorted({t for v in SECTORS.values() for t in v})
    px = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    return px.dropna(how="all")


def current_block(index, asof):
    days = index[(index >= pd.Timestamp(ANCHOR)) & (index <= pd.Timestamp(asof))]
    if len(days) == 0:
        raise SystemExit("no trading days after anchor")
    k = (len(days) - 1) // T
    blk = days[k * T:]
    return k, blk


def select_pairs(logp_est):
    sc = screen_pairs(logp_est, SECTORS, johansen=False)
    sc = sc[sc.p_eg < P_MAX]
    out = []
    for r in sc.itertuples():
        _, beta = hedge_ratio(logp_est[r.A], logp_est[r.B])
        ou = fit_ou_ar1(logp_est[r.A] - beta * logp_est[r.B])
        if HL_RANGE[0] < ou["half_life_d"] < HL_RANGE[1]:
            out.append(dict(sector=r.sector, A=r.A, B=r.B, p=r.p_eg, beta=beta,
                            mu=ou["mu"], sd=ou["sigma_eq"], hl=ou["half_life_d"]))
        if len(out) == MAX_PAIRS:
            break
    return out


def run(px, asof):
    px = clean_prices(px)
    k, blk = current_block(px.index, asof)
    loc = px.index.get_loc(blk[0])
    if loc < EST:
        raise SystemExit("not enough history before the block")
    logp = np.log(px)
    est = logp.iloc[loc - EST: loc]
    pairs = select_pairs(est)
    last_day = len(blk) == T

    rows = []
    for p in pairs:
        # include the close before the block, as in the backtest (a signal there could be filled there)
        seg = logp.iloc[loc - 1: loc + len(blk)]
        z = (seg[p["A"]] - p["beta"] * seg[p["B"]] - p["mu"]) / p["sd"]
        pos = signals(z, ENTRY, EXIT, STOP)
        today, prev = int(pos.iloc[-1]), int(pos.iloc[-2]) if len(pos) > 1 else 0
        if last_day:
            today = 0  # block ends today, everything is closed
        zt = float(z.iloc[-1])
        if today == prev:
            action = "держать" if today else "-"
        elif today == 0:
            if last_day and prev != 0:
                action = "ЗАКРЫТЬ (конец блока)"
            elif abs(zt) >= STOP:
                action = "СТОП"
            else:
                action = "ЗАКРЫТЬ"
        else:
            action = "ОТКРЫТЬ"
        rows.append(dict(p, z=zt, pos=today, prev=prev, action=action,
                         pa=float(px[p["A"]].iloc[loc + len(blk) - 1]),
                         pb=float(px[p["B"]].iloc[loc + len(blk) - 1])))
    return dict(asof=blk[-1].date(), block=k + 1, day=len(blk), block_start=blk[0].date(), rows=rows)


def legs(r, gross=1000.0):
    """Dollar legs for a given gross exposure: long spread = buy A, sell beta*B."""
    wa = gross / (1 + abs(r["beta"]))
    wb = gross - wa
    sa = "BUY" if r["pos"] == 1 else "SELL"
    # long spread is long A and short beta*B; a negative beta flips the B leg
    sb = {"BUY": "SELL", "SELL": "BUY"}[sa] if r["beta"] > 0 else sa
    return f"{sa} {r['A']} ${wa:,.0f} (~{wa / r['pa']:.1f} шт) / {sb} {r['B']} ${wb:,.0f} (~{wb / r['pb']:.1f} шт)"


def fmt(res):
    h = (f"<b>Pairs trading, сигналы на {res['asof']:%d.%m.%Y}</b>\n"
         f"Блок {res['block']}, день {res['day']}/{T} (с {res['block_start']:%d.%m}). "
         f"Пороги: вход |z|&gt;{ENTRY}, выход {EXIT}, стоп {STOP}.")
    rows = res["rows"]
    if not rows:
        return h + "\nВ этом блоке ни одна пара не прошла отбор (EG p&lt;0.05, half-life 2-60 дн). Сделок нет."
    acts = [r for r in rows if r["action"] not in ("-", "держать")]
    opn = [r for r in rows if r["pos"] != 0]
    out = [h]
    if acts:
        out.append("\n<b>Действия</b> (сигнал по закрытию, исполнять на следующей сессии)")
        for r in acts:
            line = f"• {r['A']}/{r['B']}: {r['action']}, z={r['z']:+.2f}"
            if r["action"] == "ОТКРЫТЬ":
                line += f"\n   {'long' if r['pos'] == 1 else 'short'} спред: {legs(r)}"
            out.append(line)
    else:
        out.append("\nНовых действий нет.")
    if opn:
        out.append("\n<b>Открытые позиции</b>")
        for r in opn:
            out.append(f"• {r['A']}/{r['B']} {'long' if r['pos'] == 1 else 'short'}, z={r['z']:+.2f}")
    out.append("\n<b>Пары блока</b> (z, half-life)")
    for r in sorted(rows, key=lambda r: -abs(r["z"])):
        flag = "🔴" if abs(r["z"]) >= ENTRY else ("🟡" if abs(r["z"]) >= 1.5 else "⚪")
        out.append(f"{flag} {r['A']}/{r['B']} ({r['sector']}): z={r['z']:+.2f}, HL {r['hl']:.0f}д, β={r['beta']:.2f}")
    out.append("\n<i>Исследовательский сигнал по цене закрытия, не инвест-рекомендация. Суммы указаны на $1000 gross.</i>")
    return "\n".join(out)


def send_telegram(text):
    import requests
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set, not sending")
        return
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data=dict(chat_id=chat, text=text, parse_mode="HTML", disable_web_page_preview=True),
                      timeout=30)
    r.raise_for_status()
    print("sent to Telegram")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prices", help="csv with adjusted closes instead of Yahoo")
    ap.add_argument("--asof", help="YYYY-MM-DD, default = last date in data")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.prices:
        px = pd.read_csv(a.prices, index_col=0, parse_dates=True)
    else:
        start = pd.Timestamp(ANCHOR) - timedelta(days=500)
        px = fetch_prices(start.strftime("%Y-%m-%d"))
    asof = a.asof or str(px.index[-1].date())
    res = run(px, asof)
    text = fmt(res)
    print(text)
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a") as f:
            f.write("```\n" + text + "\n```\n")
    if not a.dry_run:
        send_telegram(text)


if __name__ == "__main__":
    main()
