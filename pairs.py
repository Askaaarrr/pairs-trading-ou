"""Pairs trading toolkit: cointegration screening, OU estimation, simple backtest.

All functions are plain pandas/numpy/statsmodels so each step can be checked by hand.
"""
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

DT = 1.0 / 252  # one trading day in years

SECTORS = {
    "Banks": ["JPM", "BAC", "C", "WFC", "USB", "PNC", "TFC", "MTB", "FITB", "KEY", "RF", "HBAN", "CFG"],
    "Oil & Gas": ["XOM", "CVX", "COP", "EOG", "OXY", "DVN", "APA", "PSX", "VLO", "MPC"],
    "Utilities": ["DUK", "SO", "D", "AEP", "XEL", "ED", "EIX", "PEG", "WEC", "ES", "ETR", "DTE", "AEE", "CMS"],
    "Retail": ["WMT", "TGT", "COST", "KR", "DG", "DLTR", "HD", "LOW"],
    "Staples": ["KO", "PEP", "PG", "CL", "KMB", "GIS", "MDLZ", "HSY"],
    "Insurance": ["TRV", "CB", "ALL", "PGR", "AIG", "HIG"],
    "Railroads": ["UNP", "CSX", "NSC"],
    "REITs": ["PLD", "O", "SPG", "PSA"],
    "Payments": ["V", "MA", "AXP"],
}


# ---------------------------------------------------------------- data
def load_prices(path="data/prices.csv", start="2018-01-01", end="2026-01-01", refresh=False):
    """Daily adjusted close from Yahoo Finance, cached to CSV."""
    import os
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    tickers = sorted({t for v in SECTORS.values() for t in v})
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    px.to_csv(path)
    return px


def clean_prices(px, max_missing=0.01):
    """Drop tickers with more than max_missing share of NaNs, forward-fill short gaps."""
    keep = px.columns[px.isna().mean() <= max_missing]
    return px[keep].ffill().dropna()


# ---------------------------------------------------------------- cointegration
def hedge_ratio(la, lb):
    """OLS of log A on const + log B. Returns (alpha, beta)."""
    res = sm.OLS(la, sm.add_constant(lb)).fit()
    return res.params.iloc[0], res.params.iloc[1]


def johansen_rank_ok(la, lb, level=1):
    """True if Johansen trace test rejects r=0 (level index: 0=90%, 1=95%, 2=99%)."""
    j = coint_johansen(np.column_stack([la, lb]), det_order=0, k_ar_diff=1)
    return bool(j.lr1[0] > j.cvt[0, level])


def screen_pairs(logp, sectors, alpha=0.05):
    """Engle-Granger on every within-sector pair, both directions.

    A pair counts only if both orderings reject (p = max of the two p-values).
    Multiple testing: Bonferroni and Benjamini-Hochberg FDR across all pairs tested.
    """
    rows = []
    for sector, names in sectors.items():
        names = [n for n in names if n in logp.columns]
        for a, b in combinations(names, 2):
            p_ab = coint(logp[a], logp[b], trend="c")[1]
            p_ba = coint(logp[b], logp[a], trend="c")[1]
            # orient the pair so that A is regressed on B in the direction with the lower p-value
            if p_ba < p_ab:
                a, b = b, a
            rows.append(dict(sector=sector, A=a, B=b, p_eg=max(p_ab, p_ba),
                             corr=logp[a].diff().corr(logp[b].diff())))
    df = pd.DataFrame(rows)
    df["p_bonf"] = multipletests(df.p_eg, alpha=alpha, method="bonferroni")[1]
    df["p_fdr"] = multipletests(df.p_eg, alpha=alpha, method="fdr_bh")[1]
    df["johansen_95"] = [johansen_rank_ok(logp[r.A], logp[r.B]) for r in df.itertuples()]
    return df.sort_values("p_eg").reset_index(drop=True)


# ---------------------------------------------------------------- OU estimation
def fit_ou_ar1(s, dt=DT):
    """Exact discretisation of dX = theta(mu - X)dt + sigma dW.

    X_{t+1} = a + b X_t + e,  b = exp(-theta dt),  a = mu (1 - b),
    Var(e) = sigma^2 (1 - b^2) / (2 theta).
    OLS on this AR(1) equals the conditional Gaussian MLE.
    """
    x, y = s.values[:-1], s.values[1:]
    res = sm.OLS(y, sm.add_constant(x)).fit()
    a, b = res.params
    if not 0 < b < 1:
        return dict(theta=np.nan, mu=np.nan, sigma=np.nan, sigma_eq=np.nan, half_life_d=np.nan, b=b)
    theta = -np.log(b) / dt
    mu = a / (1 - b)
    var_e = res.resid.var(ddof=2)
    sigma = np.sqrt(var_e * 2 * theta / (1 - b ** 2))
    return dict(theta=theta, mu=mu, sigma=sigma,
                sigma_eq=sigma / np.sqrt(2 * theta),           # stationary st.dev. of the spread
                half_life_d=np.log(2) / theta / dt, b=b)        # in trading days


def ou_loglik(x, dt=DT):
    """Average OU log-likelihood at the MLE (used by the Leung-Li ratio search)."""
    p = fit_ou_ar1(pd.Series(x), dt)
    if np.isnan(p["theta"]):
        return -np.inf
    th, mu, sg = p["theta"], p["mu"], p["sigma"]
    s2 = sg ** 2 * (1 - np.exp(-2 * th * dt)) / (2 * th)
    m = x[:-1] * np.exp(-th * dt) + mu * (1 - np.exp(-th * dt))
    return -0.5 * np.log(2 * np.pi * s2) - np.mean((x[1:] - m) ** 2) / (2 * s2)


def leung_li_ratio(pa, pb, grid=np.linspace(0.01, 1.5, 150)):
    """Leung and Li (2015): hold $1 of A and short $B of B, pick B to maximise OU likelihood.

    Portfolio value X_t = A_t / A_0 - B * B_t / B_0.
    """
    xa, xb = (pa / pa.iloc[0]).values, (pb / pb.iloc[0]).values
    ll = [ou_loglik(xa - g * xb) for g in grid]
    i = int(np.argmax(ll))
    return grid[i], ll[i]


# ---------------------------------------------------------------- backtest
def signals(z, entry=2.0, exit=0.0, stop=3.5):
    """Position in the spread: +1 long spread, -1 short spread, 0 flat.

    Enter when |z| > entry, exit when z crosses `exit`, stop out when |z| > stop.
    After a stop, no new trade in the same direction until z returns to `exit`.
    """
    pos = np.zeros(len(z))
    cur, blocked = 0, 0
    for i, zi in enumerate(z.values):
        if cur == 0:
            if blocked and np.sign(zi) != blocked:  # spread came back through the mean
                blocked = 0
            if zi > entry and zi < stop and blocked != 1:
                cur = -1
            elif zi < -entry and zi > -stop and blocked != -1:
                cur = 1
        elif cur == 1:
            if zi >= -exit:
                cur = 0
            elif zi < -stop:
                cur, blocked = 0, -1
        elif cur == -1:
            if zi <= exit:
                cur = 0
            elif zi > stop:
                cur, blocked = 0, 1
        pos[i] = cur
    return pd.Series(pos, index=z.index)


def backtest_pair(pa, pb, beta, mu, sd, entry=2.0, exit=0.0, stop=3.5, cost_bp=10, lag=1):
    """Daily returns of one pair on gross exposure (1 + |beta|).

    Spread s = log A - beta log B, z = (s - mu) / sd with formation-period mu and sd.
    Signal at close t is traded at close t + lag. Cost: cost_bp per leg per side on traded notional.
    """
    s = np.log(pa) - beta * np.log(pb)
    z = (s - mu) / sd
    pos = signals(z, entry, exit, stop).shift(lag).fillna(0)
    ra, rb = pa.pct_change().fillna(0), pb.pct_change().fillna(0)
    gross = 1 + abs(beta)
    pnl = pos * (ra - beta * rb) / gross
    trades = pos.diff().abs().fillna(pos.abs())
    trades.iloc[-1] += abs(pos.iloc[-1])  # any open position is closed at the end of the window
    ret = pnl - trades * cost_bp / 1e4
    return pd.DataFrame(dict(z=z, pos=pos, ret=ret))


def trade_stats(pos):
    """Number of round trips and average holding period in days."""
    starts = ((pos != 0) & (pos.shift(1, fill_value=0) != pos)).sum()
    days_in = (pos != 0).sum()
    return int(starts), (days_in / starts if starts else np.nan)


def perf(ret):
    ann = ret.mean() * 252
    vol = ret.std() * np.sqrt(252)
    eq = (1 + ret).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    return dict(ann_ret=ann, ann_vol=vol, sharpe=ann / vol if vol > 0 else np.nan,
                max_dd=dd, total_ret=eq.iloc[-1] - 1)


def rolling_backtest(px, sectors, form_years=1, trade_months=6, start="2019-01-01", end="2025-12-31",
                     max_pairs=10, p_max=0.05, hl_range=(2, 60), **kw):
    """Gatev-style rolling scheme: re-select pairs on the last `form_years`, trade the next `trade_months`.

    Every window uses only data available at its start. Returns (portfolio daily returns, log of windows).
    """
    logp = np.log(px)
    rets, log = [], []
    for t0 in pd.date_range(start, end, freq=f"{trade_months}MS"):
        form = logp.loc[t0 - pd.DateOffset(years=form_years): t0 - pd.Timedelta(days=1)]
        trade = px.loc[t0: t0 + pd.DateOffset(months=trade_months) - pd.Timedelta(days=1)]
        if len(trade) < 20:
            continue
        sc = screen_pairs(form, sectors)
        sc = sc[sc.p_eg < p_max].head(max_pairs)
        rr = []
        for r in sc.itertuples():
            _, be = hedge_ratio(form[r.A], form[r.B])
            ou = fit_ou_ar1(form[r.A] - be * form[r.B])
            if hl_range[0] < ou["half_life_d"] < hl_range[1]:
                rr.append(backtest_pair(trade[r.A], trade[r.B], be, ou["mu"], ou["sigma_eq"], **kw).ret)
        log.append(dict(start=t0.date(), pairs=len(rr)))
        rets.append(pd.concat(rr, axis=1).mean(axis=1) if rr else pd.Series(0.0, index=trade.index))
    return pd.concat(rets), pd.DataFrame(log)
