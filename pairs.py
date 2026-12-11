import os
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

DT = 1 / 252

# only within-sector pairs get tested, so the grouping matters more than the exact list
SECTORS = {
    "Banks": ["JPM", "BAC", "C", "WFC", "USB", "PNC", "TFC", "MTB", "FITB", "KEY", "RF", "HBAN", "CFG"],
    "Oil & Gas": ["XOM", "CVX", "COP", "EOG", "OXY", "DVN", "APA", "PSX", "VLO", "MPC"],
    "Utilities": ["DUK", "SO", "D", "AEP", "XEL", "ED", "EIX", "PEG", "WEC", "ES", "ETR", "DTE", "AEE", "CMS"],
    "Retail": ["WMT", "TGT", "COST", "KR", "DG", "DLTR", "HD", "LOW"],
    "Staples": ["KO", "PEP", "PG", "CL", "KMB", "GIS", "MDLZ", "HSY"],
    "Insurance": ["TRV", "CB", "ALL", "PGR", "AIG", "HIG"],
    "Railroads": ["UNP", "CSX", "NSC"],
    "REITs": ["PLD", "O", "SPG", "PSA"],  # EQR and AVB dropped: Yahoo returned no history
    "Payments": ["V", "MA", "AXP"],
}


def load_prices(path="data/prices.csv", start="2018-01-01", end="2026-01-01"):
    """Adjusted close from Yahoo, cached to csv so reruns don't hit the API."""
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    tickers = sorted({t for v in SECTORS.values() for t in v})
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    px.to_csv(path)
    return px


def clean_prices(px, max_missing=0.01):
    keep = px.columns[px.isna().mean() <= max_missing]
    return px[keep].ffill().dropna()


def hedge_ratio(la, lb):
    res = sm.OLS(la, sm.add_constant(lb)).fit()
    return res.params.iloc[0], res.params.iloc[1]


def johansen_rank_ok(la, lb, level=1):
    # level: 0 = 90%, 1 = 95%, 2 = 99%. Trace test of r = 0.
    # For two very collinear prices the eigen solver returns tiny imaginary parts and statsmodels
    # warns when it drops them. Only the real part is used anyway, so the warning is just noise.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        j = coint_johansen(np.column_stack([la, lb]), det_order=0, k_ar_diff=1)
    return bool(j.lr1[0] > j.cvt[0, level])


def screen_pairs(logp, sectors, alpha=0.05, johansen=True):
    """Engle-Granger on every within-sector pair.

    EG depends on which leg is the dependent variable, so I run both orderings and keep the
    larger p-value: a pair only counts if it rejects both ways.
    """
    rows = []
    for sector, names in sectors.items():
        names = [n for n in names if n in logp.columns]
        for a, b in combinations(names, 2):
            p_ab = coint(logp[a], logp[b], trend="c")[1]
            p_ba = coint(logp[b], logp[a], trend="c")[1]
            if p_ba < p_ab:
                a, b = b, a
            rows.append(dict(sector=sector, A=a, B=b, p_eg=max(p_ab, p_ba),
                             corr=logp[a].diff().corr(logp[b].diff())))
    df = pd.DataFrame(rows)
    df["p_bonf"] = multipletests(df.p_eg, alpha=alpha, method="bonferroni")[1]
    df["p_fdr"] = multipletests(df.p_eg, alpha=alpha, method="fdr_bh")[1]
    if johansen:
        df["johansen_95"] = [johansen_rank_ok(logp[r.A], logp[r.B]) for r in df.itertuples()]
    return df.sort_values("p_eg").reset_index(drop=True)


def fit_ou_ar1(s, dt=DT):
    """OU params from the exact AR(1) discretisation (same as the conditional Gaussian MLE).

    x[t+1] = a + b x[t] + e,  b = exp(-theta dt),  a = mu (1 - b),  Var(e) = sigma^2 (1 - b^2) / (2 theta)
    """
    x, y = s.values[:-1], s.values[1:]
    res = sm.OLS(y, sm.add_constant(x)).fit()
    a, b = res.params
    if not 0 < b < 1:  # no mean reversion, OU doesn't apply
        return dict(theta=np.nan, mu=np.nan, sigma=np.nan, sigma_eq=np.nan, half_life_d=np.nan, b=b)
    theta = -np.log(b) / dt
    mu = a / (1 - b)
    sigma = np.sqrt(res.resid.var(ddof=2) * 2 * theta / (1 - b ** 2))
    return dict(theta=theta, mu=mu, sigma=sigma,
                sigma_eq=sigma / np.sqrt(2 * theta),
                half_life_d=np.log(2) / theta / dt, b=b)


def ou_loglik(x, dt=DT):
    p = fit_ou_ar1(pd.Series(x), dt)
    if np.isnan(p["theta"]):
        return -np.inf
    th, mu, sg = p["theta"], p["mu"], p["sigma"]
    s2 = sg ** 2 * (1 - np.exp(-2 * th * dt)) / (2 * th)
    m = x[:-1] * np.exp(-th * dt) + mu * (1 - np.exp(-th * dt))
    return -0.5 * np.log(2 * np.pi * s2) - np.mean((x[1:] - m) ** 2) / (2 * s2)


def leung_li_ratio(pa, pb, grid=np.linspace(0.01, 1.5, 150)):
    """Leung and Li (2015): long $1 of A, short $B of B, pick B with the best OU fit."""
    xa, xb = (pa / pa.iloc[0]).values, (pb / pb.iloc[0]).values
    ll = [ou_loglik(xa - g * xb) for g in grid]
    i = int(np.argmax(ll))
    return grid[i], ll[i]


def signals(z, entry=2.0, exit=0.0, stop=3.5):
    """+1 long spread, -1 short, 0 flat.

    After a stop-out I block re-entry on the same side until z crosses back through the mean,
    otherwise a broken spread keeps getting re-entered and stopped out.
    """
    pos = np.zeros(len(z))
    cur, blocked = 0, 0
    for i, zi in enumerate(z.values):
        if cur == 0:
            if blocked and np.sign(zi) != blocked:
                blocked = 0
            if entry < zi < stop and blocked != 1:
                cur = -1
            elif -stop < zi < -entry and blocked != -1:
                cur = 1
        elif cur == 1:
            if zi >= -exit:
                cur = 0
            elif zi < -stop:
                cur, blocked = 0, -1
        else:
            if zi <= exit:
                cur = 0
            elif zi > stop:
                cur, blocked = 0, 1
        pos[i] = cur
    return pd.Series(pos, index=z.index)


def backtest_pair(pa, pb, beta, mu, sd, entry=2.0, exit=0.0, stop=3.5, cost_bp=10, lag=1):
    """Daily returns of one pair on gross exposure (1 + |beta|), mu and sd fixed from formation.

    lag=1: the position from today's signal starts earning from today's close, i.e. it is filled at the
    same close the signal was computed on. lag=2 waits one more day (fill at the next close).
    """
    z = (np.log(pa) - beta * np.log(pb) - mu) / sd
    pos = signals(z, entry, exit, stop).shift(lag).fillna(0)
    ra, rb = pa.pct_change().fillna(0), pb.pct_change().fillna(0)
    pnl = pos * (ra - beta * rb) / (1 + abs(beta))
    trades = pos.diff().abs().fillna(pos.abs())
    trades.iloc[-1] += abs(pos.iloc[-1])  # close whatever is still open on the last day
    return pd.DataFrame(dict(z=z, pos=pos, ret=pnl - trades * cost_bp / 1e4))


def trade_stats(pos):
    n = int(((pos != 0) & (pos.shift(1, fill_value=0) != pos)).sum())
    return n, ((pos != 0).sum() / n if n else np.nan)


def perf(ret):
    ann, vol = ret.mean() * 252, ret.std() * np.sqrt(252)
    eq = (1 + ret).cumprod()
    return dict(ann_ret=ann, ann_vol=vol, sharpe=ann / vol if vol > 0 else np.nan,
                max_dd=(eq / eq.cummax() - 1).min(), total_ret=eq.iloc[-1] - 1)


def rolling_backtest(px, sectors, form_years=1, trade_months=6, start="2019-01-01", end="2025-12-31",
                     max_pairs=10, p_max=0.05, hl_range=(2, 60), **kw):
    """Gatev et al. (2006) style: pick pairs on the last 12 months, trade the next 6, repeat."""
    logp = np.log(px)
    rets, log = [], []
    for t0 in pd.date_range(start, end, freq=f"{trade_months}MS"):
        form = logp.loc[t0 - pd.DateOffset(years=form_years): t0 - pd.Timedelta(days=1)]
        trade = px.loc[t0: t0 + pd.DateOffset(months=trade_months) - pd.Timedelta(days=1)]
        if len(trade) < 20:
            continue
        sc = screen_pairs(form, sectors, johansen=False)  # rolling selection uses EG only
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


def block_backtest(pa, pb, T, est_window, start, end, **kw):
    """Finite-horizon version: split the test period into blocks of T trading days.

    Before each block beta and the OU parameters are re-estimated on the previous `est_window` days,
    then the z-score rule runs inside the block and anything open is closed on its last day.
    Every block is one realization of the strategy.
    """
    la, lb = np.log(pa), np.log(pb)
    days = pa.loc[start:end].index
    rows, daily = [], []
    for i in range(0, len(days) - T + 1, T):
        blk = days[i:i + T]
        loc = pa.index.get_loc(blk[0])
        est = slice(loc - est_window, loc)
        _, beta = hedge_ratio(la.iloc[est], lb.iloc[est])
        ou = fit_ou_ar1(la.iloc[est] - beta * lb.iloc[est])
        if np.isnan(ou["theta"]):  # no mean reversion in this window, sit out
            r, n = pd.Series(0.0, index=blk), 0
        else:
            # start one day early so a signal at the last pre-block close can be filled there
            d = backtest_pair(pa.iloc[loc - 1: loc + T], pb.iloc[loc - 1: loc + T], beta, ou["mu"], ou["sigma_eq"], **kw)
            r, n = d.ret.iloc[1:], trade_stats(d.pos)[0]
        rows.append(dict(start=blk[0].date(), ret=(1 + r).prod() - 1, trades=n,
                         beta=beta, half_life_d=ou["half_life_d"]))
        daily.append(r)
    return pd.DataFrame(rows), pd.concat(daily)
