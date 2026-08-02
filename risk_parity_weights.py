"""
risk_parity_weights.py
======================
Weight-generation routines for two risk-based allocation methods:

    1. ERC — Equal Risk Contribution (risk parity)
    2. HRP — Hierarchical Risk Parity (Lopez de Prado, 2016)

Run from terminal
-----------------
    python risk_parity_weights.py

Required input files (place in same directory as this script)
-------------------------------------------------------------
    etf_returns.csv   — Daily simple returns.
                        Index column : date in YYYYMMDD format (no header label)
                        Other columns: ETF tickers (e.g. SPY, TLT, AGG, ...)

Optional input files
--------------------
    rebal_dates.csv   — Single column of rebalance effective dates in YYYYMMDD
                        format (the Monday after each third Friday).
                        Column header: anything (DATE, EFFECTIVE DATE, etc.)
                        No index column.
                        If this file is absent the script generates third-Friday
                        Mondays from the returns index automatically.

Output
------
    weights.csv       — Long-format CSV: one row per asset per rebalance date.
                        Columns: date, ticker, ERC, HRP

Configurable parameters (edit below under CONFIG)
--------------------------------------------------
    RETURNS_FILE : filename of the returns CSV
    REBAL_FILE   : filename of the optional rebalance-date CSV
    OUTPUT_FILE  : filename for the weights CSV output
    LOOKBACK     : trailing estimation window in trading days (default 252)
    LAM          : EWMA decay factor (default 0.94)
    LINKAGE_METHOD: scipy linkage method for HRP dendrogram

Dependencies: numpy, pandas, scipy
"""

import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

# ===========================================================================
# CONFIG — edit here
# ===========================================================================

RETURNS_FILE   = "etf_returns.csv"
REBAL_FILE     = "rebal_dates.csv"   # optional; generated if absent
OUTPUT_FILE    = "weights.csv"
LOOKBACK       = 252                 # trailing estimation window (trading days)
LAM            = 0.94                # EWMA decay factor
LINKAGE_METHOD = "single"            # 'single' | 'complete' | 'average' | 'ward'

# ===========================================================================
# Shared utility: EWMA covariance
# ===========================================================================

def _ewma_cov(returns: pd.DataFrame, lam: float) -> np.ndarray:
    X   = returns.values
    T, N = X.shape
    cov = np.cov(X, rowvar=False)
    w   = 1.0 - lam
    mu  = np.zeros(N)
    for t in range(T):
        dev = X[t] - mu
        cov = lam * cov + w * np.outer(dev, dev)
    return cov

# ===========================================================================
# 1. ERC — Equal Risk Contribution
# ===========================================================================

def _risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    port_vol = np.sqrt(weights @ cov @ weights)
    return weights * (cov @ weights) / port_vol


def erc_weights(returns: pd.DataFrame, lam: float = LAM) -> pd.Series:
    assets = returns.columns.tolist()
    N      = len(assets)
    cov    = _ewma_cov(returns, lam)

    def objective(w):
        rc = _risk_contributions(w, cov)
        return sum((rc[i] - rc[j]) ** 2
                   for i in range(N) for j in range(i + 1, N))

    result = minimize(
        objective,
        x0          = np.ones(N) / N,
        method      = "SLSQP",
        bounds      = [(0.0, 1.0)] * N,
        constraints = {"type": "eq", "fun": lambda w: w.sum() - 1.0},
        options     = {"ftol": 1e-10, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"ERC failed: {result.message}")
    w = result.x / result.x.sum()
    return pd.Series(w, index=assets, name="ERC")

# ===========================================================================
# 2. HRP — Hierarchical Risk Parity
# ===========================================================================

def _corr_distance(corr: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))


def _quasi_diag(link: np.ndarray, N: int) -> list:
    link = link.astype(int)
    tree = {i: [i] for i in range(N)}
    for i, row in enumerate(link):
        left, right = row[0], row[1]
        tree[N + i] = tree.pop(left) + tree.pop(right)
    return tree[N + len(link) - 1]


def _cluster_var(cov: np.ndarray, indices: list) -> float:
    sub = cov[np.ix_(indices, indices)]
    iv  = 1.0 / np.diag(sub)
    w   = iv / iv.sum()
    return float(w @ sub @ w)


def _recursive_bisection(cov: np.ndarray, sorted_indices: list) -> np.ndarray:
    N       = cov.shape[0]
    weights = np.ones(N)

    def _bisect(indices):
        if len(indices) == 1:
            return
        mid   = len(indices) // 2
        left  = indices[:mid]
        right = indices[mid:]
        vl    = _cluster_var(cov, left)
        vr    = _cluster_var(cov, right)
        alpha = 1.0 - vl / (vl + vr)
        weights[left]  *= alpha
        weights[right] *= 1.0 - alpha
        _bisect(left)
        _bisect(right)

    _bisect(sorted_indices)
    return weights


def hrp_weights(
    returns: pd.DataFrame,
    lam: float = LAM,
    linkage_method: str = LINKAGE_METHOD,
) -> pd.Series:
    assets = returns.columns.tolist()
    N      = len(assets)
    cov    = _ewma_cov(returns, lam)
    std    = np.sqrt(np.diag(cov))
    corr   = cov / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)

    dist_condensed = squareform(_corr_distance(corr), checks=False)
    link           = linkage(dist_condensed, method=linkage_method)
    sorted_idx     = _quasi_diag(link, N)
    sorted_cov     = cov[np.ix_(sorted_idx, sorted_idx)]
    raw_w          = _recursive_bisection(sorted_cov, list(range(N)))

    weights = np.empty(N)
    for pos, orig in enumerate(sorted_idx):
        weights[orig] = raw_w[pos]

    weights /= weights.sum()
    return pd.Series(weights, index=assets, name="HRP")

# ===========================================================================
# Rebalance date generation
# ===========================================================================

def _third_friday_mondays(date_index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    start  = date_index.min()
    end    = date_index.max()
    months = pd.date_range(start=start.replace(day=1), end=end, freq="MS")
    mondays = []
    for month_start in months:
        fridays = [
            month_start + pd.Timedelta(days=d)
            for d in range(31)
            if (month_start + pd.Timedelta(days=d)).month == month_start.month
            and (month_start + pd.Timedelta(days=d)).weekday() == 4
        ]
        if len(fridays) >= 3:
            monday_after = fridays[2] + pd.Timedelta(days=3)
            if start <= monday_after <= end:
                mondays.append(monday_after)
    return pd.DatetimeIndex(mondays)


def _load_rebal_dates(date_index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if os.path.exists(REBAL_FILE):
        raw   = pd.read_csv(REBAL_FILE, header=0, dtype=str)
        dates = pd.to_datetime(raw.iloc[:, 0], format="%Y%m%d")
        dates = dates[(dates >= date_index.min()) & (dates <= date_index.max())]
        print(f"Loaded {len(dates)} rebalance dates from {REBAL_FILE}.")
        return pd.DatetimeIndex(dates)
    else:
        dates = _third_friday_mondays(date_index)
        print(f"Generated {len(dates)} third-Friday-Monday rebalance dates.")
        return dates

# ===========================================================================
# Main
# ===========================================================================

if __name__ == "__main__":

    # --- load returns -------------------------------------------------------
    returns = pd.read_csv(RETURNS_FILE, index_col=0, parse_dates=True)
    returns.index = pd.to_datetime(returns.index, format="%Y%m%d")
    returns = returns.sort_index().dropna()
    print(f"Loaded returns: {returns.shape[0]} days x {returns.shape[1]} assets "
          f"({returns.index[0].date()} to {returns.index[-1].date()})")

    # --- rebalance dates ----------------------------------------------------
    rebal_dates  = _load_rebal_dates(returns.index)
    trading_days = returns.index

    # snap to nearest actual trading day (forward) to handle holidays
    snapped = []
    for d in rebal_dates:
        idx = trading_days.searchsorted(d)
        if idx < len(trading_days):
            snapped.append(trading_days[idx])
    rebal_dates = pd.DatetimeIndex(sorted(set(snapped)))

    # --- compute weights at each rebalance ----------------------------------
    records = []
    for rebal in rebal_dates:
        loc    = trading_days.get_loc(rebal)
        start  = max(0, loc - LOOKBACK)
        window = returns.iloc[start:loc]

        if len(window) < LOOKBACK:
            print(f"Skipping {rebal.date()} — insufficient history ({len(window)} days).")
            continue

        w_erc = erc_weights(window)
        w_hrp = hrp_weights(window)

        date_str = rebal.strftime("%Y%m%d")
        for ticker in returns.columns:
            records.append({
                "date"  : date_str,
                "ticker": ticker,
                "ERC"   : round(w_erc[ticker], 6),
                "HRP"   : round(w_hrp[ticker], 6),
            })

        print(f"  {date_str} — weights computed.")

    # --- write output -------------------------------------------------------
    out = pd.DataFrame(records, columns=["date", "ticker", "ERC", "HRP"])
    out.to_csv(OUTPUT_FILE, index=False)
    print(f"\nWeights written to {OUTPUT_FILE}  ({len(rebal_dates)} rebalance dates).")
