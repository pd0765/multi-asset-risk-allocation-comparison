"""
fetch_etf_returns.py
====================
One-off script to fetch adjusted close prices from Yahoo Finance and
compute simple daily returns for the multi-asset ETF universe.

Run from terminal
-----------------
    python fetch_etf_returns.py

Output
------
    etf_returns.csv   — Simple daily returns.
                        Index column : date in YYYYMMDD format
                        Other columns: ETF tickers

Dependencies: yfinance, pandas
Install:      pip install yfinance pandas
"""

import pandas as pd
import yfinance as yf

# ===========================================================================
# CONFIG
# ===========================================================================

TICKERS    = ["SPY", "EFA", "EEM", "TLT", "AGG", "TIP", "DJP", "GLD", "VNQ"]
START_DATE = "2006-06-06"    # DJP inception date
END_DATE   = "2026-07-29"    # Wednesday July 29, 2026 -- update if needed: "YYYY-MM-DD"
OUTPUT_FILE = "etf_returns.csv"

# ===========================================================================
# Fetch adjusted close prices
# ===========================================================================

print(f"Fetching adjusted close prices for: {TICKERS}")
print(f"Date range: {START_DATE} to {END_DATE}\n")

raw = yf.download(
    tickers   = TICKERS,
    start     = START_DATE,
    end       = END_DATE,
    auto_adjust = True,      # prices adjusted for splits and dividends
    progress  = True,
)

# yfinance returns a MultiIndex DataFrame; extract Close prices
prices = raw["Close"][TICKERS]

print(f"\nRaw price data: {prices.shape[0]} rows x {prices.shape[1]} columns")
print(f"Date range in data: {prices.index[0].date()} to {prices.index[-1].date()}")

# ===========================================================================
# Inspect NaNs before dropping
# ===========================================================================

print("\nNaN counts per ticker (raw):")
print(prices.isna().sum())

# drop rows where ANY ticker has a NaN (common start date across all ETFs)
prices_clean = prices.dropna()
dropped = len(prices) - len(prices_clean)
print(f"\nRows dropped due to NaN: {dropped}")
print(f"Clean price data: {prices_clean.shape[0]} rows")
print(f"Effective start date: {prices_clean.index[0].date()}")

# ===========================================================================
# Compute simple daily returns
# ===========================================================================

returns = prices_clean.pct_change().dropna()
print(f"\nReturns data: {returns.shape[0]} rows x {returns.shape[1]} columns")
print(f"Date range: {returns.index[0].date()} to {returns.index[-1].date()}")

# ===========================================================================
# Write output
# ===========================================================================

returns.index = returns.index.strftime("%Y%m%d")
returns.index.name = None
returns.to_csv(OUTPUT_FILE)

print(f"\nWritten to {OUTPUT_FILE}")
print("\nFirst 5 rows:")
print(returns.head())
print("\nLast 5 rows:")
print(returns.tail())
