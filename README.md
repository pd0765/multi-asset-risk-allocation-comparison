# Hierarchical Risk Parity in a Multi-Asset Context: A Four-Strategy Comparison
### Based on López de Prado (2016)

---

## Overview

This project implements and stress-tests the **Hierarchical Risk Parity (HRP)** algorithm introduced by Marcos López de Prado in his seminal 2016 paper, benchmarking it against three competing allocation strategies in a multi-asset ETF portfolio:

- **ERC**: Equal Risk Contribution (standard risk parity)
- **EW**: Equal Weight (naïve 1/N benchmark)
- **IVL**: Inverse Volatility

The backtest spans **October 2006 through July 2026**, encompassing two major stress periods - the Global Financial Crisis (2008-09) and the COVID crash (2020) - as well as the April 2025 tariff shock. Rebalancing follows a **quarterly third-Friday schedule** with a **252-day trailing EWMA estimation window**.

---

## What Is Hierarchical Risk Parity?

Traditional portfolio construction approaches such as minimum-variance optimization and Equal Risk Contribution (ERC) rely on inverting a covariance matrix. This is computationally tractable at small universes but becomes numerically unstable as the number of assets grows: a 500×500 covariance matrix estimated from limited history is notoriously ill-conditioned and sensitive to estimation error.

ERC addresses some of these concerns by equalizing each asset's *risk contribution*: the product of its weight and its marginal contribution to portfolio volatility, where the marginal contribution for asset *i* is the dot product of its weight vector row against the full covariance matrix. Because marginal contributions are derived from the full covariance matrix, correlations do enter the ERC calculation. However, ERC equalizes risk contributions asset by asset without regard for whether two assets are nearly redundant with each other. To illustrate with a simple example: in a three-asset portfolio, ERC can arrive at 33.3% risk contributions for each of assets A, B, and C while overlooking that A and B may be highly correlated with one another. Both A and B are treated as separate claimants on the risk budget even though together they may represent a concentrated exposure to a single economic risk factor. In a multi-asset context, this matters considerably. AGG and TIP, for instance, are both fixed income instruments with high interest rate sensitivity, and ERC may assign each a 15% risk contribution while inadvertently concentrating 30% of portfolio risk in duration exposure.

HRP explicitly addresses this by organizing assets hierarchically before allocating capital. The algorithm proceeds in three steps:

1. **Distance matrix**: convert the EWMA correlation matrix into a proper distance matrix using the transformation √(½(1 − ρᵢⱼ))
2. **Hierarchical clustering**: apply agglomerative clustering to produce a dendrogram that groups similar assets together
3. **Recursive bisection**: split the portfolio top-down into sub-clusters, allocating capital in inverse proportion to each sub-cluster's variance at each level

The result is a portfolio that diversifies across regimes of *behavior* rather than merely equalizing volatility contributions. Assets that are highly correlated, such as AGG and TIP, are grouped into a single cluster and collectively allocated one capital budget before being subdivided internally, naturally limiting combined exposure to shared risk factors. Importantly, no matrix inversion is required at any step, which also means HRP scales gracefully to large universes where ERC's covariance matrix inversion becomes unreliable.

In short, ERC is bottom-up: it evaluates each asset individually and optimizes until all risk contributions are equal, without stepping back to ask whether two assets belong to the same risk family. By contrast, HRP is top-down: it first identifies the broad cluster structure of the entire universe, allocates capital across clusters, and only then subdivides within each cluster.

Practitioners sometimes reach for inverse-volatility weighting as a simpler alternative, estimating only N variances rather than an N×N covariance matrix and thereby minimizing estimation risk. However, as this project demonstrates, that approach has its own failure mode in multi-asset settings: by inverting individual asset volatilities without accounting for cross-asset correlation structure, IVL can produce a portfolio that appears conservative on a per-asset basis but is poorly diversified at the portfolio level. This failure mode does not arise in equity-only applications such as the S&P 500 Low Volatility Index, where correlations across constituents are more homogeneous and individual volatility is a reasonable proxy for portfolio-level risk contribution.

---

## ETF Universe

| Ticker | Asset Class |
|--------|-------------|
| SPY | US Large-Cap Equity |
| EFA | International Developed Equity |
| EEM | Emerging Market Equity |
| TLT | US Long-Duration Treasuries |
| AGG | US Aggregate Bonds |
| TIP | US TIPS (Inflation-Protected) |
| DJP | Broad Commodities |
| GLD | Gold |
| VNQ | US REITs |

Data sourced from **Yahoo Finance** via `yfinance` (adjusted close prices). Although DJP's stated inception date is June 6, 2006, the common return history begins **October 31, 2006**, the date from which all nine tickers have uninterrupted data in Yahoo Finance. The `dropna()` call in `fetch_etf_returns.py` drops any row where any ticker has a missing value, so the effective start date is determined by whichever ticker had the latest first available return, which may differ from its stated inception date.

---

## Repository Structure

| File | Description |
|------|-------------|
| `fetch_etf_returns.py` | Fetches adjusted close prices from Yahoo Finance and writes `etf_returns.csv` |
| `risk_parity_weights.py` | Computes ERC and HRP weights at each rebalance date and writes `weights.csv` |
| `generate_dendrograms.py` | Generates dendrogram PNGs for three market regimes (optional - see note below) |
| `etf_returns.csv` | Daily simple returns for all nine ETFs (input to weight-generation script) |
| `rebal_dates.csv` | Quarterly third-Friday rebalance effective dates in YYYYMMDD format (Monday opens - see note below) |
| `weights.csv` | Long-format output: one row per asset per rebalance date, ERC and HRP weights |
| `requirements.txt` | Python dependencies |
| `dendrogram_calm_2007.png` | Dendrogram - calm regime (2007) |
| `dendrogram_gfc_2008.png` | Dendrogram - Global Financial Crisis (Sep 2008 – Mar 2009) |
| `dendrogram_covid_2020.png` | Dendrogram - COVID crash (Feb – Mar 23, 2020) |

**Note on rebalance dates:** dates in `rebal_dates.csv` represent the **Monday open** following each quarterly third Friday, the date on which new weights take effect. The covariance estimation window uses returns *up to and including the prior Friday's close*; the Monday return is correctly excluded from the estimation window in `risk_parity_weights.py` via `returns.iloc[start:loc]`, where `loc` is the index position of the Monday date and `iloc` excludes it as the upper bound.

**Note on backtesting:** `weights.csv` is the intended interface to an external backtester. No backtesting script is included in this repository, consistent with common practice in academic and practitioner implementations where the weight-generation methodology is the primary contribution.

---

## Pipeline

### Step 1 - Fetch returns (optional if using the provided `etf_returns.csv`)

```bash
pip install -r requirements.txt
python fetch_etf_returns.py
```

This writes `etf_returns.csv` to the working directory.

### Step 2 - Generate ERC and HRP weights

```bash
python risk_parity_weights.py
```

This reads `etf_returns.csv` and `rebal_dates.csv` and writes `weights.csv`. If `rebal_dates.csv` is absent, the script generates quarterly third-Friday-Monday dates programmatically from the returns index.

### Step 3 - Generate dendrograms (optional)

```bash
python generate_dendrograms.py
```

This script is optional - the three PNG files are already included in the repository. If you wish to regenerate them (e.g. after modifying the date ranges or EWMA lambda), `etf_returns.csv` must be present in the working directory first.

---

## Dendrogram Evolution Across Regimes

The dendrogram visualizes how the HRP algorithm perceives the correlation structure of the ETF universe at a given point in time. Assets that merge at low distance (left side of the tree) are highly correlated and are treated as a single cluster for capital allocation purposes. The evolution of this structure across market regimes is one of HRP's most distinctive features - and a direct illustration of why it responds differently to stress periods than ERC does.

### Calm Regime - 2007
![Calm 2007](dendrogram_calm_2007.png)

In a low-volatility environment, the cluster structure is relatively dispersed. Equities (SPY, EFA, EEM, VNQ) form a loose grouping, fixed income (AGG, TIP, TLT) forms another, and GLD and DJP sit with some independence. Capital is spread broadly across clusters.

### Global Financial Crisis - Sep 2008 to Mar 2009
![GFC 2008](dendrogram_gfc_2008.png)

Correlations spike sharply during the crisis. The equity cluster tightens dramatically: SPY, EFA, EEM, VNQ, and DJP merge at very low distance, reflecting the indiscriminate selling that characterized the period. VNQ, while classified as real estate, exhibits strongly equity-like behavior during stress, consistent with its liquidity profile. Fixed income separates cleanly. HRP responds by collectively depriving the equity and commodity cluster of capital, which is the structural mechanism behind its shallower drawdown relative to ERC and EW.

### COVID Crash - Feb 20 to Mar 23, 2020
![COVID 2020](dendrogram_covid_2020.png)

The COVID shock was faster and more compressed than the GFC. **This dendrogram spans only 23 trading days**, isolating the acute period of US market stress (US equities did not begin pricing in pandemic risk until mid-to-late February 2020). The equity cluster collapses almost entirely, and the pattern reinforces the same narrative as 2008-09: HRP concentrates the allocation penalty on the tightly correlated cluster, limiting drawdown. The compressed estimation window is intentional: it captures the acute shock rather than diluting it with pre-crisis calm.

---

## Performance Results

Backtest period: December 24, 2007 through July 28, 2026 (75 quarterly rebalances). The first rebalance date reflects the 252-day lookback requirement applied from the October 2006 data start.

| Metric | HRP | ERC | EW | IVL |
|--------|-----|-----|----|-----|
| **Ann. Return** | 3.97% | 4.55% | **5.71%** | 5.30% |
| **Ann. Volatility** | **5.61%** | 7.21% | 10.98% | 12.50% |
| **Sharpe Ratio** | **0.707** | 0.630 | 0.524 | 0.425 |
| **Max Drawdown** | **-17.82%** | -20.41% | -33.77% | -38.85% |
| **Avg Drawdown** ¹ | **-2.69%** | -4.09% | -4.86% | -5.53% |
| **Calmar Ratio** | **0.223** | **0.223** | 0.170 | 0.137 |
| **CVaR (95%)** | **-0.82%** | -1.07% | -1.67% | -1.91% |

*Bold denotes best-in-class for each metric. Sharpe ratios computed with a risk-free rate of zero.*

¹ **Average drawdown** is the arithmetic mean of all daily observations where the portfolio was below its prior peak. It characterizes the *typical* experience of being in a losing period, as opposed to max drawdown which captures only the single worst event.

**Note on the risk-free rate assumption:** At a risk-free rate of zero, HRP's Sharpe (0.707) exceeds ERC's (0.630). The breakeven risk-free rate at which the two Sharpe ratios are equal is **1.94%**. Below 1.94%, HRP's lower volatility drives a superior risk-adjusted return; above 1.94%, ERC's higher raw return dominates. The Federal funds rate has exceeded 1.94% for much of 2023-2026, meaning HRP's Sharpe advantage over ERC narrows - and eventually reverses - in the current rate environment. This is an honest nuance worth considering when interpreting the results.

**Key findings:**

- HRP dominates on every risk-adjusted metric except Calmar, where it ties ERC (0.223 vs 0.223). The Calmar tie is noteworthy: HRP achieves the same return-per-unit-of-drawdown as ERC with materially lower volatility and better tail behavior.
- EW produces the highest raw return (5.71%) but at the cost of a 33.77% maximum drawdown and the worst Sharpe and CVaR of any method.
- IVL is the worst performer on every metric despite its intuitive appeal. In a multi-asset context, inverting individual asset volatilities without accounting for cross-asset correlation structure results in a portfolio that is poorly diversified at the portfolio level - a failure mode that does not arise in equity-only applications where correlations are more homogeneous.
- HRP recovered more quickly than ERC following both the GFC trough and the COVID trough, consistent with the algorithm's structural sensitivity to changing correlation regimes at rebalance.

---

## Strategy Comparison

Bold denotes a design advantage specific to HRP - characteristics shared by other strategies are not bolded even where favorable, to keep the narrative focus on HRP's distinguishing properties.

| Property | HRP | ERC | EW | IVL |
|----------|-----|-----|----|-----|
| Covariance matrix inversion required | **No** | Yes | No | No |
| Accounts for correlation structure | **Yes - explicitly, via clustering** | Partially - correlations enter the risk contribution calculation but highly correlated assets are not grouped or penalized as redundant | No | No |
| Scales gracefully to large N | **Yes** | No - matrix inversion becomes unstable as N grows | Yes | Yes |
| Sensitive to covariance estimation error | **Low** | High | None | Low |
| Rebalancing behavior | Regime-adaptive | Smooth | Mechanical | Mechanical |
| Target investor profile | Conservative-Moderate | Moderate | Return-seeking | — |

---

## Stress Period Analysis

Peak-to-trough drawdowns measured from the first trading day of each window to the intra-period trough.

| Period | HRP | ERC | Notes |
|--------|-----|-----|-------|
| GFC (Sep 2008 – Mar 2009) | -10.77% | -14.94% | HRP's equity cluster starved of capital; ERC trough reached Nov 20, 2008 |
| COVID (Feb 20 – Mar 23, 2020) | -13.48% | -17.45% | Both strategies troughed Mar 18, 2020; both fully recovered by Apr 30, 2020 |
| Tariff shock (Apr 2025) | -3.23% | -4.97% | Shock too brief for rebalance-driven adaptation; HRP's lower equity exposure drove outperformance |

The April 2025 tariff shock illustrates HRP's *static* defensive positioning advantage: the shock was too brief for rebalance-driven adaptation, yet HRP lost meaningfully less due to its structurally lower equity exposure. The 2008-09 and 2020 events additionally showcase HRP's *dynamic* recovery advantage, where correlation normalization at rebalance organically restored risk-asset exposure more quickly than ERC's volatility-only adjustment.

---

## Configurable Parameters

The following parameters can be adjusted in `risk_parity_weights.py` to extend or adapt the analysis:

- **Number of assets**: HRP scales gracefully to larger universes; ERC's covariance matrix inversion becomes increasingly unstable as N grows relative to the estimation window
- **Rebalance frequency** (`rebal_dates.csv`): quarterly is standard; semiannual is worth testing but risks missing regime shifts between rebalances
- **EWMA lambda** (`LAM`, default 0.94): lower values increase responsiveness to recent observations; 0.97 is a common alternative for longer-horizon strategies
- **HRP linkage method** (`LINKAGE_METHOD`, default `single`): `ward` tends to produce more balanced cluster trees and is a natural alternative
- **Lookback window** (`LOOKBACK`, default 252): 504 (two years) is a common institutional alternative that reduces sensitivity to a single year's regime but delays the effective backtest start

---

## Use Cases

- **RIAs and smaller asset managers** seeking a transparent, zero-cost alternative to commercial risk parity implementations
- **Family offices** with multi-asset mandates requiring an explainable, auditable allocation methodology
- **Fintech and robo-advisor platforms** building systematic portfolio construction pipelines
- **Quant teams at larger institutions** using HRP as a benchmark or rapid-prototyping tool against which more complex proprietary models are evaluated

---

## Dependencies

```
numpy
pandas
scipy
matplotlib
yfinance
```

Install via:

```bash
pip install -r requirements.txt
```

---

## Reference

López de Prado, M. (2016). *Building Diversified Portfolios that Outperform Out-of-Sample*. Journal of Portfolio Management, 42(4), 59-69.
