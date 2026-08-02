"""
generate_dendrograms.py
=======================
Generates HRP dendrogram visualisations for three market regimes:
    1. Calm regime      (2007)
    2. GFC              (Sep 2008 – Mar 2009)
    3. COVID crash      (Jan – Mar 23, 2020)

Run from terminal
-----------------
    python generate_dendrograms.py

Required input
--------------
    etf_returns.csv   — same file used by risk_parity_weights.py

Output
------
    dendrogram_calm_2007.png
    dendrogram_gfc_2008.png
    dendrogram_covid_2020.png

Dependencies: numpy, pandas, scipy, matplotlib
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

# ===========================================================================
# CONFIG
# ===========================================================================

RETURNS_FILE = "etf_returns.csv"
LAM          = 0.94        # EWMA decay factor — match risk_parity_weights.py
METHOD       = "single"    # linkage method — match risk_parity_weights.py

PERIODS = {
    "dendrogram_calm_2007": (
        "2007-01-01", "2007-12-31",
        "Calm Regime (2007)"
    ),
    "dendrogram_gfc_2008": (
        "2008-09-01", "2009-03-31",
        "Global Financial Crisis (Sep 2008 – Mar 2009)"
    ),
    "dendrogram_covid_2020": (
        "2020-02-20", "2020-03-23",
        "COVID Crash (Feb – Mar 23, 2020)"
    ),
}

# ===========================================================================
# Utilities
# ===========================================================================

def ewma_cov(returns: pd.DataFrame, lam: float) -> np.ndarray:
    X    = returns.values
    T, N = X.shape
    cov  = np.cov(X, rowvar=False)
    w    = 1.0 - lam
    mu   = np.zeros(N)
    for t in range(T):
        dev = X[t] - mu
        cov = lam * cov + w * np.outer(dev, dev)
    return cov


def corr_distance(corr: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))


# ===========================================================================
# Main
# ===========================================================================

if __name__ == "__main__":

    returns = pd.read_csv(RETURNS_FILE, index_col=0)
    returns.index = pd.to_datetime(returns.index, format="%Y%m%d")
    returns = returns.sort_index()
    tickers = returns.columns.tolist()

    for filename, (start, end, title) in PERIODS.items():
        window = returns.loc[start:end]
        print(f"{title}: {len(window)} trading days "
              f"({window.index[0].date()} to {window.index[-1].date()})")

        cov  = ewma_cov(window, LAM)
        std  = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        np.fill_diagonal(corr, 1.0)

        condensed = squareform(corr_distance(corr), checks=False)
        link      = linkage(condensed, method=METHOD)

        fig, ax = plt.subplots(figsize=(9, 4))
        dendrogram(
            link,
            labels          = tickers,
            ax              = ax,
            leaf_font_size  = 12,
            leaf_rotation   = 0,
            color_threshold = 0.6 * max(link[:, 2]),
        )
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_ylabel("Distance", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()

        outfile = f"{filename}.png"
        plt.savefig(outfile, dpi=150)
        plt.close()
        print(f"  Saved: {outfile}\n")
