# TDA for Market Topology

**Topological Data Analysis of financial correlation networks — detecting crises before they happen.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

Classical financial risk models measure *how much* markets move. This repository asks a different question:
**how does the *shape* of the market change before a crisis?**

Using Persistent Homology (Carlsson 2009), we model a basket of assets as a **point cloud** in metric space,
where distances encode correlation structure. As markets approach crises, the topology of this cloud changes
in characteristic ways — weeks before prices collapse.

### Two Approaches

| Approach | Target | Method |
|----------|--------|--------|
| **Correlation Topology** | Multi-asset basket | EWMA distance matrix → Vietoris-Rips complex → β₀, β₁ |
| **Takens Embedding** | Single asset | Delay reconstruction → point cloud in ℝ^d → β₀, β₁ |

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| [`01_point_cloud_and_betti_numbers.ipynb`](notebooks/01_point_cloud_and_betti_numbers.ipynb) | Distance matrix, persistence diagrams, rolling Betti numbers |
| [`02_historical_betti_crises.ipynb`](notebooks/02_historical_betti_crises.ipynb) | GFC 2008, COVID 2020, Fed hikes 2022 — ROC analysis |
| [`03_topological_stress_score.ipynb`](notebooks/03_topological_stress_score.ipynb) | Stress score, backtest, Takens embedding per asset |

---

## Mathematical Framework

### Mantegna Metric (1999)

Convert EWMA correlation matrix to topological distances:

$$d_{ij} = \sqrt{2(1 - \rho_{ij})} \quad \in [0, 2]$$

- $d = 0$: perfectly correlated (same point in metric space)
- $d = \sqrt{2}$: uncorrelated (orthogonal)
- $d = 2$: perfectly anti-correlated (antipodal)

### Vietoris-Rips Filtration

At scale $\varepsilon$, a simplex $\{x_{i_0}, \ldots, x_{i_k}\}$ is included iff all pairwise distances $\leq \varepsilon$.
Increasing $\varepsilon$ from 0 to $\infty$ traces the birth and death of topological features.

### Betti Numbers

- **$\beta_0$**: number of connected components → **market fragmentation index**
- **$\beta_1$**: number of independent 1-cycles → **herding / circular arbitrage indicator**

Persistence-weighted Betti numbers weight each feature by its lifespan $(\varepsilon_\text{death} - \varepsilon_\text{birth})$,
filtering topological noise (short-lived features near the diagonal of the persistence diagram).

### Topological Stress Score

$$S(t) = 0.4 \cdot z_{\beta_0}(t) + 0.6 \cdot z_{\beta_1}(t)$$

where $z_k(t) = (\beta_k(t) - \mu_k) / \sigma_k$ on a rolling 252-day window.

Alert thresholds:
- $S > 2.0\sigma$: elevated stress — reduce exposure
- $S > 2.5\sigma$: topological crisis alert

### Takens Delay Embedding

For a univariate series $\{r_t\}$, the $d$-dimensional delay embedding:

$$\Phi_d(t) = [r_t,\; r_{t+\tau},\; r_{t+2\tau},\; \ldots,\; r_{t+(d-1)\tau}] \in \mathbb{R}^d$$

reconstructs the attractor geometry. Topological signatures:

| $(\beta_0, \beta_1)$ | Interpretation |
|---------------------|----------------|
| $(1, 0)$ | Clean trend (momentum) |
| $(1, \geq 1)$ | Mean-reversion cycle (loop in attractor) |
| $(\geq 2, \cdot)$ | Fragmented trajectory (gap / liquidity break) |

---

## Quick Start

```bash
git clone https://github.com/yourusername/tda-market-topology.git
cd tda-market-topology
pip install -r requirements.txt
jupyter notebook notebooks/01_point_cloud_and_betti_numbers.ipynb
```

> **Note on `ripser`**: On Windows, install via `pip install ripser`. If installation fails,
> the package automatically falls back to a Union-Find estimator that provides integer Betti
> estimates without requiring compilation.

### Minimal Example

```python
import yfinance as yf
import numpy as np
from src.tda_market import CorrelationTopology, TopologicalStressMonitor

tickers = ['SPY', 'QQQ', 'GLD', 'TLT', 'XLF', 'XLE', 'HYG', 'IWM']
prices  = yf.download(tickers, period='1y', progress=False)['Close'].dropna()
returns = np.log(prices / prices.shift(1)).dropna()

topo    = CorrelationTopology()
monitor = TopologicalStressMonitor()

D   = topo.distance_matrix(returns)
hom = topo.persistent_homology(D)
sig = monitor.update(hom['betti_0'], hom['betti_1'])

print(f"β₀ = {hom['betti_0']:.3f}  β₁ = {hom['betti_1']:.3f}")
print(f"Stress = {sig['stress_score']:.2f}σ  [{sig['stress_level']}]")
```

---

## Project Structure

```
tda-market-topology/
├── src/tda_market/
│   ├── correlation_topology.py  # EWMA distance + Vietoris-Rips homology
│   ├── persistence.py           # Rolling stress monitor (z-score)
│   ├── takens.py                # Takens delay embedding (single-asset)
│   └── __init__.py
├── notebooks/
│   ├── 01_point_cloud_and_betti_numbers.ipynb
│   ├── 02_historical_betti_crises.ipynb
│   └── 03_topological_stress_score.ipynb
├── data/                        # Generated figures and cached series
├── requirements.txt
└── README.md
```

---

## References

- Carlsson, G. (2009). **Topology and data.** *Bulletin of the AMS*, 46(2), 255–308.
- Gidea, M., & Katz, Y. (2018). **Topological data analysis of financial time series: landscapes of crashes.** *Physica A*, 491, 820–834.
- Mantegna, R.N. (1999). **Hierarchical structure in financial markets.** *EPJ B*, 11(1), 193–197.
- Otter, N. et al. (2017). **A roadmap for the computation of persistent homology.** *EPJ Data Science*, 6(1).
- Takens, F. (1981). **Detecting strange attractors in turbulence.** *LNM*, 898, 366–381.
- Yen, P.T.W., & Cheong, S.A. (2021). **Using TDA and persistent homology to analyze the stock market bubble.** *Entropy*, 23(7), 853.

---

## License

MIT — see [LICENSE](LICENSE) for details.
