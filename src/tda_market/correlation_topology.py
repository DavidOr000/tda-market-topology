"""
Correlation Topology: Point Cloud Construction and Persistent Homology
======================================================================
Converts a multi-asset return matrix into a topological object via the
Vietoris-Rips complex, and extracts Betti numbers via persistent homology.

Mathematical pipeline
---------------------
1. Compute EWMA correlation matrix  Σ(ρ_ij)  on the asset return matrix.
2. Convert to topological distance:  d_ij = √(2(1 - ρ_ij))   (Mantegna 1999)
   This metric satisfies d ∈ [0, 2]:
   - d = 0 when ρ = 1   (perfectly correlated — same point in space)
   - d = √2 when ρ = 0  (uncorrelated — orthogonal)
   - d = 2 when ρ = -1  (anti-correlated — antipodal)
3. Build Vietoris-Rips complex at increasing radius ε:
   σ ∈ Rips(ε) ⟺ d(x_i, x_j) ≤ ε  ∀ x_i, x_j ∈ σ
4. Track births/deaths of topological features as ε grows:
   - β₀ (Betti-0): connected components  → market fragmentation
   - β₁ (Betti-1): 1-cycles (loops)      → herding / circular arbitrage
5. Persistence of a feature = (ε_death - ε_birth).
   Long-lived features are genuine market structure; short-lived ones are noise.

References
----------
Carlsson, G. (2009). Topology and data. Bulletin of the AMS, 46(2), 255-308.
Gidea, M., & Katz, Y. (2018). Topological data analysis of financial time series:
    landscapes of crashes. Physica A, 491, 820-834.
Mantegna, R.N. (1999). Hierarchical structure in financial markets.
    The European Physical Journal B, 11(1), 193-197.
Otter, N. et al. (2017). A roadmap for the computation of persistent homology.
    EPJ Data Science, 6(1), 1-38.
"""

import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── TDA imports with graceful fallback ────────────────────────────────────────
try:
    from ripser import ripser as _ripser
    _RIPSER_AVAILABLE = True
except ImportError:
    _RIPSER_AVAILABLE = False

try:
    from persim import plot_diagrams as _plot_diagrams  # noqa: F401
    _PERSIM_AVAILABLE = True
except ImportError:
    _PERSIM_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _union_find_betti(distance_matrix: np.ndarray, epsilon: float):
    """
    Estimate β₀ and β₁ via Union-Find on the ε-neighbourhood graph.

    For a graph G = (V, E) where E = {(i,j) : d_ij ≤ ε}:
      β₀ = number of connected components  (Euler characteristic)
      β₁ = |E| - |V| + β₀                 (cycle rank via Euler's formula)

    This is the fallback estimator when ripser is not installed.
    """
    n = distance_matrix.shape[0]
    adj = (distance_matrix <= epsilon) & (distance_matrix > 0)

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    edges = 0
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j]:
                union(i, j)
                edges += 1

    components = len(set(find(i) for i in range(n)))
    beta_1 = max(0, edges - (n - components))
    return int(components), int(beta_1)


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class CorrelationTopology:
    """
    Topological analysis of a multi-asset correlation network.

    Parameters
    ----------
    ewma_halflife : int
        Half-life for EWMA correlation weighting in trading days (default 21 ~ 1 month).
        Exponential decay ensures recent co-movements dominate.
    lookback : int
        Number of recent trading days used for the correlation window (default 60).
    """

    def __init__(self, ewma_halflife: int = 21, lookback: int = 60):
        self.ewma_halflife = ewma_halflife
        self.lookback      = lookback

    # ── Step 1 ────────────────────────────────────────────────────────────────

    def distance_matrix(self, returns: pd.DataFrame) -> np.ndarray:
        """
        Build the topological distance matrix from log-return data.

        Uses EWMA correlation (Mantegna 1999 metric):
            d_ij = √(2(1 - ρ_ij))

        Parameters
        ----------
        returns : pd.DataFrame
            Log-return matrix, shape (T, n_assets). Columns = asset tickers.

        Returns
        -------
        np.ndarray, shape (n_assets, n_assets), values in [0, 2].
        """
        buf = self.lookback * 2
        recent = returns.tail(buf) if len(returns) > buf else returns

        # EWMA covariance → correlation
        try:
            ewm_cov = recent.ewm(
                halflife=self.ewma_halflife,
                min_periods=max(10, self.ewma_halflife // 2)
            ).cov()
            last_date = ewm_cov.index.get_level_values(0)[-1]
            cov = ewm_cov.loc[last_date].values.astype(float)
        except Exception:
            # Manual weighted covariance fallback
            arr = recent.values.astype(float)
            T   = arr.shape[0]
            lam = 1.0 - 2.0 / (self.ewma_halflife + 1.0)
            t_vec = np.arange(T - 1, -1, -1, dtype=float)
            w = lam ** t_vec
            w /= w.sum()
            mu  = (w[:, None] * arr).sum(axis=0)
            dm  = arr - mu
            cov = (dm * w[:, None]).T @ dm

        var = np.diag(cov)
        var = np.where(var > 1e-12, var, 1e-12)
        vol = np.sqrt(var)
        rho = cov / np.outer(vol, vol)
        rho = (rho + rho.T) / 2.0
        np.fill_diagonal(rho, 1.0)
        rho = np.clip(np.nan_to_num(rho, nan=0.0), -1.0, 1.0)

        D = np.sqrt(np.clip(2.0 * (1.0 - rho), 0.0, 4.0))
        np.fill_diagonal(D, 0.0)
        return D

    # ── Step 2 ────────────────────────────────────────────────────────────────

    def persistent_homology(self, D: np.ndarray) -> Dict:
        """
        Compute persistent homology of the Vietoris-Rips complex.

        Parameters
        ----------
        D : np.ndarray
            Pre-computed distance matrix (n × n), as returned by distance_matrix().

        Returns
        -------
        dict with keys:
            diagrams  : list of persistence diagrams [dgm_H0, dgm_H1] (or None if fallback)
            betti_0   : persistence-weighted β₀ (float)
            betti_1   : persistence-weighted β₁ (float)
            method    : str — 'ripser' or 'union_find'
        """
        if _RIPSER_AVAILABLE:
            try:
                result = _ripser(D, metric='precomputed', maxdim=1)
                dgms   = result['dgms']

                # β₀: sum of finite persistences (the immortal component is excluded)
                d0       = dgms[0]
                finite_0 = d0[np.isfinite(d0[:, 1])]
                b0 = float(np.sum(finite_0[:, 1] - finite_0[:, 0])) if len(finite_0) else 0.0

                # β₁: sum of finite 1-cycle persistences
                b1 = 0.0
                if len(dgms) > 1:
                    d1       = dgms[1]
                    finite_1 = d1[np.isfinite(d1[:, 1])]
                    b1 = float(np.sum(finite_1[:, 1] - finite_1[:, 0])) if len(finite_1) else 0.0

                return dict(diagrams=dgms, betti_0=b0, betti_1=b1, method='ripser')

            except Exception as e:
                warnings.warn(f"ripser failed ({e}), using union-find fallback.")

        # Union-Find fallback at ε = 40th percentile of off-diagonal distances
        n   = D.shape[0]
        tri = D[np.triu_indices(n, k=1)]
        eps = float(np.percentile(tri, 40))
        b0, b1 = _union_find_betti(D, eps)
        return dict(diagrams=None, betti_0=float(b0), betti_1=float(b1), method='union_find')

    # ── Convenience ───────────────────────────────────────────────────────────

    def analyze(self, returns: pd.DataFrame) -> Dict:
        """
        One-call pipeline: returns → distance matrix → Betti numbers.

        Returns
        -------
        dict with keys: betti_0, betti_1, distance_matrix, diagrams, method, n_assets.
        """
        available = returns.dropna(axis=1, how='all').columns.tolist()
        if len(available) < 3:
            raise ValueError(f"Need ≥ 3 assets, got {len(available)}.")

        returns = returns[available].dropna()
        D       = self.distance_matrix(returns)
        hom     = self.persistent_homology(D)
        return dict(
            betti_0=hom['betti_0'],
            betti_1=hom['betti_1'],
            distance_matrix=D,
            diagrams=hom['diagrams'],
            method=hom['method'],
            n_assets=len(available),
            tickers=available,
        )
