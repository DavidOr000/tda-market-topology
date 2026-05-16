"""
Takens Embedding for Single-Asset Topological Analysis
=======================================================
For a *single* asset, there is no multi-asset correlation network to analyse.
The Takens delay-embedding theorem (Takens 1981) provides a principled way to
reconstruct the topology of a dynamical system from a univariate time series.

Takens' Theorem (informal)
--------------------------
Given a smooth dynamical system on a manifold M, and a scalar observation
function h: M → ℝ, the delay-embedding map:

    Φ_d(t) = [h(t), h(t + τ), h(t + 2τ), ..., h(t + (d-1)τ)]

is generically an *embedding* of M into ℝ^d for d ≥ 2 dim(M) + 1.

Applied to finance: the time-delay reconstruction of a return series creates
a point cloud in ℝ^d whose *shape* (topology) reflects the underlying market
dynamics — momentum, mean-reversion, or chaotic switching.

Topological signatures
----------------------
- Momentum (trend): point cloud is *elongated* — low β₁, low β₀.
- Mean-reversion: point cloud forms a *loop* — β₁ ≥ 1 (detected cycle).
- Fragmented / gapped: point cloud has *multiple components* — β₀ > 1.

References
----------
Takens, F. (1981). Detecting strange attractors in turbulence.
    Lecture Notes in Mathematics, 898, 366-381.
Gidea, M., & Katz, Y. (2018). Topological data analysis of financial time series.
    Physica A, 491, 820-834.
Pereira, C.M.M., & de Mello, R.F. (2015). Persistent homology for time series
    and spatial data clustering. Expert Systems with Applications, 42(15), 6026-6038.
"""

from typing import Dict

import numpy as np

try:
    from ripser import ripser as _ripser
    _RIPSER_AVAILABLE = True
except ImportError:
    _RIPSER_AVAILABLE = False


def _union_find_betti(D: np.ndarray, eps: float):
    n = D.shape[0]
    adj = (D <= eps) & (D > 0)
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

    comps = len(set(find(i) for i in range(n)))
    return comps, max(0, edges - (n - comps))


class TakensEmbedding:
    """
    Topological analysis of a univariate return series via Takens delay embedding.

    Parameters
    ----------
    embedding_dim : int
        Embedding dimension d (default 5). Rule of thumb: d ≥ 2 × system_dim + 1.
    delay : int
        Time delay τ in bars (default 1).
    n_points : int
        Number of most-recent embedded points to use (default 30).
    persist_threshold_frac : float
        Minimum persistence as a fraction of the point-cloud range to be counted
        as a real feature (default 0.10 = 10%).
    """

    def __init__(
        self,
        embedding_dim: int = 5,
        delay: int = 1,
        n_points: int = 30,
        persist_threshold_frac: float = 0.10,
    ):
        self.d       = embedding_dim
        self.delay   = delay
        self.n_pts   = n_points
        self.p_frac  = persist_threshold_frac

    def embed(self, series: np.ndarray) -> np.ndarray:
        """
        Build the delay-embedding point cloud from a univariate series.

        Parameters
        ----------
        series : np.ndarray
            1-D array of log-returns (or any scalar time series).

        Returns
        -------
        np.ndarray, shape (n_points, embedding_dim).
            Each row i is [x_i, x_{i+τ}, ..., x_{i+(d-1)τ}].
        """
        # Robust normalisation (MAD — resistant to outliers)
        med  = float(np.median(series))
        mad  = float(np.median(np.abs(series - med))) + 1e-8
        x    = (series - med) / mad

        n_embedded = len(x) - (self.d - 1) * self.delay
        if n_embedded < 5:
            raise ValueError(
                f"Series too short: need ≥ {(self.d-1)*self.delay + 5} obs, got {len(series)}."
            )

        points = np.stack(
            [x[i : i + self.d * self.delay : self.delay] for i in range(n_embedded)]
        )

        # Use most-recent n_pts points
        if len(points) > self.n_pts:
            points = points[-self.n_pts :]

        return points

    def analyze(self, series: np.ndarray) -> Dict:
        """
        Full pipeline: embed → distance matrix → persistent homology → Betti numbers.

        Parameters
        ----------
        series : np.ndarray
            Log-return series for a single asset.

        Returns
        -------
        dict with keys:
            betti_0, betti_1  : float — persistence-weighted Betti numbers
            diagrams          : persistence diagrams (or None if fallback)
            point_cloud       : np.ndarray — the embedded point cloud
            method            : str
            interpretation    : str — human-readable topology summary
        """
        points = self.embed(series)
        n      = len(points)

        # Euclidean distance matrix
        D = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                d_ij = float(np.linalg.norm(points[i] - points[j]))
                D[i, j] = d_ij
                D[j, i] = d_ij

        # Threshold based on distance matrix scale (not raw point values).
        # Persistence is measured in distance space; using the point-value range
        # systematically underestimates the threshold for 5D+ embeddings.
        off_diag = D[np.triu_indices(n, k=1)]
        D_max  = float(off_diag.max()) if len(off_diag) > 0 else 1.0
        thresh = max(0.01, D_max * self.p_frac)

        diagrams = None
        if _RIPSER_AVAILABLE:
            try:
                res    = _ripser(points, maxdim=1)
                diagrams = res['dgms']

                d0      = diagrams[0]
                fin0    = d0[np.isfinite(d0[:, 1])]
                # Count only components whose death time is above the 75th percentile
                # of all finite death times — avoids counting noise components.
                if len(fin0) > 0:
                    death_thr = float(np.percentile(fin0[:, 1], 75))
                    b0 = 1 + int(np.sum(fin0[:, 1] > death_thr))
                else:
                    b0 = 1

                b1 = 0
                if len(diagrams) > 1 and len(diagrams[1]) > 0:
                    d1   = diagrams[1]
                    fin1 = d1[np.isfinite(d1[:, 1])]
                    b1   = int(np.sum((fin1[:, 1] - fin1[:, 0]) > thresh))

            except Exception:
                diagrams = None
                eps = float(np.median(D[D > 0]) * 0.6) if np.any(D > 0) else 0.1
                b0, b1 = _union_find_betti(D, eps)
        else:
            eps = float(np.median(D[D > 0]) * 0.6) if np.any(D > 0) else 0.1
            b0, b1 = _union_find_betti(D, eps)

        # Interpret
        if b0 > 1:
            interpretation = f"FRAGMENTED: β₀={b0} components — price gap or liquidity break."
        elif b1 >= 1:
            interpretation = f"CYCLIC: β₁={b1} loop(s) — mean-reversion / herding cycle detected."
        else:
            interpretation = f"MOMENTUM: β₀=1, β₁=0 — clean directional trajectory."

        return dict(
            betti_0=float(b0),
            betti_1=float(b1),
            diagrams=diagrams,
            point_cloud=points,
            distance_matrix=D,
            method='ripser_takens' if (_RIPSER_AVAILABLE and diagrams is not None) else 'union_find_takens',
            interpretation=interpretation,
        )
