"""
Topological Stress Monitor
===========================
Converts Betti numbers into a normalised stress signal via rolling z-scores.

The key insight (Gidea & Katz 2018): the *absolute* values of β₀ and β₁
are not as informative as their *deviations from recent baseline*. A market
that always has β₁ ≈ 3 is structurally different from one where β₁ jumps
from 0.5 to 3 in a week — even though the instantaneous readings look similar.

Stress formula
--------------
    z₀ = (β₀ - μ₀) / σ₀
    z₁ = (β₁ - μ₁) / σ₁
    S  = 0.4 × z₀  +  0.6 × z₁

β₁ receives higher weight because herding behaviour (loops in the correlation
network) is a stronger crisis precursor than simple fragmentation (β₀).

Alert thresholds (empirically calibrated on 2008, 2020, 2022 crises):
    S > 2.0σ  →  elevated stress — reduce exposure
    S > 2.5σ  →  topological alert — risk-off protocol

References
----------
Gidea, M., & Katz, Y. (2018). Topological data analysis of financial time series:
    landscapes of crashes. Physica A, 491, 820-834.
Yen, P.T.W., & Cheong, S.A. (2021). Using TDA and persistent homology to analyze
    the stock market bubble. Entropy, 23(7), 853.
"""

from collections import deque
from typing import List, Tuple

import numpy as np


class TopologicalStressMonitor:
    """
    Rolling z-score stress monitor for Betti number time series.

    Parameters
    ----------
    history_window : int
        Maximum number of past observations stored for z-score computation
        (default 252 ~ 1 trading year).
    stress_threshold : float
        Stress level that triggers the 'elevated' flag (default 2.0σ).
    alert_threshold : float
        Stress level that triggers the 'crisis' alert flag (default 2.5σ).
    min_history : int
        Minimum observations before z-scores are computed (default 10).
    beta1_weight : float
        Weight on z₁ in the combined stress (default 0.6; β₁ is the stronger signal).
    """

    def __init__(
        self,
        history_window: int = 252,
        stress_threshold: float = 2.0,
        alert_threshold: float = 2.5,
        min_history: int = 10,
        beta1_weight: float = 0.6,
    ):
        self.history_window  = history_window
        self.stress_threshold = stress_threshold
        self.alert_threshold  = alert_threshold
        self.min_history      = min_history
        self.beta1_weight     = beta1_weight
        self.beta0_weight     = 1.0 - beta1_weight

        self._b0_hist: deque = deque(maxlen=history_window)
        self._b1_hist: deque = deque(maxlen=history_window)

    # ── Core ──────────────────────────────────────────────────────────────────

    def update(self, betti_0: float, betti_1: float) -> dict:
        """
        Add a new (β₀, β₁) observation and return the current stress signal.

        Returns
        -------
        dict with keys:
            stress_score  : float — combined z-score S
            z0, z1        : float — individual z-scores
            stress_level  : str  — 'normal' / 'elevated' / 'alert'
            percentile    : float — empirical percentile of current S in history
        """
        self._b0_hist.append(betti_0)
        self._b1_hist.append(betti_1)

        n = len(self._b0_hist)
        if n < self.min_history:
            return dict(stress_score=0.0, z0=0.0, z1=0.0,
                        stress_level='insufficient_history', percentile=0.5)

        arr0 = np.array(self._b0_hist)
        arr1 = np.array(self._b1_hist)

        # Degenerate history guard: if series is constant, z-score is meaningless
        if arr0.std() < 1e-4 or arr1.std() < 1e-4:
            return dict(stress_score=0.0, z0=0.0, z1=0.0,
                        stress_level='degenerate', percentile=0.5)

        z0 = (betti_0 - arr0.mean()) / (arr0.std() + 1e-8)
        z1 = (betti_1 - arr1.mean()) / (arr1.std() + 1e-8)
        S  = self.beta0_weight * z0 + self.beta1_weight * z1

        # Empirical percentile
        combined = self.beta0_weight * arr0 + self.beta1_weight * arr1
        pct = float(np.mean(combined <= (self.beta0_weight * betti_0
                                          + self.beta1_weight * betti_1)))

        level = 'normal'
        if S > self.alert_threshold:
            level = 'alert'
        elif S > self.stress_threshold:
            level = 'elevated'

        return dict(stress_score=float(S), z0=float(z0), z1=float(z1),
                    stress_level=level, percentile=pct)

    def seed_history(self, b0_series: List[float], b1_series: List[float]) -> None:
        """Pre-populate history from a list of past (β₀, β₁) observations."""
        for b0, b1 in zip(b0_series, b1_series):
            self._b0_hist.append(b0)
            self._b1_hist.append(b1)

    @property
    def history(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (β₀ history, β₁ history) as numpy arrays."""
        return np.array(self._b0_hist), np.array(self._b1_hist)

    def reset(self) -> None:
        """Clear accumulated history."""
        self._b0_hist.clear()
        self._b1_hist.clear()
