"""Efficiency Gain — Microsoft's metric for comparing training efficiency.

EG measures how much more compute a baseline would need to match
a candidate model's performance.

EG > 1.0 = candidate is more efficient
EG = 1.3 = baseline needs 30% more compute
EG < 1.0 = candidate is worse

Author: RavenX LLC / @DeadByDawn101
Reference: MAI-Thinking-1, Section 2.2.2
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class ScalingLaw:
    """Fitted scaling law: L = A * C^(-alpha) + E"""
    A: float      # Scaling coefficient
    alpha: float  # Scaling exponent
    E: float      # Irreducible loss

    def predict(self, cost: float) -> float:
        return self.A * (cost ** (-self.alpha)) + self.E

    def inverse(self, loss: float) -> float:
        if loss <= self.E:
            return float("inf")
        return ((loss - self.E) / self.A) ** (-1.0 / self.alpha)


def fit_scaling_law(costs: list, losses: list) -> ScalingLaw:
    """Fit L = A * C^(-alpha) + E to observed data."""
    from scipy.optimize import curve_fit

    def model(C, A, alpha, E):
        return A * np.array(C) ** (-alpha) + E

    popt, _ = curve_fit(
        model, costs, losses,
        p0=[1.0, 0.1, min(losses) * 0.9],
        bounds=([0, 0, 0], [np.inf, 1, max(losses)]),
    )
    return ScalingLaw(A=popt[0], alpha=popt[1], E=popt[2])


def efficiency_gain(
    baseline_law: ScalingLaw,
    candidate_loss: float,
    candidate_cost: float,
) -> float:
    """Compute efficiency gain.

    Returns: EG ratio (>1.0 = candidate is better)
    """
    baseline_cost = baseline_law.inverse(candidate_loss)
    return baseline_cost / candidate_cost
