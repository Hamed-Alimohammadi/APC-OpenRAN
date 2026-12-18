"""Deterministic three-specialist composer (Util, Energy, Distribution only)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

EXPERTS = ("Util", "Energy", "Distribution")
OBJECTIVES = ("utilisation", "energy", "distribution")


@dataclass(frozen=True)
class BottomLine:
    objective: str
    direction: str
    threshold: float
    observed_range: float

    def violation(self, value: float) -> float:
        """Unclipped violation normalized by the observed specialist range."""
        gap = self.threshold - value if self.direction == "min" else value - self.threshold
        return max(0.0, float(gap)) / max(float(self.observed_range), 1e-12)


def adjusted_weights(base_weights, values: Mapping[str, float], active: Mapping[str, BottomLine]):
    """Add normalized BL pressure to the matching expert, then L1 normalize.

    Pressure is capped at one observed specialist range.  There are no learned or
    tuned coefficients.  With no active/violated BL, the base intent is unchanged.
    """
    base = np.asarray(base_weights, dtype=np.float64)
    if base.shape != (3,) or np.any(base < 0) or not np.isclose(base.sum(), 1.0):
        raise ValueError("base_weights must be three non-negative values summing to one")
    pressure = np.zeros(3, dtype=np.float64)
    for i, objective in enumerate(OBJECTIVES):
        if objective in active:
            pressure[i] = min(1.0, active[objective].violation(float(values[objective])))
    raw = base + pressure
    return raw / raw.sum(), pressure


def hierarchical_weights(base_weights, values: Mapping[str, float],
                         active: Mapping[str, BottomLine]):
    """BL-first weights: intent if no violation, otherwise violated BLs only."""
    base = np.asarray(base_weights, dtype=np.float64)
    if base.shape != (3,) or np.any(base < 0) or not np.isclose(base.sum(), 1.0):
        raise ValueError("base_weights must be three non-negative values summing to one")
    violations = np.zeros(3, dtype=np.float64)
    for i, objective in enumerate(OBJECTIVES):
        if objective in active:
            violations[i] = active[objective].violation(float(values[objective]))
    violated = violations > 0.0
    count = int(violated.sum())
    if count == 0:
        return base.copy(), violations, "intent", 0
    weights = np.zeros(3, dtype=np.float64)
    if count == 1:
        weights[np.flatnonzero(violated)[0]] = 1.0
    else:
        weights[violated] = violations[violated] / violations[violated].sum()
    return weights, violations, "bl", count


def compose(probabilities, weights):
    matrix = np.asarray(probabilities, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if matrix.shape != (3, 4):
        raise ValueError("probabilities must have shape (3 experts, 4 actions)")
    result = weights @ matrix
    return result / max(float(result.sum()), 1e-12)


def compose_geometric(probabilities, weights, epsilon=1e-12):
    """Positive-expert-only weighted geometric/logit composition baseline."""
    matrix = np.asarray(probabilities, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if matrix.shape != (3, 4):
        raise ValueError("probabilities must have shape (3 experts, 4 actions)")
    if weights.shape != (3,) or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("weights must be three non-negative values summing to one")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive finite scalar")
    logits = weights @ np.log(matrix + float(epsilon))
    scores = np.exp(logits - np.max(logits))
    return scores / scores.sum()
