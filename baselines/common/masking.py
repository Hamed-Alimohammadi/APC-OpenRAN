"""Single common immediate physical-feasibility filtering layer."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from common.action_masking import project_actions


@dataclass(frozen=True)
class FilterResult:
    raw_probabilities: np.ndarray
    filtered_probabilities: np.ndarray
    projection: dict
    effective_mask: np.ndarray
    raw_action: int
    fallback: bool


def _probabilities(values) -> np.ndarray:
    probs = np.asarray(values, dtype=np.float64)
    if probs.shape != (4,) or not np.isfinite(probs).all() or np.any(probs < 0):
        raise ValueError("Expected four finite nonnegative action probabilities")
    total = float(probs.sum())
    if total <= 0:
        raise ValueError("Action probabilities must have positive mass")
    probs = probs / total
    return probs


def filter_with_projection(probabilities, projection) -> FilterResult:
    """Apply the locked feasible mask or minimum-violation candidate mask."""
    raw = _probabilities(probabilities)
    valid = np.asarray(projection["valid"], dtype=bool)
    if valid.shape != (4,):
        raise ValueError("Projection must contain a four-element valid mask")
    fallback = not bool(valid.any())
    if fallback:
        scores = np.asarray(projection["score"], dtype=np.float64)
        effective = np.isclose(scores, scores.min(), rtol=0.0, atol=1e-12)
    else:
        effective = valid.copy()
    if not bool(effective.any()):
        raise RuntimeError("Effective behavior mask must be nonempty")
    filtered = np.where(effective, raw, 0.0)
    mass = float(filtered.sum())
    if mass <= 0.0:
        filtered = effective.astype(np.float64) / float(effective.sum())
    else:
        filtered /= mass
    filtered[~effective] = 0.0
    return FilterResult(
        raw_probabilities=raw,
        filtered_probabilities=filtered,
        projection=projection,
        effective_mask=effective,
        raw_action=int(np.argmax(raw)),
        fallback=fallback,
    )


def project_and_filter(env, probabilities) -> FilterResult:
    return filter_with_projection(probabilities, project_actions(env, tolerance=1e-9))


def operational_action(result: FilterResult) -> int:
    """First-index deterministic argmax over the effective distribution."""
    return int(np.argmax(result.filtered_probabilities))


def stochastic_training_action(result: FilterResult, rng: np.random.Generator):
    """Draw once when feasible; use deterministic fallback when none is feasible."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("A dedicated numpy.random.Generator is required")
    if result.fallback:
        action = operational_action(result)
        draws = 0
    else:
        action = int(rng.choice(4, p=result.filtered_probabilities))
        draws = 1
    log_probability = float(math.log(max(result.filtered_probabilities[action], 1e-300)))
    return action, log_probability, result.effective_mask.copy(), draws


def raw_diagnostic_action(probabilities) -> int:
    return int(np.argmax(_probabilities(probabilities)))
