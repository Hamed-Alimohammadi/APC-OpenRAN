"""Twelve-feature pre-action physical observation."""
from __future__ import annotations

import numpy as np

from common.env import SplitEnv


PHYSICAL_STATE_NAMES = (
    "current_ru_demand_fraction",
    "time_slot_phase",
    "current_path_min_remaining_fraction",
    "current_du_identity_fraction",
    "current_du_remaining_fraction",
    "cu_remaining_fraction",
    "remaining_demand_fraction",
    "remaining_ru_fraction",
    "remaining_current_du_demand_fraction",
    "previous_split_fraction",
    "aggregate_du_utilisation_clipped",
    "raw_total_du_remaining_ratio",
)
PHYSICAL_STATE_DIM = len(PHYSICAL_STATE_NAMES)


def _total_du_capacity(env: SplitEnv) -> float:
    total_capacity = float(env.cfg.num_du) * float(env.cfg.du_init_cap)
    if not np.isfinite(total_capacity) or total_capacity <= 0.0:
        raise ValueError("Total O-DU capacity must be positive and finite")
    return total_capacity


def aggregate_du_utilisation_clipped(env: SplitEnv) -> float:
    """Return capacity-weighted aggregate O-DU utilisation with per-DU clipping."""
    total_capacity = _total_du_capacity(env)
    remaining = np.asarray(env.du_rem, dtype=np.float64)
    used = np.clip(float(env.cfg.du_init_cap) - remaining, 0.0, float(env.cfg.du_init_cap))
    value = float(np.sum(used, dtype=np.float64) / total_capacity)
    if not np.isfinite(value):
        raise RuntimeError("Clipped aggregate O-DU utilisation is non-finite")
    return value


def raw_total_du_remaining_ratio(env: SplitEnv) -> float:
    """Return sum(raw O-DU remaining capacity) divided by total O-DU capacity."""
    total_capacity = _total_du_capacity(env)
    raw_remaining = float(np.sum(np.asarray(env.du_rem, dtype=np.float64), dtype=np.float64))
    value = raw_remaining / total_capacity
    if not np.isfinite(value):
        raise RuntimeError("Raw total O-DU remaining-capacity ratio is non-finite")
    return float(value)


def aggregate_du_load_ratio(env: SplitEnv) -> float:
    """Derived raw O-DU load ratio; retained as a non-state audit helper."""
    return float(1.0 - raw_total_du_remaining_ratio(env))


def common_physical_state(env: SplitEnv) -> np.ndarray:
    """Construct the shared causal pre-action state without mutating ``env``."""
    base = np.asarray(SplitEnv._get_state(env), dtype=np.float32)
    if base.shape != (9,):
        raise RuntimeError(f"Expected the nine causal base features, got {base.shape}")
    ru = int(env.ru)
    previous_split = float(env.prev_actions[ru]) / max(int(env.cfg.action_dim) - 1, 1)
    result = np.concatenate([base, np.asarray([
        previous_split,
        aggregate_du_utilisation_clipped(env),
        raw_total_du_remaining_ratio(env),
    ], dtype=np.float32)]).astype(np.float32, copy=False)
    if result.shape != (PHYSICAL_STATE_DIM,) or not np.isfinite(result).all():
        raise RuntimeError("Invalid protocol-v3.5 physical state")
    return result
