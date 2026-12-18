"""Locked common state and unchanged native frozen-specialist observations."""
from __future__ import annotations

import numpy as np

from common.env import SplitEnv


COMMON_STATE_NAMES = (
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
    "current_du_active",
    "aggregate_du_utilisation",
    "aggregate_cu_utilisation",
)


def common_physical_state(env) -> np.ndarray:
    """Return the exact 13-feature causal pre-action physical vector."""
    base = np.asarray(SplitEnv._get_state(env), dtype=np.float32)
    if base.shape != (9,):
        raise RuntimeError(f"Expected nine base features, got {base.shape}")
    ru, ts = int(env.ru), int(env.ts)
    du = int(env.topo.ru_to_du[ru])
    previous_split = float(env.prev_actions[ru]) / max(env.cfg.action_dim - 1, 1)
    current_du_active = float(env.du_load_slot_du[ts, du] > 0)
    _, aggregate_du, aggregate_cu = env._dist_norm_current()
    result = np.concatenate([
        base,
        np.asarray([
            previous_split, current_du_active, aggregate_du, aggregate_cu,
        ], dtype=np.float32),
    ]).astype(np.float32, copy=False)
    if result.shape != (13,) or not np.isfinite(result).all():
        raise RuntimeError("Invalid common physical state")
    return result


def expert_native_states(env) -> dict[str, np.ndarray]:
    """Reconstruct the observation expected by each checkpoint."""
    base = np.asarray(SplitEnv._get_state(env), dtype=np.float32)
    dist, du_util, cu_util = env._dist_norm_current()
    remaining = float(np.clip(
        np.sum(env.du_rem) / max(env.cfg.num_du * env.cfg.max_du_cap, 1e-12),
        -1.0, 1.0,
    ))
    energy = np.asarray(env._get_state(), dtype=np.float32)
    result = {
        "Util": base,
        "Energy": energy,
        "Distribution": np.concatenate([
            base, np.asarray([dist, du_util, cu_util, remaining], dtype=np.float32),
        ]).astype(np.float32, copy=False),
    }
    expected = {"Util": 9, "Energy": 11, "Distribution": 13}
    if {key: len(value) for key, value in result.items()} != expected:
        raise RuntimeError("Frozen specialist native observation dimensions changed")
    return result
