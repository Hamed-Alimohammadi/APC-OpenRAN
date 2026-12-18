"""Pre-action observations for each specialist."""
from __future__ import annotations

import numpy as np

from common.env import SplitEnv
from methods.common.state import (
    aggregate_du_utilisation_clipped,
    raw_total_du_remaining_ratio,
)

BASE_NAMES = (
    "current_ru_demand_fraction",
    "time_slot_phase",
    "current_path_min_remaining_fraction",
    "current_du_identity_fraction",
    "current_du_remaining_fraction",
    "cu_remaining_fraction",
    "remaining_demand_fraction",
    "remaining_ru_fraction",
    "remaining_current_du_demand_fraction",
)
ULB_NAMES = BASE_NAMES + (
    "aggregate_du_utilisation_clipped",
    "raw_total_du_remaining_ratio",
)
ENERGY_NAMES = BASE_NAMES + (
    "previous_split_fraction",
    "current_du_active_indicator",
)
STATE_DIM = 11


def state_names(objective: str) -> tuple[str, ...]:
    if objective == "Energy Consumption":
        return ENERGY_NAMES
    if objective in ("Utilisation", "Load Imbalance"):
        return ULB_NAMES
    raise KeyError(objective)


def objective_state(env: SplitEnv, objective: str) -> np.ndarray:
    """Return the exact 11-feature state without changing the environment."""
    before = (
        int(env.ru), int(env.ru_pos), np.asarray(env.du_rem).copy(), float(env.cu_rem),
        np.asarray(env.link_rem).copy(), np.asarray(env.prev_actions).copy(),
        len(env.episode_rows),
    )
    base = np.asarray(SplitEnv._get_state(env), dtype=np.float32)
    if base.shape != (9,):
        raise RuntimeError(f"Expected nine base features, got {base.shape}")
    if objective == "Energy Consumption":
        ru = int(env.ru)
        du = int(env.topo.ru_to_du[ru])
        extra = (
            float(env.prev_actions[ru]) / max(int(env.cfg.action_dim) - 1, 1),
            float(env.du_load_slot_du[int(env.ts), du] > 0.0),
        )
    elif objective in ("Utilisation", "Load Imbalance"):
        extra = (aggregate_du_utilisation_clipped(env), raw_total_du_remaining_ratio(env))
    else:
        raise KeyError(objective)
    result = np.concatenate((base, np.asarray(extra, dtype=np.float32))).astype(np.float32, copy=False)
    after = (
        int(env.ru), int(env.ru_pos), np.asarray(env.du_rem), float(env.cu_rem),
        np.asarray(env.link_rem), np.asarray(env.prev_actions), len(env.episode_rows),
    )
    unchanged = (
        before[0] == after[0] and before[1] == after[1]
        and np.array_equal(before[2], after[2]) and before[3] == after[3]
        and np.array_equal(before[4], after[4]) and np.array_equal(before[5], after[5])
        and before[6] == after[6]
    )
    if result.shape != (STATE_DIM,) or not np.isfinite(result).all() or not unchanged:
        raise RuntimeError("Invalid or mutating objective-specific state")
    return result


def state_audit_rows() -> list[dict]:
    definitions = {
        "current_ru_demand_fraction": ("current RU demand / 120 Mbps", "120 Mbps"),
        "time_slot_phase": ("TS index / (N_TS - 1)", "N_TS - 1"),
        "current_path_min_remaining_fraction": ("minimum remaining current-path link capacity / link capacity", "link capacity"),
        "current_du_identity_fraction": ("current O-DU identity / (N_DU - 1)", "N_DU - 1"),
        "current_du_remaining_fraction": ("current O-DU raw remaining compute / O-DU capacity", "O-DU capacity"),
        "cu_remaining_fraction": ("O-CU raw remaining compute / O-CU capacity", "O-CU capacity"),
        "remaining_demand_fraction": ("known current-and-unprocessed TS demand / 9360 Mbps", "9360 Mbps"),
        "remaining_ru_fraction": ("remaining RU count including current RU / 100", "100 RUs"),
        "remaining_current_du_demand_fraction": ("known current-and-unprocessed demand for current O-DU / 9360 Mbps", "9360 Mbps"),
        "aggregate_du_utilisation_clipped": ("sum clipped O-DU used capacity / sum O-DU capacity", "total O-DU capacity"),
        "raw_total_du_remaining_ratio": ("sum raw O-DU remaining capacity / sum O-DU capacity", "total O-DU capacity"),
        "previous_split_fraction": ("current RU previous split / 3", "3"),
        "current_du_active_indicator": ("one iff current O-DU has positive load before current action", "binary"),
    }
    rows = []
    for objective in ("Utilisation", "Energy Consumption", "Load Imbalance"):
        for position, name in enumerate(state_names(objective), 1):
            definition, normalization = definitions[name]
            rows.append({
                "objective": objective,
                "position": position,
                "feature": name,
                "definition": definition,
                "normalization": normalization,
                "timing": "pre-action at current RU",
                "known_batch_summary": int(name in {"remaining_demand_fraction", "remaining_ru_fraction", "remaining_current_du_demand_fraction"}),
                "validation_derived": 0,
                "post_action": 0,
                "unknown_future": 0,
                "dimension": STATE_DIM,
            })
    return rows

