"""Frozen final thirteen-feature causal union state."""
from __future__ import annotations

import numpy as np

from common.env import SplitEnv
from methods.common.state import aggregate_du_utilisation_clipped, raw_total_du_remaining_ratio

FINAL_STATE_NAMES = (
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
    "current_du_active_indicator",
    "aggregate_du_utilisation_clipped",
    "raw_total_du_remaining_ratio",
)
FINAL_STATE_DIM = len(FINAL_STATE_NAMES)

DEFINITIONS = {
    "current_ru_demand_fraction": ("current RU demand / 120 Mbps", "120 Mbps"),
    "time_slot_phase": ("TS index / (N_TS - 1)", "N_TS - 1"),
    "current_path_min_remaining_fraction": ("minimum remaining current-path link capacity / link capacity", "link capacity"),
    "current_du_identity_fraction": ("current O-DU identity / (N_DU - 1)", "N_DU - 1"),
    "current_du_remaining_fraction": ("current O-DU raw remaining compute / O-DU capacity", "O-DU capacity"),
    "cu_remaining_fraction": ("O-CU raw remaining compute / O-CU capacity", "O-CU capacity"),
    "remaining_demand_fraction": ("known current-and-unprocessed TS demand / 9360 Mbps", "9360 Mbps"),
    "remaining_ru_fraction": ("remaining RU count including current RU / 100", "100 RUs"),
    "remaining_current_du_demand_fraction": ("known current-and-unprocessed demand for current O-DU / 9360 Mbps", "9360 Mbps"),
    "previous_split_fraction": ("current RU previous split / 3", "3"),
    "current_du_active_indicator": ("one iff current O-DU has positive load before current action", "binary"),
    "aggregate_du_utilisation_clipped": ("sum clipped O-DU used capacity / total O-DU capacity", "total O-DU capacity"),
    "raw_total_du_remaining_ratio": ("sum raw O-DU remaining capacity / total O-DU capacity", "total O-DU capacity"),
}


def _snapshot(env: SplitEnv):
    return (
        int(env.ru), int(env.ru_pos), np.asarray(env.du_rem).copy(), float(env.cu_rem),
        np.asarray(env.link_rem).copy(), np.asarray(env.prev_actions).copy(), len(env.episode_rows),
    )


def final_physical_state(env: SplitEnv) -> np.ndarray:
    """Construct the final union state without mutating the environment."""
    before = _snapshot(env)
    base = np.asarray(SplitEnv._get_state(env), dtype=np.float32)
    if base.shape != (9,):
        raise RuntimeError(f"Expected nine base features, got {base.shape}")
    ru, ts = int(env.ru), int(env.ts)
    du = int(env.topo.ru_to_du[ru])
    extras = np.asarray([
        float(env.prev_actions[ru]) / max(int(env.cfg.action_dim) - 1, 1),
        float(env.du_load_slot_du[ts, du] > 0.0),
        aggregate_du_utilisation_clipped(env),
        raw_total_du_remaining_ratio(env),
    ], dtype=np.float32)
    result = np.concatenate((base, extras)).astype(np.float32, copy=False)
    after = _snapshot(env)
    unchanged = (
        before[0] == after[0] and before[1] == after[1]
        and np.array_equal(before[2], after[2]) and before[3] == after[3]
        and np.array_equal(before[4], after[4]) and np.array_equal(before[5], after[5])
        and before[6] == after[6]
    )
    if result.shape != (FINAL_STATE_DIM,) or not np.isfinite(result).all() or not unchanged:
        raise RuntimeError("Invalid or mutating final union state")
    return result


def audit_rows() -> list[dict]:
    rows = []
    batch = {"remaining_demand_fraction", "remaining_ru_fraction", "remaining_current_du_demand_fraction"}
    for position, name in enumerate(FINAL_STATE_NAMES, 1):
        definition, normalization = DEFINITIONS[name]
        rows.append({
            "position": position, "feature": name, "definition": definition,
            "normalization": normalization, "timing": "pre-action current RU",
            "causal": True, "known_batch_summary": name in batch,
            "candidate_action_dependent": False, "post_action": False,
            "validation_derived": False, "realized_future": False,
        })
    return rows

