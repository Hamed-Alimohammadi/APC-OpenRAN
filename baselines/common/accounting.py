"""Corrected Reference-Core-equivalent KPI and physical accounting."""
from __future__ import annotations

import numpy as np


RC_POWER = {
    "du_static": 60.0,
    "du_dynamic": 140.0,
    "cu_static": 768.0,
    "cu_dynamic": 1792.0,
    "network": 5.0,
}
PHYSICAL_TOLERANCE = 1e-10


def ts_accounting(env, ts: int, decision_diagnostics: list[dict] | None = None) -> dict:
    ts = int(ts)
    duration = float(env.cfg.slot_duration_for(ts))
    loads = np.asarray(env.du_load_slot_du[ts], dtype=np.float64)
    cu_load = float(env.cu_load_slot[ts])
    traffic = float(env.traffic_slot[ts])
    migration = sum(
        float(row["migration_energy"]) for row in env.episode_rows
        if int(row["ts"]) == ts
    )
    du_static = duration * RC_POWER["du_static"] * float((loads > 0).sum())
    du_dynamic = duration * RC_POWER["du_dynamic"] * float(loads.sum() / env.cfg.du_init_cap)
    cu_static = duration * RC_POWER["cu_static"]
    cu_dynamic = duration * RC_POWER["cu_dynamic"] * cu_load / env.cfg.cu_init_cap
    network = duration * RC_POWER["network"] * traffic
    operational = du_static + du_dynamic + cu_dynamic + network
    controllable = operational + migration
    gross = controllable + cu_static
    imbalance, _, cu_util = env._dist_norm_current()
    metrics = env.episode_metrics()
    violations = {
        key: float(metrics[f"{key}_violation_norm"])
        for key in ("du", "cu", "link", "delay")
    }
    rows = list(decision_diagnostics or [])
    actions = np.asarray([row["selected_action"] for row in rows], dtype=np.int64)
    fallback = np.asarray([row["fallback"] for row in rows], dtype=np.float64)
    intervention = np.asarray([row["safety_intervention"] for row in rows], dtype=np.float64)
    unsafe_top = np.asarray([row["unsafe_top"] for row in rows], dtype=np.float64)
    unsafe_mass = np.asarray([row["unsafe_probability_mass"] for row in rows], dtype=np.float64)
    feasible = max(violations.values()) <= PHYSICAL_TOLERANCE and not bool(fallback.sum())
    return {
        "TS": ts,
        "ts_feasible": int(feasible),
        "fallback_rate": float(fallback.mean()) if len(fallback) else 0.0,
        **{f"{key}_violation": value for key, value in violations.items()},
        "odu_utilisation": float(loads.mean() / env.cfg.du_init_cap),
        "ocu_utilisation": float(cu_util),
        "operational_energy_mj": operational / 1e6,
        "migration_energy_mj": migration / 1e6,
        "controllable_energy_mj": controllable / 1e6,
        "gross_energy_mj": gross / 1e6,
        "cu_static_energy_mj": cu_static / 1e6,
        "odu_static_energy_mj": du_static / 1e6,
        "odu_dynamic_energy_mj": du_dynamic / 1e6,
        "ocu_dynamic_energy_mj": cu_dynamic / 1e6,
        "network_energy_mj": network / 1e6,
        "du_cu_load_imbalance": float(imbalance),
        "computation_cost": float(metrics["comp_cost_avg"]),
        "active_odus": int((loads > 0).sum()),
        "minimum_du_headroom": float(np.min(env.du_rem)),
        "mean_du_headroom": float(np.mean(env.du_rem)),
        "cu_headroom": float(env.cu_rem),
        "minimum_link_headroom": float(np.min(env.link_rem)),
        "mean_link_headroom": float(np.mean(env.link_rem)),
        "unsafe_top_rate": float(unsafe_top.mean()) if len(unsafe_top) else 0.0,
        "unsafe_probability_mass": float(unsafe_mass.mean()) if len(unsafe_mass) else 0.0,
        "intervention_rate": float(intervention.mean()) if len(intervention) else 0.0,
        **{
            f"action_share_{name}": float(np.mean(actions == index)) if len(actions) else 0.0
            for index, name in enumerate((
                "fully_distributed", "du_dominant", "hybrid", "fully_centralised",
            ))
        },
        "inference_runtime_s": float(sum(row.get("inference_runtime_s", 0.0) for row in rows)),
        "environment_runtime_s": float(sum(row.get("environment_runtime_s", 0.0) for row in rows)),
        "objective_values_valid": bool(feasible),
    }


def macro_accounting(ts_rows: list[dict]) -> dict:
    if len(ts_rows) != 5:
        raise ValueError("A macro must contain exactly five TS records")
    mean_fields = (
        "ts_feasible", "fallback_rate", "odu_utilisation", "ocu_utilisation",
        "du_cu_load_imbalance", "computation_cost", "active_odus",
        "unsafe_top_rate", "unsafe_probability_mass", "intervention_rate",
        "action_share_fully_distributed", "action_share_du_dominant",
        "action_share_hybrid", "action_share_fully_centralised",
    )
    sum_fields = (
        "operational_energy_mj", "migration_energy_mj", "controllable_energy_mj",
        "gross_energy_mj", "cu_static_energy_mj", "odu_static_energy_mj",
        "odu_dynamic_energy_mj", "ocu_dynamic_energy_mj", "network_energy_mj",
        "inference_runtime_s", "environment_runtime_s",
    )
    result = {
        "five_slot_feasible": int(all(row["ts_feasible"] for row in ts_rows)),
        "objective_values_valid": bool(all(row["objective_values_valid"] for row in ts_rows)),
    }
    for name in mean_fields:
        result[name if name != "ts_feasible" else "ts_feasibility"] = float(np.mean([row[name] for row in ts_rows]))
    for name in sum_fields:
        result[name] = float(sum(row[name] for row in ts_rows))
    for name in ("du_violation", "cu_violation", "link_violation", "delay_violation"):
        result[name] = float(max(row[name] for row in ts_rows))
    return result
