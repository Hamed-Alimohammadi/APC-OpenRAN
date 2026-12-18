"""Baseline identifiers and output schemas."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RunIdentifiers:
    method_id: str
    preference_id: str
    request_id: str
    ppo_seed: int
    training_order_seed: int
    macro_index: int
    traffic_sha256: str
    ru_order_sha256: str

    def record(self) -> dict:
        return asdict(self)


IDENTIFIER_FIELDS = (
    "method_id", "preference_id", "request_id", "ppo_seed",
    "training_order_seed", "macro_index", "traffic_sha256",
    "ru_order_sha256",
)

DECISION_SCHEMA = IDENTIFIER_FIELDS + (
    "TS", "RU_position", "RU_id", "mode", "raw_action",
    "selected_action", "fallback", "safety_intervention",
    "unsafe_top", "unsafe_probability_mass", "effective_mask_a0",
    "effective_mask_a1", "effective_mask_a2", "effective_mask_a3",
    "raw_probability_a0", "raw_probability_a1", "raw_probability_a2",
    "raw_probability_a3", "filtered_probability_a0",
    "filtered_probability_a1", "filtered_probability_a2",
    "filtered_probability_a3", "inference_runtime_s",
    "environment_runtime_s", "objective_values_valid",
    "weight_utilisation", "weight_energy", "weight_load_balancing",
    "expert_utilisation_probability_a0", "expert_utilisation_probability_a1",
    "expert_utilisation_probability_a2", "expert_utilisation_probability_a3",
    "expert_energy_probability_a0", "expert_energy_probability_a1",
    "expert_energy_probability_a2", "expert_energy_probability_a3",
    "expert_load_balancing_probability_a0", "expert_load_balancing_probability_a1",
    "expert_load_balancing_probability_a2", "expert_load_balancing_probability_a3",
    "expert_utilisation_entropy", "expert_utilisation_maximum",
    "expert_utilisation_margin", "expert_utilisation_effective_support",
    "expert_utilisation_argmax", "expert_utilisation_invalid_mass",
    "expert_energy_entropy", "expert_energy_maximum", "expert_energy_margin",
    "expert_energy_effective_support", "expert_energy_argmax",
    "expert_energy_invalid_mass", "expert_load_balancing_entropy",
    "expert_load_balancing_maximum", "expert_load_balancing_margin",
    "expert_load_balancing_effective_support", "expert_load_balancing_argmax",
    "expert_load_balancing_invalid_mass", "pair_utilisation_energy_agreement",
    "pair_utilisation_energy_tv", "pair_utilisation_energy_jsd",
    "pair_utilisation_load_balancing_agreement", "pair_utilisation_load_balancing_tv",
    "pair_utilisation_load_balancing_jsd", "pair_energy_load_balancing_agreement",
    "pair_energy_load_balancing_tv", "pair_energy_load_balancing_jsd",
    "composed_entropy", "composed_maximum", "composed_argmax",
    "composed_invalid_mass", "composed_filter_changed_action",
    "expert_contribution_json", "expert_influence_json",
    "matched_state_counterfactual_json",
)

TS_SCHEMA = IDENTIFIER_FIELDS + (
    "TS", "mode", "ts_feasible", "fallback_rate", "du_violation",
    "cu_violation", "link_violation", "delay_violation",
    "odu_utilisation", "ocu_utilisation", "operational_energy_mj",
    "migration_energy_mj", "controllable_energy_mj", "gross_energy_mj",
    "cu_static_energy_mj", "odu_static_energy_mj",
    "odu_dynamic_energy_mj", "ocu_dynamic_energy_mj",
    "network_energy_mj", "du_cu_load_imbalance", "computation_cost",
    "active_odus", "minimum_du_headroom", "mean_du_headroom",
    "cu_headroom", "minimum_link_headroom", "mean_link_headroom",
    "unsafe_top_rate", "unsafe_probability_mass", "intervention_rate",
    "action_share_fully_distributed", "action_share_du_dominant",
    "action_share_hybrid", "action_share_fully_centralised",
    "inference_runtime_s", "environment_runtime_s",
    "objective_values_valid", "compatible_or_stress",
    "exact_bound_satisfaction", "bound_satisfaction_1pct",
    "bound_satisfaction_5pct", "bound_satisfaction_10pct",
)

MACRO_SCHEMA = IDENTIFIER_FIELDS + (
    "mode", "five_slot_feasible", "ts_feasibility", "fallback_rate",
    "du_violation", "cu_violation", "link_violation", "delay_violation",
    "odu_utilisation", "ocu_utilisation", "operational_energy_mj",
    "migration_energy_mj", "controllable_energy_mj", "gross_energy_mj",
    "cu_static_energy_mj", "odu_static_energy_mj",
    "odu_dynamic_energy_mj", "ocu_dynamic_energy_mj",
    "network_energy_mj", "du_cu_load_imbalance", "computation_cost",
    "active_odus", "unsafe_top_rate", "unsafe_probability_mass",
    "intervention_rate", "action_share_fully_distributed",
    "action_share_du_dominant", "action_share_hybrid",
    "action_share_fully_centralised", "inference_runtime_s",
    "environment_runtime_s", "objective_values_valid",
    "compatible_or_stress", "exact_bound_satisfaction",
    "bound_satisfaction_1pct", "bound_satisfaction_5pct",
    "bound_satisfaction_10pct", "training_runtime_s",
)


def require_schema(record: dict, schema: tuple[str, ...]) -> None:
    missing = [name for name in schema if name not in record]
    if missing:
        raise ValueError(f"Missing required schema fields: {missing}")
