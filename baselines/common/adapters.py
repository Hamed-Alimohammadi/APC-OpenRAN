"""One pre-filter probability interface for frozen and future methods."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time

import numpy as np

from composer.three_expert import compose
from .state import expert_native_states


EXPERTS = ("Util", "Energy", "Distribution")
KPI_NAMES = ("Utilisation", "Energy Consumption", "Load Imbalance")


@dataclass(frozen=True)
class AdapterOutput:
    probabilities: np.ndarray
    inference_runtime_s: float
    metadata: dict


def _validate_probabilities(values) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (4,) or not np.isfinite(result).all() or np.any(result < 0):
        raise RuntimeError("Adapter must return four finite nonnegative probabilities")
    total = float(result.sum())
    if total <= 0:
        raise RuntimeError("Adapter returned zero probability mass")
    # Frozen expert softmax vectors are float32 and may differ from exact unit
    # sum by their representation error. Preserve those executable values;
    # composition/filtering performs its own authoritative normalization.
    if not np.isclose(total, 1.0):
        raise RuntimeError("Adapter output does not sum to one")
    return result


class MethodAdapter(ABC):
    """Future baselines subclass this without owning physical/filtering logic."""

    method_id: str

    @abstractmethod
    def reset_ts(self, ts: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def unfiltered_probabilities(self, env) -> AdapterOutput:
        raise NotImplementedError


class FrozenSpecialistAdapter(MethodAdapter):
    def __init__(self, expert: str, model):
        if expert not in EXPERTS:
            raise ValueError(expert)
        self.expert, self.model = expert, model
        self.method_id = {"Util": "SP-U", "Energy": "SP-E", "Distribution": "SP-LB"}[expert]
        self.hidden = None

    def reset_ts(self, ts: int) -> None:
        self.hidden = self.model.initial_state()

    def unfiltered_probabilities(self, env) -> AdapterOutput:
        started = time.perf_counter()
        state = expert_native_states(env)[self.expert]
        probabilities, hidden = self.model.policy_probs(state, self.hidden)
        self.hidden = None if hidden is None else tuple(value.detach() for value in hidden)
        return AdapterOutput(
            _validate_probabilities(probabilities), time.perf_counter() - started,
            {"native_state_dim": len(state), "expert": self.expert},
        )


class FrozenTripletAdapter(MethodAdapter):
    def __init__(self, models: dict, method_id: str):
        if set(models) != set(EXPERTS):
            raise ValueError("A complete frozen expert triplet is required")
        self.models, self.method_id = models, method_id
        self.hidden = {}

    def reset_ts(self, ts: int) -> None:
        self.hidden = {name: self.models[name].initial_state() for name in EXPERTS}

    def _expert_probabilities(self, env):
        states = expert_native_states(env)
        probabilities = []
        for name in EXPERTS:
            values, hidden = self.models[name].policy_probs(states[name], self.hidden[name])
            self.hidden[name] = None if hidden is None else tuple(value.detach() for value in hidden)
            probabilities.append(_validate_probabilities(values))
        matrix = np.stack(probabilities)
        if matrix.shape != (3, 4):
            raise RuntimeError("All three complete four-action distributions are required")
        return matrix


class APCAdapter(FrozenTripletAdapter):
    def __init__(self, models: dict, intent_weights, method_id: str = "APC"):
        super().__init__(models, method_id)
        self.intent_weights = np.asarray(intent_weights, dtype=np.float64)
        if (self.intent_weights.shape != (3,) or np.any(self.intent_weights < 0) or
                not np.isclose(self.intent_weights.sum(), 1.0, rtol=0.0, atol=1e-12)):
            raise ValueError("Intent weights must be a three-component simplex vector")

    def unfiltered_probabilities(self, env) -> AdapterOutput:
        started = time.perf_counter()
        expert_probabilities = self._expert_probabilities(env)
        mixed = _validate_probabilities(compose(expert_probabilities, self.intent_weights))
        return AdapterOutput(
            mixed, time.perf_counter() - started,
            {"expert_probabilities": expert_probabilities, "weights": self.intent_weights.copy()},
        )


class GuardedKBAdapter(FrozenTripletAdapter):
    """Frozen beta=.2, epsilon=.01 guarded controller before common filtering."""

    def __init__(self, models: dict, intent_weights, active_bounds, per_ts_bounds,
                 beta: float = 0.2, epsilon: float = 0.01):
        super().__init__(models, "GUARDED-KB")
        if float(beta) != 0.2 or float(epsilon) != 0.01:
            raise ValueError("The frozen guarded controller is beta=.2, epsilon=.01")
        self.intent_weights = np.asarray(intent_weights, dtype=np.float64)
        self.active_bounds = tuple(active_bounds)
        self.per_ts_bounds = per_ts_bounds
        self.beta, self.epsilon = float(beta), float(epsilon)

    def _current(self, env) -> dict:
        ts = int(env.ts)
        imbalance, utilisation, _ = env._dist_norm_current()
        from .accounting import ts_accounting
        energy = ts_accounting(env, ts)["controllable_energy_mj"]
        return {
            "Utilisation": float(utilisation),
            "Energy Consumption": float(energy),
            "Load Imbalance": float(imbalance),
        }

    def _weights(self, env):
        ts = int(env.ts)
        total = float(np.asarray(env.demand[ts], dtype=np.float64).sum())
        processed = sum(float(row["demand"]) for row in env.episode_rows)
        rho = processed / total
        current = self._current(env)
        pressures = {name: 0.0 for name in KPI_NAMES}
        if "Utilisation" in self.active_bounds:
            bound = float(self.per_ts_bounds["Utilisation"][ts])
            scheduled = rho + self.beta * rho * (1.0 - rho)
            pressures["Utilisation"] = max(0.0, (scheduled * bound - current["Utilisation"]) / bound)
        if "Energy Consumption" in self.active_bounds:
            bound = (1.0 - self.epsilon) * float(self.per_ts_bounds["Energy Consumption"][ts])
            pressures["Energy Consumption"] = max(0.0, (current["Energy Consumption"] - rho * bound) / bound)
        if "Load Imbalance" in self.active_bounds:
            bound = float(self.per_ts_bounds["Load Imbalance"][ts])
            pressures["Load Imbalance"] = max(0.0, (current["Load Imbalance"] - rho * bound) / bound)
        vector = np.asarray([pressures[name] for name in KPI_NAMES], dtype=np.float64)
        weights = self.intent_weights.copy() if vector.sum() <= 0 else vector / vector.sum()
        return weights, pressures, rho, current

    def unfiltered_probabilities(self, env) -> AdapterOutput:
        started = time.perf_counter()
        weights, pressures, rho, current = self._weights(env)
        expert_probabilities = self._expert_probabilities(env)
        mixed = _validate_probabilities(compose(expert_probabilities, weights))
        return AdapterOutput(
            mixed, time.perf_counter() - started,
            {
                "expert_probabilities": expert_probabilities,
                "weights": weights,
                "pressures": pressures,
                "processed_demand_fraction": rho,
                "current_kpis": current,
            },
        )
