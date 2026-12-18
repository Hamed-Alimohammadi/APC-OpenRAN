"""Collective calibration, bound conditioning and constrained PPO models."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]

from common.action_masking import project_actions
from experts.ppo import compute_gae
from methods.conditioned_baselines_unified.core import (
    ConditionedEnv, EXPERT_ORDER, config, final_physical_state, masked_dist,
    model_state_sha256, parameter_count, seed_process,
)
from methods.objective_specific_state_pilot.state import objective_state
from methods.specialists.core import current_controllable_j


ENERGY_SCALE_MJ = 139.0674245
MACRO_ENERGY_SPAN_MJ = 513.9061705
TRAIN_MACROS = 6000
CHECKPOINT_INTERVAL = 100
TOL = 1e-5
MASKS = ("none", "U", "E", "LB", "U+E", "U+LB", "E+LB", "U+E+LB")
ACTIVE = {
    "none": (0, 0, 0), "U": (1, 0, 0), "E": (0, 1, 0), "LB": (0, 0, 1),
    "U+E": (1, 1, 0), "U+LB": (1, 0, 1), "E+LB": (0, 1, 1),
    "U+E+LB": (1, 1, 1),
}
COMPATIBLE = {"U", "E", "LB", "U+E", "E+LB"}
STRESS = {"U+LB", "U+E+LB"}
OBJECTIVE_CODES = ("U", "E", "LB")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def derived_seed(root: int, code: int) -> int:
    return int(np.random.SeedSequence([19, int(root), int(code)]).generate_state(1, dtype=np.uint64)[0])


TARGET_FILE = ROOT / "results/kpi_bounds/per_ts_kpi_bounds.csv"


def load_bounds() -> dict:
    path = TARGET_FILE
    frame = pd.read_csv(path,float_precision="round_trip")
    aliases = {"Utilisation": "U", "Energy Consumption": "E", "Load Imbalance": "LB"}
    result = {name: {"relaxed": np.zeros(5), "moderate": np.zeros(5)} for name in OBJECTIVE_CODES}
    for row in frame.itertuples(index=False):
        key = aliases[str(row.KPI)]
        result[key]["relaxed"][int(row.TS)] = float(row.relaxed_bound)
        result[key]["moderate"][int(row.TS)] = float(row.moderate_bound)
    if any(np.any(~np.isfinite(v[level])) for v in result.values() for level in ("relaxed", "moderate")):
        raise RuntimeError("Nonfinite KPI bound")
    return result


BOUNDS = load_bounds()


def severity_third(alpha: float) -> int:
    return min(int(float(alpha) * 3.0), 2)


def interpolate_bounds(mask: str, alpha: float, ts: int) -> tuple[np.ndarray, np.ndarray]:
    active = np.asarray(ACTIVE[mask], dtype=np.float32)
    values = np.zeros(3, dtype=np.float32)
    for i, name in enumerate(OBJECTIVE_CODES):
        if active[i]:
            lo = BOUNDS[name]["relaxed"][int(ts)]
            hi = BOUNDS[name]["moderate"][int(ts)]
            values[i] = float(lo + float(alpha) * (hi - lo))
    return values, active


@dataclass(frozen=True)
class Request:
    intent: np.ndarray
    mask: str
    alpha: float
    request_id: str

    @property
    def region(self) -> int:
        return severity_third(self.alpha)

    @property
    def classification(self) -> str:
        if self.mask == "none":
            return "no_bound"
        return "incompatible_stress" if self.mask in STRESS else "compatible_active"


def training_request(intent_rng, request_rng, macro: int) -> Request:
    intent = intent_rng.dirichlet(np.ones(3)).astype(np.float64)
    mask = MASKS[int(request_rng.integers(0, len(MASKS)))]
    lo, hi = np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)
    alpha = float(request_rng.uniform(lo, hi))
    return Request(intent, mask, alpha, f"train_{macro:06d}")


def validation_bank() -> list[Request]:
    """Frozen 8-mask x 3-third deterministic request bank.

    Preference and severity use separate random streams.
    """
    intent_rng = np.random.default_rng(derived_seed(12026, 302))
    request_rng = np.random.default_rng(derived_seed(12026, 303))
    cells = [(mask, region) for mask in MASKS for region in range(3)]
    cells = [cells[i] for i in request_rng.permutation(len(cells))]
    result = []
    for index, (mask, region) in enumerate(cells):
        lo, hi = region / 3.0, (region + 1) / 3.0
        alpha = float(request_rng.uniform(np.nextafter(lo, hi), np.nextafter(hi, lo)))
        intent = intent_rng.dirichlet(np.ones(3)).astype(np.float64)
        result.append(Request(intent, mask, alpha, f"context_{index:02d}"))
    if len(result) != 24 or {m: sum(r.mask == m for r in result) for m in MASKS} != {m: 3 for m in MASKS}:
        raise RuntimeError("Invalid validation request bank")
    return result


def request_bank_hash(bank: list[Request]) -> str:
    payload = [{"request_id": r.request_id, "intent": r.intent.tolist(), "mask": r.mask, "alpha": r.alpha,
                "region": r.region, "classification": r.classification} for r in bank]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class BCActorCritic(nn.Module):
    def __init__(self, input_dim: int, policy_dim: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.policy_dim = int(policy_dim)
        self.fc = nn.Linear(input_dim, 64)
        self.lstm = nn.LSTM(64, 32, batch_first=True)
        self.policy = nn.Linear(32, policy_dim)
        self.reward_value = nn.Linear(32, 1)
        self.cost_values = nn.ModuleList([nn.Linear(32, 1) for _ in range(3)])

    def initial_state(self, batch_size=1):
        p = next(self.parameters())
        return (torch.zeros(1, batch_size, 32, dtype=p.dtype, device=p.device),
                torch.zeros(1, batch_size, 32, dtype=p.dtype, device=p.device))

    def forward(self, x, hidden=None):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        z = torch.tanh(self.fc(x))
        z, hidden = self.lstm(z, hidden)
        policy = self.policy(z)
        reward = self.reward_value(z).squeeze(-1)
        costs = torch.stack([head(z).squeeze(-1) for head in self.cost_values], dim=-1)
        return policy, reward, costs, hidden


def make_model(method: str) -> BCActorCritic:
    if method == "BC-PPO":
        model = BCActorCritic(24, 4); expected = 14408
    elif method == "BC-LG-PMoE":
        model = BCActorCritic(36, 3); expected = 15143
    else:
        raise ValueError(method)
    if parameter_count(model) != expected:
        raise RuntimeError((method, parameter_count(model), expected))
    return model


def expert_step(env, specialists, hidden):
    probs, new_hidden = [], {}
    with torch.no_grad():
        for objective in EXPERT_ORDER:
            p, h = specialists[objective].policy_probs(objective_state(env, objective), hidden[objective])
            probs.append(np.asarray(p, dtype=np.float32)); new_hidden[objective] = tuple(x.detach() for x in h)
    result = np.stack(probs)
    if result.shape != (3, 4) or not np.allclose(result.sum(1), 1.0, atol=1e-6):
        raise RuntimeError("Invalid specialist probabilities")
    return result, new_hidden


def processed_fraction(env) -> float:
    ts = int(env.ts)
    total = float(np.sum(env.demand[ts]))
    processed = sum(float(row["demand"]) for row in env.episode_rows if int(row["ts"]) == ts)
    return float(processed / total)


def conditioning(env, request: Request) -> np.ndarray:
    bounds, active = interpolate_bounds(request.mask, request.alpha, int(env.ts))
    encoded = bounds.copy(); encoded[1] /= ENERGY_SCALE_MJ
    progress = processed_fraction(env)
    prefix = current_controllable_j(env) / 1e6 / ENERGY_SCALE_MJ
    value = np.concatenate((request.intent.astype(np.float32), encoded, active,
                            np.asarray([progress, prefix], dtype=np.float32)))
    if value.shape != (11,) or not np.isfinite(value).all():
        raise RuntimeError("Invalid KPI-bound conditioning")
    return value


def controller_input(env, request, expert_probs=None):
    physical = final_physical_state(env)
    cond = conditioning(env, request)
    if expert_probs is None:
        result = np.concatenate((physical, cond))
    else:
        result = np.concatenate((physical, np.asarray(expert_probs, np.float32).reshape(12), cond))
    return result.astype(np.float32, copy=False)


def mixture(policy_logits, inputs, masks=None):
    gate = torch.softmax(policy_logits, dim=-1)
    experts = inputs[..., 13:25].reshape(*inputs.shape[:-1], 3, 4)
    probs = torch.sum(gate.unsqueeze(-1) * experts, dim=-2)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    logits = torch.log(probs.clamp_min(torch.finfo(probs.dtype).tiny))
    if masks is not None:
        logits = logits.masked_fill(~masks, -1e9)
    return Categorical(logits=logits), gate, probs


def terminal_costs(env, request: Request) -> np.ndarray:
    bounds, active = interpolate_bounds(request.mask, request.alpha, int(env.ts))
    d, u, _ = env._dist_norm_current()
    e = current_controllable_j(env) / 1e6
    vals = np.asarray([max(0.0, (bounds[0] - u) / max(bounds[0], 1e-8)),
                       max(0.0, (e - bounds[1]) / max(bounds[1], 1e-8)),
                       max(0.0, (d - bounds[2]) / max(bounds[2], 1e-8))], dtype=np.float32)
    return vals * active


def dual_keys():
    return [(mask, region, objective) for mask in MASKS[1:]
            for region in range(3) for objective, flag in zip(OBJECTIVE_CODES, ACTIVE[mask]) if flag]


class DualTable:
    def __init__(self):
        self.values = {key: 1.0 for key in dual_keys()}
        self.visits = {key: 0 for key in dual_keys()}
        if len(self.values) != 36:
            raise RuntimeError("Expected 36 active multiplier entries")

    def vector(self, request: Request) -> np.ndarray:
        result = np.zeros(3, dtype=np.float32)
        if request.mask in MASKS[1:]:
            for i, (name, flag) in enumerate(zip(OBJECTIVE_CODES, ACTIVE[request.mask])):
                if flag: result[i] = self.values[(request.mask, request.region, name)]
        return result

    def update(self, request: Request, mean_costs: np.ndarray):
        before = self.vector(request).copy()
        if request.mask in MASKS[1:]:
            for i, (name, flag) in enumerate(zip(OBJECTIVE_CODES, ACTIVE[request.mask])):
                if flag:
                    key = (request.mask, request.region, name)
                    self.values[key] = float(np.clip(self.values[key] + .01 * float(mean_costs[i]), 0.0, 100.0))
                    self.visits[key] += 1
        return before, self.vector(request).copy()


