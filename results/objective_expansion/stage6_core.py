"""Two-objective policies for utilisation and energy."""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.common.accounting import macro_accounting, ts_accounting
from baselines.common.masking import filter_with_projection, operational_action
from common.action_masking import project_actions
from experts.ppo import ActorCriticLSTM
from results.specialist_core.contract import load_model as load_specialist
from methods.common.temporal import reset_time_slot
from methods.conditioned_baselines_unified import core as three
from methods.objective_specific_state_pilot.state import objective_state
from methods.specialists.core import SpecialistEnv, current_controllable_j


OBJECTIVES = ("Utilisation", "Energy Consumption")
EXPERT_ORDER = OBJECTIVES
PHYSICAL_STATE_DIM = 13
INTENT_DIM = 2
PC_INPUT_DIM = 15
GATE_INPUT_DIM = 23
ACTION_DIM = 4
ENERGY_REWARD_SCALE_J = 139_067_424.5
E_MAX_MJ = three.E_MAX_MJ
E_SPAN_MJ = three.E_SPAN_MJ
TRAIN_MACROS = 6000
CHECKPOINT_INTERVAL = 100
VALIDATION_SEED = 12026
TRAINING_PREFERENCE_SEED = three.TRAINING_PREFERENCE_SEED
TOLERANCE = 1e-5
INVALID_LOGIT = three.INVALID_LOGIT
SEEDS = (1234, 1235, 1236)


def sha256(path: Path) -> str:
    return three.sha256(path)


def model_state_sha256(model) -> str:
    return three.model_state_sha256(model)


def config(seed: int):
    return three.config(seed)


def seed_process(seed: int):
    return three.seed_process(seed)


def parameter_count(model) -> int:
    return three.parameter_count(model)


def scenario_hashes(repetition: int) -> tuple[str, str]:
    return three.scenario_hashes(repetition)


def install_training_ts(env, ts: int, carried):
    return three.install_training_ts(env, ts, carried)


def masked_dist(logits, masks):
    return three.masked_dist(logits, masks)


def physical_state(env):
    return three.final_physical_state(env)


class ConditionedEnv2(SpecialistEnv):
    def __init__(self, cfg, preference):
        self.preference = self._validate(preference)
        super().__init__(cfg, "Utilisation")

    @staticmethod
    def _validate(preference):
        value = np.asarray(preference, dtype=np.float64)
        if value.shape != (2,) or np.any(value < 0) or not np.isclose(value.sum(), 1.0):
            raise ValueError("Preference must be a nonnegative two-vector summing to one")
        return value.copy()

    @property
    def state_dim(self):
        return PHYSICAL_STATE_DIM

    def _get_state(self):
        return physical_state(self)

    def set_preference(self, preference):
        self.preference = self._validate(preference)

    def _reward(self, mode, info):
        if mode != "v3":
            return super()._reward(mode, info)
        _, u_after, _ = self._dist_norm_current()
        after_e = current_controllable_j(self) + float(info["migration_energy"])
        before_u, before_e, _ = self._v3_before
        vector = np.asarray(
            [
                float(u_after) - before_u,
                -(after_e - before_e) / ENERGY_REWARD_SCALE_J,
            ],
            dtype=np.float64,
        )
        objective = float(self.preference @ vector)
        info.update(
            {
                "conditioned_delta_utilisation": float(vector[0]),
                "conditioned_negative_delta_energy": float(vector[1]),
                "conditioned_objective_reward": objective,
                "conditioned_physical_penalty": float(info["total_penalty"]),
            }
        )
        return objective + float(info["total_penalty"])


class GateActorCritic2(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(GATE_INPUT_DIM, 64)
        self.lstm = nn.LSTM(64, 32, batch_first=True)
        self.gate = nn.Linear(32, 2)
        self.value = nn.Linear(32, 1)

    def initial_state(self, batch_size=1):
        p = next(self.parameters())
        return (
            torch.zeros(1, batch_size, 32, dtype=p.dtype, device=p.device),
            torch.zeros(1, batch_size, 32, dtype=p.dtype, device=p.device),
        )

    def forward(self, x, hidden=None):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        z = torch.tanh(self.shared(x))
        z, hidden = self.lstm(z, hidden)
        return self.gate(z), self.value(z).squeeze(-1), hidden


def validation_preferences() -> np.ndarray:
    u = np.arange(0.025, 1.0, 0.05, dtype=np.float64)
    values = np.column_stack((u, 1.0 - u))
    if values.shape != (20, 2) or not np.allclose(values.sum(axis=1), 1.0):
        raise RuntimeError("Invalid frozen two-objective preference bank")
    return values


def preference_bank_sha256() -> str:
    return hashlib.sha256(validation_preferences().tobytes()).hexdigest()


def normalized_scores(row: dict, weights) -> dict:
    scores = np.asarray(
        [
            float(row["odu_utilisation"]),
            (E_MAX_MJ - float(row["controllable_energy_mj"])) / E_SPAN_MJ,
        ],
        dtype=np.float64,
    )
    if not np.isfinite(scores).all():
        raise RuntimeError("Nonfinite normalized score")
    return {
        "normalized_utilisation": float(scores[0]),
        "normalized_energy": float(scores[1]),
        "normalized_load_balancing": float(1.0 - row["du_cu_load_imbalance"]),
        "normalized_requested_utility": float(np.asarray(weights, dtype=float) @ scores),
    }


def load_frozen_pair(ppo_seed: int, order_seed: int):
    registry = pd.read_csv(
        ROOT / "results/specialist_checkpoints/frozen_specialist_registry.csv"
    )
    cell = registry[
        (registry.ppo_seed == ppo_seed)
        & (registry.active_ru_order_seed == order_seed)
        & registry.objective.isin(EXPERT_ORDER)
    ].copy()
    if len(cell) != 2 or set(cell.objective) != set(EXPERT_ORDER):
        raise RuntimeError(("Incomplete frozen U/E specialist cell", ppo_seed, order_seed))
    models, manifest = {}, []
    for objective in EXPERT_ORDER:
        row = cell[cell.objective == objective].iloc[0]
        path = ROOT / str(row.checkpoint)
        digest = sha256(path)
        if digest != str(row.checkpoint_file_sha256):
            raise RuntimeError(("Frozen specialist hash mismatch", objective, ppo_seed, order_seed))
        model, payload = load_specialist(path, objective)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        models[objective] = model
        manifest.append(
            {
                "objective": objective,
                "checkpoint": path.relative_to(ROOT).as_posix(),
                "sha256": digest,
                "canonical_model_state_sha256": str(row.canonical_model_state_sha256),
                "state_dim": int(payload["state_dim"]),
                "parameters": int(sum(p.numel() for p in model.parameters())),
            }
        )
    if sum(item["parameters"] for item in manifest) != 26954:
        raise RuntimeError("Frozen U/E resident parameter count mismatch")
    return models, manifest


def expert_probabilities(env, models, hidden):
    probabilities, next_hidden = [], {}
    with torch.no_grad():
        for objective in EXPERT_ORDER:
            values, state = models[objective].policy_probs(
                objective_state(env, objective), hidden[objective]
            )
            values = np.asarray(values, dtype=np.float64)
            if values.shape != (4,) or np.any(values < 0) or not np.isclose(
                values.sum(), 1.0, atol=1e-6
            ):
                raise RuntimeError("Invalid frozen expert distribution")
            probabilities.append(values)
            next_hidden[objective] = tuple(x.detach() for x in state)
    return np.stack(probabilities), next_hidden


def gate_input(env, probabilities, weights):
    result = np.concatenate(
        (
            physical_state(env),
            np.asarray(probabilities, dtype=np.float32).reshape(-1),
            np.asarray(weights, dtype=np.float32),
        )
    )
    if result.shape != (GATE_INPUT_DIM,) or not np.isfinite(result).all():
        raise RuntimeError("Invalid two-objective gate input")
    return result.astype(np.float32, copy=False)


def mixture_dist(gate_logits, inputs, masks=None):
    gate_weights = torch.softmax(gate_logits, dim=-1)
    expert_probs = inputs[..., 13:21].reshape(*inputs.shape[:-1], 2, 4)
    mixture = torch.sum(gate_weights.unsqueeze(-1) * expert_probs, dim=-2)
    mixture = mixture / mixture.sum(dim=-1, keepdim=True)
    logits = torch.log(mixture.clamp_min(torch.finfo(mixture.dtype).tiny))
    if masks is not None:
        logits = logits.masked_fill(~masks, INVALID_LOGIT)
    return Categorical(logits=logits), gate_weights, mixture


def ppo_update_pc(model, optimizer, batch, cfg):
    states = torch.as_tensor(np.asarray(batch["states"]), dtype=torch.float32).unsqueeze(0)
    actions = torch.as_tensor(batch["actions"], dtype=torch.long).unsqueeze(0)
    old = torch.as_tensor(batch["logprobs"], dtype=torch.float32).unsqueeze(0)
    returns = torch.as_tensor(batch["returns"], dtype=torch.float32).unsqueeze(0)
    adv = torch.as_tensor(batch["advantages"], dtype=torch.float32)
    adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).unsqueeze(0)
    masks = torch.as_tensor(np.asarray(batch["masks"]), dtype=torch.bool).unsqueeze(0)
    if states.shape != (1, 100, PC_INPUT_DIM) or masks.shape != (1, 100, 4):
        raise RuntimeError("Invalid PC-MORL-2 full-TS batch")
    with torch.no_grad():
        logits, _, _ = model(states)
        reconstructed = masked_dist(logits, masks).log_prob(actions)
        logerr = float((reconstructed - old).abs().max())
        ratioerr = float((torch.exp(reconstructed - old) - 1).abs().max())
    if logerr > TOLERANCE or ratioerr > TOLERANCE:
        raise RuntimeError(("PC-MORL-2 stored-mask reconstruction", logerr, ratioerr))
    losses, entropies = [], []
    for _ in range(cfg.ppo_epochs):
        logits, values, _ = model(states)
        dist = masked_dist(logits, masks)
        new = dist.log_prob(actions)
        ratio = torch.exp(new - old)
        policy = -torch.min(
            ratio * adv,
            torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv,
        ).mean()
        loss = (
            policy
            + cfg.value_coef * F.mse_loss(values, returns)
            - cfg.entropy_coef * dist.entropy().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimizer.step()
        losses.append(float(loss))
        entropies.append(float(dist.entropy().mean()))
    return {
        "loss": float(np.mean(losses)),
        "entropy": float(np.mean(entropies)),
        "logerr": logerr,
        "ratioerr": ratioerr,
    }


def ppo_update_gate(gate, optimizer, batch, cfg):
    states = torch.as_tensor(np.asarray(batch["states"]), dtype=torch.float32).unsqueeze(0)
    actions = torch.as_tensor(batch["actions"], dtype=torch.long).unsqueeze(0)
    old = torch.as_tensor(batch["logprobs"], dtype=torch.float32).unsqueeze(0)
    returns = torch.as_tensor(batch["returns"], dtype=torch.float32).unsqueeze(0)
    adv = torch.as_tensor(batch["advantages"], dtype=torch.float32)
    adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).unsqueeze(0)
    masks = torch.as_tensor(np.asarray(batch["masks"]), dtype=torch.bool).unsqueeze(0)
    if states.shape != (1, 100, GATE_INPUT_DIM) or masks.shape != (1, 100, 4):
        raise RuntimeError("Invalid LG-PMoE-2 full-TS batch")
    with torch.no_grad():
        logits, _, _ = gate(states)
        reconstructed = mixture_dist(logits, states, masks)[0].log_prob(actions)
        logerr = float((reconstructed - old).abs().max())
        ratioerr = float((torch.exp(reconstructed - old) - 1).abs().max())
    if logerr > TOLERANCE or ratioerr > TOLERANCE:
        raise RuntimeError(("LG-PMoE-2 stored-mask reconstruction", logerr, ratioerr))
    losses, entropies = [], []
    for _ in range(cfg.ppo_epochs):
        logits, values, _ = gate(states)
        dist = mixture_dist(logits, states, masks)[0]
        new = dist.log_prob(actions)
        ratio = torch.exp(new - old)
        policy = -torch.min(
            ratio * adv,
            torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv,
        ).mean()
        loss = (
            policy
            + cfg.value_coef * F.mse_loss(values, returns)
            - cfg.entropy_coef * dist.entropy().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), cfg.max_grad_norm)
        optimizer.step()
        losses.append(float(loss))
        entropies.append(float(dist.entropy().mean()))
    return {
        "loss": float(np.mean(losses)),
        "entropy": float(np.mean(entropies)),
        "logerr": logerr,
        "ratioerr": ratioerr,
    }


def evaluate(method, policy, weights, repetition, specialists=None, capture_trace=False):
    weights = np.asarray(weights, dtype=np.float64)
    env = ConditionedEnv2(config(VALIDATION_SEED), weights)
    carry = None
    tsrows = []
    action_counts = np.zeros(4, int)
    method_runtime = filter_runtime = env_runtime = 0.0
    policy_entropy = top_probability = top_two_margin = 0.0
    traffic_hash, order_hash = scenario_hashes(repetition)
    trace = []
    for ts in range(5):
        reset_time_slot(env, ts, three.validation_order(repetition, ts), carry)
        hidden = policy.initial_state() if method in ("PC-MORL", "LG-PMoE") else None
        expert_hidden = (
            {name: specialists[name].initial_state() for name in EXPERT_ORDER}
            if method in ("LG-PMoE", "APC")
            else None
        )
        decisions = []
        while len(env.episode_rows) < 100:
            tic = time.perf_counter()
            if method == "PC-MORL":
                x = np.concatenate((physical_state(env), weights.astype(np.float32))).astype(
                    np.float32
                )
                with torch.no_grad():
                    logits, _, next_hidden = policy(
                        torch.as_tensor(x).view(1, 1, -1), hidden
                    )
                hidden = tuple(z.detach() for z in next_hidden)
                probabilities = (
                    torch.softmax(logits[:, -1], -1).squeeze().numpy().astype(float)
                )
                mixture_weights = None
            else:
                expert_probs, expert_hidden = expert_probabilities(
                    env, specialists, expert_hidden
                )
                if method == "APC":
                    probabilities = np.sum(weights[:, None] * expert_probs, axis=0)
                    mixture_weights = weights
                else:
                    x = gate_input(env, expert_probs, weights)
                    with torch.no_grad():
                        gate_logits, _, next_hidden = policy(
                            torch.as_tensor(x).view(1, 1, -1), hidden
                        )
                        _, gate_weights, mixture = mixture_dist(
                            gate_logits[:, -1], torch.as_tensor(x).view(1, -1)
                        )
                    hidden = tuple(z.detach() for z in next_hidden)
                    probabilities = mixture.squeeze().numpy().astype(float)
                    mixture_weights = gate_weights.squeeze().numpy().astype(float)
            method_runtime += time.perf_counter() - tic
            ordered = np.sort(probabilities)
            policy_entropy += float(
                -(probabilities * np.log(np.clip(probabilities, 1e-300, None))).sum()
                / np.log(4)
            )
            top_probability += float(ordered[-1])
            top_two_margin += float(ordered[-1] - ordered[-2])
            tic = time.perf_counter()
            projection = project_actions(env)
            filtered = filter_with_projection(probabilities, projection)
            action = operational_action(filtered)
            filter_runtime += time.perf_counter() - tic
            valid = np.asarray(projection["valid"], bool)
            rawtop = int(np.argmax(probabilities))
            if capture_trace:
                trace.append(
                    {
                        "ts": ts,
                        "ru_position": len(decisions),
                        "raw_probabilities": probabilities.copy(),
                        "filtered_probabilities": np.asarray(filtered.filtered_probabilities).copy(),
                        "mask": np.asarray(filtered.effective_mask).copy(),
                        "action": int(action),
                        "fallback": int(filtered.fallback),
                        "mixture_weights": None
                        if mixture_weights is None
                        else np.asarray(mixture_weights).copy(),
                    }
                )
            tic = time.perf_counter()
            env.step(action)
            env_runtime += time.perf_counter() - tic
            action_counts[action] += 1
            decisions.append(
                {
                    "selected_action": action,
                    "fallback": int(filtered.fallback),
                    "safety_intervention": int(action != rawtop),
                    "unsafe_top": int(not valid[rawtop]),
                    "unsafe_probability_mass": float(probabilities[~valid].sum()),
                    "inference_runtime_s": 0.0,
                    "environment_runtime_s": 0.0,
                }
            )
        tsrows.append(ts_accounting(env, ts, decisions))
        carry = env.prev_actions.copy()
    row = macro_accounting(tsrows)
    row.update(
        {
            "method": method,
            "repetition": repetition,
            "weight_utilisation": float(weights[0]),
            "weight_energy": float(weights[1]),
            "weight_load_imbalance": 0.0,
            "traffic_sha256": traffic_hash,
            "ru_order_bundle_sha256": order_hash,
            "method_inference_runtime_s": method_runtime,
            "filter_runtime_s": filter_runtime,
            "environment_runtime_s": env_runtime,
        }
    )
    row.update(normalized_scores(row, weights))
    for idx, name in enumerate(
        ("fully_distributed", "du_dominant", "hybrid", "fully_centralised")
    ):
        row[f"action_share_{name}"] = float(action_counts[idx] / 500)
    positive = action_counts[action_counts > 0] / 500
    row["normalized_action_entropy"] = float(
        -(positive * np.log(positive)).sum() / np.log(4)
    )
    row["mean_normalized_policy_entropy"] = policy_entropy / 500
    row["mean_top_action_probability"] = top_probability / 500
    row["mean_top_two_margin"] = top_two_margin / 500
    return row, trace

