"""Runtime adapters for specialist observations."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from common.action_masking import project_actions
from common.env import _FIXED_DEMAND
from baselines.common.accounting import macro_accounting, ts_accounting
from baselines.common.masking import filter_with_projection, operational_action
from experts.ppo import ActorCriticLSTM
from methods.common.temporal import reset_time_slot
from methods.configs.pilot import (
    OBJECTIVE_CODES, PPO_SEED, VALIDATION_SEED, cfg, derived_seed, validation_order,
)
import methods.specialists.core as frozen_core

from .state import STATE_DIM, objective_state, state_names


class ObjectiveSpecificEnv(frozen_core.SpecialistEnv):
    @property
    def state_dim(self) -> int:
        return STATE_DIM

    def _get_state(self) -> np.ndarray:
        return objective_state(self, self.objective)


def model_for(objective: str) -> ActorCriticLSTM:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derived_seed(PPO_SEED, 100 + OBJECTIVE_CODES[objective]))
        model = ActorCriticLSTM(STATE_DIM, 4, cfg())
    model._objective = objective
    return model


def save_checkpoint(path, model, optimizer, objective, arm, macro, streams):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "protocol": "objective-specific-state amendment to v3.5",
        "objective": objective,
        "arm": arm,
        "macro": int(macro),
        "ppo_seed": 1234,
        "training_order_seed": 1234,
        "state_dim": STATE_DIM,
        "state_order": list(state_names(objective)),
        "action_dim": 4,
        "parameters": sum(p.numel() for p in model.parameters()),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "stream_seeds": streams,
    }, path)


def load_checkpoint(path, objective=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload["state_dim"]) != STATE_DIM:
        raise RuntimeError("Pilot checkpoint does not have 11 inputs")
    expected = objective or payload["objective"]
    if tuple(payload["state_order"]) != state_names(expected):
        raise RuntimeError("Checkpoint state order mismatch")
    model = ActorCriticLSTM(STATE_DIM, 4, cfg())
    model.load_state_dict(payload["model_state"])
    model.eval()
    model._objective = expected
    return model, payload


def install_training_adapter() -> None:
    """Patch only this worker process; no protected source is changed."""
    frozen_core.PHYSICAL_STATE_DIM = STATE_DIM
    frozen_core.SpecialistEnv = ObjectiveSpecificEnv
    frozen_core.model_for = model_for
    frozen_core.save_checkpoint = save_checkpoint


def train_arm(objective, arm, out):
    install_training_adapter()
    return frozen_core.train_arm(objective, arm, out)


def _hash_bundle(repetition: int) -> tuple[str, str]:
    traffic = hashlib.sha256(np.asarray(_FIXED_DEMAND, dtype=np.int32).tobytes()).hexdigest()
    orders = hashlib.sha256(b"".join(validation_order(repetition, ts).tobytes() for ts in range(5))).hexdigest()
    return traffic, orders


def evaluate_models(models, weights, repetition, raw=False, capture=False):
    """Evaluate specialists/APC with objective-specific adapters and shared physics."""
    env = ObjectiveSpecificEnv(cfg(VALIDATION_SEED), "Utilisation")
    carry = None
    ts_rows = []
    sample = []
    hidden = {key: model.initial_state() for key, model in models.items()}
    digests = {name: hashlib.sha256() for name in ("prefilter_prob", "mask", "filtered_prob", "action", "fallback")}
    for ts in range(5):
        reset_time_slot(env, ts, validation_order(repetition, ts), carry)
        hidden = {key: model.initial_state() for key, model in models.items()}
        decisions = []
        while len(env.episode_rows) < 100:
            position = len(env.episode_rows)
            probabilities = []
            tic = time.perf_counter()
            for key, model in models.items():
                objective = getattr(model, "_objective", None)
                if objective is None:
                    state = frozen_core.native_historical_state(env, key)
                else:
                    state = objective_state(env, objective)
                prob, new_hidden = model.policy_probs(state, hidden[key])
                hidden[key] = tuple(value.detach() for value in new_hidden)
                probabilities.append(np.asarray(prob, dtype=float))
            mixed = np.sum(np.asarray(weights)[:, None] * np.stack(probabilities), axis=0)
            inference = time.perf_counter() - tic
            projection = project_actions(env)
            filtered = filter_with_projection(mixed, projection)
            valid = np.asarray(projection["valid"], dtype=bool)
            raw_top = int(np.argmax(mixed))
            if raw:
                action = raw_top
                fallback = False
                effective_mask = np.ones(4, dtype=bool)
                selected_probabilities = mixed
            else:
                action = operational_action(filtered)
                fallback = bool(filtered.fallback)
                effective_mask = filtered.effective_mask
                selected_probabilities = filtered.filtered_probabilities
            tic = time.perf_counter()
            env.step(action)
            environment_runtime = time.perf_counter() - tic
            digests["prefilter_prob"].update(np.asarray(mixed, dtype="<f8").tobytes())
            digests["mask"].update(np.asarray(effective_mask, dtype=np.uint8).tobytes())
            digests["filtered_prob"].update(np.asarray(selected_probabilities, dtype="<f8").tobytes())
            digests["action"].update(np.asarray([action], dtype="<i4").tobytes())
            digests["fallback"].update(np.asarray([int(fallback)], dtype=np.uint8).tobytes())
            decisions.append({
                "selected_action": action,
                "fallback": int(fallback),
                "safety_intervention": int((not raw) and action != raw_top),
                "unsafe_top": int(not valid[raw_top]),
                "unsafe_probability_mass": float(mixed[~valid].sum()),
                "inference_runtime_s": inference,
                "environment_runtime_s": environment_runtime,
            })
            if capture and repetition == 0 and ts == 0 and position in (0, 1, 50, 99):
                sample.append({
                    "TS": ts, "RU_position": position,
                    "expert_probabilities": np.stack(probabilities).tolist(),
                    "mixed": mixed.tolist(), "mask": effective_mask.astype(int).tolist(),
                    "filtered": np.asarray(selected_probabilities).tolist(), "action": action,
                })
        ts_rows.append(ts_accounting(env, ts, decisions))
        carry = env.prev_actions.copy()
    row = macro_accounting(ts_rows)
    traffic_hash, order_hash = _hash_bundle(repetition)
    row.update({
        "repetition": repetition,
        "traffic_sha256": traffic_hash,
        "ru_order_bundle_sha256": order_hash,
        "evaluation_mode": "raw" if raw else "operational",
        **{f"{name}_sha256": digest.hexdigest() for name, digest in digests.items()},
    })
    return row, sample


def scenario_hashes():
    return [
        {"repetition": repetition, "traffic_sha256": _hash_bundle(repetition)[0], "ru_order_bundle_sha256": _hash_bundle(repetition)[1]}
        for repetition in range(20)
    ]

