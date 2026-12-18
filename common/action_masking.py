"""Evaluation-only immediate-feasibility projection and action selection."""
from __future__ import annotations

import numpy as np

from common.env import ACTION_COEFF, SplitEnv

HARD_CONSTRAINTS = ("du", "cu", "link", "delay")


def project_actions(env: SplitEnv, tolerance: float = 1e-9) -> dict:
    """Project immediate hard-constraint violations without changing ``env``."""
    ru, ts = int(env.ru), int(env.ts)
    du = int(env.topo.ru_to_du[ru])
    demand = float(env.demand[ts, ru])
    delay = env._compute_delay(ru)
    violations = {
        name: np.zeros(env.cfg.action_dim, dtype=float)
        for name in HARD_CONSTRAINTS
    }
    for action in range(env.cfg.action_dim):
        du_coeff, cu_coeff = ACTION_COEFF[action]
        violations["du"][action] = max(
            0.0, demand * du_coeff - float(env.du_rem[du])
        ) / max(env.cfg.du_init_cap, 1e-12)
        violations["cu"][action] = max(
            0.0, demand * cu_coeff - float(env.cu_rem)
        ) / max(env.cfg.cu_init_cap, 1e-12)
        traffic = env._traffic_for_action(action, demand)
        violations["link"][action] = sum(
            max(0.0, traffic - float(env.link_rem[env.topo.link_index[link]]))
            / max(env.cfg.link_cap_init, 1e-12)
            for link in env.topo.du_to_path_links[du]
        )
        threshold = (
            env.cfg.delay_thresh if action in (0, 1)
            else env.cfg.delay_thresh_action2 if action == 2
            else env.cfg.delay_thresh_action3
        )
        violations["delay"][action] = max(
            0.0, delay - threshold
        ) / max(threshold, 1e-12)
    masked = np.logical_or.reduce([
        violations[name] > tolerance for name in HARD_CONSTRAINTS
    ])
    score = sum(violations[name] for name in HARD_CONSTRAINTS)
    return {"valid": ~masked, "masked": masked, "score": score, **violations}


def choose_action(probs, projection, masked: bool, deterministic: bool = True):
    """Select from feasible actions, with least-violation fallback if none exist."""
    probs = np.asarray(probs, dtype=float)
    original = (
        int(np.argmax(probs)) if deterministic
        else int(np.random.choice(len(probs), p=probs))
    )
    if not masked:
        return original, original, 0

    valid = np.asarray(projection["valid"], dtype=bool)
    if np.any(valid):
        feasible_probs = np.where(valid, probs, 0.0)
        total = feasible_probs.sum()
        if total <= 0.0:
            feasible_probs = valid.astype(float)
            total = feasible_probs.sum()
        feasible_probs /= total
        selected = (
            int(np.argmax(feasible_probs)) if deterministic
            else int(np.random.choice(len(probs), p=feasible_probs))
        )
        return original, selected, 0

    scores = np.asarray(projection["score"], dtype=float)
    candidates = np.flatnonzero(np.isclose(
        scores, scores.min(), rtol=0.0, atol=1e-12
    ))
    selected = int(candidates[np.argmax(probs[candidates])])
    return original, selected, 1


def parse_bool(value):
    """Argparse converter accepting explicit true/false values."""
    if isinstance(value, bool):
        return value
    normalised = str(value).strip().lower()
    if normalised in {"true", "1", "yes", "on"}:
        return True
    if normalised in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"Expected true or false, received {value!r}")
