"""Shared deterministic scenario and checkpoint helpers."""
from __future__ import annotations

import numpy as np
import torch

from experts.ppo import ActorCriticLSTM


def scenarios(cfg, repeats: int, seed: int):
    rows = []
    for ts in range(cfg.num_ts):
        for permutation in range(repeats):
            rng = np.random.default_rng(np.random.SeedSequence([seed, ts, permutation]))
            rows.append({"TS": ts, "permutation": permutation,
                         "ru_order": rng.permutation(cfg.num_ru).astype(np.int32)})
    return rows


def load_model(path, env):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = ActorCriticLSTM(env.state_dim, env.cfg.action_dim, env.cfg)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload
