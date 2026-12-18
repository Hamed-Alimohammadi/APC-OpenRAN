"""Validation-only deterministic scenario construction and pairing hashes."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from canonical.runtime import scenarios


VALIDATION_SEED = 12026


def array_sha256(values) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int32).tobytes()).hexdigest()


@dataclass(frozen=True)
class ScenarioRecord:
    TS: int
    macro_index: int
    ru_order: np.ndarray
    traffic_sha256: str
    ru_order_sha256: str


class ScenarioBank:
    """The canonical traffic with 20 paired validation RU-order macros."""

    def __init__(self, cfg, repeats: int = 20, seed: int = VALIDATION_SEED):
        if int(seed) != VALIDATION_SEED:
            raise ValueError("Step 2 permits validation seed 12026 only")
        self.seed = int(seed)
        self.repeats = int(repeats)
        self._rows = {}
        probe = np.asarray(__import__("common.env", fromlist=["_FIXED_DEMAND"])._FIXED_DEMAND)
        for row in scenarios(cfg, repeats, seed):
            ts, macro = int(row["TS"]), int(row["permutation"])
            order = np.asarray(row["ru_order"], dtype=np.int32).copy()
            self._rows[(ts, macro)] = ScenarioRecord(
                TS=ts,
                macro_index=macro,
                ru_order=order,
                traffic_sha256=array_sha256(probe[ts]),
                ru_order_sha256=array_sha256(order),
            )

    def get(self, ts: int, macro_index: int) -> ScenarioRecord:
        return self._rows[(int(ts), int(macro_index))]

    def pairing_digest(self, macro_index: int) -> str:
        parts = []
        for ts in range(5):
            row = self.get(ts, macro_index)
            parts.extend((row.traffic_sha256, row.ru_order_sha256))
        return hashlib.sha256("|".join(parts).encode("ascii")).hexdigest()


def install_scenario(env, scenario: ScenarioRecord, carried_actions) -> None:
    """Reset TS resources, preserve prior splits by RU identity, and install order."""
    ts = int(scenario.TS)
    env.reset_temporal(ts, preserve_prev_actions=ts > 0)
    if ts > 0:
        if carried_actions is None or not np.array_equal(env.prev_actions, carried_actions):
            raise RuntimeError("Previous splits were not carried by RU identity")
    env.ru_orders[ts] = np.asarray(scenario.ru_order, dtype=np.int32)
    env.ru_pos = 0
    env.ru = int(env.ru_orders[ts, 0])
