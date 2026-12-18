"""Slot resets and split carry-over by RU identity."""
from __future__ import annotations

import numpy as np

from common.env import SplitEnv
from .state import PHYSICAL_STATE_DIM, common_physical_state


class V3CommonEnv(SplitEnv):
    """Environment shared by specialist and conditioned policies."""

    @property
    def state_dim(self) -> int:
        return PHYSICAL_STATE_DIM

    def _get_state(self) -> np.ndarray:
        return common_physical_state(self)

    def reset_macro(self) -> np.ndarray:
        """Start a five-TS macro with every RU at the declared initial split."""
        state = super().reset(ts=0)
        expected = np.full(self.cfg.num_ru, self.cfg.initial_prev_split, dtype=np.int32)
        if not np.array_equal(self.prev_actions, expected):
            raise RuntimeError("Macro initialization did not install the declared previous split")
        return state

    def reset_temporal(self, ts: int, preserve_prev_actions: bool) -> np.ndarray:
        """Reset TS ledgers and optionally restore the full RU-indexed split vector."""
        ts = int(ts)
        if not 0 <= ts < int(self.cfg.num_ts):
            raise ValueError(f"Invalid TS index {ts}")
        saved = np.asarray(self.prev_actions, dtype=np.int32).copy() if preserve_prev_actions else None
        super().reset(ts=ts)
        if saved is not None:
            if saved.shape != (self.cfg.num_ru,):
                raise RuntimeError("Previous-split carry has the wrong shape")
            self.prev_actions = saved.copy()
        elif ts == 0:
            expected = np.full(self.cfg.num_ru, self.cfg.initial_prev_split, dtype=np.int32)
            if not np.array_equal(self.prev_actions, expected):
                raise RuntimeError("First TS did not use the declared initial split")
        return self._get_state()


def reset_time_slot(env: V3CommonEnv, ts: int, ru_order, carried_actions) -> np.ndarray:
    """Install one known TS order after an identity-preserving physical reset."""
    ts = int(ts)
    preserve = ts > 0
    state = env.reset_temporal(ts, preserve_prev_actions=preserve)
    if preserve:
        carried = np.asarray(carried_actions, dtype=np.int32)
        if carried.shape != (env.cfg.num_ru,) or not np.array_equal(env.prev_actions, carried):
            raise RuntimeError("Previous splits were not preserved by RU identity")
    order = np.asarray(ru_order, dtype=np.int32)
    if order.shape != (env.cfg.num_ru,) or not np.array_equal(np.sort(order), np.arange(env.cfg.num_ru)):
        raise ValueError("RU order must be a permutation of all RU identities")
    env.ru_orders[ts] = order.copy()
    env.ru_pos = 0
    env.ru = int(order[0])
    # Rebuild because current-RU features depend on the newly installed order.
    return env._get_state()


class RecurrentTSScope:
    """Own hidden/cell state for exactly one 100-decision time slot."""

    def __init__(self, decisions_per_ts: int = 100):
        self.decisions_per_ts = int(decisions_per_ts)
        self.ts = None
        self.position = 0
        self.hidden = None

    def begin(self, model, ts: int):
        """Start a TS with a fresh model-provided hidden/cell state."""
        self.ts = int(ts)
        self.position = 0
        self.hidden = model.initial_state()
        return self.hidden

    def advance(self, new_hidden):
        if self.ts is None or self.hidden is None:
            raise RuntimeError("begin() must be called before recurrent advance")
        if self.position >= self.decisions_per_ts:
            raise RuntimeError("Recurrent state cannot persist beyond the current TS")
        if new_hidden is None or len(new_hidden) != 2:
            raise ValueError("Expected LSTM hidden and cell tensors")
        self.hidden = tuple(value.detach() for value in new_hidden)
        self.position += 1
        return self.hidden

    def finish(self) -> None:
        if self.position != self.decisions_per_ts:
            raise RuntimeError(
                f"TS ended after {self.position}, expected {self.decisions_per_ts} decisions"
            )
        self.ts = None
        self.position = 0
        self.hidden = None
