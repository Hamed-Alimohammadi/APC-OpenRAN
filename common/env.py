from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from .config import CFG, Config
from .topology import build_default_topology, Topology

# Same action model as CICA-SON.
# Action meaning: 0 = most DU-side, 3 = most CU-side
ACTION_COEFF = {
    0: (0.005,   0.0),
    1: (0.004,   0.001),
    2: (0.00325, 0.00175),
    3: (0.0,     0.005),
}
ACTION_COMP_COST = {
    0: 1.0,
    1: (4 + 0.017) / 5,
    2: (3.25 + 1.75 * 0.017) / 5,
    3: 0.017,
}
ACTION_DU_SHARE = {0: 1.0, 1: 0.8, 2: 0.65, 3: 0.0}

_FIXED_DEMAND = np.array([
[40,30,10,10,20,30,40,40,40,30,20,30,40,20,10,10,10,30,20,20,40,30,20,40,20,10,30,40,10,40,40,20,30,40,10,30,30,20,10,40,20,20,40,30,20,30,30,40,30,30,30,30,40,30,20,20,10,10,20,10,20,30,30,30,10,10,40,40,10,40,30,40,30,30,40,40,20,40,40,40,30,10,40,40,20,40,40,10,30,40,30,20,10,10,20,20,10,10,10,30],
[60,100,60,100,80,80,60,80,100,80,80,100,100,80,60,90,90,80,90,80,90,60,80,90,90,90,80,60,60,60,60,90,100,100,90,100,80,60,100,80,90,100,90,60,80,90,100,100,100,90,80,100,80,80,80,90,60,100,90,60,80,100,80,80,80,80,60,60,100,100,80,80,80,90,80,80,100,60,100,100,100,90,100,80,80,80,100,60,90,100,80,90,60,80,80,60,100,80,60,90],
[60,90,80,80,90,80,90,110,80,110,110,110,100,100,60,100,90,60,90,110,100,90,110,80,90,80,60,80,90,90,100,90,100,80,60,80,80,100,60,80,100,110,60,60,60,110,100,90,80,110,110,100,110,60,110,80,80,90,90,80,110,80,90,60,100,100,110,60,110,100,60,90,80,100,90,90,80,60,100,110,80,100,80,110,80,60,100,100,110,90,80,110,90,90,90,110,60,100,80,110],
[90,120,110,110,60,90,100,90,100,110,100,110,60,60,90,110,120,120,100,100,110,100,60,120,120,120,120,110,90,60,60,110,90,90,60,120,100,110,60,110,120,100,90,60,120,90,100,90,100,100,60,120,100,100,60,60,60,110,120,60,60,60,100,90,90,60,100,100,90,60,100,120,110,120,110,60,120,90,90,90,60,110,100,60,110,90,120,60,60,110,90,100,90,100,110,90,110,100,120,60],
[10,20,10,30,40,30,10,10,30,40,40,20,20,10,40,10,40,10,40,10,20,20,10,10,40,40,40,20,10,40,20,20,30,10,40,10,30,30,10,30,30,30,30,30,30,20,10,10,40,20,30,40,20,30,20,10,20,30,10,30,20,40,10,30,10,10,20,30,30,40,10,40,20,40,10,30,30,30,30,40,30,40,20,10,40,20,30,10,40,40,30,20,40,30,40,30,40,40,40,20]
], dtype=np.int32)


@dataclass
class StepResult:
    state: np.ndarray
    reward: float
    done: bool
    info: Dict


class SplitEnv:
    """O-RAN functional split environment.

    Utilisation and computation-cost logic follows CICA-SON. Energy and load-distribution
    follow the current manuscript, with normalised KPIs for rewards, BLs and composer input.
    """
    def __init__(self, cfg: Config = CFG, reward_mode: str = "util"):
        self.cfg = cfg
        self.reward_mode = reward_mode
        self.topo: Topology = build_default_topology(cfg.num_du, cfg.ru_per_du)
        self.rng = np.random.default_rng(cfg.seed)
        if len(cfg.slot_durations) != cfg.num_ts or any(
            not np.isfinite(d) or d <= 0 for d in cfg.slot_durations
        ):
            raise ValueError("slot_durations must contain one positive finite duration per slot")
        self.energy_bounds_by_ts = tuple(self._energy_bounds(ts) for ts in range(cfg.num_ts))
        self.mig_energy_max = self._mig_energy_bound()
        self.reconfig_max = self._reconfig_bound()
        self.reset()

    @property
    def energy_min(self) -> float:
        return self.energy_bounds_by_ts[self.ts][0]

    @property
    def energy_max(self) -> float:
        return self.energy_bounds_by_ts[self.ts][1]

    def energy_total_max_for_ts(self, ts: int) -> float:
        return self.energy_bounds_by_ts[ts][1] + self.mig_energy_max

    @property
    def energy_total_max(self) -> float:
        return self.energy_total_max_for_ts(self.ts)

    @property
    def state_dim(self) -> int:
        # State features:
        #   ts_norm
        #   prev_split_norm
        #   path_min_link_rem_norm
        #   current_du_norm
        #   current_du_rem_norm
        #   cu_rem_norm
        #   remaining_sum_norm
        #   remaining_mean_norm
        #   remaining_max_norm
        #   remaining_ru_fraction
        #
        # RU identity is intentionally removed to reduce memorisation.
        return 9

    def _build_ru_orders(self) -> np.ndarray:
        """Build the RU decision order for each time slot.

        ru_order options:
          - fixed:       RU0 -> RU99, matching the original CICA-SON order.
          - interleaved: RU0, RU10, RU20, ..., RU90, RU1, RU11, ...
                         This is useful when RUs are grouped by DU and we want
                         each DU to be visited fairly throughout a time slot.
          - random:      shuffled independently per time slot and per episode.
          - demand_desc: highest-demand RUs first in each time slot.
        """
        mode = getattr(self.cfg, "ru_order", "fixed")
        orders = []

        for ts in range(self.cfg.num_ts):
            if mode == "fixed":
                order = np.arange(self.cfg.num_ru, dtype=np.int32)

            elif mode == "interleaved":
                order_list = []
                # This assumes the usual grouping:
                # DU0 owns RU0..RU9, DU1 owns RU10..RU19, etc.
                max_group_size = int(max(np.bincount(self.topo.ru_to_du, minlength=self.cfg.num_du)))
                for local_idx in range(max_group_size):
                    for du_idx in range(self.cfg.num_du):
                        rus_for_du = np.where(self.topo.ru_to_du == du_idx)[0]
                        if local_idx < len(rus_for_du):
                            order_list.append(int(rus_for_du[local_idx]))
                order = np.asarray(order_list, dtype=np.int32)

            elif mode == "random":
                order = self.rng.permutation(self.cfg.num_ru).astype(np.int32)

            elif mode == "demand_desc":
                order = np.argsort(-self.demand[ts]).astype(np.int32)

            else:
                raise ValueError(
                    f"Unknown ru_order={mode!r}. "
                    "Use fixed, interleaved, random, or demand_desc."
                )

            if len(order) != self.cfg.num_ru:
                raise RuntimeError(
                    f"RU order has length {len(order)}, expected {self.cfg.num_ru}."
                )

            orders.append(order)

        return np.stack(orders, axis=0)

    def reset(self, ts: int | None = None) -> np.ndarray:
        self.single_ts_episode = (
            ts is not None
            or getattr(self.cfg, "episode_mode", "all_ts") == "single_ts"
        )

        if self.single_ts_episode:
            if ts is None:
                ts = int(self.rng.integers(self.cfg.num_ts))
            self.ts = int(ts)
        else:
            self.ts = 0

        self.ru_pos = 0

        self.du_rem = np.full(self.cfg.num_du, self.cfg.du_init_cap, dtype=np.float32)
        self.cu_rem = float(self.cfg.cu_init_cap)
        self.link_rem = np.full(
            len(self.topo.link_index),
            self.cfg.link_cap_init,
            dtype=np.float32,
        )

        if self.cfg.initial_prev_split not in ACTION_COEFF:
            raise ValueError("initial_prev_split must be a valid split (0, 1, 2, 3)")
        self.prev_actions = np.full(
            self.cfg.num_ru, self.cfg.initial_prev_split, dtype=np.int32
        )
        self.demand = _FIXED_DEMAND.copy()

        self.ru_orders = self._build_ru_orders()
        self.ru = int(self.ru_orders[self.ts, self.ru_pos])

        self.episode_rows: List[Dict] = []
        self.du_load_episode = 0.0
        self.cu_load_episode = 0.0
        self.du_load_slot = np.zeros(self.cfg.num_ts, dtype=np.float32)
        self.cu_load_slot = np.zeros(self.cfg.num_ts, dtype=np.float32)
        self.du_load_slot_du = np.zeros((self.cfg.num_ts, self.cfg.num_du), dtype=np.float32)
        self.traffic_slot = np.zeros(self.cfg.num_ts, dtype=np.float32)

        self.reconfig_total = 0.0
        self.reconfig_norm_total = 0.0
        self.reconfig_energy_total = 0.0
        self.reconfig_time_total = 0.0
        self.comp_total = 0.0
        self.util_score_total = 0.0
        self.energy_raw_total = 0.0
        self.energy_norm_total = 0.0
        self.energy_total_raw_total = 0.0
        self.energy_total_norm_total = 0.0
        self.dist_norm_total = 0.0
        self.dist_delta_total = 0.0
        self.constraint_pen_total = 0.0
        self.reward_total = 0.0

        self.pen_du_total = 0.0
        self.pen_cu_total = 0.0
        self.pen_link_total = 0.0
        self.pen_delay_total = 0.0

        self.du_violation_norm_total = 0.0
        self.cu_violation_norm_total = 0.0
        self.link_violation_norm_total = 0.0
        self.delay_violation_norm_total = 0.0

        self.du_violation_inc_raw_total = 0.0
        self.cu_violation_inc_raw_total = 0.0
        self.link_violation_inc_raw_total = 0.0

        self.pen_du_slot = np.zeros(self.cfg.num_ts, dtype=np.float64)
        self.pen_cu_slot = np.zeros(self.cfg.num_ts, dtype=np.float64)
        self.pen_link_slot = np.zeros(self.cfg.num_ts, dtype=np.float64)
        self.pen_delay_slot = np.zeros(self.cfg.num_ts, dtype=np.float64)

        self.du_violation_norm_slot = np.zeros(self.cfg.num_ts, dtype=np.float64)
        self.cu_violation_norm_slot = np.zeros(self.cfg.num_ts, dtype=np.float64)
        self.link_violation_norm_slot = np.zeros(self.cfg.num_ts, dtype=np.float64)
        self.delay_violation_norm_slot = np.zeros(self.cfg.num_ts, dtype=np.float64)

        return self._get_state()
        
    def _get_state(self) -> np.ndarray:
        ru = int(self.ru)
        ts = int(self.ts)
        du = int(self.topo.ru_to_du[ru])

        # Global normalisation references.
        max_ru_demand = max(float(_FIXED_DEMAND.max()), 1e-12)
        max_ts_demand = max(float(np.sum(_FIXED_DEMAND, axis=1).max()), 1e-12)

        max_du_cap = max(float(self.cfg.max_du_cap), 1e-12)
        max_cu_cap = max(float(self.cfg.max_cu_cap), 1e-12)
        max_link_cap = max(float(self.cfg.max_link_cap), 1e-12)

        # Current RU demand.
        current_demand_norm = float(self.demand[ts, ru]) / max_ru_demand
        current_demand_norm = float(np.clip(current_demand_norm, 0.0, 1.0))

        # Remaining RUs in actual decision order, including current RU.
        remaining_rus = self.ru_orders[ts, self.ru_pos:]
        remaining_demands = self.demand[ts, remaining_rus]

        # Absolute remaining TS demand, globally normalised.
        remaining_demand_norm = (
            float(np.sum(remaining_demands))
            / max_ts_demand
        )
        remaining_demand_norm = float(
            np.clip(remaining_demand_norm, 0.0, 1.0)
        )

        # Fraction of RUs still remaining.
        remaining_ru_fraction = (
            float(len(remaining_rus))
            / max(float(self.cfg.num_ru), 1e-12)
        )
        remaining_ru_fraction = float(
            np.clip(remaining_ru_fraction, 0.0, 1.0)
        )

        # Remaining demand belonging to the current DU.
        all_ru_dus = self.topo.ru_to_du
        remaining_dus = all_ru_dus[remaining_rus]

        current_du_mask = remaining_dus == du

        remaining_current_du_demand = float(
            np.sum(remaining_demands[current_du_mask])
        )

        remaining_current_du_demand_norm = (
            remaining_current_du_demand
            / max_ts_demand
        )
        remaining_current_du_demand_norm = float(
            np.clip(remaining_current_du_demand_norm, 0.0, 1.0)
        )

        # Time-slot identity.
        ts_norm = float(ts) / max(self.cfg.num_ts - 1, 1)

        # Remaining link capacity on current DU path.
        path_link_ratios = []
        for lk in self.topo.du_to_path_links[du]:
            idx = self.topo.link_index[lk]
            path_link_ratios.append(
                float(self.link_rem[idx]) / max_link_cap
            )

        if path_link_ratios:
            path_min_link_rem_norm = float(
                np.clip(min(path_link_ratios), -1.0, 1.0)
            )
        else:
            path_min_link_rem_norm = 1.0

        # Current DU identity.
        current_du_norm = float(du) / max(self.cfg.num_du - 1, 1)

        # Globally normalised DU remaining capacity.
        current_du_rem_norm = float(self.du_rem[du]) / max_du_cap
        current_du_rem_norm = float(
            np.clip(current_du_rem_norm, -1.0, 1.0)
        )

        # Globally normalised CU remaining capacity.
        cu_rem_norm = float(self.cu_rem) / max_cu_cap
        cu_rem_norm = float(
            np.clip(cu_rem_norm, -1.0, 1.0)
        )

        return np.array(
            [
                current_demand_norm,
                ts_norm,
                path_min_link_rem_norm,
                current_du_norm,
                current_du_rem_norm,
                cu_rem_norm,
                remaining_demand_norm,
                remaining_ru_fraction,
                remaining_current_du_demand_norm,
            ],
            dtype=np.float32,
        )

    def _compute_delay(self, ru: int) -> float:
        du = int(self.topo.ru_to_du[ru])
        length = sum(float(self.topo.midhaul_length[lk]) for lk in self.topo.du_to_path_links[du])
        hops = len(self.topo.du_to_path_links[du])
        return (12000 / (self.cfg.link_cap_init * 1e9)) + (4e-6) * length + 5e-6 * max(hops, 1)

    def _traffic_for_action(self, action: int, demand: float) -> float:
        if action in (0, 1):
            return demand * 1e-3
        if action == 2:
            return (1.02 * demand + 1.4) * 1e-3
        return 2500 * 1e-3

    def _constraint_penalty(
        self,
        du: int,
        action: int,
        traffic: float,
        delay: float,
        du_before: float,
        cu_before: float,
        link_before: Dict[int, float],
    ) -> Tuple[float, Dict]:
        """Return an incremental, normalised feasibility penalty.

        Charge only the increase in overload caused by this placement.
        Earlier placements have already incurred their penalties.
        """
        du_after = float(self.du_rem[du])
        cu_after = float(self.cu_rem)

        du_violation_before_raw = max(0.0, -float(du_before))
        du_violation_after_raw = max(0.0, -du_after)
        du_violation_inc_raw = max(0.0, du_violation_after_raw - du_violation_before_raw)
        du_violation = du_violation_inc_raw / max(self.cfg.du_init_cap, 1e-12)

        cu_violation_before_raw = max(0.0, -float(cu_before))
        cu_violation_after_raw = max(0.0, -cu_after)
        cu_violation_inc_raw = max(0.0, cu_violation_after_raw - cu_violation_before_raw)
        cu_violation = cu_violation_inc_raw / max(self.cfg.cu_init_cap, 1e-12)

        link_violation = 0.0
        link_violation_inc_raw_total = 0.0
        for lk in self.topo.du_to_path_links[du]:
            idx = self.topo.link_index[lk]
            before = float(link_before[idx])
            after = float(self.link_rem[idx])
            before_over = max(0.0, -before)
            after_over = max(0.0, -after)
            inc_raw = max(0.0, after_over - before_over)
            link_violation_inc_raw_total += inc_raw
            link_violation += inc_raw / max(self.cfg.link_cap_init, 1e-12)

        if action in (0, 1):
            thresh = self.cfg.delay_thresh
        elif action == 2:
            thresh = self.cfg.delay_thresh_action2
        else:
            thresh = self.cfg.delay_thresh_action3
        delay_violation = max(0.0, (float(delay) - thresh) / max(thresh, 1e-12))

        pen_du = -self.cfg.w_pen_du * du_violation
        pen_cu = -self.cfg.w_pen_cu * cu_violation
        pen_link = -self.cfg.w_pen_link * link_violation
        pen_delay = -self.cfg.w_pen_delay * delay_violation
        total = pen_du + pen_cu + pen_link + pen_delay

        # Raw excesses in physical units.
        pen_du_raw = -self.cfg.w_pen_du * du_violation_inc_raw
        pen_cu_raw = -self.cfg.w_pen_cu * cu_violation_inc_raw
        pen_link_raw = -self.cfg.w_pen_link * link_violation_inc_raw_total
        pen_delay_raw = -abs(self.cfg.w_pen_delay * (thresh - delay)) if delay > thresh else 0.0
        total_raw = pen_du_raw + pen_cu_raw + pen_link_raw + pen_delay_raw

        return total, {
            "pen_du": float(pen_du), "pen_cu": float(pen_cu),
            "pen_link": float(pen_link), "pen_delay": float(pen_delay),
            "total_penalty_raw": float(total_raw),
            "pen_du_raw": float(pen_du_raw), "pen_cu_raw": float(pen_cu_raw),
            "pen_link_raw": float(pen_link_raw), "pen_delay_raw": float(pen_delay_raw),
            "du_violation_norm": float(du_violation), "cu_violation_norm": float(cu_violation),
            "link_violation_norm": float(link_violation), "delay_violation_norm": float(delay_violation),
            "du_violation_inc_raw": float(du_violation_inc_raw),
            "cu_violation_inc_raw": float(cu_violation_inc_raw),
            "link_violation_inc_raw": float(link_violation_inc_raw_total),
        }

    def _split_locations(self, split: int) -> Tuple[int, int, int]:
        """Return locations of highPHY, MAC/RLC, PDCP/RRC as 1=DU, 0=CU.
        Matches the coarse action semantics: action 0 all DU, action 3 all CU.
        """
        if split == 0:
            return (1, 1, 1)
        if split == 1:
            return (1, 1, 0)
        if split == 2:
            return (1, 0, 0)
        return (0, 0, 0)

    def _migration(self, prev_a: int, action: int) -> Tuple[float, float, float]:
        if prev_a == action:
            return 0.0, 0.0, 0.0
        prev_loc = self._split_locations(prev_a)
        new_loc = self._split_locations(action)
        footprints = [self.cfg.omega_highphy_mb, self.cfg.omega_mac_rlc_mb, self.cfg.omega_pdcp_rrc_mb]
        moved_mb = self.cfg.omega_rep * sum(fp for fp, a, b in zip(footprints, prev_loc, new_loc) if a != b)
        if moved_mb <= 0:
            return 0.0, 0.0, 0.0
        mig_energy = self.cfg.alpha_mig * moved_mb + self.cfg.beta_mig
        mig_time = moved_mb / max(self.cfg.r_mig_mb_per_s, 1e-12)
        reconf_cost = self.cfg.eta_energy * mig_energy + self.cfg.eta_time * mig_time
        return float(mig_energy), float(mig_time), float(reconf_cost)

    def _mig_energy_bound(self) -> float:
        """Maximum physical migration energy over all split transitions."""
        return float(max(1e-12, max(
            self._migration(prev, cur)[0]
            for prev in ACTION_COEFF for cur in ACTION_COEFF
        )))

    def _reconfig_bound(self) -> float:
        """Maximum migration-aware reconfiguration cost for one RU decision."""
        mx = 0.0
        for prev in ACTION_COEFF:
            for cur in ACTION_COEFF:
                if prev == cur:
                    continue
                prev_loc = self._split_locations(prev)
                new_loc = self._split_locations(cur)
                footprints = [self.cfg.omega_highphy_mb, self.cfg.omega_mac_rlc_mb, self.cfg.omega_pdcp_rrc_mb]
                moved_mb = self.cfg.omega_rep * sum(fp for fp, a, b in zip(footprints, prev_loc, new_loc) if a != b)
                if moved_mb > 0:
                    mig_energy = self.cfg.alpha_mig * moved_mb + self.cfg.beta_mig
                    mig_time = moved_mb / max(self.cfg.r_mig_mb_per_s, 1e-12)
                    mx = max(mx, self.cfg.eta_energy * mig_energy + self.cfg.eta_time * mig_time)
        return float(max(mx, 1e-12))

    def _slot_energy_raw(self, ts: int) -> float:
        """
        Slot-level operational energy for the partial split configuration
        already assigned in time slot ts.

        Static power is charged once per active DU/CU in the slot.
        Dynamic power is based on capacity-capped DU/CU load.
        Network energy is proportional to accumulated midhaul traffic.
        """
        ts = int(ts)
        duration = self.cfg.slot_duration_for(ts)

        du_loads = np.asarray(self.du_load_slot_du[ts], dtype=np.float64)
        du_caps = max(float(self.cfg.du_init_cap), 1e-12)

        du_active = du_loads > 0.0
        du_loads_eff = np.clip(du_loads, 0.0, du_caps)

        e_du = duration * np.sum(
            du_active.astype(np.float64) * self.cfg.p_du_static
            + (du_loads_eff / du_caps) * self.cfg.p_du_dynamic
        )

        cu_load = float(self.cu_load_slot[ts])
        cu_cap = max(float(self.cfg.cu_init_cap), 1e-12)

        cu_active = 1.0 if cu_load > 0.0 else 0.0
        cu_load_eff = min(max(cu_load, 0.0), cu_cap)

        e_cu = duration * (
            cu_active * self.cfg.p_cu_static
            + (cu_load_eff / cu_cap) * self.cfg.p_cu_dynamic
        )

        e_net = (
            duration
            * self.cfg.p_net
            * float(self.traffic_slot[ts])
        )

        return float(e_du + e_cu + e_net)

    def _energy_bounds(self, ts: int) -> Tuple[float, float]:
        """
        Bounds used to normalise the incremental slot-level energy.

        The upper bound is deliberately conservative: one step may activate
        both DU and CU static power and add the maximum split-dependent traffic.
        """
        duration = self.cfg.slot_duration_for(ts)
        max_demand = float(_FIXED_DEMAND.max())
        max_traffic = max(
            self._traffic_for_action(a, max_demand)
            for a in ACTION_COEFF
        )

        e_max = (
            duration * (self.cfg.p_du_static + self.cfg.p_du_dynamic)
            + duration * (self.cfg.p_cu_static + self.cfg.p_cu_dynamic)
            + duration * self.cfg.p_net * max_traffic
        )

        return 0.0, float(max(e_max, 1e-12))

    def _energy_norm(self, energy_raw: float, ts: int | None = None) -> float:
        energy_min, energy_max = self.energy_bounds_by_ts[self.ts if ts is None else ts]
        return float(np.clip((energy_raw - energy_min) / max(energy_max - energy_min, 1e-12), 0.0, 1.0))

    def _du_util_current(self, ts: int | None = None) -> np.ndarray:
        """
        Current per-DU utilisation.

        u_d(k) = current DU-side load of DU d / DU capacity.
        """
        ts = int(self.ts if ts is None else ts)
        util = self.du_load_slot_du[ts] / max(self.cfg.du_init_cap, 1e-12)
        return np.clip(util, 0.0, 1.0)

    def _du_max_possible_util(self, ts: int | None = None) -> np.ndarray:
        """
        Maximum achievable per-DU utilisation in the current time slot.

        This assumes all RUs attached to each DU choose the most DU-side split.
        It is used only to decide whether the utilisation bottom-line is
        achievable for each DU.
        """
        ts = int(self.ts if ts is None else ts)
        max_du_coeff = max(v[0] for v in ACTION_COEFF.values())

        max_util = np.zeros(self.cfg.num_du, dtype=np.float32)

        for du in range(self.cfg.num_du):
            ru_indices = np.where(self.topo.ru_to_du == du)[0]
            offered_demand = float(np.sum(self.demand[ts, ru_indices]))
            offered_du_load = offered_demand * max_du_coeff
            max_util[du] = offered_du_load / max(self.cfg.du_init_cap, 1e-12)

        return max_util

    def util_bl_violation_current(self, u_min: float, ts: int | None = None) -> float:
        """
        CICA-SON-style utilisation bottom-line violation.

        First compute the violation DU by DU:

            max(0, U_min - u_d)

        Then average violations only over DUs for which U_min is achievable.
        Pass ts to evaluate a completed action's slot after step() advances time.
        """
        return float(self.util_bl_status_current(u_min, ts)["violation"])

    def util_bl_status_current(self, u_min: float, ts: int | None = None) -> Dict:
        """Return eligible-DU violation and whether the threshold is achievable."""
        u_d = self._du_util_current(ts)
        max_possible_u_d = self._du_max_possible_util(ts)
        eligible = max_possible_u_d + self.cfg.util_bl_eps >= float(u_min)
        eligible_count = int(np.count_nonzero(eligible))
        violation = (float(np.mean(np.maximum(0.0, float(u_min) - u_d[eligible])))
                     if eligible_count else 0.0)
        return {"violation": violation, "feasible": bool(eligible_count),
                "eligible_count": eligible_count}

    def _dist_norm_current(self) -> Tuple[float, float, float]:
        du_used_total = np.sum(np.clip(self.cfg.du_init_cap - self.du_rem, 0.0, self.cfg.du_init_cap))
        cu_used = np.clip(self.cfg.cu_init_cap - self.cu_rem, 0.0, self.cfg.cu_init_cap)
        u_du = float(np.clip(du_used_total / max(self.cfg.num_du * self.cfg.du_init_cap, 1e-12), 0.0, 1.0))
        u_cu = float(np.clip(cu_used / max(self.cfg.cu_init_cap, 1e-12), 0.0, 1.0))
        return abs(u_du - u_cu), u_du, u_cu

    def _reward(self, mode: str, info: Dict) -> float:
        """Reward used by expert training and full composition.

        Expert rewards intentionally exclude reconfiguration cost. Experts learn
        objective-specific behaviour under feasibility/capacity penalties only.
        Energy includes physical migration energy, but not migration time or
        weighted reconfiguration cost. The composed reward is unchanged.

        Main objective terms are normalised or bounded:
          util_score in [-1, 1] following CICA-SON's infeasibility-aware sign,
          comp_cost in [0, 1], energy_total_norm in [0, 1], dist_delta in [-1, 1].
        Distribution rewards use the change in imbalance; KPIs retain dist_norm.
        """
        constraint_pen = info["total_penalty"]  # normalised feasibility penalty
        if mode == "util":
            main = info["util_score"]
            return float(main + constraint_pen)
        if mode == "cost":
            main = -info["comp_cost"]
            return float(main + constraint_pen)
        if mode == "energy":
            main = -info["energy_total_norm"]
            return float(main + constraint_pen)
        if mode == "dist":
            main = -info["dist_delta"]
            return float(main + constraint_pen)
        if mode == "composed":
            main = info.get("intent_reward", 0.0)
            reconfig_pen = -self.cfg.w_reconfig * info["reconfig_norm"]
            return float(main + constraint_pen + reconfig_pen)
        raise ValueError(f"Unknown reward_mode: {mode}")

    def counterfactual_rewards(self, actions=None):
        """Evaluate rewards for actions at current state without changing env."""
        if actions is None:
            actions = range(self.cfg.action_dim)

        saved = {
            "ts": self.ts,
            "ru_pos": self.ru_pos,
            "ru": self.ru,
            "du_rem": self.du_rem.copy(),
            "cu_rem": self.cu_rem,
            "link_rem": self.link_rem.copy(),
            "prev_actions": self.prev_actions.copy(),
            "episode_rows": list(self.episode_rows),
            "du_load_episode": self.du_load_episode,
            "cu_load_episode": self.cu_load_episode,
            "du_load_slot": self.du_load_slot.copy(),
            "cu_load_slot": self.cu_load_slot.copy(),
            "du_load_slot_du": self.du_load_slot_du.copy(),
            "traffic_slot": self.traffic_slot.copy(),
            "reconfig_total": self.reconfig_total,
            "reconfig_norm_total": self.reconfig_norm_total,
            "reconfig_energy_total": self.reconfig_energy_total,
            "reconfig_time_total": self.reconfig_time_total,
            "comp_total": self.comp_total,
            "util_score_total": self.util_score_total,
            "energy_raw_total": self.energy_raw_total,
            "energy_norm_total": self.energy_norm_total,
            "energy_total_raw_total": self.energy_total_raw_total,
            "energy_total_norm_total": self.energy_total_norm_total,
            "dist_norm_total": self.dist_norm_total,
            "dist_delta_total": self.dist_delta_total,
            "constraint_pen_total": self.constraint_pen_total,
            "reward_total": self.reward_total,
            "pen_du_total": self.pen_du_total,
            "pen_cu_total": self.pen_cu_total,
            "pen_link_total": self.pen_link_total,
            "pen_delay_total": self.pen_delay_total,
            "du_violation_norm_total": self.du_violation_norm_total,
            "cu_violation_norm_total": self.cu_violation_norm_total,
            "link_violation_norm_total": self.link_violation_norm_total,
            "delay_violation_norm_total": self.delay_violation_norm_total,
            "du_violation_inc_raw_total": self.du_violation_inc_raw_total,
            "cu_violation_inc_raw_total": self.cu_violation_inc_raw_total,
            "link_violation_inc_raw_total": self.link_violation_inc_raw_total,
            "pen_du_slot": self.pen_du_slot.copy(),
            "pen_cu_slot": self.pen_cu_slot.copy(),
            "pen_link_slot": self.pen_link_slot.copy(),
            "pen_delay_slot": self.pen_delay_slot.copy(),
            "du_violation_norm_slot": self.du_violation_norm_slot.copy(),
            "cu_violation_norm_slot": self.cu_violation_norm_slot.copy(),
            "link_violation_norm_slot": self.link_violation_norm_slot.copy(),
            "delay_violation_norm_slot": self.delay_violation_norm_slot.copy(),
        }

        out = []
        for a in actions:
            res = self.step(int(a))
            out.append(float(res.reward))

            self.ts = saved["ts"]
            self.ru_pos = saved["ru_pos"]
            self.ru = saved["ru"]
            self.du_rem = saved["du_rem"].copy()
            self.cu_rem = saved["cu_rem"]
            self.link_rem = saved["link_rem"].copy()
            self.prev_actions = saved["prev_actions"].copy()
            self.episode_rows = list(saved["episode_rows"])
            self.du_load_episode = saved["du_load_episode"]
            self.cu_load_episode = saved["cu_load_episode"]
            self.du_load_slot = saved["du_load_slot"].copy()
            self.cu_load_slot = saved["cu_load_slot"].copy()
            self.du_load_slot_du = saved["du_load_slot_du"].copy()
            self.traffic_slot = saved["traffic_slot"].copy()
            self.reconfig_total = saved["reconfig_total"]
            self.reconfig_norm_total = saved["reconfig_norm_total"]
            self.reconfig_energy_total = saved["reconfig_energy_total"]
            self.reconfig_time_total = saved["reconfig_time_total"]
            self.comp_total = saved["comp_total"]
            self.util_score_total = saved["util_score_total"]
            self.energy_raw_total = saved["energy_raw_total"]
            self.energy_norm_total = saved["energy_norm_total"]
            self.energy_total_raw_total = saved["energy_total_raw_total"]
            self.energy_total_norm_total = saved["energy_total_norm_total"]
            self.dist_norm_total = saved["dist_norm_total"]
            self.dist_delta_total = saved["dist_delta_total"]
            self.constraint_pen_total = saved["constraint_pen_total"]
            self.reward_total = saved["reward_total"]
            self.pen_du_total = saved["pen_du_total"]
            self.pen_cu_total = saved["pen_cu_total"]
            self.pen_link_total = saved["pen_link_total"]
            self.pen_delay_total = saved["pen_delay_total"]
            self.du_violation_norm_total = saved["du_violation_norm_total"]
            self.cu_violation_norm_total = saved["cu_violation_norm_total"]
            self.link_violation_norm_total = saved["link_violation_norm_total"]
            self.delay_violation_norm_total = saved["delay_violation_norm_total"]
            self.du_violation_inc_raw_total = saved["du_violation_inc_raw_total"]
            self.cu_violation_inc_raw_total = saved["cu_violation_inc_raw_total"]
            self.link_violation_inc_raw_total = saved["link_violation_inc_raw_total"]
            self.pen_du_slot = saved["pen_du_slot"].copy()
            self.pen_cu_slot = saved["pen_cu_slot"].copy()
            self.pen_link_slot = saved["pen_link_slot"].copy()
            self.pen_delay_slot = saved["pen_delay_slot"].copy()
            self.du_violation_norm_slot = saved["du_violation_norm_slot"].copy()
            self.cu_violation_norm_slot = saved["cu_violation_norm_slot"].copy()
            self.link_violation_norm_slot = saved["link_violation_norm_slot"].copy()
            self.delay_violation_norm_slot = saved["delay_violation_norm_slot"].copy()

        return np.asarray(out, dtype=np.float32)

    def step(self, action: int, reward_mode: str | None = None, extra_info: Dict | None = None) -> StepResult:
        mode = reward_mode or self.reward_mode
        action = int(action)
        assert 0 <= action < self.cfg.action_dim
        ru, ts = int(self.ru_orders[self.ts, self.ru_pos]), int(self.ts)
        du = int(self.topo.ru_to_du[ru])
        demand = float(self.demand[ts, ru])
        dist_before, _, _ = self._dist_norm_current()
        
        energy_before = self._slot_energy_raw(ts)

        du_coeff, cu_coeff = ACTION_COEFF[action]
        du_load = demand * du_coeff
        cu_load = demand * cu_coeff

        # Save pre-action resource state so penalties can be incremental.
        du_before = float(self.du_rem[du])
        cu_before = float(self.cu_rem)
        link_before = {
            self.topo.link_index[lk]: float(self.link_rem[self.topo.link_index[lk]])
            for lk in self.topo.du_to_path_links[du]
        }

        self.du_load_episode += du_load
        self.cu_load_episode += cu_load
        self.du_load_slot[ts] += du_load
        self.cu_load_slot[ts] += cu_load
        self.du_load_slot_du[ts, du] += du_load
        self.du_rem[du] -= du_load
        self.cu_rem -= cu_load

        traffic = self._traffic_for_action(action, demand)
        self.traffic_slot[ts] += traffic

        for lk in self.topo.du_to_path_links[du]:
            self.link_rem[self.topo.link_index[lk]] -= traffic

        delay = self._compute_delay(ru)
        constraint_pen, pen_parts = self._constraint_penalty(
            du=du,
            action=action,
            traffic=traffic,
            delay=delay,
            du_before=du_before,
            cu_before=cu_before,
            link_before=link_before,
        )

        demand_norm = demand / max(float(_FIXED_DEMAND.max()), 1e-12)

        comp_cost = float(ACTION_COMP_COST[action] * demand_norm)

        util_coeff = 0.0 if self.du_rem[du] < 0 else 1.0
        util_score = float(util_coeff * ACTION_DU_SHARE[action] * demand_norm)

        prev_a = int(self.prev_actions[ru])
        reconfig_simple = abs(prev_a - action)
        reconfig_count_norm = reconfig_simple / max(self.cfg.action_dim - 1, 1)
        mig_energy, mig_time, reconf_cost = self._migration(prev_a, action)
        migration_reconfig_norm = float(np.clip(reconf_cost / max(self.reconfig_max, 1e-12), 0.0, 1.0))
        # Use migration-aware normalised reconfiguration cost at orchestration level.
        reconfig_norm = migration_reconfig_norm
        self.prev_actions[ru] = action

        energy_after = self._slot_energy_raw(ts)
        energy_raw = max(0.0, energy_after - energy_before)
        energy_norm = self._energy_norm(energy_raw, ts)
        energy_total_raw = float(energy_raw + mig_energy)
        energy_total_norm = float(np.clip(
            energy_total_raw / max(self.energy_total_max_for_ts(ts), 1e-12), 0.0, 1.0
        ))

        dist_after, u_du_agg, u_cu = self._dist_norm_current()
        dist_delta = dist_after - dist_before

        # Running averages include the current decision and reset only at episode start.
        # One episode spans all configured time slots and all RUs.
        step_index = len(self.episode_rows) + 1
        comp_cost_running_avg = (self.comp_total + comp_cost) / step_index
        util_score_running_avg = (self.util_score_total + util_score) / step_index
        energy_norm_running_avg = (self.energy_norm_total + energy_norm) / step_index
        energy_total_norm_running_avg = (
            self.energy_total_norm_total + energy_total_norm) / step_index
        dist_norm_running_avg = (self.dist_norm_total + dist_after) / step_index
        energy_raw_running_avg = (self.energy_raw_total + energy_raw) / step_index

        info = {
            "step": step_index - 1,
            "global_step_in_episode": step_index - 1,
            "ts": ts, "ru": int(ru), "ru_pos": int(self.ru_pos), "ru_order_mode": getattr(self.cfg, "ru_order", "fixed"), "du": du, "demand": demand, "action": action,
            "du_load": float(du_load), "cu_load": float(cu_load),
            "du_remaining": float(self.du_rem[du]), "cu_remaining": float(self.cu_rem),
            "comp_cost": comp_cost, "comp_cost_running_avg": float(comp_cost_running_avg),
            "util_score": util_score, "util_score_running_avg": float(util_score_running_avg),
            "energy_operational_raw": float(energy_raw),
            "energy_operational_norm": float(energy_norm),
            "energy_operational_norm_running_avg": float(energy_norm_running_avg),
            "slot_duration": self.cfg.slot_duration_for(ts),
            "initial_prev_split": int(self.cfg.initial_prev_split),
            "energy_total_max": self.energy_total_max_for_ts(ts),
            "energy_total_raw": energy_total_raw,
            "energy_total_norm": energy_total_norm,
            "energy_total_norm_running_avg": float(energy_total_norm_running_avg),
            "energy_raw": float(energy_raw), "energy_raw_running_avg": float(energy_raw_running_avg),
            "energy_norm": float(energy_norm), "energy_norm_running_avg": float(energy_norm_running_avg),
            "dist_norm": float(dist_after), "dist_norm_running_avg": float(dist_norm_running_avg),
            "dist_before": float(dist_before), "dist_after": float(dist_after),
            "dist_delta": float(dist_delta),
            "u_du_agg": float(u_du_agg), "u_cu": float(u_cu),
            "traffic": float(traffic), "delay": float(delay),
            "reconfig_cost": float(reconfig_simple),
            "reconfig_count_norm": float(reconfig_count_norm),
            "reconfig_norm": float(reconfig_norm),
            "mig_energy": float(mig_energy),
            "migration_energy": float(mig_energy),
            "mig_time": float(mig_time), "migration_reconfig_cost": float(reconf_cost),
            "migration_reconfig_norm": float(migration_reconfig_norm),
            "total_penalty": float(constraint_pen), **pen_parts,
        }
        if extra_info:
            info.update(extra_info)
        reward = self._reward(mode, info)
        info["reward"] = reward

        self.episode_rows.append(info.copy())
        self.reward_total += reward
        self.reconfig_total += reconfig_simple
        self.reconfig_norm_total += reconfig_norm
        self.reconfig_energy_total += mig_energy
        self.reconfig_time_total += mig_time
        self.comp_total += comp_cost
        self.util_score_total += util_score
        self.energy_raw_total += energy_raw
        self.energy_norm_total += energy_norm
        self.energy_total_raw_total += energy_total_raw
        self.energy_total_norm_total += energy_total_norm
        self.dist_norm_total += dist_after
        self.dist_delta_total += dist_delta
        self.constraint_pen_total += constraint_pen

        self.pen_du_total += pen_parts["pen_du"]
        self.pen_cu_total += pen_parts["pen_cu"]
        self.pen_link_total += pen_parts["pen_link"]
        self.pen_delay_total += pen_parts["pen_delay"]

        self.du_violation_norm_total += pen_parts["du_violation_norm"]
        self.cu_violation_norm_total += pen_parts["cu_violation_norm"]
        self.link_violation_norm_total += pen_parts["link_violation_norm"]
        self.delay_violation_norm_total += pen_parts["delay_violation_norm"]

        self.du_violation_inc_raw_total += pen_parts["du_violation_inc_raw"]
        self.cu_violation_inc_raw_total += pen_parts["cu_violation_inc_raw"]
        self.link_violation_inc_raw_total += pen_parts["link_violation_inc_raw"]

        self.pen_du_slot[ts] += pen_parts["pen_du"]
        self.pen_cu_slot[ts] += pen_parts["pen_cu"]
        self.pen_link_slot[ts] += pen_parts["pen_link"]
        self.pen_delay_slot[ts] += pen_parts["pen_delay"]

        self.du_violation_norm_slot[ts] += pen_parts["du_violation_norm"]
        self.cu_violation_norm_slot[ts] += pen_parts["cu_violation_norm"]
        self.link_violation_norm_slot[ts] += pen_parts["link_violation_norm"]
        self.delay_violation_norm_slot[ts] += pen_parts["delay_violation_norm"]

        done = False

        if self.ru_pos < self.cfg.num_ru - 1:
            self.ru_pos += 1
            self.ru = int(self.ru_orders[self.ts, self.ru_pos])
        else:
            self.ru_pos = 0

            if getattr(self, "single_ts_episode", False):
                done = True
            else:
                if self.ts < self.cfg.num_ts - 1:
                    self.ts += 1
                    self.ru = int(self.ru_orders[self.ts, self.ru_pos])

                    self.du_rem[:] = self.cfg.du_init_cap
                    self.cu_rem = float(self.cfg.cu_init_cap)
                    self.link_rem[:] = self.cfg.link_cap_init
                else:
                    done = True
        return StepResult(state=self._get_state(), reward=reward, done=done, info=info)

    def get_du_fraction_per_slot(self):
        eps = 1e-12
        return self.du_load_slot / (self.du_load_slot + self.cu_load_slot + eps)

    def episode_metrics(self) -> Dict[str, float]:
        util_ts_du = np.clip(self.du_load_slot_du / max(self.cfg.du_init_cap, 1e-12), 0.0, 1.0)
        util_du = util_ts_du.mean(axis=0)
        total_du = float(self.du_load_episode)
        total_cu = float(self.cu_load_episode)
        rows = max(len(self.episode_rows), 1)
        energy_raw_avg = float(self.energy_raw_total / rows)
        energy_norm_avg = float(self.energy_norm_total / rows)
        dist_norm_avg = float(self.dist_norm_total / rows)
        out = {
            "episode_steps": int(rows),
            "time_slots": int(self.cfg.num_ts),
            "num_ru": int(self.cfg.num_ru),
            "reward": float(self.reward_total),
            "reward_avg_step": float(self.reward_total / rows),
            "comp_cost": float(self.comp_total),
            "comp_cost_avg": float(self.comp_total / rows),
            "util_score": float(self.util_score_total),
            "util_score_avg": float(self.util_score_total / rows),
            "initial_prev_split": int(self.cfg.initial_prev_split),
            "energy_operational_raw_total": float(self.energy_raw_total),
            "energy_operational_raw_avg": energy_raw_avg,
            "energy_operational_norm_avg": energy_norm_avg,
            "energy_total_raw_avg": float(self.energy_total_raw_total / rows),
            "energy_raw_total": float(self.energy_raw_total),
            "mig_energy_total": float(self.reconfig_energy_total),
            "energy_total_raw_total": float(self.energy_total_raw_total),
            "energy_total_norm_avg": float(self.energy_total_norm_total / rows),
            "reconfig_total": float(self.reconfig_total),
            "reconfig_energy_total": float(self.reconfig_energy_total),
            "reconfig_time_total": float(self.reconfig_time_total),
            "energy_raw": float(self.energy_raw_total),
            "energy_raw_avg": energy_raw_avg,
            "energy_norm": energy_norm_avg,
            "energy_norm_avg": energy_norm_avg,
            "dist_norm": dist_norm_avg,
            "dist_norm_avg": dist_norm_avg,
            "dist_delta_total": float(self.dist_delta_total),
            "dist_delta_avg": float(self.dist_delta_total / rows),
            "reconfig_cost": float(self.reconfig_total),
            "reconfig_cost_avg": float(self.reconfig_total / rows),
            "reconfig_norm": float(self.reconfig_norm_total),
            "reconfig_norm_avg": float(self.reconfig_norm_total / rows),
            "mig_energy": float(self.reconfig_energy_total),
            "migration_energy": float(self.reconfig_energy_total),
            "mig_energy_avg": float(self.reconfig_energy_total / rows),
            "mig_time": float(self.reconfig_time_total),
            "mig_time_avg": float(self.reconfig_time_total / rows),
            "total_penalty": float(self.constraint_pen_total),
            "penalty_avg_step": float(self.constraint_pen_total / rows),
            "traffic_total": float(np.sum(self.traffic_slot)),
            # Weighted penalties. Their sum should match total_penalty.
            "pen_du": float(self.pen_du_total),
            "pen_cu": float(self.pen_cu_total),
            "pen_link": float(self.pen_link_total),
            "pen_delay": float(self.pen_delay_total),
            "pen_du_avg_step": float(self.pen_du_total / rows),
            "pen_cu_avg_step": float(self.pen_cu_total / rows),
            "pen_link_avg_step": float(self.pen_link_total / rows),
            "pen_delay_avg_step": float(self.pen_delay_total / rows),

            # Coefficient-free normalised violations. Use these to compare the
            # actual severity of DU, CU, link and delay violations.
            "du_violation_norm": float(self.du_violation_norm_total),
            "cu_violation_norm": float(self.cu_violation_norm_total),
            "link_violation_norm": float(self.link_violation_norm_total),
            "delay_violation_norm": float(self.delay_violation_norm_total),
            "du_violation_norm_avg_step": float(self.du_violation_norm_total / rows),
            "cu_violation_norm_avg_step": float(self.cu_violation_norm_total / rows),
            "link_violation_norm_avg_step": float(self.link_violation_norm_total / rows),
            "delay_violation_norm_avg_step": float(self.delay_violation_norm_total / rows),

            # Physical-unit totals.
            "du_violation_inc_raw": float(self.du_violation_inc_raw_total),
            "cu_violation_inc_raw": float(self.cu_violation_inc_raw_total),
            "link_violation_inc_raw": float(self.link_violation_inc_raw_total),

            "du_util_avg": float(util_du.mean()),
            "du_util_min": float(util_du.min()),
            "du_util_max": float(util_du.max()),
            "du_util_std": float(util_du.std()),
            "du_load_total": total_du,
            "cu_load_total": total_cu,
            "du_fraction": total_du / max(total_du + total_cu, 1e-12),
        }
        for i, v in enumerate(self.get_du_fraction_per_slot()):
            out[f"du_fraction_ts_{i}"] = float(v)
            out[f"du_load_ts_{i}"] = float(self.du_load_slot[i])
            out[f"cu_load_ts_{i}"] = float(self.cu_load_slot[i])
            out[f"du_util_avg_ts_{i}"] = float(np.clip(self.du_load_slot_du[i] / max(self.cfg.du_init_cap, 1e-12), 0.0, 1.0).mean())
            out[f"traffic_ts_{i}"] = float(self.traffic_slot[i])
            out[f"pen_du_ts_{i}"] = float(self.pen_du_slot[i])
            out[f"pen_cu_ts_{i}"] = float(self.pen_cu_slot[i])
            out[f"pen_link_ts_{i}"] = float(self.pen_link_slot[i])
            out[f"pen_delay_ts_{i}"] = float(self.pen_delay_slot[i])
            out[f"du_violation_norm_ts_{i}"] = float(self.du_violation_norm_slot[i])
            out[f"cu_violation_norm_ts_{i}"] = float(self.cu_violation_norm_slot[i])
            out[f"link_violation_norm_ts_{i}"] = float(self.link_violation_norm_slot[i])
            out[f"delay_violation_norm_ts_{i}"] = float(self.delay_violation_norm_slot[i])

            ts_actions = [
                int(r["action"]) for r in self.episode_rows
                if int(r["ts"]) == i
            ]
            ts_counts = np.bincount(ts_actions, minlength=self.cfg.action_dim)
            for a, c in enumerate(ts_counts):
                out[f"action_{a}_count_ts_{i}"] = int(c)

        counts = np.bincount([int(r["action"]) for r in self.episode_rows], minlength=self.cfg.action_dim)
        for a, c in enumerate(counts):
            out[f"action_{a}_count"] = int(c)
        return out
