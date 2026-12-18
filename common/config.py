from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    # Topology / episode
    num_du: int = 10
    ru_per_du: int = 10
    num_ru: int = 100
    num_ts: int = 5
    initial_prev_split: int = 1
    action_dim: int = 4
    # Episode definition: "all_ts" or "single_ts"
    episode_mode: str = "single_ts"
    # RU decision order within each time slot: fixed | random | demand_desc
    ru_order: str = "random"

    # Capacities: kept consistent with CICA-SON
    du_init_cap: float = 2.0
    cu_init_cap: float = 32.0
    link_cap_init: float = 60.0
    
    max_du_cap: float = 2.0
    max_cu_cap: float = 32.0
    max_link_cap: float = 60.0

    # Delay thresholds: kept consistent with CICA-SON
    delay_thresh: float = 30e-3
    delay_thresh_action2: float = 2e-3
    delay_thresh_action3: float = 0.25e-3

    # Penalties: kept consistent with CICA-SON
    w_pen_du: float = 20.0
    w_pen_cu: float = 200.0
    w_pen_link: float = 400.0
    w_pen_delay: float = 40.0
    w_reconfig: float = 0.05

    # Energy model from manuscript
    slot_durations: tuple = (5*3600, 5*3600, 5*3600, 5*3600, 4*3600)
    p_du_static: float = 120.0
    p_du_dynamic: float = 280.0
    p_cu_static: float = 240.0
    p_cu_dynamic: float = 560.0
    p_net: float = 0.0001

    # Migration-aware reconfiguration model from manuscript
    omega_highphy_mb: float = 1795.0
    omega_mac_rlc_mb: float = 415.0
    omega_pdcp_rrc_mb: float = 820.0
    omega_rep: float = 3.0
    alpha_mig: float = 0.512
    beta_mig: float = 20.165
    r_mig_mb_per_s: float = 1000.0
    eta_energy: float = 1.0
    eta_time: float = 1.0
    
    # Composer
    composer_deterministic = True      # True: argmax, False: sample
    composer_dynamic_weights = False   # selected composer: fixed weights per episode
    util_bl_eps: float = 1e-8
    
    # Bottom-line penalty weight used in composed intent reward.
    w_bl: float = 5.0

    # PPO defaults
    seed: int = 1234
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_epochs: int = 2
    minibatches: int = 1
    clip_eps: float = 0.2
    # Slightly conservative defaults to reduce PPO overshooting after early good policies.
    lr: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    eval_interval: int = 20

    # PPO-LSTM network
    hidden_dim: int = 64
    lstm_dim: int = 32
    


    # Output structure
    results_dir: str = "results"
    models_dir: str = "models"
    
    # Other
    plot_interval: int = 100
    save_step_csv: bool = False
    torch_threads: int = 1
    # Policy network
    policy_net: str = "lstm"      # "lstm" or "mlp"

    def slot_duration_for(self, ts: int) -> float:
        return float(self.slot_durations[ts])

    @property
    def steps_per_episode(self) -> int:
        if self.episode_mode == "single_ts":
            return self.num_ru
        return self.num_ru * self.num_ts


CFG = Config()
