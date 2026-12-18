"""Experiment constants and random stream derivation."""
from dataclasses import replace
import numpy as np
from common.config import Config

PROTOCOL_CODE=35
PPO_SEED=1234
ORDER_SEED=1234
VALIDATION_SEED=12026
TRAIN_MACROS=2000
CHECKPOINT_INTERVAL=100
REPETITIONS=20
E_MIN_MJ=2.8148400
E_MAX_MJ=516.7210105
E_SPAN_MJ=513.9061705
CU_STATIC_MACRO_MJ=66.3552
OBJECTIVES=("Utilisation","Energy Consumption","Load Imbalance")
OBJECTIVE_CODES={"Utilisation":11,"Energy Consumption":12,"Load Imbalance":13}
ARMS=("masked","unmasked")
INTENTS=(
 ("Balanced",(1/3,1/3,1/3)),
 ("Utilisation > Energy Consumption > Load Imbalance",(.50,.35,.15)),
 ("Utilisation > Load Imbalance > Energy Consumption",(.50,.15,.35)),
 ("Energy Consumption > Utilisation > Load Imbalance",(.35,.50,.15)),
 ("Energy Consumption > Load Imbalance > Utilisation",(.15,.50,.35)),
 ("Load Imbalance > Utilisation > Energy Consumption",(.35,.15,.50)),
 ("Load Imbalance > Energy Consumption > Utilisation",(.15,.35,.50)),
)
CORNERS=(("Utilisation only",(1.,0.,0.)),("Energy Consumption only",(0.,1.,0.)),("Load Imbalance only",(0.,0.,1.)))

def cfg(seed=PPO_SEED):
    return Config(seed=int(seed),gamma=.95,gae_lambda=.95,ppo_epochs=2,minibatches=1,
      clip_eps=.2,lr=3e-4,value_coef=.5,entropy_coef=.01,max_grad_norm=.5,
      hidden_dim=64,lstm_dim=32,episode_mode="single_ts",ru_order="fixed",
      du_init_cap=2.,max_du_cap=2.,cu_init_cap=32.,max_cu_cap=32.,
      link_cap_init=100.,max_link_cap=100.,w_pen_du=20.,w_pen_cu=20.,
      w_pen_link=20.,w_pen_delay=20.,initial_prev_split=1,torch_threads=1,save_step_csv=False)

def derived_seed(root,code):
    return int(np.random.SeedSequence([PROTOCOL_CODE,int(root),int(code)]).generate_state(1,dtype=np.uint64)[0])

def training_order(macro,ts):
    return np.random.default_rng(np.random.SeedSequence([PROTOCOL_CODE,ORDER_SEED,int(macro),int(ts)])).permutation(100).astype(np.int32)

def validation_order(repetition,ts):
    return np.random.default_rng(np.random.SeedSequence([VALIDATION_SEED,int(ts),int(repetition)])).permutation(100).astype(np.int32)
