"""Specialist configuration, seeding and checkpoint loading."""
from __future__ import annotations
import hashlib, random, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
STEP2H=ROOT/"results/specialist_engine"
for p in (str(ROOT),str(STEP2H)):
    if p not in sys.path: sys.path.insert(0,p)
import engine as synchronized
from experts.ppo import ActorCriticLSTM
from methods.configs.pilot import cfg as v3_cfg
from methods.objective_specific_state_pilot.state import STATE_DIM,state_names

OBJECTIVES=("Utilisation","Energy Consumption","Load Imbalance")
SLUG={"Utilisation":"utilisation","Energy Consumption":"energy","Load Imbalance":"load_balancing"}
PPO_SEED=1234; ORDER_SEED=1234; VALIDATION_SEED=12026; TRAIN_MACROS=2000; INTERVAL=100

def config(seed=PPO_SEED):
    return replace(v3_cfg(seed),ru_order="random")

def seed_process(seed=PPO_SEED):
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)

def model_hash(model):
    h=hashlib.sha256()
    for n,v in sorted(model.state_dict().items()):
        t=v.detach().cpu().contiguous();h.update(n.encode()+b"\0"+str(tuple(t.shape)).encode()+b"\0"+str(t.dtype).encode()+b"\0"+t.numpy().tobytes())
    return h.hexdigest()

def load_model(path,objective=None):
    q=torch.load(path,map_location="cpu",weights_only=False); obj=objective or q["objective"]
    if q["state_dim"]!=STATE_DIM or tuple(q["state_order"])!=state_names(obj):raise RuntimeError("state contract mismatch")
    m=ActorCriticLSTM(STATE_DIM,4,config(int(q["ppo_seed"])));m.load_state_dict(q["model_state"]);m.eval();m._objective=obj
    return m,q

FinalRewardEnv=synchronized.FinalRewardEnv

