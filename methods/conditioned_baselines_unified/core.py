"""Shared final PC-MORL/LG-PMoE training and evaluation contract."""
from __future__ import annotations

import hashlib
import io
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]

from baselines.common.accounting import macro_accounting, ts_accounting
from baselines.common.masking import filter_with_projection, operational_action
from common.action_masking import project_actions
from common.env import _FIXED_DEMAND
from experts.ppo import ActorCriticLSTM, compute_gae
from methods.configs.pilot import CORNERS, INTENTS, cfg as base_cfg, validation_order
from methods.objective_specific_state_pilot.state import objective_state
from methods.specialists.core import current_controllable_j
from results.specialist_core.contract import load_model as load_final_specialist
from methods.common.temporal import reset_time_slot
from .state import FINAL_STATE_DIM, FINAL_STATE_NAMES, final_physical_state

PPO_SEED = 1234
ORDER_SEED = 1234
VALIDATION_SEED = 12026
TRAIN_MACROS = 6000
CHECKPOINT_INTERVAL = 100
RU_PER_TS = 100
TS_PER_MACRO = 5
INVALID_LOGIT = -1e9
ENERGY_REWARD_SCALE_J = 139_067_424.5
E_MAX_MJ = 516.7210105
E_SPAN_MJ = 513.9061705
TRAINING_PREFERENCE_SEED = 6817903963994190938
VALIDATION_PREFERENCE_SEED = 12249300089427818080
CONTINUOUS_BANK_SHA256 = "3907313287c0d988f9266ff5af245f6e7fee88ca64e19ae86da028029a298bb7"
OBJECTIVES = ("Utilisation", "Energy Consumption", "Load Imbalance")
EXPERT_ORDER = OBJECTIVES


def config(seed=PPO_SEED):
    return replace(base_cfg(seed), ru_order="random")


def seed_process(seed=PPO_SEED):
    np.random.seed(int(seed)); random.seed(int(seed)); torch.manual_seed(int(seed))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_state_sha256(model) -> str:
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        h.update(name.encode() + b"\0" + str(tuple(tensor.shape)).encode() + b"\0" + tensor.numpy().tobytes())
    return h.hexdigest()


class ConditionedEnv(__import__("methods.specialists.core", fromlist=["SpecialistEnv"]).SpecialistEnv):
    def __init__(self, cfg, preference):
        self.preference = np.asarray(preference, dtype=np.float64)
        if self.preference.shape != (3,) or np.any(self.preference < 0) or not np.isclose(self.preference.sum(), 1.0):
            raise ValueError("Preference must be a nonnegative three-vector summing to one")
        super().__init__(cfg, "Utilisation")

    @property
    def state_dim(self):
        return FINAL_STATE_DIM

    def _get_state(self):
        return final_physical_state(self)

    def set_preference(self, preference):
        value = np.asarray(preference, dtype=np.float64)
        if value.shape != (3,) or np.any(value < 0) or not np.isclose(value.sum(), 1.0):
            raise ValueError("Invalid preference")
        self.preference = value.copy()

    def _reward(self, mode, info):
        if mode != "v3":
            return super()._reward(mode, info)
        d_after, u_after, _ = self._dist_norm_current()
        after_e = current_controllable_j(self) + float(info["migration_energy"])
        before_u, before_e, before_d = self._v3_before
        vector = np.asarray([
            float(u_after) - before_u,
            -(after_e - before_e) / ENERGY_REWARD_SCALE_J,
            -(float(d_after) - before_d),
        ], dtype=np.float64)
        objective = float(self.preference @ vector)
        info.update({
            "conditioned_delta_utilisation": float(vector[0]),
            "conditioned_negative_delta_energy": float(vector[1]),
            "conditioned_negative_delta_imbalance": float(vector[2]),
            "conditioned_objective_reward": objective,
            "conditioned_physical_penalty": float(info["total_penalty"]),
        })
        return objective + float(info["total_penalty"])


class GateActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(28, 64)
        self.lstm = nn.LSTM(64, 32, batch_first=True)
        self.gate = nn.Linear(32, 3)
        self.value = nn.Linear(32, 1)

    def initial_state(self, batch_size=1):
        p = next(self.parameters())
        return (torch.zeros(1, batch_size, 32, dtype=p.dtype, device=p.device),
                torch.zeros(1, batch_size, 32, dtype=p.dtype, device=p.device))

    def forward(self, x, hidden=None):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        z = torch.tanh(self.shared(x))
        z, hidden = self.lstm(z, hidden)
        return self.gate(z), self.value(z).squeeze(-1), hidden


def parameter_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def validation_preferences() -> np.ndarray:
    values = np.random.default_rng(VALIDATION_PREFERENCE_SEED).dirichlet(np.ones(3), size=20).astype(np.float64)
    digest = hashlib.sha256(values.tobytes()).hexdigest()
    if digest != CONTINUOUS_BANK_SHA256:
        raise RuntimeError(f"Continuous validation preference bank hash mismatch: {digest}")
    return values


def normalized_scores(row: dict, weights) -> dict:
    scores = np.asarray([
        float(row["odu_utilisation"]),
        (E_MAX_MJ - float(row["controllable_energy_mj"])) / E_SPAN_MJ,
        1.0 - float(row["du_cu_load_imbalance"]),
    ], dtype=np.float64)
    if not np.isfinite(scores).all():
        raise RuntimeError("Nonfinite normalized score")
    return {
        "normalized_utilisation": float(scores[0]),
        "normalized_energy": float(scores[1]),
        "normalized_load_balancing": float(scores[2]),
        "normalized_requested_utility": float(np.asarray(weights, dtype=float) @ scores),
    }


def scenario_hashes(repetition: int) -> tuple[str, str]:
    traffic = hashlib.sha256(np.asarray(_FIXED_DEMAND, dtype=np.int32).tobytes()).hexdigest()
    orders = hashlib.sha256(b"".join(validation_order(repetition, ts).astype("<i4").tobytes() for ts in range(5))).hexdigest()
    return traffic, orders


def install_training_ts(env, ts: int, carried):
    state = env.reset_temporal(ts, preserve_prev_actions=ts > 0)
    if ts > 0 and not np.array_equal(env.prev_actions, carried):
        raise RuntimeError("RU-identity previous-split carry failed")
    return state


def masked_dist(logits, masks):
    masks = torch.as_tensor(masks, dtype=torch.bool, device=logits.device).reshape(logits.shape)
    if not bool(masks.any(dim=-1).all()):
        raise RuntimeError("Empty effective behavior mask")
    return Categorical(logits=logits.masked_fill(~masks, INVALID_LOGIT))


def mixture_dist(gate_logits, inputs, masks=None):
    gate_weights = torch.softmax(gate_logits, dim=-1)
    expert_probs = inputs[..., 13:25].reshape(*inputs.shape[:-1], 3, 4)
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
    if states.shape != (1, 100, 16) or masks.shape != (1, 100, 4):
        raise RuntimeError("Invalid PC-MORL full-TS batch")
    with torch.no_grad():
        logits, _, _ = model(states); reconstructed = masked_dist(logits, masks).log_prob(actions)
        logerr = float((reconstructed - old).abs().max()); ratioerr = float((torch.exp(reconstructed-old)-1).abs().max())
    if logerr > 1e-5 or ratioerr > 1e-5:
        raise RuntimeError(("PC stored-mask reconstruction", logerr, ratioerr))
    losses=[]; entropies=[]
    for _ in range(cfg.ppo_epochs):
        starts=[0]; np.random.shuffle(starts)
        logits, values, _ = model(states); dist = masked_dist(logits, masks)
        new = dist.log_prob(actions); ratio = torch.exp(new-old)
        policy = -torch.min(ratio*adv, torch.clamp(ratio, 1-cfg.clip_eps, 1+cfg.clip_eps)*adv).mean()
        loss = policy + cfg.value_coef*F.mse_loss(values, returns) - cfg.entropy_coef*dist.entropy().mean()
        optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm); optimizer.step()
        losses.append(float(loss)); entropies.append(float(dist.entropy().mean()))
    return {"loss":float(np.mean(losses)),"entropy":float(np.mean(entropies)),"logerr":logerr,"ratioerr":ratioerr}


def ppo_update_gate(gate, optimizer, batch, cfg):
    states = torch.as_tensor(np.asarray(batch["states"]), dtype=torch.float32).unsqueeze(0)
    actions = torch.as_tensor(batch["actions"], dtype=torch.long).unsqueeze(0)
    old = torch.as_tensor(batch["logprobs"], dtype=torch.float32).unsqueeze(0)
    returns = torch.as_tensor(batch["returns"], dtype=torch.float32).unsqueeze(0)
    adv = torch.as_tensor(batch["advantages"], dtype=torch.float32)
    adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).unsqueeze(0)
    masks = torch.as_tensor(np.asarray(batch["masks"]), dtype=torch.bool).unsqueeze(0)
    if states.shape != (1, 100, 28) or masks.shape != (1, 100, 4):
        raise RuntimeError("Invalid LG-PMoE full-TS batch")
    with torch.no_grad():
        logits, _, _ = gate(states); reconstructed = mixture_dist(logits, states, masks)[0].log_prob(actions)
        logerr = float((reconstructed-old).abs().max()); ratioerr = float((torch.exp(reconstructed-old)-1).abs().max())
    if logerr > 1e-5 or ratioerr > 1e-5:
        raise RuntimeError(("LG stored-mask reconstruction", logerr, ratioerr))
    losses=[]; entropies=[]
    for _ in range(cfg.ppo_epochs):
        starts=[0]; np.random.shuffle(starts)
        logits, values, _ = gate(states); dist = mixture_dist(logits, states, masks)[0]
        new=dist.log_prob(actions); ratio=torch.exp(new-old)
        policy=-torch.min(ratio*adv,torch.clamp(ratio,1-cfg.clip_eps,1+cfg.clip_eps)*adv).mean()
        loss=policy+cfg.value_coef*F.mse_loss(values,returns)-cfg.entropy_coef*dist.entropy().mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(gate.parameters(),cfg.max_grad_norm);optimizer.step()
        losses.append(float(loss));entropies.append(float(dist.entropy().mean()))
    return {"loss":float(np.mean(losses)),"entropy":float(np.mean(entropies)),"logerr":logerr,"ratioerr":ratioerr}


def load_frozen_triplet():
    registry = pd.read_csv(ROOT/"results/specialist_checkpoints/frozen_specialist_registry.csv")
    cell = registry[(registry.ppo_seed==1234)&(registry.active_ru_order_seed==1234)].copy()
    if len(cell)!=3 or set(cell.objective)!=set(EXPERT_ORDER):
        raise RuntimeError("Final frozen 1234/1234 triplet is incomplete")
    models={}; manifest=[]
    for objective in EXPERT_ORDER:
        row=cell[cell.objective==objective].iloc[0]; path=ROOT/str(row.checkpoint); digest=sha256(path)
        if digest!=str(row.checkpoint_file_sha256):
            raise RuntimeError(f"Frozen {objective} checkpoint hash mismatch")
        model,payload=load_final_specialist(path,objective)
        for parameter in model.parameters(): parameter.requires_grad_(False)
        models[objective]=model
        manifest.append({"objective":objective,"checkpoint":path.relative_to(ROOT).as_posix(),"sha256":digest,
                         "canonical_model_state_sha256":str(row.canonical_model_state_sha256),"state_dim":int(payload["state_dim"]),
                         "parameters":int(sum(p.numel() for p in model.parameters()))})
    if sum(x["parameters"] for x in manifest)!=40431:
        raise RuntimeError("Frozen resident specialist parameter count mismatch")
    return models,manifest


def expert_probabilities(env, models, hidden):
    probabilities=[]; next_hidden={}
    with torch.no_grad():
        for objective in EXPERT_ORDER:
            values,h=models[objective].policy_probs(objective_state(env,objective),hidden[objective])
            values=np.asarray(values,dtype=np.float64)
            if values.shape!=(4,) or np.any(values<0) or not np.isclose(values.sum(),1.0,atol=1e-6):
                raise RuntimeError("Invalid frozen expert distribution")
            probabilities.append(values);next_hidden[objective]=tuple(x.detach() for x in h)
    return np.stack(probabilities),next_hidden


def gate_input(env, probabilities, weights):
    result=np.concatenate((final_physical_state(env),np.asarray(probabilities,dtype=np.float32).reshape(-1),np.asarray(weights,dtype=np.float32)))
    if result.shape!=(28,) or not np.isfinite(result).all():raise RuntimeError("Invalid gate input")
    return result.astype(np.float32,copy=False)


def evaluate(method, policy, weights, repetition, specialists=None, capture=False):
    weights=np.asarray(weights,dtype=np.float64); env=ConditionedEnv(config(VALIDATION_SEED),weights);carry=None;tsrows=[]
    diagnostics=[]; action_counts=np.zeros(4,int); method_runtime=filter_runtime=env_runtime=0.0
    policy_entropy=top_probability=top_two_margin=0.0
    traffic_hash,order_hash=scenario_hashes(repetition)
    for ts in range(5):
        state=reset_time_slot(env,ts,validation_order(repetition,ts),carry)
        hidden=policy.initial_state() if method=="PC-MORL" else None
        gate_hidden=policy.initial_state() if method=="LG-PMoE" else None
        expert_hidden={o:specialists[o].initial_state() for o in EXPERT_ORDER} if method in ("LG-PMoE","APC") else None
        decisions=[]
        while len(env.episode_rows)<100:
            tic=time.perf_counter(); extra={}
            if method=="PC-MORL":
                x=np.concatenate((final_physical_state(env),weights.astype(np.float32))).astype(np.float32)
                with torch.no_grad(): logits,_,h=policy(torch.as_tensor(x).view(1,1,-1),hidden)
                hidden=tuple(z.detach() for z in h); probs=torch.softmax(logits[:,-1],-1).squeeze().numpy().astype(float)
            else:
                ep,expert_hidden=expert_probabilities(env,specialists,expert_hidden)
                if method=="APC": probs=np.sum(weights[:,None]*ep,axis=0);extra={"expert_probabilities":ep,"mixture_weights":weights}
                else:
                    x=gate_input(env,ep,weights)
                    with torch.no_grad(): gl,_,h=policy(torch.as_tensor(x).view(1,1,-1),gate_hidden);dist,gw,mix=mixture_dist(gl[:,-1],torch.as_tensor(x).view(1,-1))
                    gate_hidden=tuple(z.detach() for z in h);probs=mix.squeeze().numpy().astype(float);gw=gw.squeeze().numpy().astype(float)
                    extra={"expert_probabilities":ep,"mixture_weights":gw,"gate_entropy":float(-(gw*np.log(np.clip(gw,1e-300,None))).sum()),"gate_argmax":int(np.argmax(gw))}
            method_runtime+=time.perf_counter()-tic
            ordered=np.sort(np.asarray(probs,dtype=float));policy_entropy+=float(-(probs*np.log(np.clip(probs,1e-300,None))).sum()/np.log(4));top_probability+=float(ordered[-1]);top_two_margin+=float(ordered[-1]-ordered[-2])
            tic=time.perf_counter();projection=project_actions(env);filtered=filter_with_projection(probs,projection);action=operational_action(filtered);filter_runtime+=time.perf_counter()-tic
            valid=np.asarray(projection["valid"],bool);rawtop=int(np.argmax(probs));selected=float(probs[action]); contrib=np.zeros(3)
            if method in ("LG-PMoE","APC") and selected>0:
                contrib=np.asarray(extra["mixture_weights"])*np.asarray(extra["expert_probabilities"])[:,action]/selected
            tic=time.perf_counter();env.step(action);env_runtime+=time.perf_counter()-tic;action_counts[action]+=1
            decisions.append({"selected_action":action,"fallback":int(filtered.fallback),"safety_intervention":int(action!=rawtop),"unsafe_top":int(not valid[rawtop]),"unsafe_probability_mass":float(probs[~valid].sum()),"inference_runtime_s":0.0,"environment_runtime_s":0.0})
            if capture and method in ("LG-PMoE","APC"):
                diagnostics.append({"TS":ts,"RU_position":len(decisions)-1,**{f"weight_{o}":float(extra["mixture_weights"][i]) for i,o in enumerate(EXPERT_ORDER)},**{f"contribution_{o}":float(contrib[i]) for i,o in enumerate(EXPERT_ORDER)},"gate_entropy":float(extra.get("gate_entropy",-(weights*np.log(np.clip(weights,1e-300,None))).sum())),"gate_argmax":int(extra.get("gate_argmax",np.argmax(weights)))})
        tsrows.append(ts_accounting(env,ts,decisions));carry=env.prev_actions.copy()
    row=macro_accounting(tsrows);row.update({"method":method,"repetition":repetition,"weight_utilisation":float(weights[0]),"weight_energy":float(weights[1]),"weight_load_imbalance":float(weights[2]),"traffic_sha256":traffic_hash,"ru_order_bundle_sha256":order_hash,"method_inference_runtime_s":method_runtime,"filter_runtime_s":filter_runtime,"environment_runtime_s":env_runtime})
    row.update(normalized_scores(row,weights))
    for i,name in enumerate(("fully_distributed","du_dominant","hybrid","fully_centralised")):row[f"action_share_{name}"]=float(action_counts[i]/500)
    row["normalized_action_entropy"]=float(-(action_counts[action_counts>0]/500*np.log(action_counts[action_counts>0]/500)).sum()/np.log(4))
    row["mean_normalized_policy_entropy"]=policy_entropy/500;row["mean_top_action_probability"]=top_probability/500;row["mean_top_two_margin"]=top_two_margin/500
    return row,diagnostics


def write_json(path: Path, value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n",encoding="utf-8")

