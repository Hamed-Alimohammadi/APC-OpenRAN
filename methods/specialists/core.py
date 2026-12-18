"""Specialist training and deterministic evaluation."""
from __future__ import annotations
import hashlib,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from common.env import SplitEnv,_FIXED_DEMAND
from common.action_masking import project_actions
from baselines.common.masking import filter_with_projection,operational_action
from baselines.common.accounting import ts_accounting,macro_accounting,RC_POWER
from experts.ppo import ActorCriticLSTM,compute_gae
from methods.common import PHYSICAL_STATE_DIM,V3CommonEnv,common_physical_state,reset_time_slot
from methods.configs.pilot import *

INVALID_LOGIT=-1e9

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def current_controllable_j(env):
    ts=int(env.ts);duration=float(env.cfg.slot_duration_for(ts));loads=np.asarray(env.du_load_slot_du[ts],float)
    operational=duration*(RC_POWER["du_static"]*float((loads>0).sum())+RC_POWER["du_dynamic"]*float(loads.sum()/env.cfg.du_init_cap)+RC_POWER["cu_dynamic"]*float(env.cu_load_slot[ts])/env.cfg.cu_init_cap+RC_POWER["network"]*float(env.traffic_slot[ts]))
    migration=sum(float(row["migration_energy"]) for row in env.episode_rows if int(row["ts"])==ts)
    return float(operational+migration)

class SpecialistEnv(V3CommonEnv):
    def __init__(self,cfg,objective):self.objective=objective;super().__init__(cfg,"v3")
    def step(self,action,reward_mode=None,extra_info=None):
        d,u,_=self._dist_norm_current();self._v3_before=(float(u),current_controllable_j(self),float(d))
        return super().step(action,"v3",extra_info)
    def _reward(self,mode,info):
        if mode!="v3":return super()._reward(mode,info)
        d,u,_=self._dist_norm_current();after_e=current_controllable_j(self)+float(info["migration_energy"])
        before_u,before_e,before_d=self._v3_before
        components={"Utilisation":(float(u)-before_u)/5.,"Energy Consumption":-(after_e-before_e)/1e6/E_SPAN_MJ,"Load Imbalance":-(float(d)-before_d)/5.}
        info.update({"v3_util_reward":components["Utilisation"],"v3_energy_reward":components["Energy Consumption"],"v3_load_imbalance_reward":components["Load Imbalance"]})
        return float(components[self.objective]+float(info["total_penalty"]))

def model_for(objective):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derived_seed(PPO_SEED,100+OBJECTIVE_CODES[objective]));return ActorCriticLSTM(PHYSICAL_STATE_DIM,4,cfg())

def masked_categorical(logits,mask):
    m=torch.as_tensor(mask,dtype=torch.bool,device=logits.device).reshape(logits.shape)
    return Categorical(logits=logits.masked_fill(~m,INVALID_LOGIT))

def recurrent_replay(model,states):
    """Replay one RU at a time, matching the rollout LSTM kernel exactly."""
    hidden=model.initial_state();logits=[];values=[]
    for position in range(states.shape[1]):
        step_logits,step_value,hidden=model(states[:,position:position+1,:],hidden)
        logits.append(step_logits);values.append(step_value)
    return torch.cat(logits,dim=1),torch.cat(values,dim=1)

def ppo_update(model,opt,batch,masked,shuffle_rng):
    states=torch.as_tensor(np.asarray(batch["states"]),dtype=torch.float32).unsqueeze(0)
    actions=torch.as_tensor(batch["actions"],dtype=torch.long).unsqueeze(0)
    old=torch.as_tensor(batch["logprobs"],dtype=torch.float32).unsqueeze(0)
    returns=torch.as_tensor(batch["returns"],dtype=torch.float32).unsqueeze(0)
    adv=torch.as_tensor(batch["advantages"],dtype=torch.float32);adv=((adv-adv.mean())/(adv.std()+1e-8)).unsqueeze(0)
    masks=torch.as_tensor(np.asarray(batch["masks"]),dtype=torch.bool).unsqueeze(0)
    if states.shape != (1,100,PHYSICAL_STATE_DIM) or masks.shape != (1,100,4):
        raise RuntimeError(("PPO requires one complete 100-step TS batch",states.shape,masks.shape))
    with torch.no_grad():
        logits,_=recurrent_replay(model,states);dist=masked_categorical(logits,masks) if masked else Categorical(logits=logits);re=dist.log_prob(actions);err=float(torch.max(torch.abs(re-old)));ratioerr=float(torch.max(torch.abs(torch.exp(re-old)-1)))
    if err>1e-6 or ratioerr>1e-6:raise RuntimeError(("PPO reconstruction",err,ratioerr))
    losses=[]
    for _ in range(2):
        _=torch.randperm(1,generator=shuffle_rng);logits,values=recurrent_replay(model,states);dist=masked_categorical(logits,masks) if masked else Categorical(logits=logits);new=dist.log_prob(actions);ratio=torch.exp(new-old)
        pl=-torch.min(ratio*adv,torch.clamp(ratio,.8,1.2)*adv).mean();vl=F.mse_loss(values,returns);loss=pl+.5*vl-.01*dist.entropy().mean();opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step();losses.append(float(loss))
    return float(np.mean(losses)),err,ratioerr

def save_checkpoint(path,model,opt,objective,arm,macro,streams):
    path.parent.mkdir(parents=True,exist_ok=True);torch.save({"protocol":"v3.5","objective":objective,"arm":arm,"macro":int(macro),"ppo_seed":1234,"training_order_seed":1234,"state_dim":PHYSICAL_STATE_DIM,"action_dim":4,"parameters":sum(p.numel() for p in model.parameters()),"model_state":model.state_dict(),"optimizer_state":opt.state_dict(),"stream_seeds":streams},path)

def load_checkpoint(path,objective=None):
    q=torch.load(path,map_location="cpu",weights_only=False);m=ActorCriticLSTM(int(q["state_dim"]),4,cfg());m.load_state_dict(q["model_state"]);m.eval();return m,q

def train_arm(objective,arm,out):
    masked=arm=="masked";streams={"initialization":derived_seed(PPO_SEED,100+OBJECTIVE_CODES[objective]),"action":derived_seed(PPO_SEED,200+OBJECTIVE_CODES[objective]),"shuffle":derived_seed(PPO_SEED,300+OBJECTIVE_CODES[objective]),"training_order":ORDER_SEED}
    model=model_for(objective);opt=torch.optim.Adam(model.parameters(),lr=3e-4);action_rng=torch.Generator().manual_seed(streams["action"]);shuffle_rng=torch.Generator().manual_seed(streams["shuffle"]);env=SpecialistEnv(cfg(),objective);rows=[];started=time.perf_counter()
    for macro in range(1,TRAIN_MACROS+1):
        carry=None;macro_reward=0.;fb=inter=unsafe=0
        for ts in range(5):
            state=reset_time_slot(env,ts,training_order(macro,ts),carry);hidden=model.initial_state();batch={k:[] for k in ("states","actions","logprobs","rewards","values","dones","masks")}
            while len(env.episode_rows)<100:
                with torch.no_grad():
                    x=torch.as_tensor(state,dtype=torch.float32).view(1,1,-1);logits,value,newh=model(x,hidden);raw=Categorical(logits=logits[:,-1]);rawp=raw.probs.squeeze(0).numpy();filt=filter_with_projection(rawp,project_actions(env))
                    if masked:
                        dist=masked_categorical(logits[:,-1],filt.effective_mask)
                        if filt.fallback:a=int(torch.argmax(dist.probs,dim=-1))
                        else:a=int(torch.multinomial(dist.probs.squeeze(0),1,generator=action_rng))
                        behavior_mask=filt.effective_mask.copy()
                    else:
                        dist=raw;a=int(torch.multinomial(dist.probs.squeeze(0),1,generator=action_rng));behavior_mask=np.ones(4,bool)
                    lp=float(dist.log_prob(torch.tensor([a])));v=float(value[:,-1]);hidden=tuple(z.detach() for z in newh)
                rawtop=int(np.argmax(rawp));valid=np.asarray(filt.projection["valid"],bool);res=env.step(a);done=len(env.episode_rows)==100
                for k,val in (("states",state),("actions",a),("logprobs",lp),("rewards",res.reward),("values",v),("dones",float(done)),("masks",behavior_mask)):batch[k].append(val)
                state=res.state;macro_reward+=res.reward;fb+=int(filt.fallback);inter+=int(a!=rawtop);unsafe+=int(not valid[rawtop])
            ret,adv=compute_gae(batch["rewards"],batch["values"],batch["dones"],.95,.95);batch["returns"]=ret;batch["advantages"]=adv
            progress=((macro-1)*5+ts)/(TRAIN_MACROS*5-1);lr=3e-4+(3e-5-3e-4)*progress
            for g in opt.param_groups:g["lr"]=lr
            loss,le,re=ppo_update(model,opt,batch,masked,shuffle_rng);carry=env.prev_actions.copy()
        rows.append({"objective":objective,"arm":arm,"macro":macro,"reward":macro_reward,"fallback_rate":fb/500,"intervention_rate":inter/500,"unsafe_top_rate":unsafe/500,"loss":loss,"lr":lr,"logp_reconstruction_error":le,"ratio_reconstruction_error":re})
        if macro%CHECKPOINT_INTERVAL==0:save_checkpoint(out/"checkpoints"/f"{arm}_macro_{macro}.pt",model,opt,objective,arm,macro,streams)
    return rows,{"objective":objective,"arm":arm,"wall_seconds":time.perf_counter()-started,"interactions":TRAIN_MACROS*500}

def native_historical_state(env,expert):
    base=np.asarray(SplitEnv._get_state(env),np.float32);dist,du,cu=env._dist_norm_current()
    if expert=="Util":return base
    if expert=="Energy":
        ru=int(env.ru);d=int(env.topo.ru_to_du[ru]);return np.concatenate([base,np.asarray([env.prev_actions[ru]/3.,float(env.du_load_slot_du[int(env.ts),d]>0)],np.float32)])
    rem=float(np.clip(np.sum(env.du_rem)/(env.cfg.num_du*env.cfg.max_du_cap),-1,1));return np.concatenate([base,np.asarray([dist,du,cu,rem],np.float32)])

def evaluate_models(models,objective_inputs,weights,repetition,capture=False):
    env=SpecialistEnv(cfg(VALIDATION_SEED),"Utilisation");carry=None;tsrows=[];sample=[];hidden={k:m.initial_state() for k,m in models.items()}
    digests={name:hashlib.sha256() for name in ("prefilter_prob","mask","filtered_prob","action","fallback")}
    for ts in range(5):
        state=reset_time_slot(env,ts,validation_order(repetition,ts),carry);hidden={k:m.initial_state() for k,m in models.items()};decisions=[]
        while len(env.episode_rows)<100:
            pos=len(env.episode_rows);probs=[];tic=time.perf_counter()
            for key,m in models.items():
                s=common_physical_state(env) if objective_inputs[key]=="v3" else native_historical_state(env,objective_inputs[key]);p,h=m.policy_probs(s,hidden[key]);hidden[key]=tuple(z.detach() for z in h);probs.append(np.asarray(p,float))
            mixed=np.sum(np.asarray(weights)[:,None]*np.stack(probs),axis=0);inference=time.perf_counter()-tic;filt=filter_with_projection(mixed,project_actions(env));a=operational_action(filt);raw=int(np.argmax(mixed));valid=np.asarray(filt.projection["valid"],bool);tic=time.perf_counter();env.step(a);envtime=time.perf_counter()-tic
            digests["prefilter_prob"].update(np.asarray(mixed,dtype="<f8").tobytes());digests["mask"].update(np.asarray(filt.effective_mask,dtype=np.uint8).tobytes());digests["filtered_prob"].update(np.asarray(filt.filtered_probabilities,dtype="<f8").tobytes());digests["action"].update(np.asarray([a],dtype="<i4").tobytes());digests["fallback"].update(np.asarray([int(filt.fallback)],dtype=np.uint8).tobytes())
            decisions.append({"selected_action":a,"fallback":int(filt.fallback),"safety_intervention":int(a!=raw),"unsafe_top":int(not valid[raw]),"unsafe_probability_mass":float(mixed[~valid].sum()),"inference_runtime_s":inference,"environment_runtime_s":envtime})
            if capture and repetition==0 and ts==0 and pos in (0,1,50,99):sample.append({"TS":ts,"RU_position":pos,"expert_probabilities":np.stack(probs).tolist(),"mixed":mixed.tolist(),"mask":filt.effective_mask.astype(int).tolist(),"filtered":filt.filtered_probabilities.tolist(),"action":a})
        tsrows.append(ts_accounting(env,ts,decisions));carry=env.prev_actions.copy()
    row=macro_accounting(tsrows);row.update({"repetition":repetition,"traffic_sha256":hashlib.sha256(np.asarray(_FIXED_DEMAND,dtype=np.int32).tobytes()).hexdigest(),"ru_order_bundle_sha256":hashlib.sha256(b"".join(validation_order(repetition,ts).tobytes() for ts in range(5))).hexdigest(),**{f"{name}_sha256":digest.hexdigest() for name,digest in digests.items()}});return row,sample

def scenario_hashes():
    return [{"repetition":r,"traffic_sha256":hashlib.sha256(np.asarray(_FIXED_DEMAND,dtype=np.int32).tobytes()).hexdigest(),"ru_order_bundle_sha256":hashlib.sha256(b"".join(validation_order(r,t).tobytes() for t in range(5))).hexdigest()} for r in range(20)]
