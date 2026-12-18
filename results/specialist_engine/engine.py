"""Specialist PPO with one recurrent replay pass per slot."""
from __future__ import annotations
import hashlib, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from common.action_masking import project_actions
from baselines.common.masking import filter_with_projection
from experts.ppo import ActorCriticLSTM, compute_gae
from methods.configs.pilot import (CHECKPOINT_INTERVAL, OBJECTIVE_CODES, ORDER_SEED,
    PPO_SEED, TRAIN_MACROS, cfg, derived_seed, training_order)
from methods.common.temporal import reset_time_slot
from methods.objective_specific_state_pilot.runtime import ObjectiveSpecificEnv
from methods.objective_specific_state_pilot.state import STATE_DIM, state_names
from methods.specialists.core import current_controllable_j

STEP_SCALE_J=2065674.245
INVALID_LOGIT=-1e9

class FinalRewardEnv(ObjectiveSpecificEnv):
    def _reward(self, mode, info):
        if mode != "v3": return super()._reward(mode, info)
        d_after,u_after,_=self._dist_norm_current()
        after_e=current_controllable_j(self)+float(info["migration_energy"])
        before_u,before_e,before_d=self._v3_before
        if self.objective=="Utilisation": obj=float(u_after)-before_u
        elif self.objective=="Energy Consumption": obj=-(after_e-before_e)/STEP_SCALE_J
        elif self.objective=="Load Imbalance": obj=-(float(d_after)-before_d)
        else: raise KeyError(self.objective)
        info["step2h_objective_increment"]=float(obj)
        info["step2h_physical_penalty"]=float(info["total_penalty"])
        return float(obj+float(info["total_penalty"]))

def model_for(objective):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derived_seed(PPO_SEED,100+OBJECTIVE_CODES[objective]))
        m=ActorCriticLSTM(STATE_DIM,4,cfg())
    m._objective=objective
    return m

def masked_dist(logits,masks):
    return Categorical(logits=logits.masked_fill(~masks,INVALID_LOGIT))

def stepwise_reconstruct(model,states,initial):
    h=tuple(x.clone() for x in initial); ls=[]; vs=[]
    for i in range(states.shape[1]):
        l,v,h=model(states[:,i:i+1],h);ls.append(l);vs.append(v)
    return torch.cat(ls,1),torch.cat(vs,1)

def batched_reconstruct(model,states,initial):
    return model(states,tuple(x.clone() for x in initial))[:2]

def batch_ppo_update(model,opt,batch,shuffle_rng):
    states=torch.as_tensor(np.asarray(batch["states"]),dtype=torch.float32).unsqueeze(0)
    actions=torch.as_tensor(batch["actions"],dtype=torch.long).unsqueeze(0)
    old=torch.as_tensor(batch["logprobs"],dtype=torch.float32).unsqueeze(0)
    returns=torch.as_tensor(batch["returns"],dtype=torch.float32).unsqueeze(0)
    adv=torch.as_tensor(batch["advantages"],dtype=torch.float32)
    adv=((adv-adv.mean())/(adv.std()+1e-8)).unsqueeze(0)
    masks=torch.as_tensor(np.asarray(batch["masks"]),dtype=torch.bool).unsqueeze(0)
    initial=(torch.as_tensor(batch["initial_h"],dtype=torch.float32),torch.as_tensor(batch["initial_c"],dtype=torch.float32))
    if states.shape!=(1,100,STATE_DIM) or masks.shape!=(1,100,4): raise RuntimeError("invalid complete-TS batch")
    with torch.no_grad():
        logits,_=batched_reconstruct(model,states,initial); dist=masked_dist(logits,masks)
        reconstructed=dist.log_prob(actions); logerr=float((reconstructed-old).abs().max())
        ratioerr=float((torch.exp(reconstructed-old)-1).abs().max())
    if logerr>1e-5 or ratioerr>1e-5: raise RuntimeError(("batch reconstruction",logerr,ratioerr))
    losses=[]
    for _ in range(2):
        _=torch.randperm(1,generator=shuffle_rng)
        logits,values=batched_reconstruct(model,states,initial);dist=masked_dist(logits,masks)
        new=dist.log_prob(actions);ratio=torch.exp(new-old)
        policy=-torch.min(ratio*adv,torch.clamp(ratio,.8,1.2)*adv).mean()
        value=F.mse_loss(values,returns);loss=policy+.5*value-.01*dist.entropy().mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step();losses.append(float(loss))
    return float(np.mean(losses)),logerr,ratioerr

def save_checkpoint(path,model,opt,objective,macro,streams):
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"protocol":"v3.7 Step 2H synchronized batched replay","objective":objective,
      "reward_contract":{"Utilisation":"delta_U+P_phys","Energy Consumption":"-delta_E_J/2065674.245+P_phys","Load Imbalance":"-delta_D+P_phys"}[objective],
      "recurrent_reconstruction":"one batch-first 100-step sequence per TS","macro":int(macro),
      "ppo_seed":1234,"training_order_seed":1234,"state_dim":STATE_DIM,"state_order":list(state_names(objective)),
      "action_dim":4,"parameters":sum(p.numel() for p in model.parameters()),"model_state":model.state_dict(),
      "optimizer_state":opt.state_dict(),"stream_seeds":streams},path)

def load_checkpoint(path,objective=None):
    q=torch.load(path,map_location="cpu",weights_only=False);o=objective or q["objective"]
    if int(q["state_dim"])!=11 or tuple(q["state_order"])!=state_names(o): raise RuntimeError("state contract mismatch")
    m=ActorCriticLSTM(11,4,cfg());m.load_state_dict(q["model_state"]);m.eval();m._objective=o;return m,q

def train(objective,out):
    streams={"initialization":derived_seed(PPO_SEED,100+OBJECTIVE_CODES[objective]),"action":derived_seed(PPO_SEED,200+OBJECTIVE_CODES[objective]),"shuffle":derived_seed(PPO_SEED,300+OBJECTIVE_CODES[objective]),"training_order":ORDER_SEED}
    model=model_for(objective);opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    action_rng=torch.Generator().manual_seed(streams["action"]);shuffle_rng=torch.Generator().manual_seed(streams["shuffle"])
    env=FinalRewardEnv(cfg(),objective);history=[];started=time.perf_counter()
    for macro in range(1,TRAIN_MACROS+1):
        carry=None;macro_reward=0.;fb=inter=unsafe=0
        for ts in range(5):
            state=reset_time_slot(env,ts,training_order(macro,ts),carry);hidden=model.initial_state()
            initial=tuple(x.detach().clone() for x in hidden)
            batch={k:[] for k in ("states","actions","logprobs","rewards","values","dones","masks")}
            while len(env.episode_rows)<100:
                with torch.no_grad():
                    x=torch.as_tensor(state,dtype=torch.float32).view(1,1,-1);logits,value,newh=model(x,hidden)
                    raw=Categorical(logits=logits[:,-1]);rawp=raw.probs.squeeze(0).numpy();filt=filter_with_projection(rawp,project_actions(env))
                    dist=masked_dist(logits[:,-1],torch.as_tensor(filt.effective_mask,dtype=torch.bool).view(1,4))
                    action=int(torch.argmax(dist.probs)) if filt.fallback else int(torch.multinomial(dist.probs.squeeze(0),1,generator=action_rng))
                    lp=float(dist.log_prob(torch.tensor([action])));v=float(value[:,-1]);hidden=tuple(z.detach() for z in newh)
                rawtop=int(np.argmax(rawp));valid=np.asarray(filt.projection["valid"],bool);res=env.step(action);done=len(env.episode_rows)==100
                for k,val in (("states",state),("actions",action),("logprobs",lp),("rewards",res.reward),("values",v),("dones",float(done)),("masks",filt.effective_mask.copy())): batch[k].append(val)
                state=res.state;macro_reward+=res.reward;fb+=int(filt.fallback);inter+=int(action!=rawtop);unsafe+=int(not valid[rawtop])
            batch["initial_h"]=initial[0].numpy();batch["initial_c"]=initial[1].numpy()
            batch["returns"],batch["advantages"]=compute_gae(batch["rewards"],batch["values"],batch["dones"],.95,.95)
            progress=((macro-1)*5+ts)/(TRAIN_MACROS*5-1);lr=3e-4+(3e-5-3e-4)*progress
            for group in opt.param_groups:group["lr"]=lr
            loss,le,re=batch_ppo_update(model,opt,batch,shuffle_rng);carry=env.prev_actions.copy()
        history.append({"objective":objective,"macro":macro,"reward":macro_reward,"fallback_rate":fb/500,"intervention_rate":inter/500,"unsafe_top_rate":unsafe/500,"loss":loss,"lr":lr,"logp_reconstruction_error":le,"ratio_reconstruction_error":re})
        if macro%CHECKPOINT_INTERVAL==0:save_checkpoint(out/"checkpoints"/f"masked_macro_{macro}.pt",model,opt,objective,macro,streams)
    return history,{"objective":objective,"wall_seconds":time.perf_counter()-started,"interactions":TRAIN_MACROS*500}

def hash_state_dict(model):
    h=hashlib.sha256()
    for n,v in sorted(model.state_dict().items()):h.update(n.encode()+b"\0"+v.detach().numpy().tobytes())
    return h.hexdigest()
