from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
from contract import *
from common.action_masking import project_actions
from baselines.common.masking import filter_with_projection
from ppo import ActorCriticLSTM,PPOBatch,compute_gae,ppo_update
def save(path,model,opt,obj,macro,ppo,order,initial,first):
 path.parent.mkdir(parents=True,exist_ok=True);torch.save({"protocol":"v3.10 unified historical stochastic 3x3","objective":obj,"ppo_seed":ppo,"training_order_seed":order,"macro":macro,"state_dim":11,"state_order":list(state_names(obj)),"action_dim":4,"parameters":sum(p.numel() for p in model.parameters()),"initial_model_state_sha256":initial,"model_state_sha256":model_hash(model),"model_state":model.state_dict(),"optimizer_state":opt.state_dict(),"initialization_contract":"historical global torch manual_seed(PPO seed)","action_sampling_contract":"historical global torch Categorical.sample continuation","ppo_randomness_contract":"global NumPy seeded PPO seed; one full contiguous sequence","ru_order_contract":"random stateful environment default_rng(active labelled order seed)","first_macro_order_hashes":first,"learning_rate_contract":"historical max(3e-4*(1-progress),3e-5)","reward_contract":{"Utilisation":"delta_U+P_phys","Energy Consumption":"-delta_E_controllable_J/2065674.245+P_phys","Load Imbalance":"-delta_D+P_phys"}[obj],"mask_contract":"immediate physical mask stored and reconstructed"},path)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("objective",choices=OBJECTIVES);ap.add_argument("ppo_seed",type=int,choices=SEEDS);ap.add_argument("order_seed",type=int,choices=SEEDS);ap.add_argument("--smoke",type=int,default=0);a=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);out=ROOT/'runs'/SLUG[a.objective]/f"p{a.ppo_seed}_o{a.order_seed}"/f"macros_{a.smoke or 2000}";out.mkdir(parents=True,exist_ok=False)
 if (out/"complete.json").exists():raise RuntimeError("completed cell exists")
 seed_process(a.ppo_seed);c=config(a.ppo_seed);env=FinalRewardEnv(c,a.objective);env.rng=np.random.default_rng(a.order_seed);model=ActorCriticLSTM(11,4,c);model._objective=a.objective;initial=model_hash(model);opt=torch.optim.Adam(model.parameters(),lr=c.lr);hist=[];first=[];started=time.perf_counter()
 for macro in range(1,(a.smoke or 2000)+1):
  objret=penret=totret=0.;fb=inter=unsafe=0;losses=[];log_errors=[];ratio_errors=[];measured_ts=0
  for ts in range(5):
   state=env.reset_temporal(ts,preserve_prev_actions=ts>0)
   if macro==1:first.append(hashlib.sha256(env.ru_orders[ts].astype('<i4').tobytes()).hexdigest())
   hidden=model.initial_state();states=[];actions=[];logps=[];rewards=[];values=[];dones=[];masks=[];fallback_flags=[]
   while len(env.episode_rows)<100:
    rawp,_=model.policy_probs(state,hidden);f=filter_with_projection(rawp,project_actions(env));valid=np.asarray(f.projection["valid"],bool);action,lp,value,newh,_=model.act(state,hidden,deterministic=f.fallback,action_mask=f.effective_mask);hidden=tuple(x.detach() for x in newh);rawtop=int(np.argmax(rawp));res=env.step(action);done=len(env.episode_rows)==100
    states.append(state);actions.append(action);logps.append(0.0 if f.fallback else lp);fallback_flags.append(bool(f.fallback));rewards.append(res.reward);values.append(value);dones.append(float(done));masks.append(f.effective_mask.copy());pen=float(res.info["total_penalty"]);objret+=float(res.reward)-pen;penret+=pen;totret+=float(res.reward);fb+=int(f.fallback);inter+=int(action!=rawtop);unsafe+=int(not valid[rawtop]);state=res.state
   ret,adv=compute_gae(rewards,values,dones,.95,.95)
   progress=((macro-1)*5+ts)/(2000*5-1);lr=max(c.lr*(1-progress),c.lr*.1)
   for g in opt.param_groups:g["lr"]=lr
   update_result=ppo_update(model,opt,PPOBatch(np.asarray(states),np.asarray(actions),np.asarray(logps),ret,adv,np.asarray(masks),np.asarray(fallback_flags)),c)
   losses.append(update_result["loss"])
   if update_result["initial_probability_measurement_available"]:
    log_errors.append(update_result["initial_log_error"]);ratio_errors.append(update_result["initial_ratio_error"]);measured_ts+=1
  hist.append({"objective":a.objective,"ppo_seed":a.ppo_seed,"order_seed":a.order_seed,"macro":macro,"objective_return":objret,"penalty_return":penret,"total_return":totret,"fallback_rate":fb/500,"intervention_rate":inter/500,"unsafe_top_rate":unsafe/500,"loss":float(np.mean(losses)),"learning_rate":lr,"max_logprob_reconstruction_error":max(log_errors) if log_errors else None,"max_initial_ratio_error":max(ratio_errors) if ratio_errors else None,"probability_diagnostic_measured_TS":measured_ts,"probability_diagnostic_unavailable_TS":5-measured_ts})
  if macro%100==0 or macro==(a.smoke or 2000):save(out/"checkpoints"/f"checkpoint_macro_{macro}.pt",model,opt,a.objective,macro,a.ppo_seed,a.order_seed,initial,first);pd.DataFrame(hist).to_csv(out/"training_history.csv",index=False)
 pd.DataFrame(hist).to_csv(out/"training_history.csv",index=False)
 (out/"complete.json").write_text(json.dumps({"objective":a.objective,"ppo_seed":a.ppo_seed,"order_seed":a.order_seed,"macros":(a.smoke or 2000),"interactions":(a.smoke or 2000)*500,"ppo_source":__import__("ppo").__file__,"trainer_source":__file__,"initial_model_state_sha256":initial,"final_model_state_sha256":model_hash(model),"wall_seconds":time.perf_counter()-started,"seed_2026_accessed":False},indent=2)+"\n")
if __name__=="__main__":main()

