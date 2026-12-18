"""Production-update regression tests; synthetic data, no checkpoints or evaluation."""
import os
os.environ.update({k:'1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')})
import sys,copy,json
from pathlib import Path
import numpy as np,torch
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'results/learned_baselines/source'),str(R)]
import train_cell as t
from online_step import online_step
from probability_contract import update
torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[]
for family in t.FAMILIES:
 n=2 if family.endswith('-2') else 3;gate='LG' in family;bc=family.startswith('BC');core=t.c2 if n==2 else t.c3;cfg=t.c3.config(1234)
 for kind in ('zero','singleton','multiple','all'):
  torch.manual_seed(314);rng=np.random.default_rng(314)
  model=t.bc.make_model(family) if bc else ((t.c2.GateActorCritic2() if n==2 else t.c3.GateActorCritic()) if gate else t.ActorCriticLSTM(13+n,4,cfg))
  dim=next(v for v in model.state_dict().values() if v.ndim==2).shape[1];st=rng.normal(0,.1,(100,dim)).astype(np.float32)
  if gate:
   probs=rng.uniform(.1,1,(100,n,4)).astype(np.float32);probs/=probs.sum(-1,keepdims=True);st[:,13:13+4*n]=probs.reshape(100,-1)
  masks=np.ones((100,4),bool);flags=np.zeros(100,bool)
  if kind=='singleton':flags[[7,35]]=True;masks[flags]=[0,1,0,0]
  if kind=='multiple':flags[[7,35]]=True;masks[flags]=[1,0,1,0]
  if kind=='all':flags[:]=True;masks[:]=[1,0,1,0]
  distribution=(lambda l,s,m:(t.bc.mixture if bc else core.mixture_dist)(l,s,m)[0]) if gate else (lambda l,s,m:core.masked_dist(l,m))
  hidden=model.initial_state();initial=tuple(x.clone() for x in hidden);actions=[];lp=[]
  for i in range(100):
   x=torch.as_tensor(st[i]).view(1,1,-1);out=online_step(model,x,hidden);hidden=out[-1];d=distribution(out[0][:,-1],x[:,0],torch.as_tensor(masks[i]).view(1,4));action=int(d.probs.argmax()) if flags[i] else int(d.sample());actions.append(action);lp.append(0. if flags[i] else float(d.log_prob(torch.tensor([action]))))
  b={'states':st,'actions':actions,'masks':masks,'fallback':flags,'initial_state':initial};original=list(lp)
  if bc:b.update(old_logprobs=lp,reward_returns=rng.normal(size=100).astype(np.float32),reward_advantages=rng.normal(size=100).astype(np.float32),cost_returns=rng.normal(size=(100,3)).astype(np.float32),cost_advantages=rng.normal(size=(100,3)).astype(np.float32))
  else:b.update(logprobs=lp,returns=rng.normal(size=100).astype(np.float32),advantages=rng.normal(size=100).astype(np.float32))
  actor_grads=[];critic_grads=[]
  def hook(module,inputs,outputs):
   outputs[0].register_hook(lambda g:actor_grads.append(float(g.abs().max())))
   outputs[1].register_hook(lambda g:critic_grads.append(float(g.abs().max())))
  handle=model.register_forward_hook(hook);opt=torch.optim.Adam(model.parameters(),lr=cfg.lr)
  result=update(model,opt,b,cfg,distribution,'sequential',np.ones(3)*.2 if bc else None);handle.remove()
  assert lp==original and result['old_logp_immutable']
  assert result['initial_log_error']<=1e-5 and result['initial_ratio_error']<=1e-5
  assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
  if kind=='all':assert max(actor_grads)==0 and max(critic_grads)>0
  rows.append({'family':family,'branch':kind,'pass':True,**result})
print(json.dumps({'tests':len(rows),'all_pass':True,'no_training_grid_or_evaluation':True}))
