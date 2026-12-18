"""Actual rollout denominators; guarded gradient-enabled recurrent PPO."""
import copy,random,time
import numpy as np
import torch
import torch.nn.functional as F
TOLERANCE=1e-5
class ProbabilityFailure(RuntimeError):pass
def forward(model,states,initial,mode):
 if mode=='batched':return model(states,initial)
 if mode!='sequential':raise ValueError(mode)
 hidden=initial;parts=None
 for i in range(states.shape[1]):
  out=model(states[:,i:i+1],hidden);hidden=out[-1]
  if parts is None:parts=[[] for _ in out[:-1]]
  for items,value in zip(parts,out[:-1]):items.append(value)
 return (*[torch.cat(x,1) for x in parts],hidden)
def update(model,optimizer,batch,cfg,distribution,mode='sequential',lambdas=None,context=None,failure_path=None):
 bc=lambdas is not None;context=context or {};start=time.perf_counter()
 st=torch.as_tensor(np.asarray(batch['states']),dtype=torch.float32).unsqueeze(0)
 masks=torch.as_tensor(np.asarray(batch['masks']),dtype=torch.bool).unsqueeze(0)
 actions=torch.as_tensor(batch['actions'],dtype=torch.long).view(1,-1)
 nf=~torch.as_tensor(batch['fallback'],dtype=torch.bool).view(1,-1)
 old=torch.as_tensor(np.asarray(batch['old_logprobs'] if bc else batch['logprobs']),dtype=torch.float32).view(1,-1).detach().clone();oldcopy=old.clone()
 initial=tuple(x.detach().clone() for x in batch['initial_state'])
 if st.shape[:2]!=(1,100) or not masks.any(-1).all() or not masks.gather(-1,actions.unsqueeze(-1)).all():raise ProbabilityFailure('sequence/mask/action contract')
 if not torch.equal(old[~nf],torch.zeros_like(old[~nf])):raise ProbabilityFailure('fallback log probability must be zero')
 if bc:
  ar=np.asarray(batch['reward_advantages'],np.float32);ac=np.asarray(batch['cost_advantages'],np.float32)
  combined=(ar-np.sum(np.asarray(lambdas,np.float32)[None,:]*ac,axis=1))/(1+float(np.sum(lambdas)))
  adv=torch.as_tensor((combined-combined.mean())/(combined.std()+1e-8)).view(1,-1)
  returns=torch.as_tensor(batch['reward_returns'],dtype=torch.float32).view(1,-1);costret=torch.as_tensor(np.asarray(batch['cost_returns']),dtype=torch.float32).unsqueeze(0)
 else:
  adv=torch.as_tensor(batch['advantages'],dtype=torch.float32);adv=((adv-adv.mean())/(adv.std()+1e-8)).view(1,-1);returns=torch.as_tensor(batch['returns'],dtype=torch.float32).view(1,-1)
 losses=[];clips=[];kls=[];norms=[];logerr=ratioerr=0.;worst=0
 for epoch in range(cfg.ppo_epochs):
  if not torch.equal(old,oldcopy):raise ProbabilityFailure('old_logp mutated')
  outputs=forward(model,st,initial,mode);dist=distribution(outputs[0],st,masks);new=dist.log_prob(actions)
  if epoch==0:
   diff=(new-old).detach();abslog=torch.where(nf,diff.abs(),0.);abratio=torch.where(nf,(torch.exp(diff)-1).abs(),0.)
   logerr=float(abslog.max());ratioerr=float(abratio.max());worst=int(abslog.argmax())
   if not torch.isfinite(new).all() or logerr>TOLERANCE or ratioerr>TOLERANCE:
    evidence={'context':context,'epoch':epoch,'position':worst,'initial_log_error':logerr,'initial_ratio_error':ratioerr,'mode':mode,'model_state':copy.deepcopy(model.state_dict()),'optimizer_state':copy.deepcopy(optimizer.state_dict()),'batch':copy.deepcopy(batch),'cfg':cfg,'lambdas':lambdas,'rng':{'torch':torch.get_rng_state(),'numpy':np.random.get_state(),'python':random.getstate()}}
    if failure_path is not None:failure_path.parent.mkdir(parents=True,exist_ok=True);torch.save(evidence,failure_path)
    raise ProbabilityFailure(str({k:evidence[k] for k in ('context','epoch','position','initial_log_error','initial_ratio_error','mode')}))
  ratio=torch.exp(torch.where(nf,new,old)-old)
  actor=-(torch.minimum(ratio*adv,torch.clamp(ratio,1-cfg.clip_eps,1+cfg.clip_eps)*adv)*nf).mean()
  critic=F.mse_loss(outputs[1],returns)
  if bc:critic=critic+sum(F.mse_loss(outputs[2][...,i],costret[...,i]) for i in range(3))
  loss=actor+cfg.value_coef*critic-cfg.entropy_coef*(dist.entropy()*nf).mean()
  optimizer.zero_grad(set_to_none=True);loss.backward()
  ps=list(model.parameters())
  if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps):raise ProbabilityFailure('nonfinite loss/gradient')
  norms.append(float(torch.sqrt(sum(torch.sum(p.grad.detach()**2) for p in ps))))
  torch.nn.utils.clip_grad_norm_(ps,cfg.max_grad_norm);optimizer.step();losses.append(float(loss.detach()))
  clips.append(float((((ratio[nf]<1-cfg.clip_eps)|(ratio[nf]>1+cfg.clip_eps)).float().mean())) if nf.any() else 0.)
  kls.append(float((old-new)[nf].mean().detach()) if nf.any() else 0.)
 if not torch.equal(old,oldcopy):raise ProbabilityFailure('old_logp mutated')
 return {'loss':float(np.mean(losses)),'initial_log_error':logerr,'initial_ratio_error':ratioerr,'worst_position':worst,'max_clip_fraction':max(clips),'max_abs_approx_kl':max(abs(k) for k in kls),'minimum_gradient_norm':min(norms),'old_logp_immutable':True,'update_seconds':time.perf_counter()-start}
