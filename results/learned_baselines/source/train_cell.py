"""Fresh/resumable six-family baseline training, no validation or test access."""
import os
os.environ.update({k:'1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')})
import argparse,copy,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
HERE=Path(__file__).resolve().parent;OUT=HERE.parent;ROOT=OUT.parents[1];sys.path[:0]=[str(HERE),str(ROOT)];sys.dont_write_bytecode=True
from experts.ppo import ActorCriticLSTM,compute_gae
from methods.conditioned_baselines_unified import core as c3
from results.objective_expansion import stage6_core as c2
from methods.kpi_bound import core as bc
from methods.common.temporal import reset_time_slot
from common.action_masking import project_actions
from baselines.common.masking import filter_with_projection
from results.specialist_core.contract import load_model
from probability_contract import update
from online_step import online_step
sys.path.insert(0,str(OUT))
from robust_io import json_write,tensor_write,csv_write,exclusive,PersistenceError,approved_sources
FAMILIES=('PC-MORL-2','PC-MORL-3','LG-PMoE-2','LG-PMoE-3','BC-PPO','BC-LG-PMoE')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,obj):
 return json_write(path,obj,critical=path.name not in ('progress.json','validation_manifest.json','worker_status.json'))
def save_tensor(path,obj):
 return tensor_write(path,obj)
def load_experts(p,o,n):
 reg=pd.read_csv(ROOT/'results/specialist_checkpoints/frozen_specialist_registry.csv');cell=reg[(reg.ppo_seed==p)&(reg.active_ru_order_seed==o)];models={};manifest=[]
 for name in c3.EXPERT_ORDER[:n]:
  row=cell[cell.objective==name].iloc[0];path=ROOT/row.checkpoint
  if digest(path)!=row.checkpoint_file_sha256:raise RuntimeError('specialist checkpoint hash')
  m,_=load_model(path,name);m.eval()
  for parameter in m.parameters():parameter.requires_grad_(False)
  models[name]=m;manifest.append({'objective':name,'checkpoint':str(path.relative_to(ROOT)),'sha256':digest(path)})
 return models,manifest
def train(family,p,o,smoke=0,stop_after=0):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);isbc=family.startswith('BC');n=2 if family.endswith('-2') else 3;gate='LG' in family;core=c2 if n==2 else c3
 mode=json.loads((OUT/'replay_decision.json').read_text())['replay'];out=ROOT/'runs'/family/f'p{p}_o{o}'/f'macros_{smoke or 6000}';out.mkdir(parents=True,exist_ok=True)
 if (out/'training_complete.json').exists():return
 experts,manifest=load_experts(p,o,n) if gate else (None,[])
 if isbc:
  seed=bc.derived_seed(p,101);np.random.seed(seed%(2**32));torch.manual_seed(seed%(2**63-1));cfg=c3.config(p);model=bc.make_model(family)
  action_gen=torch.Generator().manual_seed(bc.derived_seed(p,102));pref=np.random.default_rng(bc.derived_seed(p,104));request_rng=np.random.default_rng(bc.derived_seed(p,105));order=np.random.default_rng(bc.derived_seed(o,201));duals=bc.DualTable();env=c3.ConditionedEnv(cfg,np.ones(3)/3)
 else:
  core.seed_process(p);cfg=core.config(p);pref=np.random.default_rng(core.TRAINING_PREFERENCE_SEED);order=np.random.default_rng(o);action_gen=request_rng=duals=None
  env=core.ConditionedEnv2(cfg,np.ones(2)/2) if n==2 else core.ConditionedEnv(cfg,np.ones(3)/3)
  model=(c2.GateActorCritic2() if n==2 else c3.GateActorCritic()) if gate else ActorCriticLSTM(13+n,4,cfg)
 expected={'PC-MORL-2':13733,'PC-MORL-3':13797,'LG-PMoE-2':14179,'LG-PMoE-3':14532,'BC-PPO':14408,'BC-LG-PMoE':15143}
 if c3.parameter_count(model)!=expected[family]:raise RuntimeError('architecture parameter count')
 env.rng=order;optimizer=torch.optim.Adam(model.parameters(),lr=cfg.lr);initial_hash=c3.model_state_sha256(model);history=[];diag=[];events=[];startmacro=0;prior_time=0.;sourcehash={str(x.relative_to(ROOT)):digest(x) for x in HERE.glob('*.py')};resume=out/'resume.pt'
 if isbc:
  random.seed(seed)
  target_hash=digest(bc.TARGET_FILE)
  sourcehash[str(Path(bc.__file__).relative_to(ROOT))]=digest(bc.__file__)
 if resume.exists():
  q=torch.load(resume,map_location='cpu',weights_only=False)
  if (q['family'],q['ppo_seed'],q['order_seed'])!=(family,p,o) or q['specialists']!=manifest:raise RuntimeError('resume identity mismatch')
  if isbc and (q.get('target_hash')!=target_hash or set(q['dual_values'])!=set(bc.dual_keys())):raise RuntimeError('resume calibration mismatch')
  if not approved_sources(q['source_hashes'],sourcehash,OUT) or q['replay']!=mode:raise RuntimeError('resume source/replay mismatch')
  model.load_state_dict(q['model_state']);optimizer.load_state_dict(q['optimizer_state']);history=q['history'];diag=q['diagnostics'];events=q['events'];initial_hash=q['initial_model_state_sha256'];startmacro=q['macro'];prior_time=q['wall_seconds'];pref.bit_generator.state=q['rng']['preference'];order.bit_generator.state=q['rng']['order']
  if isbc:action_gen.set_state(q['rng']['action']);request_rng.bit_generator.state=q['rng']['request'];duals.values=q['dual_values'];duals.visits=q['dual_visits']
  torch.set_rng_state(q['rng']['torch']);np.random.set_state(q['rng']['numpy']);random.setstate(q['rng']['python'])
 start=time.perf_counter();end=smoke or 6000
 def snapshot(macro):
  rng={'torch':torch.get_rng_state(),'numpy':np.random.get_state(),'python':random.getstate(),'preference':copy.deepcopy(pref.bit_generator.state),'order':copy.deepcopy(order.bit_generator.state)}
  if isbc:rng.update(action=action_gen.get_state(),request=copy.deepcopy(request_rng.bit_generator.state))
  q={'family':family,'method':family if isbc else family[:-2],'macro':macro,'ppo_seed':p,'order_seed':o,'active_ru_order_seed':o,'ru_order_seed':o,'input_dim':24 if family=='BC-PPO' else 36 if isbc else 13+n+4*n*gate,'model_state':model.state_dict(),'optimizer_state':optimizer.state_dict(),'rng':rng,'source_hashes':sourcehash,'replay':mode,'history':history,'diagnostics':diag,'events':events,'initial_model_state_sha256':initial_hash,'specialists':manifest,'wall_seconds':prior_time+time.perf_counter()-start}
  if gate and not isbc:q['gate_state']=q['model_state']
  if isbc:q.update(target_hash=target_hash,dual_values=duals.values,dual_visits=duals.visits)
  return q
 for macro in range(startmacro+1,end+1):
  if isbc:request=bc.training_request(pref,request_rng,macro);weights=request.intent;lambdas=duals.vector(request)
  else:request=None;weights=pref.dirichlet(np.ones(n));lambdas=None
  env.set_preference(weights);carry=None;rewards_macro=0.;fallbacks=0;cost_end=[];stats=[]
  for ts in range(5):
   if isbc:reset_time_slot(env,ts,order.permutation(100),carry)
   else:core.install_training_ts(env,ts,carry)
   hidden=model.initial_state();initial=tuple(x.clone() for x in hidden);eh={k:m.initial_state() for k,m in experts.items()} if gate else None
   states=[];actions=[];logps=[];masks=[];flags=[];rewards=[];values=[];costvalues=[];costs=[];dones=[]
   for step in range(100):
    if gate:
     ep,eh=(bc.expert_step if isbc else core.expert_probabilities)(env,experts,eh)
     x=bc.controller_input(env,request,ep) if isbc else core.gate_input(env,ep,weights)
    else:x=bc.controller_input(env,request) if isbc else np.concatenate(((c2.physical_state(env) if n==2 else c3.final_physical_state(env)),weights.astype(np.float32))).astype(np.float32)
    outputs=online_step(model,torch.as_tensor(x).view(1,1,-1),hidden)
    logits=outputs[0];hidden=tuple(h.detach() for h in outputs[-1]);raw=(bc.mixture if isbc else core.mixture_dist)(logits[:,-1],torch.as_tensor(x).view(1,-1))[2].squeeze().detach().numpy() if gate else torch.softmax(logits[:,-1],-1).squeeze().detach().numpy()
    projection=project_actions(env);f=filter_with_projection(raw,projection);mask=torch.as_tensor(f.effective_mask).view(1,4)
    distribution=(lambda l,s,m:(bc.mixture if isbc else core.mixture_dist)(l,s,m)[0]) if gate else (lambda l,s,m:core.masked_dist(l,m))
    dist=distribution(logits[:,-1],torch.as_tensor(x).view(1,-1),mask)
    action=int(torch.argmax(dist.probs)) if f.fallback else (int(torch.multinomial(dist.probs.squeeze(0),1,generator=action_gen)) if isbc else int(dist.sample()))
    lp=0. if f.fallback else float(dist.log_prob(torch.tensor([action])))
    if f.fallback:events.append({'macro':macro,'ts':ts,'step':step,'candidates':np.flatnonzero(f.effective_mask).tolist(),'scores':np.asarray(projection['score']).tolist(),'masked_probabilities':dist.probs.detach().numpy().ravel().tolist(),'action':action,'behavior_logp':lp})
    result=env.step(action);done=step==99
    states.append(x.copy());actions.append(action);logps.append(lp);masks.append(f.effective_mask.copy());flags.append(f.fallback);rewards.append(result.reward);values.append(float(outputs[1].reshape(-1)[0]));dones.append(float(done));rewards_macro+=result.reward;fallbacks+=int(f.fallback)
    if isbc:costvalues.append(outputs[2].detach().reshape(-1).numpy());costs.append(bc.terminal_costs(env,request) if done else np.zeros(3,np.float32))
   returns,adv=compute_gae(rewards,values,dones,.95,.95);b={'states':states,'actions':actions,'masks':masks,'fallback':flags,'initial_state':initial}
   if isbc:
    cr=[];ca=[]
    for j in range(3):ret,ad=compute_gae(np.asarray(costs)[:,j].tolist(),np.asarray(costvalues)[:,j].tolist(),dones,.95,.95);cr.append(ret);ca.append(ad)
    b.update(old_logprobs=logps,reward_returns=returns,reward_advantages=adv,cost_returns=np.stack(cr,1),cost_advantages=np.stack(ca,1));cost_end.append(costs[-1])
   else:b.update(logprobs=logps,returns=returns,advantages=adv)
   progress=((macro-1)*5+ts)/(6000*5-1);lr=cfg.lr+(cfg.lr*.1-cfg.lr)*progress if isbc else max(cfg.lr*(1-progress),cfg.lr*.1)
   for group in optimizer.param_groups:group['lr']=lr
   ctx={'family':family,'ppo_seed':p,'order_seed':o,'macro':macro,'ts':ts};failure=out/'failures'/f'macro{macro}_ts{ts}.pt'
   b['rng_streams']={'preference':copy.deepcopy(pref.bit_generator.state),'order':copy.deepcopy(order.bit_generator.state)}
   if isbc:b['rng_streams'].update(action=action_gen.get_state().clone(),request=copy.deepcopy(request_rng.bit_generator.state))
   detail={}
   if isbc:
    from baselines.common.accounting import ts_accounting
    phys=ts_accounting(env,ts)
    active=np.asarray(bc.ACTIVE[request.mask])
    assert np.array_equal(lambdas>0,active) and not np.any(costs[-1][active==0])
    detail=dict(mask=request.mask,zeta=request.alpha,region=request.region,physical=int(phys['ts_feasible'] and not any(flags)),reward_adv_mean=float(np.mean(adv)),reward_adv_sd=float(np.std(adv)))
    for j,k in enumerate('UEL'):
     detail.update({f'cost_{k}':float(costs[-1][j]),f'adv_{k}':float(np.mean(ca[j])),f'mu_{k}':float(lambdas[j]),f'q_{k}':weights[j]})
    assert np.isfinite([v for k,v in detail.items() if k!='mask']).all()
   stat=update(model,optimizer,b,cfg,distribution,mode,lambdas,ctx,failure);stats.append(stat);diag.append({**detail,**ctx,**stat,'fallback_count':sum(flags),'order_sha256':hashlib.sha256(env.ru_orders[ts].astype('<i4').tobytes()).hexdigest()});carry=env.prev_actions.copy()
   if gate and any(param.requires_grad or param.grad is not None for m in experts.values() for param in m.parameters()):raise RuntimeError('frozen specialist gradient')
  if isbc:duals.update(request,np.mean(cost_end,axis=0))
  history.append({'macro':macro,'reward':rewards_macro,'fallback_rate':fallbacks/500,'mean_loss':float(np.mean([s['loss'] for s in stats])),'learning_rate_end':lr,'initial_log_error':max(s['initial_log_error'] for s in stats),'initial_ratio_error':max(s['initial_ratio_error'] for s in stats)})
  if macro%10==0 or macro==end:
   q=snapshot(macro);save_tensor(resume,q);write_json(out/'progress.json',{'completed_macros':macro,'budget':end,'replay':mode,'wall_seconds':q['wall_seconds']})
  if macro%100==0 or macro==end:
   q=snapshot(macro);q.pop('history');q.pop('diagnostics');q.pop('events');save_tensor(out/'checkpoints'/f'checkpoint_macro_{macro}.pt',q);csv_write(pd.DataFrame(history),out/'training_history.csv');print(f'{family} {p}/{o} {macro}/{end}',flush=True)
  if (stop_after and macro>=stop_after) or (OUT/'STOP_SCHEDULING').exists():
   save_tensor(resume,snapshot(macro));write_json(out/'paused.json',{'macro':macro,'reason':'controlled macro-boundary stop','replay':mode});return
 for r in manifest:
  if digest(ROOT/r['checkpoint'])!=r['sha256']:raise RuntimeError('specialist hash changed')
 csv_write(pd.DataFrame(history),out/'training_history.csv');csv_write(pd.DataFrame(diag),out/'probability_diagnostics.csv.gz',compression='gzip');write_json(out/'fallback_events.json',events);write_json(out/'training_complete.json',{'family':family,'ppo_seed':p,'order_seed':o,'completed_macros':end,'interactions':end*500,'replay':mode,'wall_seconds':prior_time+time.perf_counter()-start,'specialists_hash_identical':True,'source_hashes':sourcehash,'initial_model_state_sha256':initial_hash,'maximum_reconstruction_error':max(x['initial_log_error'] for x in diag),'maximum_initial_ratio_error':max(x['initial_ratio_error'] for x in diag),'seed_2026_accessed':False})
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('family',choices=FAMILIES);a.add_argument('ppo',type=int,choices=(1234,1235,1236));a.add_argument('order',type=int,choices=(1234,1235,1236));a.add_argument('--smoke',type=int,default=0);a.add_argument('--stop-after',type=int,default=0);args=a.parse_args()
 try:
  with exclusive(ROOT/'runs'/args.family/f'p{args.ppo}_o{args.order}'/f'macros_{args.smoke or 6000}'/'worker.lock'):
   train(args.family,args.ppo,args.order,args.smoke,args.stop_after)
 except PersistenceError as e:
  print('WORKER_IO_PAUSED: '+str(e),flush=True)
  raise SystemExit(75)
