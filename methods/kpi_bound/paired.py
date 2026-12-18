from methods.kpi_bound.validate import *
from methods.objective_specific_state_pilot.state import objective_state
def current(env):d,u,_=env._dist_norm_current();return np.asarray([u,current_controllable_j(env)/1e6,d],float)
def pressures(env,request,beta,epsilon):
 b,a=interpolate_bounds(request.mask,request.alpha,int(env.ts));rho=processed_fraction(env);cur=current(env);p=np.zeros(3)
 if a[0]:p[0]=max(0.,((rho+beta*rho*(1-rho))*b[0]-cur[0])/b[0])
 if a[1]:ctrl=(1-epsilon)*b[1];p[1]=max(0.,(cur[1]-rho*ctrl)/ctrl)
 if a[2]:p[2]=max(0.,(cur[2]-rho*b[2])/b[2])
 return p

def baseline(method,request,rep,specialists,beta_guard,epsilon_guard):
 env=ConditionedEnv(config(12026),request.intent);carry=None;tsrows=[];traffic,orders=scenario_hash(rep);l1=0.;priority_n=0;weight_sum=np.zeros(3);expert_time=controller_time=composition_time=filter_time=0.;expert_times=np.zeros(3)
 for ts in range(5):
  reset_time_slot(env,ts,validation_order(rep,ts),carry);hidden={o:specialists[o].initial_state() for o in EXPERT_ORDER};dec=[]
  while len(env.episode_rows)<100:
   probs=[]
   for ix,objective in enumerate(EXPERT_ORDER):
    tic=time.perf_counter();p,h=specialists[objective].policy_probs(objective_state(env,objective),hidden[objective]);expert_times[ix]+=time.perf_counter()-tic;hidden[objective]=tuple(x.detach() for x in h);probs.append(np.asarray(p,float))
   ep=np.stack(probs);expert_time=float(expert_times.sum())
   tic=time.perf_counter()
   if method=="FIXED-KB":w=request.intent
   else:
    beta,eps=(0.,0.) if method=="REACTIVE-KB" else (beta_guard,epsilon_guard);p=pressures(env,request,beta,eps);w=request.intent if p.sum()<=0 else p/p.sum();priority_n+=int(p.sum()>0)
   l1+=np.abs(w-request.intent).sum()
   controller_time+=time.perf_counter()-tic;weight_sum+=w
   tic=time.perf_counter();raw=np.sum(w[:,None]*ep,axis=0);composition_time+=time.perf_counter()-tic
   tic=time.perf_counter();proj=project_actions(env);f=filter_with_projection(raw,proj);action=operational_action(f);filter_time+=time.perf_counter()-tic
   rawtop=int(np.argmax(raw));valid=np.asarray(proj["valid"],bool);env.step(action);dec.append({"selected_action":action,"fallback":int(f.fallback),"safety_intervention":int(action!=rawtop),"unsafe_top":int(not valid[rawtop]),"unsafe_probability_mass":float(raw[~valid].sum()),"inference_runtime_s":0.,"environment_runtime_s":0.})
  row=ts_accounting(env,ts,dec);b,a=interpolate_bounds(request.mask,request.alpha,ts);vals=current(env)
  for tol in (0,.01,.05,.10):
   flags=[sat(vals[i],b[i],OBJECTIVE_CODES[i],tol) for i in range(3) if a[i]];row[f"joint_sat_{int(tol*100)}pct"]=int(all(flags))
   for i,obj in enumerate(OBJECTIVE_CODES):row[f"{obj}_sat_{int(tol*100)}pct"]=int(sat(vals[i],b[i],obj,tol)) if a[i] else np.nan
  row.update({f'bound_{OBJECTIVE_CODES[i]}':float(b[i]) for i in range(3)})
  row.update({f'achieved_{OBJECTIVE_CODES[i]}':float(vals[i]) for i in range(3)})
  row.update({f'violation_pct_{OBJECTIVE_CODES[i]}':100*max(0.,float((b[i]-vals[i]) if i==0 else (vals[i]-b[i])))/float(b[i]) if a[i] else float('nan') for i in range(3)})
  tsrows.append(row);carry=env.prev_actions.copy()
 macro=macro_accounting(tsrows);macro.update({"method":method,"request_id":request.request_id,"mask":request.mask,"severity_alpha":request.alpha,"severity_third":request.region,"classification":request.classification,"repetition":rep,"weight_utilisation":request.intent[0],"weight_energy":request.intent[1],"weight_load_imbalance":request.intent[2],"traffic_sha256":traffic,"ru_order_bundle_sha256":orders,"requested_intent_utility":normalized(macro,request.intent),"kb_priority_fraction":priority_n/500,"specialist_runtime_s":expert_time,"specialist_parallel_critical_path_s":float(expert_times.max()),"controller_runtime_s":controller_time,"composition_runtime_s":composition_time,"filter_runtime_s":filter_time,**{f"specialist_runtime_{OBJECTIVE_CODES[i]}_s":float(expert_times[i]) for i in range(3)}})
 for tol in (0,.01,.05,.10):
  macro[f"joint_sat_{int(tol*100)}pct"]=int(all(r[f"joint_sat_{int(tol*100)}pct"] for r in tsrows))
  for obj in OBJECTIVE_CODES:
   q=[r[f"{obj}_sat_{int(tol*100)}pct"] for r in tsrows if not pd.isna(r[f"{obj}_sat_{int(tol*100)}pct"])]
   macro[f"{obj}_sat_{int(tol*100)}pct"]=int(all(q)) if q else np.nan
 for i,obj in enumerate(OBJECTIVE_CODES):macro[f"mean_controller_weight_{obj}"]=weight_sum[i]/500
 macro['mean_macro_worst_violation_pct']=max(r[f'violation_pct_{obj}'] for r in tsrows for obj in OBJECTIVE_CODES if np.isfinite(r[f'violation_pct_{obj}']))
 macro['mean_l1']=l1/500
 return macro,tsrows
