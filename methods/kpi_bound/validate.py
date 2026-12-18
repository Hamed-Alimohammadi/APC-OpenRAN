"""Bound-conditioned policy evaluation on validation orders."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS","1");os.environ.setdefault("MKL_NUM_THREADS","1");os.environ.setdefault("OPENBLAS_NUM_THREADS","1");os.environ.setdefault("NUMEXPR_NUM_THREADS","1")
ROOT_HINT=Path(__file__).resolve().parents[2]
if str(ROOT_HINT) not in sys.path:sys.path.insert(0,str(ROOT_HINT))
import numpy as np, pandas as pd, torch
from baselines.common.accounting import macro_accounting,ts_accounting
from baselines.common.masking import filter_with_projection,operational_action
from common.action_masking import project_actions
from common.env import _FIXED_DEMAND
from methods.common.temporal import reset_time_slot
from methods.configs.pilot import validation_order
from methods.kpi_bound.core import *

def load_policy(method,path):
 q=torch.load(path,map_location="cpu",weights_only=False);m=make_model(method);m.load_state_dict(q["model_state"]);m.eval();return m,q
def normalized(row,intent):
 scores=np.asarray([row["odu_utilisation"],(516.7210105-row["controllable_energy_mj"])/MACRO_ENERGY_SPAN_MJ,1-row["du_cu_load_imbalance"]]);return float(np.asarray(intent)@scores)
def scenario_hash(rep):
 traffic=hashlib.sha256(np.asarray(_FIXED_DEMAND,dtype=np.int32).tobytes()).hexdigest();orders=hashlib.sha256(b"".join(validation_order(rep,t).astype("<i4").tobytes() for t in range(5))).hexdigest();return traffic,orders
def sat(value,bound,obj,tol):return bool(value>=bound*(1-tol)-1e-12) if obj=="U" else bool(value<=bound*(1+tol)+1e-12)

def _active_for_mask(mask,obj):
 """Return whether an objective-specific field is active for this request."""
 return obj in str(mask).split("+") and str(mask).lower()!="none"

def field_aware_checkpoint_eligibility(g,reconstruction_error,initial_ratio_error,expected_rows=480):
 """Frozen physical eligibility with schema-aware finiteness handling.

 Individual KPI-satisfaction fields are structurally NaN when their KPI is
 inactive.  All other numeric validation fields, and every active KPI field,
 must be finite.  This function affects status generation only.
 """
 reasons=[]
 if len(g)!=expected_rows:reasons.append(f"row_count={len(g)} expected={expected_rows}")
 required=("five_slot_feasible","objective_values_valid","ts_feasibility","fallback_rate","odu_utilisation","ocu_utilisation","du_cu_load_imbalance","computation_cost","active_odus","unsafe_top_rate","unsafe_probability_mass","intervention_rate","action_share_fully_distributed","action_share_du_dominant","action_share_hybrid","action_share_fully_centralised","operational_energy_mj","migration_energy_mj","controllable_energy_mj","gross_energy_mj","cu_static_energy_mj","odu_static_energy_mj","odu_dynamic_energy_mj","ocu_dynamic_energy_mj","network_energy_mj","inference_runtime_s","environment_runtime_s","du_violation","cu_violation","link_violation","delay_violation","severity_alpha","weight_utilisation","weight_energy","weight_load_imbalance","requested_intent_utility","joint_sat_0pct","joint_sat_1pct","joint_sat_5pct","joint_sat_10pct","repetition","checkpoint_macro")
 missing=[c for c in required if c not in g]
 if missing:reasons.append("missing_required="+";".join(missing))
 expected_sat=[f"{obj}_sat_{tol}pct" for obj in OBJECTIVE_CODES for tol in (0,1,5,10)]
 missing_sat=[c for c in expected_sat if c not in g]
 if missing_sat:reasons.append("missing_active_schema="+";".join(missing_sat))
 individual_sat=[c for c in expected_sat if c in g]
 numeric=[c for c in g.select_dtypes(include=[np.number]).columns if c not in individual_sat]
 bad_required=[c for c in numeric if not np.isfinite(g[c].to_numpy(dtype=float)).all()]
 if bad_required:reasons.append("nonfinite_required="+";".join(bad_required))
 for obj in OBJECTIVE_CODES:
  active=g["mask"].map(lambda mask:_active_for_mask(mask,obj)).to_numpy(bool)
  for col in [c for c in individual_sat if c.startswith(f"{obj}_sat_")]:
   if not np.isfinite(g.loc[active,col].to_numpy(dtype=float)).all():reasons.append(f"nonfinite_active={col}")
 if "objective_values_valid" in g and not g.objective_values_valid.astype(bool).all():reasons.append("objective_values_invalid")
 if "five_slot_feasible" in g and not g.five_slot_feasible.eq(1).all():reasons.append("macro_infeasible")
 if "ts_feasibility" in g and not g.ts_feasibility.eq(1).all():reasons.append("ts_infeasible")
 if "fallback_rate" in g and not g.fallback_rate.eq(0).all():reasons.append("fallback")
 for col in ("du_violation","cu_violation","link_violation","delay_violation"):
  if col in g and not g[col].eq(0).all():reasons.append(col)
 if not np.isfinite(reconstruction_error) or reconstruction_error>1e-5:reasons.append("reconstruction_error")
 if not np.isfinite(initial_ratio_error) or initial_ratio_error>1e-5:reasons.append("initial_ratio_error")
 return not reasons,reasons

def evaluate(method,policy,request,rep,specialists=None):
 env=ConditionedEnv(config(12026),request.intent);carry=None;tsrows=[];gate_sum=np.zeros(3);gate_n=0;traffic_hash,order_hash=scenario_hash(rep)
 for ts in range(5):
  reset_time_slot(env,ts,validation_order(rep,ts),carry);hidden=policy.initial_state();expert_hidden={o:specialists[o].initial_state() for o in EXPERT_ORDER} if specialists else None;dec=[]
  while len(env.episode_rows)<100:
   tic=time.perf_counter()
   if specialists:
    ep,expert_hidden=expert_step(env,specialists,expert_hidden);x=controller_input(env,request,ep)
   else:x=controller_input(env,request)
   with torch.no_grad():logits,_,_,h=policy(torch.as_tensor(x).view(1,1,-1),hidden)
   hidden=tuple(z.detach() for z in h)
   if method=="BC-PPO":raw=torch.softmax(logits[:,-1],-1).squeeze().numpy()
   else:
    _,gw,mix=mixture(logits[:,-1],torch.as_tensor(x).view(1,-1));raw=mix.squeeze().numpy();gate_sum+=gw.squeeze().numpy();gate_n+=1
   infer=time.perf_counter()-tic;proj=project_actions(env);f=filter_with_projection(raw,proj);action=operational_action(f);rawtop=int(np.argmax(raw));valid=np.asarray(proj["valid"],bool);env.step(action)
   dec.append({"selected_action":action,"fallback":int(f.fallback),"safety_intervention":int(action!=rawtop),"unsafe_top":int(not valid[rawtop]),"unsafe_probability_mass":float(raw[~valid].sum()),"inference_runtime_s":infer,"environment_runtime_s":0.})
  row=ts_accounting(env,ts,dec);bounds,active=interpolate_bounds(request.mask,request.alpha,ts);vals=np.asarray([row["odu_utilisation"],row["controllable_energy_mj"],row["du_cu_load_imbalance"]])
  for tol in (0,.01,.05,.10):
   flags=[sat(vals[i],bounds[i],OBJECTIVE_CODES[i],tol) for i in range(3) if active[i]];row[f"joint_sat_{int(tol*100)}pct"]=int(all(flags))
   for i,obj in enumerate(OBJECTIVE_CODES):row[f"{obj}_sat_{int(tol*100)}pct"]=int(sat(vals[i],bounds[i],obj,tol)) if active[i] else np.nan
  for i,k in enumerate(OBJECTIVE_CODES):
   row['bound_'+k]=float(bounds[i]);row['achieved_'+k]=float(vals[i])
  tsrows.append(row);carry=env.prev_actions.copy()
 macro=macro_accounting(tsrows);macro.update({"method":method,"request_id":request.request_id,"mask":request.mask,"severity_alpha":request.alpha,"severity_third":request.region,"classification":request.classification,"repetition":rep,"weight_utilisation":request.intent[0],"weight_energy":request.intent[1],"weight_load_imbalance":request.intent[2],"traffic_sha256":traffic_hash,"ru_order_bundle_sha256":order_hash,"requested_intent_utility":normalized(macro,request.intent)})
 for tol in (0,.01,.05,.10):
  macro[f"joint_sat_{int(tol*100)}pct"]=int(all(r[f"joint_sat_{int(tol*100)}pct"] for r in tsrows))
  for obj in OBJECTIVE_CODES:
   q=[r[f"{obj}_sat_{int(tol*100)}pct"] for r in tsrows if not pd.isna(r[f"{obj}_sat_{int(tol*100)}pct"])]
   macro[f"{obj}_sat_{int(tol*100)}pct"]=int(all(q)) if q else np.nan
 if gate_n:
  for i,obj in enumerate(OBJECTIVE_CODES):macro[f"mean_gate_{obj}"]=gate_sum[i]/gate_n
 return macro,tsrows
