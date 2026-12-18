import sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'results/learned_baselines/source'),str(root)]
import torch,train_cell as t
from online_step import online_step
from probability_contract import forward
torch.set_num_threads(1)
for family in t.FAMILIES:
 n=2 if family.endswith('-2') else 3;gate='LG' in family
 model=t.bc.make_model(family) if family.startswith('BC') else ((t.c2.GateActorCritic2() if n==2 else t.c3.GateActorCritic()) if gate else t.ActorCriticLSTM(13+n,4,t.c3.config(1234)))
 dim=next(v for k,v in model.state_dict().items() if v.ndim==2).shape[1]
 x=torch.zeros(1,5,dim);h=model.initial_state();initial=tuple(a.clone() for a in h);online=[]
 for i in range(5):
  out=online_step(model,x[:,i:i+1],h);h=out[-1];online.append(out[0])
 replay=forward(model,x,initial,'sequential');assert torch.allclose(torch.cat(online,1),replay[0],atol=1e-5,rtol=0)
 replay[0].sum().backward();assert any(p.grad is not None for p in model.parameters())
for m in list(sys.modules.values()):
 p=getattr(m,'__file__',None)
 if p and 'ordered_ts_specialists_canonical' in p:assert Path(p).resolve().is_relative_to(root),p
print('Six-family isolated source smoke PASS')
