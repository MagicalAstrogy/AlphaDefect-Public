"""Check materialization of the unused auxiliary outputs before considering any alternate tail backend."""
import importlib.util,json,pickle,sys,time
from pathlib import Path
import numpy as np
import torch

w=Path(__file__).resolve().parent
source=w/'optimized-v2/extracted/game-v0.114.0/python'
sys.path.insert(0,str(source))
from sts2rl import train,model
s=importlib.util.spec_from_file_location('parity',w/'check-parity.py');check=importlib.util.module_from_spec(s);s.loader.exec_module(check)
torch.set_num_threads(1)
ck=torch.load(w/'corpus/last-before-ritsu.pt',map_location='cpu',mmap=True,weights_only=False)
cfg=ck['config']
net=model.PolicyValueNet(model.ModelConfig(**cfg['model']));net.load_state_dict(ck['state'],strict=True);net.train()
with (w/'corpus/parity-corpus.pkl').open('rb') as f:d=pickle.load(f)
data=d['data']
oc=np.diff(np.r_[0,np.cumsum(data.tok_ints[:,0]==20)][data.tok_off]);idx=np.flatnonzero(oc==0)[:12]
_,b=next(train.minibatches(data,idx,len(idx),torch.device('cpu'),per_step=d['targets'],packed=True))
def tail(b):
    return net.forward_all(b)
t0=time.perf_counter();fast=torch.compile(tail,backend='aot_eager',dynamic=True)
out={}
for name,fn in [('eager',tail),('aot_eager',fast),('aot_eager_repeat',fast)]:
    before=time.perf_counter();ans=fn(b);loss=check.objective(ans,b,net,cfg)
    net.zero_grad(set_to_none=True);loss.backward()
    grads={k:None if p.grad is None else p.grad.norm().item() for k,p in net.phi_mlp.named_parameters()}
    out[name]=dict(phi=grads,elapsed=time.perf_counter()-before,loss=loss.item(),gradient_tensors=sum(p.grad is not None for p in net.parameters()))
(w/'alternative-tail-cpu.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
