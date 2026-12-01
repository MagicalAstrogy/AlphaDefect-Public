"""Compare the existing FP32 actor forward with two masked attention groups on the same real CPU."""
import argparse
import hashlib
import json
import os
import pickle
import statistics
import sys
import time
from pathlib import Path

def digest(p):
 with p.open('rb') as stream:
  h=hashlib.sha256()
  for part in iter(lambda:stream.read(1<<20),b''):h.update(part)
  return h.hexdigest()
def main():
 ap=argparse.ArgumentParser()
 for f in ('root','weights','config','data','output'):ap.add_argument('--'+f,type=Path,required=True)
 a=ap.parse_args();sys.path.insert(0,str(a.root/'python'))
 import numpy as np
 import torch
 from sts2rl.features import N_POOLS,collate_ragged
 from sts2rl.model import PolicyValueNet,ModelConfig,load_state
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 cfg=json.loads(a.config.read_text());blob=torch.load(a.weights,weights_only=False,map_location='cpu',mmap=True)
 net=PolicyValueNet(ModelConfig(**cfg['model'])).eval();load_state(net,blob['state'])
 with a.data.open('rb') as f:data=pickle.load(f)['data']
 assert np.all(data.header[:,0]==30)
 rng=np.random.default_rng(9941);widths=(1,2,4,6,8,10,12,16);examples=[];prep=0.;changed=0
 for j in range(80):
  n=widths[j%len(widths)];ix=rng.choice(len(data),n,replace=False);b=collate_ragged(data.select(ix)).to('cpu')
  assert len(b['groups'])==1
  counts=b['core_mask'].sum(1).numpy();K=b['core_mask'].shape[1]
  start=time.perf_counter();new=b;order=np.argsort(counts,kind='stable');values=counts[order];splits=np.flatnonzero(np.diff(values)>0)+1
  if len(splits):
   initial=n*(K+N_POOLS);cost=splits*(values[splits-1]+N_POOLS)+(n-splits)*(K+N_POOLS);best=int(cost.argmin());gain=initial-int(cost[best])
   if gain>=24 and gain>=.35*initial:
    j=int(splits[best]);small=np.sort(order[:j]);large=np.sort(order[j:])
    new=dict(b,groups=[(torch.from_numpy(small),max(1,int(counts[small].max()))),(torch.from_numpy(large),max(1,int(counts[large].max())))])
    changed+=1
  prep+=time.perf_counter()-start;examples.append((n,b,new))
 accuracy=dict(rows=0,changed_batches=changed,prob_max=0.,logit_max=0.,value_max=0.,phi_max=0.,argmax_different=0,large_margin_argmax_different=0)
 with torch.no_grad():
  for n,b,new in examples:
   l0,v0,z0=net.forward_phi(b);l1,v1,z1=net.forward_phi(new)
   assert torch.equal(torch.isfinite(l0),torch.isfinite(l1))
   masks=torch.isfinite(l0);p0=l0.float().softmax(-1);p1=l1.float().softmax(-1);neq=l0.argmax(-1)!=l1.argmax(-1)
   if l0.shape[1]>=2:
    top=p0.topk(2,dim=1).values
    accuracy['large_margin_argmax_different']+=int((neq&((top[:,0]-top[:,1])>1e-5)).sum())
   accuracy['rows']+=n;accuracy['argmax_different']+=int(neq.sum())
   for key,diff in [('prob_max',p0-p1),('logit_max',l0[masks]-l1[masks]),('value_max',v0-v1),('phi_max',z0-z1)]:
    assert torch.isfinite(diff).all()
    accuracy[key]=max(accuracy[key],diff.abs().max().item())
  passes={'stock':[],'split35':[]}
  for k in range(4):
   for label in (('stock','split35') if k%2==0 else ('split35','stock')):
    wall={n:[] for n in widths};cpu={n:[] for n in widths}
    for n,b,new in examples:
     t=time.perf_counter_ns();c=time.process_time_ns();net.forward_phi(b if label=='stock' else new)
     cpu[n].append((time.process_time_ns()-c)/1e6);wall[n].append((time.perf_counter_ns()-t)/1e6)
    passes[label].append(dict(total_wall_ms=sum(map(sum,wall.values())),total_cpu_ms=sum(map(sum,cpu.values())),
         wall_at_width={n:statistics.median(v) for n,v in wall.items()},cpu_at_width={n:statistics.median(v) for n,v in cpu.items()}))
 report=dict(version=int(blob['version']),source=digest(a.data),weights=digest(a.weights),torch=str(torch.__version__),cpu_threads=torch.get_num_threads(),samples=len(examples),
  original_forward='PolicyValueNet.forward_phi, eval mode and torch.no_grad in FP32',group_setup_ms_per_batch=1000*prep/len(examples),accuracy=accuracy,passes=passes,
  configuration=cfg['character'],host_model=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),None))
 tmp=a.output.with_suffix('.next');tmp.write_text(json.dumps(report,indent=2)+'\n');os.replace(tmp,a.output)
 print(accuracy,{k:statistics.median(x['total_cpu_ms'] for x in v) for k,v in passes.items()},flush=True)
if __name__=='__main__':main()
