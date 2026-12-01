"""Benchmark the actual actor's fixed policy/value outputs on a recorded v30 trajectory corpus."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import pickle
import statistics
import sys
import time
from pathlib import Path

def run():
 ap=argparse.ArgumentParser()
 for n in ('project','data','weights','config','output'):ap.add_argument('--'+n,type=Path,required=True)
 ap.add_argument('--threads',type=int,default=2);ap.add_argument('--batches',type=int,default=30);ap.add_argument('--trials',type=int,default=3)
 ap.add_argument('--bf16',action='store_true');a=ap.parse_args()
 sys.path.insert(0,str(a.project/'python'))
 os.environ.setdefault('STS2_VOCAB',str(a.project/'engine/catalog/vocab.txt'));os.environ.setdefault('OMP_NUM_THREADS',str(a.threads))
 import torch
 import numpy as np
 from sts2rl.model import PolicyValueNet,ModelConfig,load_state
 from sts2rl.features import collate_ragged, CORE_BUCKETS, N_POOLS
 from torch.nn import functional as F
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 cfg=json.loads(a.config.read_text())
 saved=torch.load(a.weights,weights_only=False,mmap=True,map_location='cpu')
 with a.data.open('rb') as f:original=pickle.load(f)['data']
 assert np.all(original.header[:,0]==30)
 rng=np.random.default_rng(9941);sizes=(1,2,4,6,8,12,16,24);selected=[];batches=[];empty=0
 for j in range(a.batches):
  n=sizes[j%len(sizes)];idx=rng.choice(len(original),n,replace=False)
  sample=original.select(idx)
  b=collate_ragged(sample).to('cpu')
  if b['width']==0:empty+=1;continue
  selected.append(idx.tolist());batches.append(b)
 modes=['actor-fp32','infer-fp32','always-bucket','split20','split35']
 def groups(values,method):
  n=len(values);base_max=int(values.max())
  if n<2:return None
  order=np.argsort(values,kind='stable');length=values[order]
  if method=='always-bucket':
   keys=np.searchsorted(CORE_BUCKETS,values);distinct=np.unique(keys)
   if len(distinct)<=1:return None
   return [(torch.from_numpy(ix),max(1,int(values[ix].max()))) for k in distinct if len(ix:=np.flatnonzero(keys==k))]
  candidates=np.flatnonzero(np.diff(length)>0)+1
  if not len(candidates):return None
  initial=n*(base_max+N_POOLS)
  costs=candidates*(length[candidates-1]+N_POOLS)+(n-candidates)*(base_max+N_POOLS)
  best=int(np.argmin(costs));gain=initial-int(costs[best])
  if gain<24 or gain/initial<(.20 if method=='split20' else .35):return None
  j=int(candidates[best]);left=np.sort(order[:j]);right=np.sort(order[j:])
  return [(torch.from_numpy(left),max(1,int(values[left].max()))),(torch.from_numpy(right),max(1,int(values[right].max())))]
 layouts={};layout_time=0.
 for b in batches:
  length=b['core_mask'].sum(1).numpy()
  before=time.perf_counter()
  for method in modes[2:]:layouts[method,id(b)]=groups(length,method)
  layout_time+=time.perf_counter()-before
 schema={key:[] for key in modes};accuracy={};ref=[];timings={}
 def model():
  net=PolicyValueNet(ModelConfig(**cfg['model'])).eval()
  load_state(net,saved['state'])
  return net.infer_ready()
 def call(net,mode,b):
  if mode=='actor-fp32':return net.forward_phi(b)[:2]
  if mode not in ('actor-fp32','infer-fp32') and (group:=layouts[mode,id(b)]) is not None:
   b=dict(b,groups=group)
  return net.forward_infer(b)
 models={mode:model() for mode in modes}
 def ctx(mode):
  return torch.no_grad() if mode=='actor-fp32' else torch.inference_mode()
 def amp(mode):
  return torch.autocast('cpu',dtype=torch.bfloat16,enabled=True) if mode=='bf16' else contextlib.nullcontext()
 def runmode(mode,compare):
  previous=torch.backends.mha.get_fastpath_enabled()
  if mode=='bf16':torch.backends.mha.set_fastpath_enabled(False)
  times=[];prob_max=val_max=logit_max=0.;kl_sum=0.;argdiff=0;bit_eq=True;total=0
  try:
   with ctx(mode),amp(mode):
    for j,b in enumerate(batches):
     before=time.perf_counter_ns();l,v=call(models[mode],mode,b);after=time.perf_counter_ns()
     times.append((after-before)/1e6)
     if compare:
      l=l.float();v=v.float()
      if mode=='actor-fp32':
       ref.append((l.clone(),v.clone()))
      orig,val=ref[j]
      mask=torch.isfinite(orig);assert torch.equal(mask,torch.isfinite(l)) and torch.isfinite(v).all()
      meaningful=mask.any(dim=1)
      lp=F.log_softmax(l[meaningful],dim=1);lr=F.log_softmax(orig[meaningful],dim=1)
      diff=(lr-lp).nan_to_num()
      p=lr.exp();kl_sum+=(p*diff).sum().item()
      bit_eq=bit_eq and torch.equal(l,orig) and torch.equal(val,v)
      prob_max=max(prob_max,(p-lp.exp()).abs().max().item())
      val_max=max(val_max,(v-val).abs().max().item())
      logit_max=max(logit_max,(l[mask]-orig[mask]).abs().max().item())
      argdiff+=int((l[meaningful].argmax(dim=1)!=orig[meaningful].argmax(dim=1)).sum())
      total+=int(meaningful.sum())
  finally:torch.backends.mha.set_fastpath_enabled(previous)
  return times,dict(rows=total,bit_equal=bit_eq,probability_max_abs=prob_max,logit_max_abs=logit_max,value_max_abs=val_max,
                    argmax_differences=argdiff,average_policy_kl=kl_sum/max(1,total))
 excluded={}
 for mode in modes:
  try:_,accuracy[mode]=runmode(mode,True)
  except (RuntimeError,AssertionError) as e:
   if mode=='actor-fp32':raise
   excluded[mode]=str(e)[:250]
 for repeat in range(a.trials):
  order=[m for m in modes if m not in excluded];rng.shuffle(order)
  for mode in order:
   times,_=runmode(mode,False);schema[mode].append(times)
 for mode in schema:
  if mode in excluded:continue
  passes=schema[mode];sh={}
  for n in sizes:
   by_batch=[trial[j] for trial in passes for j,b in enumerate(batches) if b['core_idx'].shape[0]==n]
   sh[str(n)]=statistics.median(by_batch)
  timings[mode]=dict(median_all_pass_ms=statistics.median(sum(v) for v in passes),passes_ms=[sum(v) for v in passes],
                     median_ms_at_batch_size=sh)
 report=dict(torch=str(torch.__version__),model_version=saved['version'],threads=a.threads,rows_in_corpus=len(original),batch_sizes=sizes,batches=len(batches),
             source_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
             indices_sha256=hashlib.sha256(json.dumps(selected).encode()).hexdigest(),warmup_excluded=True,group_build_ms_per_batch_per_variant=1000*layout_time/(len(batches)*(len(modes)-2)),changed_batches={k:sum(layouts[k,id(b)] is not None for b in batches) for k in modes[2:]},accuracy=accuracy,timing=timings,excluded=excluded)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
 print({k:round(v['median_all_pass_ms'],2) for k,v in timings.items()},accuracy,excluded,flush=True)
if __name__=='__main__':run()
