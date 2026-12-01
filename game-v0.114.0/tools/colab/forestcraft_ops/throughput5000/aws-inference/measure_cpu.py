"""Paired CPU actor forwards at the deployed batch widths on an AMX-capable donor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import time

arg=argparse.ArgumentParser()
for key in ('project','config','work'):
    arg.add_argument('--'+key,type=Path,required=True)
a=arg.parse_args();sys.path.insert(0,str(a.project/'python'))
import numpy as np
import torch
from sts2rl.features import collate_ragged
from sts2rl.model import ModelConfig,PolicyValueNet,use_tf32

torch.set_num_threads(2);torch.set_num_interop_threads(1);use_tf32()
cfg=json.loads(a.config.read_text());assert cfg['full_card_pool'] and cfg['nostalgic_cards']
ck=torch.load(a.work/'actor.pt',weights_only=False,mmap=True,map_location='cpu')
with (a.work/'observations.pkl').open('rb') as f:data=pickle.load(f)['data']
assert np.all(data.header[:,0]==30)
rng=np.random.default_rng(291875);widths=[1,2,4,6,8,10]
ix=[rng.choice(len(data),w,replace=False) for _ in range(5) for w in widths]
batches=[collate_ragged(data.select(v),group_small_cpu_batches=True).to('cpu') for v in ix]
order=list(np.random.default_rng(82132).permutation(len(batches)))
modes=['stock','bf16_matmul','autocast']
def network():
    model=PolicyValueNet(ModelConfig(**cfg['model'])).eval();model.load_state_dict(ck['state'],strict=True)
    return model
def sample(model,b,mode):
    # A separate autocast scope per inference batch matches the actual actor's weight reload boundary.
    with torch.autocast(device_type='cpu',dtype=torch.bfloat16,enabled=mode=='autocast'):
        logits,val,phi=model.forward_phi(b)
    return logits.float().softmax(-1).numpy(),val.float().numpy(),phi.float().numpy()
def read_precision():
    return torch.backends.mkldnn.matmul.fp32_precision
has_precision=False
try:stock_precision=read_precision();has_precision=True
except (AttributeError,RuntimeError):stock_precision=None
flagged={}
if not has_precision:
    modes.remove('bf16_matmul');flagged['bf16_matmul']='backend option unavailable in installed PyTorch'
def activate(mode):
    if has_precision:torch.backends.mkldnn.matmul.fp32_precision='bf16' if mode=='bf16_matmul' else stock_precision
def compare(pred,ref):
    deltas=[0.,0.,0.];kl=[];tv=[];changed=0;outliers=0
    for b,r in zip(pred,ref):
        for n in range(3):
            assert np.isfinite(b[n]).all() and b[n].shape==r[n].shape
            deltas[n]=max(deltas[n],float(abs(b[n]-r[n]).max()))
        x=r[0].astype(np.float64);y=b[0].astype(np.float64)
        assert not np.any((x==0)&(y>1e-6))
        kl.extend(np.sum(x*(np.log(np.maximum(x,1e-36))-np.log(np.maximum(y,1e-36))),1))
        tv.extend(.5*np.sum(abs(x-y),1));changed+=int((x.argmax(1)!=y.argmax(1)).sum())
        outliers+=float(np.sum(np.where((x>0)&(abs(y/np.maximum(x,1e-36)-1)>.2),x,0)))
    return dict(rows=len(kl),max_abs_prob_value_phi=deltas,mean_kl=float(np.mean(kl)),p99_kl=float(np.quantile(kl,.99)),
                mean_total_variation=float(np.mean(tv)),worst_total_variation=max(tv),changed=changed,clip_mass=float(outliers/len(kl)))
with torch.no_grad():
    models={};outputs={};metrics={};times={}
    for name in modes.copy():
        try:
            activate(name);models[name]=network()
            outputs[name]=[sample(models[name],b,name) for b in batches]
            metrics[name]=compare(outputs[name],outputs['stock'])
            times[name]=[]
        except (RuntimeError,TypeError) as exc:
            if name=='stock':raise
            modes.remove(name);flagged[name]=type(exc).__name__+': '+str(exc)[:350]
    for run in range(6):
        configs=modes[run%len(modes):]+modes[:run%len(modes)]
        if run%2:configs=configs[::-1]
        for name in configs:
            activate(name);cpu=time.process_time();wall=time.monotonic()
            for j in order:sample(models[name],batches[j],name)
            times[name].append(dict(cpu=time.process_time()-cpu,wall=time.monotonic()-wall))
    activate('stock')
summary={k:{'cpu_s':statistics.median(r['cpu'] for r in v),'wall_s':statistics.median(r['wall'] for r in v)} for k,v in times.items()}
measure=dict(version=ck['version'],sha256=hashlib.file_digest((a.work/'actor.pt').open('rb'),'sha256').hexdigest(),
             batch_indices=hashlib.sha256(b''.join(v.tobytes() for v in ix)).hexdigest(),torch_version=str(torch.__version__),
             n_threads=torch.get_num_threads(),widths=widths,blocks=6,metrics=metrics,median=summary,times=times,unsupported=flagged,at=time.time())
q=a.work/'result.pending';q.write_text(json.dumps(measure,indent=1));q.replace(a.work/'result.json')
