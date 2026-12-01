"""Compare the ordinary actor against padded eager and PJRT execution on saved real v30 trajectories."""
import argparse
import copy
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

arg=argparse.ArgumentParser()
arg.add_argument("--source",required=True);arg.add_argument("--corpus",required=True);arg.add_argument("--config",required=True)
arg.add_argument("--wide",action="store_true");arg.add_argument("--native-smoke",action="store_true");arg.add_argument("--collector-cache");arg.add_argument("--weights",nargs="+",required=True);arg.add_argument("--backend",choices=["eager","CPU","TPU"]);arg.add_argument("--report",required=True)
a=arg.parse_args()
sys.path.insert(0,a.source)
from sts2rl.config import TrainConfig
from sts2rl.model import PolicyValueNet,load_state
from sts2rl.features import collate_ragged
from sts2rl.tpu_actor import padded_batch,TpuActorInference

def sha(p):
 with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
 torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
 target=torch.device("cpu")
 if a.backend!="eager":
  import torch_xla
  import torch_xla.runtime as xr
  import torch_xla.debug.metrics as met
  if a.backend=="TPU" and a.collector_cache:
   from sts2rl.tpu_actor import open_tpu
   Path(a.collector_cache).mkdir(parents=True,exist_ok=True)
   target=open_tpu(a.collector_cache)
  else:target=torch_xla.device()
  assert xr.device_type()==a.backend
 cfg=TrainConfig.from_args(["--config",a.config])
 base=PolicyValueNet(cfg.model).eval();net=copy.deepcopy(base).to(target).eval()
 proxy=TpuActorInference(net,target)
 corpus=pickle.loads(Path(a.corpus).read_bytes())["data"]
 batches=[np.arange(8),np.arange(122,130),np.arange(484,485),np.r_[np.arange(11,17),np.arange(730,735)]]
 if a.wide:batches.extend([np.arange(32,64),np.arange(274,338),np.arange(621,690)])
 audit=[];data=dict(backend=a.backend,torch=torch.__version__,corpus_sha=sha(a.corpus),rows=audit)
 if a.backend!="eager":data.update(runtime=xr.runtime_device_attributes(str(target)),xla=torch_xla.__version__)
 for path in a.weights:
  ck=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
  load_state(base,dict(ck["state"]));load_state(net,dict(ck["state"]))
  if a.backend!="eager":proxy.weights_loaded()
  for j,idx in enumerate(batches):
   r=corpus.select(idx);b=collate_ragged(r);ref=base.forward_phi(b.to("cpu"));start=time.monotonic()
   if a.backend=="eager":
    chunks=[]
    for begin in range(0,len(r),8):
     c=r.select(np.arange(begin,min(len(r),begin+8)));h=collate_ragged(c);p=padded_batch(h,8).to("cpu")
     p["padded_actor"]=True
     raw=net.forward_phi(p);lg=raw[0][:len(c),:h.width]
     chunks.append((torch.nn.functional.pad(lg,(0,b.width-h.width),value=float("-inf")),raw[1][:len(c)],raw[2][:len(c)]))
    actual=tuple(torch.cat(e) for e in zip(*chunks))
   else:actual=proxy.forward(r)
   runtime=time.monotonic()-start
   masks=torch.isfinite(ref[0]);assert torch.equal(masks,torch.isfinite(actual[0]))
   errors=[float((x-y).abs().max()) for x,y in [(ref[0].softmax(-1),actual[0].softmax(-1)),(ref[1],actual[1]),(ref[2],actual[2])]]
   row=dict(version=ck["version"],n=len(r),j=j,macro=int(b.macro.sum()),time=runtime,probability=errors[0],value=errors[1],phi=errors[2])
   if a.backend!="eager":
    for key in ("CompileTime","ExecuteTime"):
     metric=met.metric_data(key);row[key]=int(metric[0]) if metric else 0
   audit.append(row);print(json.dumps(row),flush=True)
   assert max(errors)<2e-4,errors
 if a.native_smoke:
  from contextlib import ExitStack
  from sts2env import Sts2Env
  from sts2rl.archetypes import FORESTCRAFT_ID,FORESTCRAFT_INITIAL_4
  from sts2rl.features import Ragged
  assert a.backend=="TPU"
  with ExitStack() as stack:
   games=[stack.enter_context(Sts2Env()) for _ in range(4)]
   observations=[e.reset_run(FORESTCRAFT_ID,10,"TPU-REAL-"+str(i),archetypes=FORESTCRAFT_INITIAL_4,oracle=True) for i,e in enumerate(games)]
   frames=0
   for k in range(8):
    assert all(o.header[0]==30 and not o.done and not o.stuck and o.num_actions>0 for o in observations)
    bundle=Ragged.from_obs(observations,np.ones(len(games),dtype=np.int64));scores,values,_=proxy.forward(bundle)
    assert values.isfinite().all() and all(torch.isfinite(scores[i,:o.num_actions]).all() for i,o in enumerate(observations))
    assert all(scores[i,o.num_actions:].isneginf().all() for i,o in enumerate(observations))
    frames+=len(games)
    if k<7:observations=[e.step(int(scores[i,:o.num_actions].argmax())) for i,(e,o) in enumerate(zip(games,observations))]
   data["native_policy_preflight"]=dict(format=30,real_frames=frames,host_game_processes=[e._proc.p.pid for e in games],network_device=str(target))
 if a.backend!="eager":
  data["aten_fallbacks"]={k:met.counter_value(k) for k in met.counter_names() if k.startswith("aten::")}
 Path(a.report).write_text(json.dumps(data,indent=2))
with torch.no_grad():main()
