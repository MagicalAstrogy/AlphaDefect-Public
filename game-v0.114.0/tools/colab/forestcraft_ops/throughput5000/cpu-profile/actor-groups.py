"""A bounded on-policy CPU rollout trial using the existing Forestcraft actor and game engines."""
import argparse
import collections
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

def trial():
 ap=argparse.ArgumentParser();ap.add_argument('method',choices=('stock','split35'));ap.add_argument('label')
 ap.add_argument('--envs',type=int,default=8);ap.add_argument('--seconds',type=int,default=85);ap.add_argument('--warm',type=int,default=35)
 a=ap.parse_args();d=Path(__file__).resolve().parent;w=d.parent;release=w/'optimized-v2/extracted';game=release/'game-v0.114.0'
 dest=d/('actor-'+a.label);dest.mkdir(exist_ok=True);assert not (dest/'result.json').exists()
 source=PROJECT_ROOT / "python/runs/forestcraft_colab/config.json"
 ref=w/'hardware/frozen-reference';dll=w/'native-profile/candidate/publish/Sts2Headless.dll'
 affinity=sorted(os.sched_getaffinity(0))[:6];os.sched_setaffinity(0,affinity)
 os.environ.update(STS2_DOTNET=str(release/'dotnet/dotnet'),STS2_DLL=str(dll),STS2_GAME_DIR=str(game/'game/v0.114.0'),
     STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
 sys.path.insert(0,str(game/'python'))
 import numpy as np
 import torch
 from sts2rl import features
 from sts2rl.actor import run_actor
 from sts2rl.config import TrainConfig
 torch.manual_seed(7979);torch.set_num_interop_threads(1)
 cfg=TrainConfig.from_args(['--config',str(source),'--run-dir',str(dest)])
 cfg.envs_per_actor=a.envs;cfg.actors=1;cfg.actor_threads=2;cfg.actor_device='cpu';cfg.room_log=0
 shutil.copyfile(ref/'course.json',dest/'archetypes_state.json')
 ready=threading.Event();stop=threading.Event();lock=threading.Lock()
 source_rows=collections.Counter();stats=collections.Counter();sizes=collections.Counter();real=features._groups
 def grouped(length,K):
  chosen=None;n=len(length);cost=n*(K+features.N_POOLS);new_cost=cost
  if n>=2 and a.method=='split35':
   order=np.argsort(length,kind='stable');values=length[order];splits=np.flatnonzero(np.diff(values)>0)+1
   if len(splits):
    costs=splits*(values[splits-1]+features.N_POOLS)+(n-splits)*(K+features.N_POOLS);best=costs.argmin();gain=cost-int(costs[best])
    if gain>=24 and gain>=.35*cost:
     j=splits[best];small=np.sort(order[:j]);large=np.sort(order[j:])
     chosen=[(small,max(1,int(length[small].max()))),(large,max(1,int(length[large].max())))];new_cost=int(costs[best])
  with lock:
   sizes[n]+=1;stats['batches']+=1;stats['changed']+=int(chosen is not None);stats['ungrouped_tokens']+=cost;stats['actual_padded_tokens']+=new_cost
  return chosen if chosen is not None else real(length,K)
 features._groups=grouped
 class Sink:
  def put(self,obj,**_):
   kind,rank,body=obj
   if kind=='error':raise RuntimeError(body)
   if kind=='traj':
    assert rank==700 and (body['ragged'].header[:,0]==30).all() and (body['vers']==1784).all()
    with lock:source_rows[int(body['mode'])]+=int(body['len'])
    ready.set()
  def cancel_join_thread(self):pass
 def snap():
  with lock:return time.monotonic(),dict(source_rows),dict(stats),dict(sizes)
 record={}
 def watch():
  if not ready.wait(150):stop.set();return
  if stop.wait(a.warm):return
  v0=snap()
  if stop.wait(a.seconds):return
  v1=snap();record.update(start=v0,end=v1);stop.set()
 timer=threading.Thread(target=watch,daemon=True);timer.start()
 try:run_actor(700,cfg,str(ref/'actor.pt'),Sink(),stop)
 finally:stop.set();timer.join(4)
 assert record
 start,end=record['start'],record['end'];t=end[0]-start[0]
 def delta(i):return {str(k):v-start[i].get(k,0) for k,v in end[i].items()}
 by=delta(1)
 report=dict(variant=a.method,envs=a.envs,actor_threads=2,policy_version=1784,seconds=t,decision_rows=by,
      inferred_batch_sizes=delta(3),grouping=delta(2),generated_sps=sum(by.values())/t,affinity=affinity)
 (dest/'result.json').write_text(json.dumps(report,indent=2)+'\n')
 print(report,flush=True)
if __name__=='__main__':trial()
