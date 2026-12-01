"""Repeatedly restore episode checkpoints inside real sampled v30 runs and combat choices."""
import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

w=Path(__file__).resolve().parent
release=w.parent/'optimized-v2/extracted';game=release/'game-v0.114.0'
os.environ.update(STS2_DOTNET=str(release/'dotnet/dotnet'),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),
                  STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(game/'python'))
from sts2env import Sts2Env
from sts2env.protocol import parse
def sha(data):return hashlib.sha256(data).hexdigest()
def run(variant):
 default=game/'engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
 dll=default if variant=='deployed' else w/variant/'publish/Sts2Headless.dll'
 target=w/('clone-actor-'+variant);target.mkdir(exist_ok=True);receipts=[]
 for slot in (0,3):
  wanted={1:[15,100,240],2:[1],3:[1],5:[1],6:[1],11:[1]}
  with gzip.open(w/f'actor-fixtures/slot-{slot}.jsonl.gz','rt') as tape:
   requests=[json.loads(line) for line in tape]
  with (target/f'slot-{slot}.log').open('wb') as log,Sts2Env(dll,log=log) as env:
   def exchange(req):
    env._proc.send(req);return env._proc.recv()
   for idx,(req,digest,size) in enumerate(requests):
    raw=exchange(req);assert len(raw)==size and sha(raw)==digest,(slot,idx,'original',req['op'])
    obs=parse(raw);decision=int(obs.decision);plan=wanted.get(decision)
    if not plan or idx<plan[0] or obs.done or obs.stuck or obs.num_actions<2:continue
    branch=requests[idx+1:idx+6]
    if len(branch)!=5 or any(r['op']!='step' for r,_,_ in branch):continue
    plan.pop(0);snap=env.snapshot(0)
    for attempt in range(2):
     for delta,(action,expected,length) in enumerate(branch):
      actual=exchange(action)
      assert len(actual)==length and sha(actual)==expected,(slot,idx,delta,'branch',attempt)
     restored=exchange(dict(op='restore',slot=0));o=parse(restored)
     assert not o.stuck and int(o.decision)==decision and o.num_actions==obs.num_actions,(slot,idx,'restored decision')
     if sha(restored)!=digest:
      # The server only attaches transition metadata to the first emitted map/reward frame.
      # Compare the native observation arrays and labels separately, then verify every next wire reply.
      import numpy as np
      assert o.labels==obs.labels
      for field in ('header','tok_ints','tok_feats','tok_priv','cand_ints','cand_feats'):
       assert np.array_equal(getattr(o,field),getattr(obs,field),equal_nan=True),(slot,idx,'restored fields',field)
    env.drop(0)
    receipts.append(dict(slot=slot,offset=idx,decision=decision,objects=snap['objects'],actions=5,repeats=2,root_wire_equal=sha(restored)==digest))
    print(variant,slot,idx,decision,snap['objects'],flush=True)
 assert len(receipts)>=6 and any(v['decision']==2 for v in receipts)
 (target/'result.json').write_text(json.dumps(dict(binary=sha(dll.read_bytes()),cases=receipts),indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1])
