"""Compare native v30 replies across all ten-archetype combinations and ordinary unmodded runs."""
import argparse
import hashlib
import itertools
import json
import os
import random
import struct
import sys
import time
from pathlib import Path

def verify(name):
    w=Path(__file__).resolve().parent;release=w.parent/"optimized-v2/extracted";game=release/"game-v0.114.0"
    os.environ.update(STS2_DOTNET=str(release/"dotnet/dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),
         STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0,str(game/"python"))
    from sts2env import Sts2Env
    from sts2env.protocol import format_for,parse
    from sts2rl.archetypes import FORESTCRAFT_ID,FORESTCRAFT_ALL_10
    import numpy as np
    dst=w/("verify-"+name);dst.mkdir(exist_ok=True)
    baseline=game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll";candidate=w/name/"publish/Sts2Headless.dll"
    cases=[(FORESTCRAFT_ID,list(g),f"FCVERIFY{i:03d}",96) for i,g in enumerate(itertools.combinations(FORESTCRAFT_ALL_10,4))]
    cases.extend([("DEFECT",[],s,6000) for s in ("BASERESP0","BASERESP1")])
    summaries=[];started=time.monotonic()
    with (dst/"control.log").open("wb") as log1,(dst/"test.log").open("wb") as log2,Sts2Env(baseline,log=log1) as old,Sts2Env(candidate,log=log2) as new:
        for i,(character,arch,seed,limit) in enumerate(cases):
            rng=random.Random(seed);digest=hashlib.sha256()
            req=dict(op="reset",mode="run",character=character,ascension=10,seed=seed,labels=True,snapshots=True,route_summary=True,privileged=True)
            if arch:req["archetypes"]=arch
            actions=[];kinds=set()
            while True:
                for engine in (old,new):engine._proc.send(req)
                left,right=old._proc.recv(),new._proc.recv()
                a=parse(left)
                if left!=right:
                    b=parse(right)
                    fields=[]
                    for field in ("header","tok_ints","tok_feats","tok_priv","cand_ints","cand_feats"):
                        x,y=getattr(a,field),getattr(b,field)
                        if x.shape!=y.shape or not np.array_equal(x,y,equal_nan=True):fields.append(field)
                    diag=dict(seed=seed,arch=arch,actions=actions,decision=int(a.decision),fields=fields,
                              labels_differ=a.labels!=b.labels,extra_differs=a.extra!=b.extra)
                    (dst/"mismatch.json").write_text(json.dumps(diag,indent=2));raise ValueError((seed,len(actions),fields))
                digest.update(struct.pack("<Q",len(left)));digest.update(left);kinds.add(int(a.decision))
                assert not a.stuck and int(a.header[0])==format_for(character)
                if a.done or len(actions)>=limit:break
                action=rng.randrange(a.num_actions);actions.append(action);req=dict(op="step",action=action)
            summaries.append(dict(seed=seed,archetypes=arch,frames=len(actions)+1,signature=digest.hexdigest(),done=bool(a.done),kinds=sorted(kinds)))
            if i%30==29:print("matched",i+1,"cases",sum(v["frames"] for v in summaries),"frames",flush=True)
    assert len(summaries)==212 and all(v["done"] for v in summaries[-2:])
    result=dict(control_dll=hashlib.sha256(baseline.read_bytes()).hexdigest(),candidate_dll=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                cases=len(summaries),archetype_combinations=210,frames=sum(v["frames"] for v in summaries),wall=time.monotonic()-started,scenarios=summaries)
    tmp=dst/"result.next";tmp.write_text(json.dumps(result,indent=2)+"\n");os.replace(tmp,dst/"result.json")
    print("Verified",result["cases"],result["frames"],flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("variant",choices=("candidate","capacity","combined","enumerator"));verify(a.parse_args().variant)
