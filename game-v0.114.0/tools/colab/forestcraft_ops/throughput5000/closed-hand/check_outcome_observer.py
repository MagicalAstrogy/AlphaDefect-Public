"""Verify the before/after learner observers on the same complete recorded actor packets."""
from collections import deque
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import numpy as np
from outcome_receipts import here,t,run,read,record,sha,columns,episode_outcome

proof=read(here/"outcome-observer.json")
image=Path(read(here/"g4-release.json")["directory"])/"extracted/game-v0.114.0"
sys.path.insert(0,str(image/"python"))
from sts2rl.bridge import decode,encode
packets=[]
folder=t/"forest-training-mix/step-size/train"
for item in read(folder/"cohort.json")["files"]:
    raw=(folder/item["file"]).read_bytes()
    h,n=struct.unpack_from("<QQ",raw,4)
    msg=decode(raw[20:20+h],raw[20+h:])
    if not msg[2].get("segment"):
        packets.append(msg)
    if sum(x[2]["mode"]==1 for x in packets)>=5:break
assert sum(x[2]["mode"]==1 for x in packets)==5
sums=sum(x[2]["len"] for x in packets)
before=[encode(p) for p in packets]
def exercise(script, stage, offset, broken=False):
    imp=importlib.util.spec_from_file_location("observer",script)
    mod=importlib.util.module_from_spec(imp);imp.loader.exec_module(mod)
    class Feeder:
        def __init__(self):self.items=deque(packets)
        def get(self):return self.items.popleft()
    def batches(data,perm):
        for block in np.array_split(perm,3):yield block,None
    def publish(*args,**kw):return "weights"
    train=SimpleNamespace(Feeder=Feeder,macro_defer=lambda *x:None,minibatches=batches,publish=publish)
    def step():
        nonlocal train
        q=train.Feeder();trajs=[q.get()[2] for _ in packets];N=total_steps=sums
        use=np.arange(N);version=offset-1;epochs_done=3;stats={"nan_skipped":0}
        runs=[r for r in trajs if r["mode"]==1];mids=[]
        if broken:runs=[{}]
        seen=[]
        for index,_ in train.minibatches(None,use):
            seen.extend(index.tolist())
        assert seen==use.tolist()
        version+=1
        assert train.publish(None,None,version)=="weights"
    train.main=step
    with tempfile.TemporaryDirectory(dir=here) as d:
        target=Path(d)/stage;target.mkdir()
        (target/"learner-switch.json").write_text('{"version":0}')
        mod.install(train,target);step()
        assert not (target/"audit-errors.jsonl").exists()
        return json.loads((target/"ppo-ranks.jsonl").read_bytes())

old=run/"native_updates"/"native-afdc835ff9ca"/"ppo-audit.py";new=here/"outcome-ppo-audit.py"
assert sha(old)==proof["parent"] and sha(new)==proof["candidate"]
a=exercise(old,proof["stage"],1)
b=exercise(new,proof["stage"],1)
events=b.pop("run_outcomes");assert a==b and a["rows"]==sums
assert events==[episode_outcome(t,r) for _,r,t in packets if t["mode"]==1]
outside=exercise(new,proof["stage"],1201);assert outside==exercise(old,proof["stage"],1201)
wrong=exercise(new,"another-native",1);assert wrong==a
bad=exercise(new,proof["stage"],1,True);assert bad.pop("outcome_error").startswith("KeyError") and bad==a
assert all(encode(p)==expected for p,expected in zip(packets,before))
record("outcome-observer-checked",dict(source=sha(old),candidate=sha(new),packets=len(packets),terminal_runs=len(events),
       minibatch_rows=sums,identical_rows_and_rank_receipts=True,serialized_packets_unchanged=True,
       disabled_after_limit=True,disabled_other_stage=True,optional_error_isolated=True))
