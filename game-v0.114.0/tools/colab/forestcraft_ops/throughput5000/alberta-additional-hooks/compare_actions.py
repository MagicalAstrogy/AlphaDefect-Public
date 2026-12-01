"""Compare complete observable frames against the shipped game's interactive execution path."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
t=here.parent
diag=t/"native-incidents-late/active-combat-fault"
sys.path.insert(0,str(diag))
import trace as reference
import numpy as np
from sts2env import Sts2Env
from sts2env.protocol import ActionKind,parse

panel=t/"boss-panel-parity"
parent=panel/"published/Sts2Headless.dll"
candidate=here/"published/Sts2Headless.dll"
out=reference.run/"performance_5000"/here.name
reference.dll=here/"reference-published/Sts2Headless.dll"


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def save(name,value):
    for directory in (here,out):
        directory.mkdir(exist_ok=True,parents=True)
        tmp=directory/(name+".tmp");tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")
        os.replace(tmp,directory/(name+".json"))


def metadata(obs):
    extra=dict(obs.extra or {})
    if "snapshot" in extra:extra["snapshot"]=json.loads(extra["snapshot"])
    if "act_start" in extra:
        event=extra["act_start"]=dict(extra["act_start"])
        for k in ("Player","History","Events"):
            if isinstance(event.get(k),str):event[k]=json.loads(event[k])
    return extra


def same(left,right,digest):
    for k in ("header","tok_ints","tok_feats","tok_priv","cand_ints","cand_feats"):
        a,b=getattr(left,k),getattr(right,k)
        np.testing.assert_array_equal(a,b,err_msg=k)
        digest.update(a.tobytes())
    assert left.labels==right.labels and metadata(left)==metadata(right)
    digest.update(json.dumps(metadata(left),sort_keys=True,separators=(",",":")).encode())


def compare(row,negative):
    digest=hashlib.sha256()
    prefix=hashlib.sha256()
    version=row["version"];length=len(row["actions"])
    transcript=[]
    with contextlib.ExitStack() as stack:
        logs=[here/f"{version}-{kind}.log" for kind in ("reference","candidate")]
        paths=(parent if negative else reference.dll,candidate)
        procs=[stack.enter_context(Sts2Env(file,log=stack.enter_context(log.open("wb"))))._proc for file,log in zip(paths,logs)]
        for handle in procs:handle.send(row["req"])
        l,r=[parse(h.recv()) for h in procs]
        for i,action in enumerate(row["actions"]):
            same(l,r,prefix)
            assert not l.stuck and not l.done and 0<=action<l.num_actions
            req=dict(op="step",action=action)
            procs[0].send(dict(req,fault_reference="retail") if i+1==length and not negative else req)
            procs[1].send(req)
            l,r=[parse(h.recv()) for h in procs]
        same(l,r,digest)
        assert l.stuck==negative
        first=dict(legal=l.num_actions,kinds=sorted(set(map(int,l.cand_ints[:,0]))),hp=int(l.hp),floor=int(l.floor))
        for _ in range(80):
            if l.done or l.stuck:break
            assert l.num_actions>0
            ends=np.flatnonzero(l.cand_ints[:,0]==ActionKind.END_TURN)
            a=int(ends[0]) if len(ends) else 0
            for h in procs:h.send(dict(op="step",action=a))
            l,r=[parse(h.recv()) for h in procs]
            same(l,r,digest)
            transcript.append(dict(action=a,hp=int(l.hp),floor=int(l.floor),legal=l.num_actions,done=l.done,stuck=l.stuck))
        if not negative:assert l.done and not l.stuck
    old,new=[p.read_text(errors="replace") for p in logs]
    markers=[line for line in new.splitlines() if line.startswith("[finished-card-error]")]
    if negative:
        assert not markers and "No valid followup state" in old and "No valid followup state" in new
        witness=None
    else:
        assert len(markers)==1
        [witness]=[json.loads(l.partition(" ")[2]) for l in old.splitlines() if l.startswith("[fault-reference] ")]
        assert witness["ended"]==witness["began"]==1 and witness["queued"] is None
        assert witness["queueTask"]=="RanToCompletion" and len(witness["errors"])==2 and all(e["kind"] for e in witness["errors"])
    return dict(version=version,mode=row["mode"] if "mode" in row else row["kind"],original_steps=length,
                prefix_sha=prefix.hexdigest(),first=first,following=transcript,post_sha=digest.hexdigest(),
                terminal=dict(stuck=l.stuck,done=l.done,victory=l.victory,floor=int(l.floor),hp=int(l.hp)),stock=witness)


def main():
    rows=[json.loads(l) for l in (reference.run/"stuck.jsonl").open()]
    for version in (38615,38621,37032,36550,36576,36631,36689,37036):
        key=f"case-{version}"
        if (here/(key+".json")).is_file():continue
        row=next(r for r in rows if r["version"]==version and r.get("reason")=="引擎判卡住")
        value=compare(row,version==37036)
        save(key,value)
        print(key,value["first"]["legal"],len(value["following"]),value["terminal"],flush=True)
    cases=[json.loads((here/f"case-{v}.json").read_bytes()) for v in (37032,36550,36576,36631,36689,38615,38621,37036)]
    save("comparison",dict(native=sha(candidate),parent=sha(parent),interactive_reference=sha(reference.dll),
         shipped_game=sha(Path.home()/".local/share/sls2/game/v0.114.0/sts2.dll"),
         pre_fault_frames=sum(c["original_steps"] for c in cases),after_fault_frames=sum(1+len(c["following"]) for c in cases),
         candidates=[c["first"]["legal"] for c in cases],cases=cases))


if __name__=="__main__":main()
