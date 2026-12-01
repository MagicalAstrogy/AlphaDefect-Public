"""Restore native state before and after each verified Alberta hook and compare the actual following decisions."""
import hashlib
import json
from pathlib import Path
import time

from compare_actions import here,candidate,reference,Sts2Env,parse,same,save,sha


def check(row,case):
    number=row["version"]
    log=here/f"clones-{number}.log"
    with log.open("wb") as lf,Sts2Env(candidate,log=lf) as env:
        p=env._proc;p.send(row["req"]);obs=parse(p.recv())
        for index in row["actions"][:-1]:
            obs=env.step(index)
        left=env.snapshot(0)
        action=row["actions"][-1]
        initial=env.step(action);assert not initial.stuck and initial.num_actions==case["first"]["legal"]
        right=env.snapshot(1)
        after=[];path=[x["action"] for x in case["following"]]
        for step in path:
            after.append(env.step(step))
        assert after and after[-1].done and not after[-1].stuck
        sig=hashlib.sha256()
        for slot in (0,1,0,1):
            restored=env.restore(slot)
            if slot==0:
                same(obs,restored,sig);restored=env.step(action)
            same(initial,restored,sig)
            for control,step in zip(after,path,strict=True):
                same(control,env.step(step),sig)
    count=sum(l.startswith("[finished-card-error] ") for l in log.read_text(errors="replace").splitlines())
    assert count==3
    return dict(origin=number,pre_objects=left["objects"],post_objects=right["objects"],
                restored=4,following=len(after),observed_recoveries=count,sha256=sig.hexdigest())


if __name__=="__main__":
    rows=[json.loads(l) for l in (reference.run/"stuck.jsonl").open()]
    data=[]
    for v in (36550,38615,38621):
        file=here/f"case-{v}.json"
        while not file.exists():time.sleep(4)
        r=next(x for x in rows if x["version"]==v and x.get("reason")=="引擎判卡住")
        data.append(check(r,json.loads(file.read_bytes())))
    save("clone-continuation",dict(native=sha(candidate),cases=data,restores=sum(c["restored"] for c in data)))
