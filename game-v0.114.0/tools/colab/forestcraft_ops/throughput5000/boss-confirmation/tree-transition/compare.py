"""Compare a closed combat hand with the next native boss and with contemporaneous live faults."""
from collections import Counter
import hashlib
import json
import re
import sys
from probe import here, t, game, native, release, run, read, save, sha, observed, Sts2Env, parse

candidate=here/"candidate/Sts2Headless.dll"


def reproduce(dll, rows, label):
    result=[]
    log=here/(label+"-controls.log")
    with log.open("w") as stream, Sts2Env(dll,log=stream) as env:
        for case in rows:
            req=case["req"]; actions=case["actions"]
            env._proc.send(req);raw=env._proc.recv();o=parse(raw)
            digest=hashlib.sha256();idx=0
            while idx<len(actions) and not o.done and not o.stuck and 0<=actions[idx]<o.num_actions:
                # Header 12 counts wins in the process across resets.
                digest.update(raw[:48]);digest.update(raw[52:])
                env._proc.send(dict(op="step",action=actions[idx]));raw=env._proc.recv();o=parse(raw);idx+=1
            result.append(dict(version=case.get("version"),seed=req.get("seed",req.get("spec",{}).get("seed")),n=idx,
                               expected=len(actions),prefix=digest.hexdigest(),hp=o.hp,stage=int(o.header[23]),
                               stuck=o.stuck,done=o.done,decisions=o.num_actions))
    errors=[json.loads(l.partition("] ")[2]) for l in log.open() if l.startswith("[stuck-detail]")]
    by_seed={}
    for e in errors:
        req=json.loads(e["reset"]); seed=req.get("seed",req.get("spec",{}).get("seed"))
        by_seed[seed]=(e.get("error") or e["context"]).splitlines()[:8]
    for row in result:
        row["error"]=by_seed.get(row["seed"]) if row["stuck"] else None
    save(here/(label+"-controls.json"),result)
    return result


def main():
    endpoint=read(t/"pair-practice/endpoint.json")["version"]
    rows=[q for l in (run/"stuck.jsonl").open() if 23350<=(q:=json.loads(l)).get("version",0)<=endpoint]
    assert len(rows)>=37
    all_results=[]
    for dll,label in ((native,"source"),(candidate,"candidate")):
        p=here/(label+"-controls.json")
        all_results.append(read(p) if p.exists() else reproduce(dll,rows,label))
    old,new=all_results
    assert len(old)==len(new)==len(rows) and all((a["version"],a["seed"])==(b["version"],b["seed"]) for a,b in zip(old,new))
    def normalized(row):
        if not row["error"]:
            return row
        first,*stack=row["error"]
        # The native exception string embeds this process's managed card-object hash.
        first=re.sub(r"(Key: CARD\.SHADOWVERSEBYDMOD_CARD_ALBERTA_THE_AUTUMNBLADE) \(\d+\)$",r"\1",first)
        return dict(row,error=[first,*stack])
    changes=[(a,b) for a,b in zip(old,new) if normalized(a)!=normalized(b)]
    save(here/"control-comparison.json",dict(source=sha(native),candidate=sha(candidate),controls=len(old),
         reproduced=sum(a["stuck"] and a["expected"]==a["n"] for a in old),actions=sum(a["n"] for a in old),
         differences=changes,origin_signatures=dict(Counter(next((s.strip() for s in (a["error"] or []) if "Power." in s or "Power+" in s),"other") for a in old))))


if __name__=="__main__":main()
