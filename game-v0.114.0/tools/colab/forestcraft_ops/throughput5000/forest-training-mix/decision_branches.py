"""Test whether native branches improve an uncertain boss decision on unseen random futures."""
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

work=Path(__file__).resolve().parent
sys.path.insert(0,str(work.parent/"glade-lesson"))
from quality_probe import (TrainConfig, PolicyValueNet, load_state, read, release, run, sha, torch, w)
from build_roles import save
import numpy as np
from sts2env import Sts2Env
from sts2rl.actor import MODE_RUN
from sts2rl.features import Ragged,collate_ragged
from sts2rl.greedy import equivalence_classes

out=run/"performance_5000/learning-diagnostics"


def rows(p):
    return [json.loads(v) for v in p.read_text().splitlines()] if p.exists() else []


def entry_keys(obs):
    return [(int(row[0]),int(row[3]),obs.labels[i]) for i,row in enumerate(obs.cand_ints)]


def frame(obs):
    h=hashlib.sha256()
    for a in (obs.header,obs.tok_ints,obs.tok_feats,obs.tok_priv,obs.cand_ints,obs.cand_feats):
        h.update(a.tobytes())
    h.update(json.dumps(obs.labels).encode())
    return h.hexdigest()


def ranking(net,obs):
    data=Ragged.from_obs([obs],np.array([MODE_RUN]))
    logits,_=net(collate_ragged(data).to("cpu"))
    probs=torch.softmax(logits[0,:obs.num_actions].float(),-1).numpy()
    groups=collections.Counter()
    for key,prob in zip(equivalence_classes(obs),probs):
        groups[key]+=float(prob)
    return sorted(groups.items(), key=lambda kv:(-kv[1],kv[0]))


def finish(env,net,obs):
    stage2=bool(obs.header[23])
    for j in range(1201):
        if obs.done or obs.stuck or obs.num_actions==0:
            return dict(win=bool(obs.done and obs.victory and not obs.stuck),finished=bool(obs.done and not obs.stuck),
                        stage2=stage2,stuck=obs.stuck,actions=j)
        chosen=ranking(net,obs)[0][0] if obs.num_actions>1 else 0
        obs=env.step(chosen)
        stage2|=bool(obs.header[23])
    return dict(win=False,finished=False,stage2=stage2,stuck=False,actions=1200)


def compare(env,net,req,tag):
    obs=env.reset_combat(req)
    actions=[]
    for _ in range(18):
        if obs.done or obs.stuck or not obs.num_actions:
            return dict(tag=tag,eligible=False,reason="terminal before eligible decision")
        options=ranking(net,obs)
        if obs.in_combat and len(options)>=2 and options[0][1]<=.90 and options[1][1]>=.05:
            break
        action=options[0][0]
        actions.append(action);obs=env.step(action)
    else:return dict(tag=tag,eligible=False,reason="no eligible decision in prefix")
    digest=frame(obs);keys=entry_keys(obs);choices=options[:2]
    captured=env.snapshot(0);assert captured["objects"]>0 and frame(env.restore(0))==digest
    def pair(seed):
        outcomes=[]
        for action,_ in choices:
            root=env.restore(0,reseed=seed)
            if entry_keys(root)!=keys:
                return None
            if seed is None:
                assert frame(root)==digest
            outcomes.append(finish(env,net,env.step(action)))
        assert frame(env.restore(0))==digest
        return outcomes
    # No outcome on the native held-out future is consulted when choosing the action.
    selection=[pair(7169300+23*tag+j) for j in range(4)]
    if any(v is None or not all(r["finished"] for r in v) for v in selection):
        return dict(tag=tag,eligible=False,reason="branch changed legal actions or did not finish",prefix=actions)
    scores=[sum(v[j]["win"] for v in selection) for j in range(2)]
    selected=int(scores[1]>scores[0])
    native=pair(None)
    validation=[pair(9671000+19*tag+j) for j in range(2)]
    return dict(tag=tag,eligible=True,prefix=actions,root=digest,snapshot_objects=captured["objects"],
                labels=[keys[a] for a,_ in choices],probabilities=[v for _,v in choices],selected=selected,
                selection_wins=scores,native=native,validation=validation)


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    cfg=TrainConfig.from_args(["--config",str(run/"config.json")])
    prior=read(w/"before-exam-design.json")
    ck=w/"before-checkpoint.pt";assert sha(ck)==prior["checkpoint_sha256"]
    b=torch.load(ck,mmap=True,map_location="cpu",weights_only=False);assert b["version"]==prior["version"]
    net=PolicyValueNet(cfg.model).eval()
    load_state(net,{k:b["ema"].get(k,v).to(v.dtype) for k,v in b["state"].items()});del b
    archive=[r for r in rows(out/"late-fights-runs.jsonl") if "boss3" in r]
    assert len(archive)==17
    result=out/"boss-branch-results.jsonl";seen={r["tag"] for r in rows(result)}
    save(out/"boss-branch-design.json",dict(model=prior["checkpoint_sha256"],version=prior["version"],native=release["native"],
         roots=17,max_prefix=18,selection_futures=4,validation_futures=2,check_original_future=True,
         rule="First combat choice with top class <=0.90 and runner-up >=0.05. Select runner-up only with strictly more native wins on the four preparation futures.",
         diagnostic_only=True,time=time.time()))
    with torch.inference_mode():
        for item in archive:
            tag=item["tag"]*3+2
            if tag in seen:continue
            boss=item["boss3"]
            req=dict(character=cfg.character,ascension=10,seed=f"FOREST-DIAG-FIGHT-{tag:03d}",act=2,
                     room="Boss",encounter=boss["encounter"],next_encounter=boss["next_encounter"],
                     player_snapshot=boss["snap"],archetypes=prior["archetypes"])
            log=work/"decision-modes"/("branch-"+str(tag)+".log")
            with log.open("wb") as f,Sts2Env(Path(os.environ["STS2_DLL"]),labels=True,log=f) as env:
                rec=compare(env,net,req,tag)
            with result.open("a") as f:f.write(json.dumps(rec)+"\n")
            print(tag,rec["eligible"],rec.get("selection_wins"),flush=True)
    all_rows=rows(result)
    assert {r["tag"] for r in all_rows}=={r["tag"]*3+2 for r in archive}
    eligible=[r for r in all_rows if r["eligible"]]
    summary={}
    for name in ("native","validation"):
        comparisons=collections.Counter();incomplete=0
        for rec in eligible:
            for trial in ([rec["native"]] if name=="native" else rec["validation"]):
                if trial is None or not all(z["finished"] for z in trial):
                    incomplete+=1;continue
                left,right=trial[0]["win"],trial[rec["selected"]]["win"]
                comparisons[str(int(left))+"->"+str(int(right))]+=1
        summary[name]=dict(pairs=dict(comparisons),incomplete=incomplete)
    save(out/"boss-branch-summary.json",dict(roots=17,eligible=len(eligible),changed=sum(r["selected"] for r in eligible),
         results=summary,checkpoint=prior["checkpoint_sha256"],time=time.time()))


if __name__=="__main__":
    main()
