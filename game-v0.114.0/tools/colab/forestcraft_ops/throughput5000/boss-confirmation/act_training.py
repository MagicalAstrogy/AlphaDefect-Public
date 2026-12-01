"""Measure true run endings obtained by starting the current actor at an authentic Act 3 entry."""
import gzip
import json
import os
from pathlib import Path
import sys
import threading
import time

from pair_bank import here,t,lab,base,read,save,sha,release,image,game,dll
out=base.reports/"act-training-starts"
out.mkdir(exist_ok=True)
work=here/"act-training"
work.mkdir(exist_ok=True)
os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_DLL=str(dll),STS2_GAME_DIR=str(game/"game/v0.114.0"),
                  STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                  DOTNET_TieredPGO="1",DOTNET_EnableWriteXorExecute="0",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
sys.path.insert(0,str(game/"python"))


def main():
    import numpy as np
    import torch
    from sts2rl import evaluator
    from sts2rl.archetypes import snapshot_archetypes
    from sts2rl.config import TrainConfig
    from sts2rl.features import collate_ragged
    from sts2rl.model import PolicyValueNet,load_state
    from sts2env import Sts2Env
    from sts2env.protocol import parse
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    held=read(base.reports/"solver-practice-chains/split.json")
    cohort=read(base.reports/"solver-practice-chains/cohort.json")
    original={r["seed"]:r for l in (lab/"runs_s0.jsonl").open() if (r:=json.loads(l))["seed"] in held["training"]}
    assert len(original)==len(held["training"]) and not set(original)&set(held["reserved"])
    cfg=TrainConfig.from_args(["--config",str(image/release["config_member"])])
    meta=read(lab/"policy.json")
    design=dict(version=meta["version"],checkpoint=meta["parent"],source_ema=meta["policy"],native=release["native"],
                source_cohort=cohort["sha256"],split_sha=sha(base.reports/"solver-practice-chains/split.json"),
                training_ids=sorted(original),excluded_count=len(held["reserved"]),ascension=10,archetypes=cfg.active_archetypes,
                source="Use every training-partition world, including unresolved boss pairs. Reproduce each observed boss snapshot with its generating EMA to validate the complete ActStart history.",
                arms=["floor-one","act-three"],rng_base=173621,futures_per_source=2,
                experiment="On the same new future seeds, compare full first-floor resets with native Act 3 resets from real, strong-policy decks. Sample the frozen raw actor and its usual exploration. Count true wins and decisions separately for these two starting distributions.")
    assert sha(dll)==design["native"]
    if (out/"design.json").exists():assert read(out/"design.json")==design
    else:save(out/"design.json",design)
    caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight)
    def request(seed,ast=None,training=False):
        q=dict(mode="run",character=cfg.character,seed=seed,ascension=10,archetypes=design["archetypes"],snapshots=True,
               route_summary=cfg.route_summary,privileged=training,**cfg.cut_flags(evaluating=not training))
        if ast:q["act_start"]=ast
        if cfg.manual_gold_start is not None and meta["version"]>=cfg.manual_gold_start+cfg.manual_gold_span:q["auto_gold"]=False
        return q
    archive=base.run/"solver/act-training-starts.json.gz"
    net=PolicyValueNet(cfg.model).eval()
    if not (out/"captured.json").exists():
        ck=torch.load(lab/"ema.pt",mmap=True,weights_only=False,map_location="cpu");load_state(net,ck["state"]);del ck
        vector=evaluator.VecEnv;seeds={};starts={};checked=set()
        class Capture(vector):
            def send(self,i,req):
                if req.get("op")=="reset":seeds[i]=req["seed"]
                return super().send(i,req)
            def recv_ready(self,timeout=None):
                replies=super().recv_ready(timeout)
                for i,o in replies:
                    ast=(getattr(o,"extra",None) or {}).get("act_start")
                    if ast and ast["Act"] in (1,2):
                        assert set(snapshot_archetypes(ast["Player"]))==set(design["archetypes"])
                        starts.setdefault(seeds[i],{})[str(ast["Act"])]=ast
                return replies
        def commit(row):
            k=row["seed"]
            assert k not in checked and row["boss3"]["snap"]==original[k]["boss3"]["snap"]
            assert all(row["boss3"][f]==original[k]["boss3"][f] for f in ("encounter","next_encounter"))
            assert set(starts[k])=={"1","2"}
            checked.add(k)
        evaluator.VecEnv=Capture
        try:
            tasks=iter((request(k),evaluator.MODE_RUN,"run") for k in sorted(original))
            with torch.inference_mode():
                evaluator.play(net,"cpu",lambda:next(tasks,None),1,threading.Event(),caps=caps,version=meta["version"],on_result=commit,
                               time_cap=cfg.eval_time_cap,policy=dict(merge=True,boss3_snap=True))
        finally:evaluator.VecEnv=vector
        assert set(original)==checked==set(starts)
        with Sts2Env(dll) as env:
            for k in sorted(starts):
                for stage,ast in starts[k].items():
                    env._proc.send(dict(op="reset",**request("FOREST-ACT-VERIFY-"+k,ast=ast,training=True)))
                    o=parse(env._proc.recv());assert not o.stuck and o.act==int(stage)
                    restored=json.loads(env.player()["snapshot"])["archetype_run_data"]
                    assert restored==json.loads(ast["Player"])["archetype_run_data"] and restored["ResolvedPoolChecksum"]
        tmp=archive.with_suffix(".building")
        tmp.write_bytes(gzip.compress(json.dumps(starts,separators=(",",":")).encode(),mtime=0));tmp.replace(archive)
        save(out/"captured.json",dict(worlds=len(starts),pairs=len(checked),native_act_restores=2*len(starts),
                                      sha256=sha(archive),archive=archive.name,at=time.time()))
    assert sha(archive)==read(out/"captured.json")["sha256"]
    starts=json.loads(gzip.decompress(archive.read_bytes()))
    assert set(starts)==set(design["training_ids"])
    ck=torch.load(lab/"parent.pt",mmap=True,weights_only=False,map_location="cpu")
    assert ck["version"]==meta["version"] and sha(lab/"parent.pt")==meta["parent"]
    load_state(net,ck["state"]);del ck
    class Count:
        def __init__(self):self.steps=0
        def from_ragged(self,rg,device):
            self.steps+=len(rg.header)
            return net(collate_ragged(rg).to(device))
    results=out/"runs.jsonl"
    completed={(r["source"],r["future"],r["arm"]) for l in results.open() if (r:=json.loads(l))} if results.exists() else set()
    number=0
    for k in sorted(starts):
        for rep in range(design["futures_per_source"]):
            number+=1;seed=f"FOREST-ACT-PRACTICE-{k}-{rep}"
            for arm in design["arms"][::1 if number%2 else -1]:
                if (k,rep,arm) in completed:continue
                counter=Count();ast=starts[k]["2"] if arm=="act-three" else None
                one=iter([(request(seed,ast=ast,training=True),evaluator.MODE_RUN,"run")])
                with torch.inference_mode():
                    row,=evaluator.play(counter,"cpu",lambda:next(one,None),1,threading.Event(),caps=caps,version=meta["version"],
                                        time_cap=cfg.eval_time_cap,policy=dict(temp=1.,explore=cfg.explore_probs,seed=design["rng_base"]+number))
                assert row["seed"]==seed and row["archetypes"]==design["archetypes"] and counter.steps>0
                info=dict(source=k,future=rep,seed=seed,arm=arm,decisions=counter.steps,finished=row["finished"],win=row["win"],
                          stuck=row["stuck"],floor=row["floor"],act=row["act"],bosses=sum(x["room"]=="Boss" and x["act"]==2 for x in row["combats"]))
                with results.open("a") as f:f.write(json.dumps(info)+"\n")
        if number%24==0:print("Completed",number,"paired future seeds",flush=True)
    data=[json.loads(l) for l in results.open()]
    arms={a:{(r["source"],r["future"]):r for r in data if r["arm"]==a} for a in design["arms"]}
    left,right=arms.values()
    assert left.keys()==right.keys() and len(left)==number and len(data)==2*number
    summary={}
    for key,records in arms.items():
        rows=list(records.values());steps=sum(r["decisions"] for r in rows);wins=sum(r["win"] for r in rows)
        summary[key]=dict(runs=len(rows),finished=sum(r["finished"] for r in rows),stuck=sum(r["stuck"] for r in rows),wins=wins,
                          decisions=steps,wins_per_10000_steps=10000*wins/steps,boss1=sum(r["bosses"]>=1 for r in rows),boss2=sum(r["bosses"]>=2 for r in rows))
    differences=np.array([np.mean([int(right[(k,rep)]["win"])-int(left[(k,rep)]["win"]) for rep in (0,1)]) for k in sorted(starts)])
    boot=np.random.default_rng(78317).choice(differences,(5000,len(differences))).mean(axis=1)
    save(out/"result.json",dict(arms=summary,source_worlds=len(starts),paired_win_frequency_change=float(differences.mean()),
                                source_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),episodes_sha=sha(results),design_sha=sha(out/"design.json"),at=time.time()))


if __name__=="__main__":main()
