"""Collect training-only examples of the actual final two bosses in fresh A10 runs."""
import collections
import fcntl
import errno
import gzip
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import threading
import time

import practice_intake as base

here=Path(__file__).resolve().parent
t=here.parent
lab=here/"pair-bank"
lab.mkdir(exist_ok=True)
out=base.reports/"solver-practice-chains"
out.mkdir(exist_ok=True)
read,save,sha=base.read,base.save,base.sha
release=read(t/"macro-cuts/g4-release.json")
image=Path(release["directory"])/"extracted"
game=image/"game-v0.114.0"
dll=game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"


def setup():
    import torch
    receipt=lab/"policy.json"
    policy=lab/"ema.pt"
    if not receipt.exists():
        pinned=lab/"source.json"
        if not pinned.exists():
            source=(base.run.parent/".forestcraft_recovery/current").resolve()
            meta=read(source/"recovery.json")
            save(pinned,dict(version=meta["version"],runtime_release=meta["runtime_release"],sha256=meta["sha256"],source=str(source)))
        meta=read(pinned)
        source=Path(meta["source"])
        assert meta["runtime_release"]==release["bundle"] and meta["version"]>=20000
        link=lab/"parent.pt"
        if not link.exists():
            origin=source/"forestcraft/latest.pt"
            try:
                os.link(origin,link)
            except OSError as exc:
                if exc.errno!=errno.EXDEV:
                    raise
                tmp=link.with_suffix(".copying")
                with origin.open("rb") as src,tmp.open("wb") as dst:shutil.copyfileobj(src,dst,4<<20)
                assert sha(tmp)==meta["sha256"]
                tmp.replace(link)
        assert sha(link)==meta["sha256"]
        ck=torch.load(link,map_location="cpu",weights_only=False,mmap=True)
        assert ck["version"]==meta["version"] and len(ck["ema"])==162
        if not policy.exists():
            tmp=policy.with_suffix(".pending")
            state={k:ck["ema"].get(k,v).to(v.dtype) for k,v in ck["state"].items()}
            torch.save({"state":state,"version":ck["version"]},tmp)
            tmp.replace(policy)
        save(receipt,dict(version=ck["version"],steps=ck["total_steps"],parent=meta["sha256"],policy=sha(policy),
                          archive=meta["runtime_release"],weights="ema"))
        del ck
    spec=read(receipt)
    assert sha(policy)==spec["policy"] and sha(dll)==release["native"]
    cfg=read(image/release["config_member"])
    assert cfg["rolling_archetypes"] and cfg["nostalgic_cards"] and cfg["full_card_pool"]
    plan=dict(policy=spec,native=release["native"],archetypes=cfg["active_archetypes"],target_roots=64,max_source_runs=240,
              source_prefix=f'FOREST-TRAIN-CHAIN-{spec["version"]}-',ascension=10,selection="Take consecutive training worlds that reach their first Act 3 boss. Keep that run's actual pair and player snapshot regardless of success. All source seeds are new training worlds.",
              split="Reserve every fourth root in fixed hash order within each ordered pair before attempting any fight. Use these reserved roots only with independent new encounter seeds.")
    if (out/"source-design.json").exists():assert read(out/"source-design.json")==plan
    else:save(out/"source-design.json",plan)
    return plan


def collect():
    import torch
    spec=setup()
    os.environ.update(STS2_DLL=str(dll),STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),
                      STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                      DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1")
    sys.path.insert(0,str(game/"python"))
    from sts2rl.config import TrainConfig
    from sts2rl.evaluator import MODE_RUN,play
    from sts2rl.model import PolicyValueNet,load_state
    cfg=TrainConfig.from_args(["--config",str(image/release["config_member"])])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    net=PolicyValueNet(cfg.model).eval()
    blob=torch.load(lab/"ema.pt",mmap=True,map_location="cpu",weights_only=False)
    assert blob["version"]==spec["policy"]["version"]
    load_state(net,blob["state"]);del blob
    path=lab/"runs_s0.jsonl"
    if path.exists():
        with path.open("rb+") as f:
            data=f.read();end=data.rfind(b"\n")+1
            if end<len(data):f.truncate(end)
    prior={q["tag"]:q for q in map(json.loads,path.read_text().splitlines())} if path.exists() else {}
    tags=iter(i for i in range(spec["max_source_runs"]) if i not in prior)
    def task():
        if sum("boss3" in r for r in prior.values())>=spec["target_roots"]:return None
        i=next(tags,None)
        if i is None:return None
        req=dict(mode="run",character=cfg.character,ascension=10,seed=spec["source_prefix"]+f"{i:03d}",tag=i,
                 archetypes=spec["archetypes"],snapshots=True,route_summary=cfg.route_summary,privileged=False,**cfg.cut_flags(evaluating=True))
        return req,MODE_RUN,"run"
    def receive(row):
        record={k:row[k] for k in ("tag","seed","win","stuck","finished","archetypes","floor")}
        assert record["tag"] not in prior and record["archetypes"]==spec["archetypes"]
        if "boss3" in row:
            start=row["boss3"];pool=json.loads(start["snap"])["archetype_run_data"]
            assert start["next_encounter"] and start["encounter"] and pool["FullCardPoolEnabled"] and pool["NostalgicCardsEnabled"]
            assert pool["ResolvedPoolChecksum"] and set(pool["ResolvedActiveArchetypeIds"])==set(spec["archetypes"])
            record["boss3"]=start
        with path.open("a") as f:f.write(json.dumps(record,ensure_ascii=False)+"\n")
        prior[record["tag"]]=record
    with torch.inference_mode():
        play(net,"cpu",task,1,threading.Event(),caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight),
             time_cap=cfg.eval_time_cap,version=spec["policy"]["version"],on_result=receive,policy={"merge":True,"boss3_snap":True})
    # Check the original pair against the stock specialist-problem exporter.
    official=lab/"pairs.jsonl"
    builder=base.root/"tools/specialist_problems.py"
    subprocess.run([sys.executable,"-I",str(builder),str(lab),"--out",str(official)],check=True,timeout=45)
    exports=[json.loads(l) for l in official.read_text().splitlines()]
    assert len(exports)==spec["target_roots"]==len({x["snap"] for x in exports})
    byseed={r["seed"]:r for r in prior.values()}
    tickets=[]
    for item in exports:
        key=item["id"];root=byseed[key]["boss3"]
        assert item["encounter"]==root["encounter"] and item["next"]==root["next_encounter"] and item["snap"]==root["snap"]
        tickets.append(dict(id=key,label={k:root[k] for k in ("hp","max_hp","deck")},spec=dict(character=cfg.character,
            ascension=10,act=2,room="Boss",encounter=item["encounter"],next_encounter=item["next"],player_snapshot=item["snap"],
            archetypes=spec["archetypes"],seed="V"+key)))
    dest=base.run/"solver/act3-chain-training-tickets.json.gz"
    data=gzip.compress(json.dumps(tickets,ensure_ascii=False,separators=(",",":")).encode(),mtime=0)
    temp=dest.with_suffix(".pending");temp.write_bytes(data);temp.replace(dest)
    source=dict(archive=dest.name,sha256=sha(dest),tickets=len(tickets),games=len(prior),roots=len(exports),
                native=spec["native"],policy_sha=spec["policy"]["policy"],source_worlds=sha(path),specialist_problems=sha(official),
                source_stuck=sum(r["stuck"] for r in prior.values()),source_wins=sum(r["win"] for r in prior.values()),
                ordered_pairs=dict(collections.Counter(x["encounter"]+" / "+x["next"] for x in exports)))
    save(base.run/"solver/act3-chain-training-manifest.json",source)
    save(out/"cohort.json",source)


if __name__=="__main__":
    if sys.argv[-1]=="pin":setup()
    else:
        with (t/"forest-training-mix/local-study-memory.lock").open("a") as gate:
            fcntl.flock(gate,fcntl.LOCK_SH)
            if not (out/"cohort.json").exists():collect()
