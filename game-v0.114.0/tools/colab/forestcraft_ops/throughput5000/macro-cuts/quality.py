"""Track complete native games and held-out boss practice as the same Forestcraft policy continues learning."""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from release_cut import here, root, run, p, read, save, sha

report = run/"performance_5000/learning-diagnostics/cut-quality"
report.mkdir(parents=True,exist_ok=True)
lab = here/"quality"
lab.mkdir(exist_ok=True)
spec = read(here/"g4-release.json")
start = read(here/"g4-started.json")
split_path = run/"performance_5000/learning-diagnostics/solver-practice-donors/split.json"


def plan():
    split = read(split_path)
    base = read(here/"g4-fenced.json")
    assert start["sha"]==base["sha"] and start["version"]==base["version"]
    assert set(split["training"]).isdisjoint(split["reserved"])
    design = dict(native=start["native"],bundle=start["release"],start_version=start["version"],
                  checkpoint=start["sha"],ascension=10,weights="ema",archetypes=base["course"]["focus"],
                  seeds=[f"FOREST-CUT-QUALITY-FULL-{i:03d}" for i in range(80)],
                  boss_seeds={k:"FOREST-CUT-QUALITY-BOSS-"+k for k in split["reserved"]},
                  donor_split_sha256=sha(split_path),after_minimum_version=start["version"]+3600,
                  followup="First observed externally verified generation at or after 3,600 further updates of the continuing learner. Evaluate both checkpoints on the same native runtime.",
                  comparison="Paired fixed new seeds over time in one continuing learner. Other learning during the interval also affects the difference.")
    path=report/"design.json"
    if path.exists():assert read(path)==design
    else:save(path,design)
    return design


def checkpoint(arm,design):
    path=lab/(arm+".pt")
    meta=lab/(arm+".json")
    if meta.is_file():
        r=read(meta);assert sha(path)==r["sha"];return r
    if arm=="before":
        source=here/"source-generation/state.tar"
        assert sha(source)==read(here/"source-generation/index.json")["state_sha256"]
        tmp=path.with_suffix(".incoming")
        with tarfile.open(source) as arc,arc.extractfile("runs/forestcraft/latest.pt") as src,tmp.open("wb") as dst:
            shutil.copyfileobj(src,dst,1<<20)
        assert sha(tmp)==design["checkpoint"]
        tmp.replace(path)
        r=dict(version=start["version"],steps=start["steps"],sha=start["sha"],runtime=spec["parent"])
    else:
        while True:
            gen=(run.parent/".forestcraft_recovery/current").resolve()
            q=read(gen/"recovery.json")
            if q["version"]>=design["after_minimum_version"]:
                tmp=path.with_suffix(".incoming")
                tmp.unlink(missing_ok=True)
                try:
                    with (gen/"forestcraft/latest.pt").open("rb") as original,tmp.open("wb") as copy:
                        shutil.copyfileobj(original,copy,4<<20)
                except FileNotFoundError:
                    time.sleep(1)
                    continue
                assert sha(tmp)==q["sha256"];tmp.replace(path)
                r=dict(version=q["version"],steps=q["total_steps"],sha=q["sha256"],runtime=q["runtime_release"])
                break
            if read(run/"archetypes_state.json")["mastered"]:return None
            time.sleep(40)
    save(meta,r);return r


def examine(arm, design=None, *, lab=lab, report=report, spec=spec, prepare_model=None, wrap_model=None, loop_log=None):
    if design is None:
        design=plan()
    ck=read(lab/(arm+".json"));path=lab/(arm+".pt");assert sha(path)==ck["sha"]
    image=Path(spec["directory"])/"extracted";game=image/"game-v0.114.0"
    dll=game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll";assert sha(dll)==design["native"]
    os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_DLL=str(dll),
        STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",
        OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.path.insert(0,str(game/"python"))
    import torch
    from sts2rl.config import TrainConfig
    from sts2rl.evaluator import MODE_COMBAT, MODE_RUN, play
    from sts2rl.model import PolicyValueNet, load_state
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    cfg=TrainConfig.from_args(["--config",str(image/spec["config_member"])])
    blob=torch.load(path,map_location="cpu",mmap=True,weights_only=False)
    assert blob["version"]==ck["version"]
    net=PolicyValueNet(cfg.model).eval()
    if ck.get("weights")=="distilled":
        assert blob["distillation"]["design"]==ck["distillation_design"] and blob["obs_format"]==30
        state=blob["state"]
    else:
        assert blob["total_steps"]==ck["steps"] and len(blob["ema"])==162
        state=blob["state"] if ck.get("weights")=="raw" else {k:blob["ema"].get(k,v).to(v.dtype) for k,v in blob["state"].items()}
    load_state(net,state);del state,blob
    if prepare_model is not None:prepare_model(net)
    if wrap_model is not None:net=wrap_model(net)
    flags=dict(obs_format=30,privileged=False,**cfg.cut_flags(evaluating=True))
    tasks=[]
    for seed in design["seeds"]:
        req=dict(op="reset",mode="run",seed=seed,character=cfg.character,ascension=10,archetypes=design["archetypes"],
                 route_summary=cfg.route_summary,snapshots=True,**flags)
        tasks.append((req,MODE_RUN,"run",seed))
    if design["boss_seeds"]:
        manifest=read(run/"solver/act3-donor-manifest.json");data=run/"solver"/manifest["archive"]
        assert sha(data)==read(split_path)["source"]==manifest["sha256"]
        tickets={q["id"]:q for q in json.loads(gzip.decompress(data.read_bytes()))}
        for ticket_id,seed in design["boss_seeds"].items():
            sp=dict(tickets[ticket_id]["spec"],seed=seed)
            assert set(sp["archetypes"])==set(design["archetypes"]) and sp["act"]==2
            tasks.append((dict(op="reset",mode="combat",seed=seed,spec=sp,**flags),MODE_COMBAT,"combat",seed))
    rows=report/(arm+"-runs.jsonl")
    seen=set()
    if rows.exists():
        with rows.open("rb+") as stream:
            raw=stream.read();end=raw.rfind(b"\n")+1
            if end<len(raw):stream.truncate(end)
        for line in raw[:end].splitlines():
            record=json.loads(line);assert record["version"]==ck["version"] and record["seed"] not in seen
            seen.add(record["seed"])
    for base in range(0,len(tasks),24):
        chosen=[(dict(req,tag=key),mode,kind) for req,mode,kind,key in tasks[base:base+24] if key not in seen]
        if not chosen:continue
        it=iter(chosen)
        def result(raw):
            seed=raw["tag"];assert seed not in seen and raw["seed"]==seed
            entry={k:raw[k] for k in ("kind","seed","win","floor","act","finished","stuck")}
            entry["version"]=ck["version"]
            with rows.open("a") as f:f.write(json.dumps(entry,separators=(",",":"))+"\n")
            seen.add(seed)
        with torch.inference_mode():
            play(net,"cpu",lambda:next(it,None),1,threading.Event(),on_result=result,version=ck["version"],
                 policy={"merge":True},caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight),time_cap=cfg.eval_time_cap,loop_log=loop_log)
    assert seen=={k for _,_,_,k in tasks}
    all_rows=[json.loads(l) for l in rows.open()];assert len(all_rows)==len(seen)
    def stats(kind):
        v=[r for r in all_rows if r["kind"]==kind]
        return dict(n=len(v),wins=sum(r["win"] for r in v),stuck=sum(r["stuck"] for r in v),mean_floor=sum(r["floor"] for r in v)/len(v) if v else None)
    save(report/(arm+".json"),dict(checkpoint=ck,design=sha(report/"design.json"),per_seed=sha(rows),run=stats("run"),combat=stats("combat")))


def compare():
    import numpy as np
    def rows(arm):
        path=report/(arm+"-runs.jsonl");assert sha(path)==read(report/(arm+".json"))["per_seed"]
        return {r["seed"]:r for l in path.open() if (r:=json.loads(l))}
    before,after=rows("before"),rows("after");assert set(before)==set(after)
    result={}
    for kind in ("run","combat"):
        delta=np.array([int(after[k]["win"])-int(before[k]["win"]) for k in sorted(before) if before[k]["kind"]==kind])
        boot=np.random.default_rng(958043).choice(delta,(5000,len(delta))).mean(axis=1)
        result[kind]=dict(paired_seeds=len(delta),gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                          mean_change=float(delta.mean()),seed_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
    save(report/"result.json",dict(comparisons=result,source={k:sha(report/(k+".json")) for k in ("before","after")},at=time.time()))


if __name__=="__main__":
    if sys.argv[-1] in ("before","after"):
        examine(sys.argv[-1])
    else:
        design=plan()
        for arm in ("before","after"):
            if not checkpoint(arm,design):sys.exit(0)
            while not (report.parent/"solver-practice-donors/result.json").exists():
                if read(run/"archetypes_state.json")["mastered"]:sys.exit(0)
                time.sleep(30)
            if not (report/(arm+".json")).exists():
                subprocess.run([sys.executable,"-u",__file__,arm],check=True)
        compare()
