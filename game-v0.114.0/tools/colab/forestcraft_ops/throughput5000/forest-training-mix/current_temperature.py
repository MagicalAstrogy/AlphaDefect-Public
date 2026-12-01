"""Measure how actor temperature changes the supply of completed on-policy Forestcraft runs."""
import fcntl
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

here = Path(__file__).resolve().parent
t = here.parent
sys.path.insert(0,str(t/"g4-replacement"))
from prepare import read, save, sha, run

report = run / "performance_5000/learning-diagnostics/current-temperature"
lab = t / "g4-replacement/single-student/confirmation"
release = read(t/"closed-hand/g4-release.json")
image = Path(release["directory"])/"extracted"
game = image / "game-v0.114.0"
dll = game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_DLL=str(dll),STS2_GAME_DIR=str(game/"game/v0.114.0"),
                  STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                  DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
sys.path.insert(0,str(game/"python"))
import numpy as np
import torch
from sts2rl.config import TrainConfig
from sts2rl.evaluator import MODE_RUN, play
from sts2rl.features import collate_ragged, macro_rows
from sts2rl.model import PolicyValueNet, load_state


def design():
    meta=read(lab/"current.json")
    assert sha(lab/"current.pt")==meta["sha"] and sha(dll)==release["native"] and release["bundle"]==meta["release"]
    outcomes=read(t/"g4-replacement/real-returns-1200.json")["groups"]["0"]
    cfg=TrainConfig.from_args(["--config",str(image/release["config_member"])])
    seeds=[f"FOREST-TRAIN-TEMPERATURE-{meta['version']}-{i:03d}" for i in range(192)]
    d=dict(checkpoint=meta["sha"],version=meta["version"],steps=meta["steps"],weights="raw actor state",
           native=release["native"],configuration=release["config_sha"],archetypes=cfg.active_archetypes,
           seeds=seeds, exploration=cfg.explore_probs, rng_base=3549218,
           arms={"standard":[1.,1.],"macro":[.6,1.],"both":[.6,.6]},
           order="Cycle the order of the three arms by game number. Both entries are sampling temperatures, macro first and combat second.",
           observations="Full A10 starts and configured uniform action overrides. Count all games including nonfinishes. Primary endpoint is terminal wins per 10,000 actor decisions, with paired win and floor differences and reach of both late bosses.",
           motivation=dict(field_complete=outcomes["completed"],field_wins=outcomes["wins"],source=sha(t/"g4-replacement/real-returns-1200.json")),
           scope="Frozen behavior comparison on unused seeds. Training weights and evaluation thresholds are separate.")
    assert cfg.nostalgic_cards and cfg.full_card_pool and len(cfg.active_archetypes)==4 and not cfg.explore_temper
    path=report/"design.json"
    if path.exists():assert read(path)==d
    else:save(path,d)
    return d,cfg


class ActorPolicy:
    def __init__(self,net,temps):
        self.net,self.temps=net,temps
        self.count=np.zeros(2,dtype=np.int64)

    def from_ragged(self,rg,device):
        batch=collate_ragged(rg).to(device)
        logits,value=self.net(batch)
        macro=macro_rows(rg.header,rg.modes())
        self.count += (int(macro.sum()),int((~macro).sum()))
        if self.temps!=[1.,1.]:
            temp=torch.tensor(np.where(macro,self.temps[0],self.temps[1]),dtype=logits.dtype,device=logits.device)
            logits=logits/temp[:,None]
        return logits,value


def run_games(d,cfg):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    blob=torch.load(lab/"current.pt",map_location="cpu",mmap=True,weights_only=False)
    assert blob["version"]==d["version"] and blob["total_steps"]==d["steps"]
    net=PolicyValueNet(cfg.model).eval();load_state(net,blob["state"]);del blob
    path=report/"runs.jsonl";existing={}
    if path.is_file():
        with path.open("rb+") as stream:
            while line:=stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell()-len(line));break
                row=json.loads(line);key=row["seed"],row["arm"]
                assert key not in existing and row["version"]==d["version"]
                existing[key]=row
    names=list(d["arms"])
    caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight)
    for i,seed in enumerate(d["seeds"]):
        for arm in names[i%3:]+names[:i%3]:
            if (seed,arm) in existing:continue
            policy=ActorPolicy(net,d["arms"][arm])
            req=dict(op="reset",mode="run",seed=seed,character=cfg.character,ascension=10,
                     archetypes=d["archetypes"],obs_format=30,snapshots=True,privileged=False,
                     route_summary=cfg.route_summary,**cfg.cut_flags())
            tasks=iter([(req,MODE_RUN,"run")])
            with torch.inference_mode():
                row,=play(policy,"cpu",lambda:next(tasks,None),1,threading.Event(),caps=caps,version=d["version"],
                          time_cap=cfg.eval_time_cap,policy=dict(temp=1.,explore=cfg.explore_probs,seed=d["rng_base"]+i),
                          loop_log=str(report/"loops.jsonl"))
            assert row["seed"]==seed and row["archetypes"]==d["archetypes"] and sum(policy.count)>0
            rec={k:row[k] for k in ("seed","win","finished","stuck","floor","act")}
            rec.update(arm=arm,version=d["version"],macro=int(policy.count[0]),combat=int(policy.count[1]),
                       final_bosses_entered=sum(c["room"]=="Boss" and c["act"]==2 for c in row["combats"]))
            with path.open("a") as stream:stream.write(json.dumps(rec,separators=(",",":"))+"\n")
            existing[seed,arm]=rec
    return {arm:[existing[seed,arm] for seed in d["seeds"]] for arm in names}


def summarize(d,groups):
    arms={}
    for name,rows in groups.items():
        n=len(rows);w=sum(r["win"] for r in rows);steps=sum(r["macro"]+r["combat"] for r in rows)
        arms[name]=dict(n=n,wins=w,steps=steps,wins_per_10000_steps=10000*w/steps,
                        stuck=sum(r["stuck"] for r in rows),act3=sum(r["act"]==2 for r in rows),
                        first_final_boss=sum(r["final_bosses_entered"]>=1 for r in rows),
                        second_final_boss=sum(r["final_bosses_entered"]>=2 for r in rows),
                        mean_floor=statistics.mean(r["floor"] for r in rows))
    pairs={}
    idx=np.random.default_rng(2901229).integers(len(d["seeds"]),size=(8000,len(d["seeds"])))
    for before,after in (("standard","macro"),("macro","both"),("standard","both")):
        a,b=groups[before],groups[after]
        win=np.array([int(y["win"])-int(x["win"]) for x,y in zip(a,b)])
        floor=np.array([y["floor"]-x["floor"] for x,y in zip(a,b)])
        pairs[before+" to "+after]=dict(gains=int(sum(win>0)),losses=int(sum(win<0)),
            win_delta=float(win.mean()),win_95=np.quantile(win[idx].mean(1),[.025,.975]).tolist(),
            floor_delta=float(floor.mean()),floor_95=np.quantile(floor[idx].mean(1),[.025,.975]).tolist())
    save(report/"result.json",dict(design=sha(report/"design.json"),records=sha(report/"runs.jsonl"),arms=arms,pairs=pairs,at=time.time()))


if __name__=="__main__":
    report.mkdir(exist_ok=True,parents=True)
    with (here/"current-temperature.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d,cfg=design()
        if sys.argv[1:]==["design"]:print(d["version"],len(d["seeds"]),d["arms"])
        elif not sys.argv[1:]:summarize(d,run_games(d,cfg))
        else:raise SystemExit("Unexpected study argument")
