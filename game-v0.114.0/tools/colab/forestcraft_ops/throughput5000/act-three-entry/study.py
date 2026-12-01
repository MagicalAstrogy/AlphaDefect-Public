"""Compare stochastic and greedy Act 1–2 collection using one frozen actor and paired native Act 3 futures."""
from collections import deque
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here = Path(__file__).resolve().parent
roll = here.parent / "alberta-additional-hooks"
run = PROJECT_ROOT / "python/runs/forestcraft_colab"
out = run / "performance_5000/learning-diagnostics" / here.name
out.mkdir(parents=True, exist_ok=True)
games = here / "games"
games.mkdir(exist_ok=True)

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(p)

release = read(roll / "g4-release.json")
start = read(roll / "g4-fenced-local.json")
image = Path(release["directory"]) / "extracted"
project = image / "game-v0.114.0"
dll = project / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
os.environ.update(STS2_DOTNET=str(image / "dotnet/dotnet"), STS2_DLL=str(dll), STS2_GAME_DIR=str(project/"game/v0.114.0"),
                  STS2_VOCAB=str(project/"engine/catalog/vocab.txt"), DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1",
                  MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
sys.path.insert(0, str(project/"python"))

import numpy as np
import torch
from sts2env.env import VecEnv
from sts2rl.actor import MODE_RUN, explore_choice, is_macro
from sts2rl.catalog import Catalog
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged, collate_ragged
from sts2rl.greedy import merged_argmax
from sts2rl.model import PolicyValueNet, load_state

cfg = TrainConfig.from_args(["--config", str(image / release["config_member"])])
arms = ("sampled", "greedy")
size, futures = 192, 2
flags = dict(mode="run", character=cfg.character, ascension=10, archetypes=cfg.active_archetypes,
             obs_format=30, route_summary=cfg.route_summary, privileged=True, snapshots=True,
             shadowverse_bosses=False, **cfg.cut_flags())

@dataclass(frozen=True)
class Game:
    index: int
    arm: str
    future: int = -1

    @property
    def name(self):
        return f"{self.index:03d}-{self.arm}-{self.future}"

    @property
    def seed(self):
        part = "START" if self.future == -1 else f"FUTURE-{self.future}"
        return f"FOREST-ACT3-ENTRY-{start['version']}-{self.index:03d}-{part}"

    def snapshot(self):
        return games / f"{self.index:03d}-{self.arm}.json.gz"

def freeze():
    file = here / "actor.pt"
    if not file.exists():
        origin = run / "latest.pt"
        if sha(origin) == start["sha"]:
            try: os.link(origin, file)
            except OSError: shutil.copyfile(origin, file.with_suffix(".next")); file.with_suffix(".next").replace(file)
        else:
            import tarfile
            with tarfile.open(roll/"source-generation/state.tar") as archive, file.with_suffix(".next").open("wb") as dest:
                with archive.extractfile("runs/forestcraft/latest.pt") as source:
                    shutil.copyfileobj(source,dest)
            file.with_suffix(".next").replace(file)
    assert sha(file) == start["sha"] and sha(dll) == release["native"]
    blob = torch.load(file, weights_only=False, map_location="cpu", mmap=True)
    assert blob["version"] == start["version"] and blob["total_steps"] == start["total_steps"]
    model = PolicyValueNet(cfg.model).eval()
    load_state(model, blob["state"])
    return model

def pool(player):
    data = player["archetype_run_data"]
    assert set(data["SelectedArchetypeIds"]) == set(cfg.active_archetypes) and data["ResolvedPoolChecksum"]
    assert data["FullCardPoolEnabled"] and data["NostalgicCardsEnabled"]
    return data

def evidence():
    assert cfg.nostalgic_cards and cfg.full_card_pool and not cfg.combat_explore and not cfg.explore_temper
    plan = dict(version=start["version"], steps=start["total_steps"], checkpoint=start["sha"], weights="raw",
                native=release["native"], release=release["bundle"], configuration=release["config_sha"],
                prefix_seeds=[Game(i,arms[0]).seed for i in range(size)], futures_per_entry=futures,
                options=cfg.active_archetypes, sampling_overrides=cfg.explore_probs, cut_flags=cfg.cut_flags(),
                arms=list(arms), comparisons="Same original native game seed. Stop each prefix at the real third-act boundary or its genuine terminal or stuck state. Restart every saved third act on the same two future seeds in both arms. In both continuations sample the same raw policy with the usual macro overrides and independent per-seed RNG. Keep the original resolved card pools, deck, history, and relics.",
                endpoints="Record Act 3 reach among all original seeds and actual terminal wins per initial seed and per 10,000 decisions. Also compare continuations restricted to initial seeds where both reached Act 3, with intervals clustered by initial seed. Interrupted sequences count in every applicable denominator.")
    path=out/"design.json"
    if path.is_file(): assert read(path)==plan
    else: save(path,plan)

def summary(rows):
    def stats(arm, ids):
        first=[rows[Game(i,arm)] for i in ids]
        tails=[rows[Game(i,arm,r)] for i in ids if rows[Game(i,arm)]["entry"] for r in range(futures)]
        wins=sum(x["win"] for x in tails)
        cost=sum(x["steps"] for x in first)+sum(x["steps"] for x in tails)
        return dict(sources=len(first),entries=sum(x["entry"] for x in first),prefix_stuck=sum(x["stuck"] for x in first),
                    tails=len(tails),tail_stuck=sum(x["stuck"] for x in tails),wins=wins,total_steps=cost,
                    stochastic_tail_steps=sum(x["steps"] for x in tails),wins_per_10k_total_steps=10000*wins/max(1,cost))
    both=[i for i in range(size) if all(rows[Game(i,arm)]["entry"] for arm in arms)]
    result={}
    for kind,ids in (("all",list(range(size))),("both_reached",both)):
        sums={a:stats(a,ids) for a in arms}
        deltas=np.asarray([sum(int(rows.get(Game(i,arms[1],r),{}).get("win",False))-
                                int(rows.get(Game(i,arms[0],r),{}).get("win",False)) for r in range(futures))/futures for i in ids])
        ci=np.quantile(np.random.default_rng(31040260).choice(deltas,(6000,len(ids))).mean(1),[.025,.975]).tolist() if ids else []
        result[kind]=dict(arms=sums,paired_win_difference=float(deltas.mean()) if ids else None,source_bootstrap95=ci)
    archive=out/"episodes.jsonl.gz"
    content="".join(json.dumps(v,separators=(",",":"))+"\n" for k,v in sorted(rows.items(),key=lambda pair:pair[0].name))
    archive.write_bytes(gzip.compress(content.encode(),mtime=0))
    save(out/"results.json",dict(comparisons=result,episodes_sha256=sha(archive),design_sha256=sha(out/"design.json"),at=time.time()))

def simulate():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    evidence()
    model=freeze()
    vocab=Catalog().vocab
    todo=deque(Game(i,arm) for i in range(size) for arm in arms[::(1 if i%2==0 else -1)])
    rows={}
    def commit(job,result):
        rows[job]=result
        if job.future==-1 and result["entry"]:
            assert sha(job.snapshot())==result["snapshot"]
            todo.extendleft(Game(job.index,job.arm,r) for r in reversed(range(futures)))
    slots=4
    with (here/"native.log").open("ab") as log, VecEnv(slots,dll=dll,engine="csharp",log=log,recycle_anon_mib=550) as env, torch.inference_mode():
        active={}; obs={}
        while todo or active:
            for i in range(slots):
                if i in active:continue
                while todo:
                    job=todo.popleft()
                    path=games/(job.name+".json")
                    if path.exists():
                        commit(job,read(path))
                        continue
                    request=dict(flags,seed=job.seed)
                    if job.future>=0:request["act_start"]=json.loads(gzip.decompress(job.snapshot().read_bytes()))
                    env.send(i,dict(request,op="reset"))
                    [(ready,o)]=env.recv_ready(timeout=90)
                    assert ready==i and hasattr(o,"header")
                    actual=pool(json.loads(env.envs[i].player()["snapshot"]))
                    if job.future>=0:
                        assert o.act==2 and actual==pool(json.loads(request["act_start"]["Player"]))
                    rng=np.random.default_rng(19240260+10*job.index+job.future+1)
                    active[i]=dict(job=job,requests=0,fight=0,rng=rng,pool=actual["ResolvedPoolChecksum"],
                                   highest_floor=o.floor)
                    obs[i]=o
                    break
            for i in list(active):
                a=active[i];job=a["job"];o=obs[i]
                ast=(o.extra or {}).get("act_start")
                entry=job.future==-1 and ast is not None and ast["Act"]==2
                a["highest_floor"]=max(a["highest_floor"],o.floor)
                cap=a["requests"]>=cfg.max_steps_run or a["fight"]>=cfg.max_steps_fight
                if not (entry or o.done or o.stuck or o.num_actions<=0 or cap):continue
                record=dict(index=job.index,arm=job.arm,future=job.future,seed=job.seed,pool=a["pool"],entry=entry,
                            win=bool(o.done and o.victory and not o.stuck),stuck=bool(o.stuck or (not o.done and not entry)),
                            finished=o.done,steps=a["requests"],floor=a["highest_floor"],act=o.act)
                if entry:
                    player=json.loads(ast["Player"]);assert pool(player)["ResolvedPoolChecksum"]==a["pool"]
                    blob=gzip.compress(json.dumps(ast,separators=(",",":")).encode(),mtime=0)
                    tmp=job.snapshot().with_suffix(".tmp");tmp.write_bytes(blob);tmp.replace(job.snapshot())
                    record.update(snapshot=sha(job.snapshot()),deck=len(player["deck"]),hp=player["current_hp"],
                                  max_hp=player["max_hp"],gold=player["gold"],relics=len(player["relics"]))
                save(games/(job.name+".json"),record)
                commit(job,record);del active[i],obs[i]
            if not active:continue
            ids=list(active)
            rg=Ragged.from_obs([obs[i] for i in ids],np.full(len(ids),MODE_RUN))
            logits,_=model(collate_ragged(rg).to("cpu"))
            prob=torch.softmax(logits.float(),-1).numpy().astype(np.float64)
            actions=[None]*slots
            for index,i in enumerate(ids):
                a=active[i];job=a["job"];o=obs[i];w=prob[index,:o.num_actions]
                if job.future==-1 and job.arm=="greedy": action=merged_argmax(o,w)
                else:
                    action=int(a["rng"].choice(o.num_actions,p=w/w.sum()))
                    if is_macro(o):
                        changed=explore_choice(o,action,vocab,cfg.explore_probs,a["rng"])
                        if changed:action=changed[1]
                actions[i]=action;a["requests"]+=1
                a["fight"]=a["fight"]+1 if o.in_combat else 0
            frames=env.step(actions)
            for i in ids:obs[i]=frames[i]
    assert sum(j.future==-1 for j in rows)==2*size
    for i in range(size): assert rows[Game(i,arms[0])]["pool"]==rows[Game(i,arms[1])]["pool"]
    summary(rows)

if __name__=="__main__": simulate()

