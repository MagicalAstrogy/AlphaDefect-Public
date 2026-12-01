"""Compare the two native policy contexts on the same held-out Forestcraft boss states and complete final-boss pairs."""
import errno
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

work = Path(__file__).resolve().parent
native = json.loads((work.parent / "lycoris-rewards/g4-release.json").read_text())
image = Path(native["directory"]) / "extracted"
game = image / "game-v0.114.0"
project = PROJECT_ROOT
run = project / "python/runs/forestcraft_colab"
out = run / "performance_5000/learning-diagnostics"
os.environ.update(STS2_DOTNET=str(image / "dotnet/dotnet"),
                  STS2_DLL=str(game / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
                  STS2_GAME_DIR=str(game / "game/v0.114.0"), DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1")
sys.path.insert(0, str(game / "python"))
import torch
from sts2rl.config import TrainConfig
from sts2rl.model import PolicyValueNet, load_state
from sts2rl.archetypes import FORESTCRAFT_INITIAL_4, snapshot_archetypes
from sts2rl.evaluator import play, MODE_RUN, MODE_COMBAT


def load(p):
    return json.loads(p.read_text())


def save(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")] if path.exists() else []


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out.mkdir(exist_ok=True)
    cfg = TrainConfig.from_args(["--config", str(run / "config.json")])
    pinned = work / "late-fights-weights.pt"
    if not pinned.exists():
        try:os.link(run / "latest.pt", pinned)
        except OSError as exc:
            if exc.errno != errno.EXDEV:raise
            tmp = pinned.with_suffix(".building");shutil.copyfile(run/"latest.pt",tmp);tmp.replace(pinned)
    with pinned.open("rb") as stream:digest = hashlib.file_digest(stream, "sha256").hexdigest()
    ck = torch.load(pinned, mmap=True, weights_only=False, map_location="cpu")
    version = ck["version"]
    net = PolicyValueNet(cfg.model).eval()
    weights = {name: ck["ema"].get(name, value).to(value.dtype) for name,value in ck["state"].items()}
    assert len(ck["ema"]) == 162 and len(weights) == 163
    load_state(net, weights);del ck, weights
    seeds = [f"FOREST-DIAG-LATE-{j:03d}" for j in range(36)]
    arch = list(FORESTCRAFT_INITIAL_4)
    provenance = dict(version=version,checkpoint_sha256=digest,native=native["native"],weights="ema",
                      ascension=10,archetypes=arch,game_seeds=seeds)
    save(out/"late-fights-design.json",provenance)
    maps = out/"late-fights-runs.jsonl"
    summary = out/"late-fights-results.jsonl"
    existing = rows(maps)
    assert all(r["version"]==version and r["seed"] in seeds for r in existing)
    completed = {r["seed"] for r in existing}
    specs=[]
    for i,seed in enumerate(seeds):
        if seed in completed:continue
        req = dict(mode="run",character=cfg.character,ascension=10,seed=seed,tag=i,archetypes=arch,snapshots=True,
                   route_summary=cfg.route_summary,**cfg.cut_flags(evaluating=True))
        if cfg.manual_gold_start is not None and version>=cfg.manual_gold_start+cfg.manual_gold_span:req["auto_gold"]=False
        specs.append((req,MODE_RUN,"run"))
    caps={"run":cfg.max_steps_run,"combat":cfg.max_steps_combat,"boss-pair":cfg.max_steps_combat*2}
    if cfg.max_steps_fight:caps["fight"]=cfg.max_steps_fight
    stop=threading.Event()
    def game_result(r):
        assert r["seed"] in seeds and r["archetypes"]==arch
        keep={k:r[k] for k in ("tag","seed","win","finished","stuck","floor","act")}
        for key in ("boss1","boss2","boss3"):
            if key in r:
                assert set(snapshot_archetypes(r[key]["snap"]))==set(arch)
                keep[key]=r[key]
        append(maps,dict(**keep,version=version));print("Game",r["tag"],r["floor"],r["win"],flush=True)
    with torch.inference_mode():
        if specs:
            it=iter(specs)
            play(net,"cpu",lambda:next(it,None),2,stop,caps=caps,version=version,policy=dict(merge=True,boss_snaps=True,boss3_snap=True),
                 time_cap=cfg.eval_time_cap,on_result=game_result)
        games=sorted(rows(maps),key=lambda r:r["tag"])
        assert len(games)==len(seeds) and len({r["seed"] for r in games})==len(seeds)
        # Each arm uses a real saved player and the same native combat seed, archetype data, current HP and potions.
        tasks={}
        for r in games:
            for act in (1,2,3):
                key="boss"+str(act)
                if key not in r:continue
                b=r[key];idx=r["tag"]*3+act-1
                spec=dict(character=cfg.character,ascension=10,seed=f"FOREST-DIAG-FIGHT-{idx:03d}",act=act-1,encounter=b["encounter"],
                          room="Boss",player_snapshot=b["snap"],archetypes=arch)
                if act==3:spec["next_encounter"]=b["next_encounter"]
                tasks[idx]=(dict(mode="combat",spec=spec,tag=idx,**cfg.cut_flags(evaluating=True)),MODE_COMBAT,"boss-pair" if act==3 else "combat")
        for name,mode in (("run_context",MODE_RUN),("practice_context",MODE_COMBAT)):
            before={r["tag"] for r in rows(summary) if r["arm"]==name and r["version"]==version}
            it=iter(v for k,v in sorted(tasks.items()) if k not in before)
            pol=dict(merge=True,mode_as=mode,mode_cmp=MODE_COMBAT if mode==MODE_RUN else MODE_RUN)
            def fight_result(r):
                append(summary,dict(arm=name,version=version,tag=r["tag"],act=(r["tag"]%3)+1,win=r["win"],
                                    finished=r["finished"],stuck=r["stuck"],stage2=r.get("stage2",False)))
            play(net,"cpu",lambda:next(it,None),2,stop,caps=caps,version=version,policy=pol,time_cap=cfg.eval_time_cap,on_result=fight_result)
            print("Context",name,pol.get("_cmp"),flush=True)
    result=rows(summary)
    assert len(result)==2*len(tasks) and len({(r["tag"],r["arm"]) for r in result})==len(result)
    result_by={(r["tag"],r["arm"]):r for r in result};counts={}
    for act in (1,2,3):
        pairs=[(result_by[k,"run_context"],result_by[k,"practice_context"]) for k in tasks if k%3==act-1]
        counts[str(act)]=dict(n=len(pairs),both_win=sum(x["win"] and y["win"] for x,y in pairs),
            run_only=sum(x["win"] and not y["win"] for x,y in pairs),practice_only=sum(y["win"] and not x["win"] for x,y in pairs),
            both_loss=sum(not x["win"] and not y["win"] for x,y in pairs),stuck_pairs=sum(x["stuck"] or y["stuck"] for x,y in pairs))
    save(out/"late-fights-summary.json",dict(**provenance,whole_wins=sum(r["win"] for r in games),whole_stuck=sum(r["stuck"] for r in games),
        whole_mean_floor=sum(r["floor"] for r in games)/len(games),paired_by_act=counts,time=time.time()))
    print("Finished",counts,flush=True)
if __name__=="__main__":main()
