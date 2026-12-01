"""Train two local PPO continuations on matched Act 3 entries from the two opening policies."""
from collections import Counter
import fcntl
import gzip
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
t=here.parent
h=t/"alberta-additional-hooks"
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
exposure=run/"performance_5000/learning-diagnostics"/here.name
out=exposure/"ppo"
work=here/"ppo"
ck=here/"actor.pt"
arms=("sampled","greedy")

def read(f):return json.loads(f.read_bytes())

def sha(file):
    with file.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def once(file,obj):
    if file.is_file():assert read(file)==obj,file
    else:
        file.parent.mkdir(exist_ok=True,parents=True)
        temp=file.with_suffix(".pending");temp.write_text(json.dumps(obj,indent=2)+"\n");temp.replace(file)

def release():
    return read(h/"g4-release.json")

def configure():
    r=release();image=Path(r["directory"])/"extracted";game=image/"game-v0.114.0"
    os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),
                      STS2_DLL=str(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
                      STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                      DOTNET_TieredPGO="1",DOTNET_EnableWriteXorExecute="0",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    sys.path.insert(0,str(game/"python"))

def design():
    work.mkdir(exist_ok=True)
    base=read(exposure/"design.json")
    source=read(h/"g4-fenced-local.json")
    seeds=[f"FOREST-ENTRY-PPO-{source['version']}-{i:03d}" for i in range(192)]
    plan=dict(native=release()["native"],checkpoint=source["sha"],version=source["version"],steps=source["total_steps"],
              behavior_design=sha(exposure/"design.json"),archetypes=base["options"],ascension=10,seeds=seeds,boss_seeds={},
              arms=list(arms),actor_seed=90840260,effective_decisions=262144,epochs=3,batch_steps=16384,
              minibatch=32,accumulations=64,full_game_start_probabilities=[.5,0,.5],
              sources="All paired original training seeds for which both prefixes reached Act 3. Include each once per arm independent of any continuation outcome. Sample the corresponding serialized entry uniformly when the native actor requests Act 3. All other resets use the same native whole-game and practice settings.",
              primary="Paired genuine full A10 wins of the two EMA policies on the 192 new seeds. Count every loss and interruption. Also compare the two raw policies.",
              scope="Isolated CPU continuation of the same raw network, Adam, Muon, EMA and archetype journal. The canonical learner continues independently.")
    once(out/"design.json",plan)
    return plan

def banks(plan):
    records=read(exposure/"results.json")
    assert records["design_sha256"]==plan["behavior_design"]
    snapshots={a:{} for a in arms}
    for i in range(len(read(exposure/"design.json")["prefix_seeds"])):
        rows={a:read(here/"games"/f"{i:03d}-{a}--1.json") for a in arms}
        if not all(v["entry"] for v in rows.values()):continue
        assert rows["sampled"]["seed"]==rows["greedy"]["seed"] and rows["sampled"]["pool"]==rows["greedy"]["pool"]
        for a,r in rows.items():
            f=here/"games"/f"{i:03d}-{a}.json.gz";assert sha(f)==r["snapshot"]
            snapshots[a][r["seed"]]=json.loads(gzip.decompress(f.read_bytes()))
    assert set(snapshots["sampled"])==set(snapshots["greedy"]) and set(snapshots["greedy"]).isdisjoint(plan["seeds"])
    assert len(snapshots["sampled"])==records["comparisons"]["both_reached"]["arms"]["sampled"]["sources"]
    index={}
    for a,bank in snapshots.items():
        data=gzip.compress(json.dumps(bank,sort_keys=True,separators=(",",":")).encode(),mtime=0)
        f=work/(a+"-entries.json.gz")
        if f.exists():assert f.read_bytes()==data
        else:
            tmp=f.with_suffix(".next");tmp.write_bytes(data);tmp.replace(f)
        index[a]=dict(sources=len(bank),sha256=sha(f))
    once(out/"banks.json",index)
    return records

def study_actor(rank,cfg,weights_path,queue,stop):
    configure()
    import numpy as np
    import torch
    from sts2rl import actor
    path=Path(os.environ["FORESTCRAFT_PPO_ENTRY_BANK"])
    bank=json.loads(gzip.decompress(path.read_bytes()));entries=[];lookup={}
    for seed,snapshot in sorted(bank.items()):
        player=json.loads(snapshot["Player"]);pool=player["archetype_run_data"]
        assert snapshot["Act"]==2 and set(pool["SelectedArchetypeIds"])==set(cfg.active_archetypes)
        assert pool["FullCardPoolEnabled"] and pool["NostalgicCardsEnabled"] and pool["ResolvedPoolChecksum"]
        digest=hashlib.sha256(json.dumps(snapshot,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        assert digest not in lookup
        lookup[digest]=seed
        entries.append(dict(snapshot,_archetypes=list(pool["SelectedArchetypeIds"])))
    source=inspect.getsource(actor._actor_loop)
    marker='            pool = matching_snapshots(act_pools.get(a, ()), ep_arch, "_archetypes")'
    assert source.count(marker)==1
    changed=source.replace(marker,'            initial_entries = study_entries if a==2 and not bosses else act_pools.get(a, ())\n'
                                 '            pool = matching_snapshots(initial_entries, ep_arch, "_archetypes")')
    namespace=dict(vars(actor),study_entries=entries)
    exec(compile(changed,actor.__file__,"exec"),namespace)
    actor._actor_loop=namespace["_actor_loop"]
    original=actor.VecEnv.send
    intake=Path(cfg.run_dir).parent/"entry-resets.jsonl"
    def traced(worlds,i,req):
        if req.get("op")=="reset" and req.get("mode")=="run":
            source_id=None
            if "act_start" in req:
                snap=req["act_start"]
                msg=hashlib.sha256(json.dumps(snap,sort_keys=True,separators=(",",":")).encode()).hexdigest()
                source_id=lookup[msg]
                assert set(req["archetypes"])==set(json.loads(snap["Player"])["archetype_run_data"]["SelectedArchetypeIds"])
            with intake.open("a") as f:f.write(json.dumps(dict(seed=req["seed"],source=source_id,act=2 if source_id else 0))+"\n")
        return original(worlds,i,req)
    actor.VecEnv.send=traced
    torch.manual_seed(cfg.seed+rank);np.random.seed(cfg.seed+rank)
    actor.run_actor(rank,cfg,weights_path,queue,stop)

def train_arm(name,plan):
    configure()
    import numpy as np
    import torch
    from sts2rl import train
    sys.path.insert(0,str(t/"forest-training-mix"));from current_ppo_temperature import publish_for_local_actor
    module=importlib.util.spec_from_file_location("short_branch",t/"short-study.py")
    helper=importlib.util.module_from_spec(module);module.loader.exec_module(helper)
    args=SimpleNamespace(batch_steps=plan["batch_steps"],budget=plan["effective_decisions"],epochs=plan["epochs"],
                         checkpoint=ck,course=work/"course.json",collection_timeout=300,disk_actor_weights=True)
    with tarfile.open(h/"source-generation/state.tar") as data:
        course=json.load(data.extractfile("runs/forestcraft/archetypes_state.json"))
    assert course["epoch"]==0 and course["focus"]==plan["archetypes"] and course["full_card_pool"] and course["nostalgic_cards"]
    once(args.course,course)
    assert sha(ck)==plan["checkpoint"]
    initial=torch.load(ck,map_location="cpu",weights_only=False,mmap=True)
    assert initial["version"]==plan["version"] and initial["total_steps"]==plan["steps"]
    cfg=dict(initial["config"])
    cfg.update(seed=plan["actor_seed"],actors=1,envs_per_actor=2,run_fraction=.5,run_start_probs=plan["full_game_start_probabilities"],
               local_cpu_actors=0,actor_threads=1,actor_nice=0,actor_device="cpu",learner_device="cpu",learner_threads=4,
               learner_compile=False,collate_workers=1,queue_steps=.15,bridge_port=0,minibatch=plan["minibatch"],grad_accum=plan["accumulations"],
               checkpoint_write_ahead=0,save_every=1)
    path=work/(name+"-entries.json.gz")
    assert sha(path)==read(out/"banks.json")[name]["sha256"]
    os.environ["FORESTCRAFT_PPO_ENTRY_BANK"]=str(path)
    os.environ["STS2_ACTOR_ENGINE_RECYCLE_MIB"]="480"
    os.environ.pop("STS2_RANK_CPUS",None)
    np.random.seed(cfg["seed"]);torch.manual_seed(cfg["seed"])
    train.run_actor=study_actor;train.publish=publish_for_local_actor(train.publish)
    folder=work/name/"train";folder.mkdir(exist_ok=True,parents=True)
    helper.branch(args,initial,cfg,folder)
    result=read(folder.parent/"short-training.json")
    assert result["start_sha256"]==plan["checkpoint"] and result["effective_steps"]==plan["effective_decisions"]
    final=folder/"latest.pt";state=torch.load(final,map_location="cpu",mmap=True,weights_only=False)
    assert [len(x) for x in (state["state"],state["opt"]["state"],state["muon"]["buf"],state["ema"])]==[163,124,38,162]
    rows=[json.loads(l) for l in (folder.parent/"entry-resets.jsonl").open()]
    freq=Counter(r["source"] for r in rows if r["source"])
    assert freq and any(r["act"]==0 for r in rows)
    for mode in ("ema","raw"):
        tag=name+"-"+mode
        if not (work/(tag+".pt")).exists():os.link(final,work/(tag+".pt"))
        once(work/(tag+".json"),dict(version=state["version"],steps=state["total_steps"],weights=mode,sha=result["final_sha256"]))
    once(out/(name+"-training.json"),dict(result,first_floor=sum(not r["source"] for r in rows),third_act=sum(freq.values()),
                                         unique_sources=len(freq),entries=sha(path)))

def exam(tag,plan):
    sys.path.insert(0,str(t/"macro-cuts"))
    import quality
    quality.examine(tag,plan,lab=work,report=out,spec=release(),loop_log=str(work/(tag+"-loops.jsonl")))

def compare(plan):
    import numpy as np
    pairs={}
    for mode in ("ema","raw"):
        groups=[]
        for name in arms:
            tag=name+"-"+mode;f=out/(tag+"-runs.jsonl")
            assert sha(f)==read(out/(tag+".json"))["per_seed"]
            seen={r["seed"]:r for l in f.open() if (r:=json.loads(l))["kind"]=="run"}
            assert set(seen)==set(plan["seeds"])
            groups.append(seen)
        a,b=groups;d=np.array([int(b[s]["win"])-int(a[s]["win"]) for s in plan["seeds"]])
        ci=np.quantile(np.random.default_rng(9740260).choice(d,(8000,len(d))).mean(1),[.025,.975]).tolist()
        pairs[mode]=dict(wins=[sum(r["win"] for r in z.values()) for z in groups],
                         stuck=[sum(r["stuck"] for r in z.values()) for z in groups],gained=int((d>0).sum()),lost=int((d<0).sum()),
                         paired_win_difference=d.mean().item(),paired_family_95=ci)
    once(out/"result.json",dict(design=sha(out/"design.json"),arms=list(arms),paired_seeds=len(plan["seeds"]),pairs=pairs))

def schedule(plan):
    while not (exposure/"results.json").is_file():
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(30)
    records=banks(plan)
    measured=records["comparisons"]["all"]["arms"]
    if measured["greedy"]["wins_per_10k_total_steps"]<=measured["sampled"]["wins_per_10k_total_steps"]:
        once(out/"behavior-check.json",dict(source=sha(exposure/"results.json"),first_phase_wins_per_10k={a:measured[a]["wins_per_10k_total_steps"] for a in arms}))
        return
    def launch(action):
        with (work/(action+".log")).open("ab") as log:
            subprocess.run([sys.executable,"-u",__file__,action],check=True,stdout=log,stderr=subprocess.STDOUT)
    with (t/"boss-confirmation/native-study-slot.lock").open("a") as native,(t/"forest-training-mix/local-study-memory.lock").open("a") as memory:
        fcntl.flock(native,fcntl.LOCK_EX);fcntl.flock(memory,fcntl.LOCK_EX)
        for a in arms:
            if (out/(a+"-training.json")).is_file():continue
            while next(int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:"))<6*1024**2:
                if read(run/"archetypes_state.json")["mastered"]:return
                time.sleep(30)
            launch(a)
        one,two=[read(work/name/"training.json") for name in arms]
        assert {k for k in one if one[k]!=two[k]}=={"run_dir"}
        for mode in ("ema","raw"):
            for a in arms:
                tag=a+"-"+mode
                if not (out/(tag+".json")).is_file():launch(tag)
    compare(plan)

if __name__=="__main__":
    p=design();action=sys.argv[1]
    if action=="schedule":schedule(p)
    elif action in arms:train_arm(action,p)
    elif action in {a+"-"+m for a in arms for m in ("raw","ema")}:exam(action,p)
    elif action=="design":print(p["version"],p["effective_decisions"],len(p["seeds"]))
    else:raise SystemExit("Unknown study action")

