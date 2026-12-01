"""Measure the native training actor's stream of final-boss practice on real and certified snapshots."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
t=here.parent;x=t/"macro-cuts"
root=PROJECT_ROOT
run=root/"python/runs/forestcraft_colab";reports=run/"performance_5000/learning-diagnostics"
paired="--pairs" in sys.argv
out=reports/("certified-pair-intake" if paired else "certified-practice-intake");out.mkdir(exist_ok=True)
lab=here/("pair-intake" if paired else "practice-intake");lab.mkdir(exist_ok=True)


def read(f):return json.loads(f.read_bytes())
def sha(f):
    with f.open("rb") as s:return hashlib.file_digest(s,"sha256").hexdigest()
def save(f,d):
    tmp=f.with_suffix(".pending");tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n");tmp.replace(f)


def design():
    reco=read(x/"g4-cold-restore.json");split=read(reports/"solver-practice-donors/split.json")
    spec=dict(budget_per_arm=16384,raw_checkpoint=reco["checkpoint"],version=reco["version"],native=reco["native"],
              bundle=reco["archive"],seed=118073,training_sources=[read(run/"solver/pending-manifest.json")["sha256"],split["source"]],
              arms={"real":[0.,0.5],"cert-reroll":[1.,0.],"cert-mixed":[1.,0.5]},
              selection="Only the single-fight Act 3 real-boss lesson is sampled. Both samplers start from the same bank of training snapshots. Withheld tickets are excluded.",
              measures="Compare completed wins per 1,000 actual actor decisions, wins per encounter, distinct snapshots, and counts for original versus new encounter seeds. Frozen raw actor, no optimizer updates.")
    if paired:
        policy=read(here/"pair-bank/policy.json")
        assert policy["archive"]==spec["bundle"]
        spec.update(version=policy["version"],raw_checkpoint=policy["parent"],budget_per_arm=24576,seed=593271,
                    training_sources=[read(reports/"solver-practice-chains/split.json")["source"]],
                    selection="Each practice episode plays the captured first and second boss in their original order. All arms use only the training partition of the pair bank. Original versus new seeds concern the combat simulation.")
    if (out/"design.json").exists():assert spec==read(out/"design.json")
    else:save(out/"design.json",spec)
    return spec


def data():
    m=run/"solver"
    if paired:
        ds={}
        split=read(reports/"solver-practice-chains/split.json")
        tickets=m/"act3-chain-training-tickets.json.gz"
        banks=[("boss3-chain-verified-training.jsonl","solver-practice-chains")]
    else:
        with tarfile.open(m/"pending-from-g4.tar.gz") as arc:
            initial=[json.load(arc.extractfile(f)) for f in arc if f.isfile()]
        ds={q["id"]:q for q in initial if q["spec"]["act"]==2}
        split=read(reports/"solver-practice-donors/split.json")
        tickets=m/"act3-donor-tickets.json.gz"
        banks=[("boss3-verified-training.jsonl","solver-practice"),("boss3-donor-verified-training.jsonl","solver-practice-donors")]
    allowed=set(split["training"])
    initial_count=len(ds)
    assert sha(tickets)==split["source"]
    for item in json.loads(gzip.decompress(tickets.read_bytes())):
        if item["id"] in allowed:ds[item["id"]]=item
    assert len(ds)==initial_count+len(allowed) and not set(ds)&set(split["reserved"])
    labels={}
    for file,report in banks:
        f=m/file;assert sha(f)==read(reports/report/"result.json")["labels_sha256"]
        for line in f.open():
            q=json.loads(line);k=q["id"];assert q["win"] and q["spec"]==ds[k]["spec"] and k not in labels
            labels[k]=q
    return ds,labels


def run_arm(arm):
    spec=design()
    ds,labels=data()
    release=read(x/"g4-release.json");image=Path(release["directory"])/"extracted";game=image/"game-v0.114.0"
    dll=game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll";assert sha(dll)==spec["native"]
    os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_DLL=str(dll),STS2_GAME_DIR=str(game/"game/v0.114.0"),
                      STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                      DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",STS2_ACTOR_ENGINE_RECYCLE_MIB="560",
                      OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    sys.path.insert(0,str(game/"python"))
    import numpy as np
    import torch
    from sts2rl import actor
    from sts2rl.config import TrainConfig
    cfg=TrainConfig.from_args(["--config",str(image/release["config_member"])])
    cfg.actor_device=cfg.learner_device="cpu";cfg.actor_threads=1;cfg.actors=1;cfg.envs_per_actor=2;cfg.local_cpu_actors=0
    cfg.actor_nice=0;cfg.bridge_port=0;cfg.room_log=0.;cfg.seed=spec["seed"];cfg.run_fraction=0.
    cfg.boss_fraction=cfg.boss_real_share=1.;cfg.boss_act_probs=[0.,0.,1.];cfg.boss_chain_share=cfg.second_boss_share=cfg.probe_share=0.
    if paired:cfg.boss_chain_share=1.
    cfg.solver_share,cfg.solver_same_seed=spec["arms"][arm]
    cfg.snapshot_pool=max(cfg.snapshot_pool,len(ds));cfg.solver_pool=max(cfg.solver_pool,len(labels))
    mapping={item["spec"]["player_snapshot"]:key for key,item in ds.items()};assert len(mapping)==len(ds)
    class SeededPool(actor.SnapshotPools):
        def __init__(self,size):
            super().__init__(size)
            for key in sorted(ds):
                sp=ds[key]["spec"]
                self.add(dict(act=2,room="Boss",encounter=sp["encounter"]),sp["player_snapshot"],archetypes=sp["archetypes"],
                         next_encounter=sp.get("next_encounter"))
    class ReadySolver(actor.SolverPool):
        def __init__(self,settings,rank):
            super().__init__(settings,rank);self.refresh();assert set(self.by_id)==set(labels)
    actor.SnapshotPools=SeededPool;actor.SolverPool=ReadySolver
    stop=threading.Event();rows=[];current=None;accepted=0
    class Sink:
        def put(self,packet,timeout=None):
            nonlocal accepted
            kind,_,item=packet
            if kind=="error":raise RuntimeError(str(item)[:600])
            if kind!="traj" or accepted>=spec["budget_per_arm"]:return
            assert current and not item.get("segment") and item["mode"]==actor.MODE_COMBAT and item["real"]
            encounter,hp,maximum=current
            assert np.all(item["vers"]==spec["version"]) and item["encounter"]==encounter["encounter"] and item["act"]==2
            key=mapping[encounter["player_snapshot"]];cert=encounter.get("cert")
            if cfg.solver_share:assert cert==key and key in labels
            else:assert cert is None
            n=min(item["len"],spec["budget_per_arm"]-accepted);accepted+=n
            rows.append(dict(id=key,encounter=item["encounter"],cert=bool(cert),original=encounter["seed"]==ds[key]["spec"]["seed"],
                             start_hp=hp,max_hp=maximum,deck=ds[key]["label"]["deck"],
                             hp_delta=float(item["hp_delta"]) if item["hp_delta"] is not None else None,
                             used=n,complete=n==item["len"],win=bool(item["win"]),stuck=bool(item["stuck"])))
            if paired:
                assert item["chain"] and encounter["next_encounter"]==ds[key]["spec"]["next_encounter"]
                assert not item["win"] or item["chain_reached"]
                rows[-1].update(reached_second=bool(item["chain_reached"]),
                                encounter=item["encounter"]+" / "+encounter["next_encounter"])
            if accepted//4096>(accepted-n)//4096:print(arm,accepted,"decisions",len(rows),"fights",flush=True)
            if accepted>=spec["budget_per_arm"]:stop.set()
        def cancel_join_thread(self):pass
    finish=actor._finish
    def observe(cfg,trajectory,final,queue,rank):
        nonlocal current
        current=(trajectory.spec,trajectory.hp_start,trajectory.max_hp)
        try:return finish(cfg,trajectory,final,queue,rank)
        finally:current=None
    actor._finish=observe
    pub=lab/"actor.pt"
    with tempfile.TemporaryDirectory(dir=lab) as temp:
        work=Path(temp);cfg.run_dir=str(work)
        with tarfile.open(x/"restore-kit/state.tar") as arc:
            (work/"archetypes_state.json").write_bytes(arc.extractfile("runs/forestcraft/archetypes_state.json").read())
            if not pub.exists():
                if paired:
                    checkpoint=here/"pair-bank/parent.pt"
                else:
                    checkpoint=work/"state.pt"
                    with arc.extractfile("runs/forestcraft/latest.pt") as src,checkpoint.open("wb") as dst:shutil.copyfileobj(src,dst,1<<20)
                assert sha(checkpoint)==spec["raw_checkpoint"]
                blob=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=False)
                assert blob["version"]==spec["version"]
                tmp=pub.with_suffix(".pending");torch.save(dict(version=blob["version"],state=blob["state"],progress=blob["progress"],shaping=0.),tmp);tmp.replace(pub);del blob
        f=work/"solver/labeled.jsonl";f.parent.mkdir();f.write_text("".join(json.dumps(q,separators=(",",":"))+"\n" for q in labels.values()))
        torch.manual_seed(cfg.seed);np.random.seed(cfg.seed)
        actor.run_actor(0,cfg,str(pub),Sink(),stop)
    assert accepted==spec["budget_per_arm"] and sum(q["used"] for q in rows)==accepted
    save(lab/(arm+"-episodes.json"),rows)
    groups={}
    for label,sel in [("all",rows),("original",[q for q in rows if q["original"]]),("fresh",[q for q in rows if not q["original"]])]:
        complete=[q for q in sel if q["complete"]];wins=sum(q["win"] for q in complete)
        strata={}
        observed_hp=[q for q in complete if q["start_hp"] is not None and q["max_hp"]]
        for row in observed_hp:
            frac=row["start_hp"]/max(1,row["max_hp"])
            band="below_35pct" if frac<.35 else "35_to_75pct" if frac<.75 else "at_least_75pct"
            cell=strata.setdefault(row["encounter"]+"/"+band,[0,0])
            cell[0]+=int(row["win"]);cell[1]+=1
        groups[label]=dict(rows=sum(q["used"] for q in sel),completed=len(complete),wins=wins,stuck=sum(q["stuck"] for q in complete),
                           distinct=len({q["id"] for q in sel}),per_encounter_start_hp=strata,
                           mean_start_hp_fraction=float(np.mean([q["start_hp"]/q["max_hp"] for q in observed_hp])) if observed_hp else None,
                           mean_deck_size=float(np.mean([q["deck"] for q in complete])) if complete else None,
                           per_encounter={enc:[sum(q["win"] for q in complete if q["encounter"]==enc),sum(q["encounter"]==enc for q in complete)] for enc in sorted({q["encounter"] for q in sel})})
        if paired:
            groups[label]["reached_second"]=sum(q["reached_second"] for q in complete)
    if arm in ("real","cert-reroll"):assert not groups["original"]["completed"]
    else:assert groups["original"]["completed"] and groups["fresh"]["completed"]
    save(out/(arm+".json"),dict(design=sha(out/"design.json"),native=spec["native"],frozen_actor=sha(pub),bank=len(ds),
        verified=len(labels),decisions=accepted,wins_per_1000_rows=1000*groups["all"]["wins"]/accepted,
        groups=groups,episodes=sha(lab/(arm+"-episodes.json")),at=time.time()))


if __name__=="__main__":
    d=design()
    if sys.argv[-1] in d["arms"]:run_arm(sys.argv[-1])
    else:
        needed=("solver-practice-chains",) if paired else ("solver-practice","solver-practice-donors")
        while not all((reports/name/"result.json").exists() for name in needed) or not (reports/"cut-quality/before.json").exists():
            if read(run/"archetypes_state.json")["mastered"]:sys.exit(0)
            time.sleep(35)
        with (here/"native-study-slot.lock").open("a") as native_slot:
            fcntl.flock(native_slot,fcntl.LOCK_EX)
            for arm in d["arms"]:
                if not (out/(arm+".json")).exists():subprocess.run([sys.executable,"-u",__file__,*(["--pairs"] if paired else []),arm],check=True)
        save(out/"result.json",{arm:read(out/(arm+".json")) for arm in d["arms"]})
