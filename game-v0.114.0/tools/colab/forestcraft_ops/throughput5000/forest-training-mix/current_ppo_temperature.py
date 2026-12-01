"""Compare matched PPO policies at the current native fix, using an identical full-state checkpoint."""
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"saved-property-registration"))
from package_properties import read,save,sha,run
native=t/"saved-property-registration"
work=here/"current-ppo-temperature"
out=run/"performance_5000/learning-diagnostics/current-ppo-temperature"
frozen=out.parent/"current-temperature"
release=read(native/"g4-release.json")
image=Path(release["directory"])/"extracted"
game=image/"game-v0.114.0"
checkpoint=work/"initial.pt"


def write_once(path,data):
    if path.is_file():
        assert read(path)==data, str(path)
    else:
        save(path,data)


def configure():
    dll=game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    assert sha(dll)==release["native"]
    os.environ.update(STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_DLL=str(dll),STS2_GAME_DIR=str(game/"game/v0.114.0"),
                      STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
                      DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.path.insert(0,str(game/"python"))


def design():
    work.mkdir(exist_ok=True);out.mkdir(exist_ok=True,parents=True)
    source=read(native/"g4-fenced-local.json")
    restored=read(native/"g4-cold-restore.json")
    assert restored["native"]==release["native"] and restored["version"]>source["version"]
    arc=native/"source-generation/state.tar"
    if not checkpoint.is_file():
        info=read(native/"source-generation/index.json")
        assert sha(arc)==info["state_sha256"]==source["state_sha"]
        with tarfile.open(arc) as container:
            with container.extractfile("runs/forestcraft/latest.pt") as old, tempfile.NamedTemporaryFile(dir=work,delete=False) as dest:
                shutil.copyfileobj(old,dest,1<<20);tmp=Path(dest.name)
            assert sha(tmp)==source["sha"]
            os.replace(tmp,checkpoint)
    assert sha(checkpoint)==source["sha"]
    course_path=work/"course.json"
    if course_path.is_file():
        course=read(course_path)
    else:
        with tarfile.open(arc) as container:
            course=json.load(container.extractfile("runs/forestcraft/archetypes_state.json"))
    # The freeze refreshes updated_time. Use the course stored alongside these weights.
    assert course.keys()==source["course"].keys()
    assert all(course[k]==source["course"][k] for k in course if k!="updated_time")
    assert course["epoch"]==0 and course["nostalgic_cards"] and course["full_card_pool"]
    write_once(work/"course.json",course)
    seed_set=[f"FOREST-MATCHED-TEMP-{source['version']}-{i:03d}" for i in range(192)]
    assert not set(seed_set)&set(read(frozen/"design.json")["seeds"])
    plan=dict(checkpoint=source["sha"],version=source["version"],steps=source["total_steps"],native=release["native"],
              package=release["bundle"],course=sha(work/"course.json"),archetypes=course["focus"],ascension=10,
              temperatures={"standard":1.,"both":.6},seed=40307155,seeds=seed_set,boss_seeds={},
              effective_steps=262144,batch_steps=16384,epochs=3,minibatch=32,grad_accum=64,
              primary="Paired full-run win difference for EMA on all 192 fresh seeds, with unfinished games counted.",
              secondary="The raw weights play the same official merged-greedy policy and the same 192 seeds.",
              paired_training="Both arms start with the same raw, Adam, Muon, EMA and course. Training policy temperature applies to both macro and combat logits in both the real actor and learner; configured exploration and rewards stay on their usual paths.",
              behavior_design=sha(frozen/"design.json"))
    write_once(out/"design.json",plan)
    return plan


def temperature():
    return float(os.environ.get("FORESTCRAFT_MATCHED_LOGIT_TEMPERATURE","1"))


def transform_policy():
    from sts2rl.model import PolicyValueNet
    value=temperature()
    assert value in (1.,.6)
    original=PolicyValueNet.forward_all
    if value==1. or getattr(original,"study_temperature",None)==value:
        return
    def forward(model,batch):
        logits,score,phi,extras=original(model,batch)
        return logits/value,score,phi,extras
    forward.study_temperature=value
    PolicyValueNet.forward_all=forward


def study_actor(rank,cfg,weights_path,queue,stop):
    configure()
    import numpy as np
    import torch
    from sts2rl.actor import run_actor
    cfg.seed=int(os.environ.get("FORESTCRAFT_STUDY_ACTOR_SEED",cfg.seed))
    torch.manual_seed(cfg.seed+rank);np.random.seed(cfg.seed+rank)
    transform_policy()
    run_actor(rank,cfg,weights_path,queue,stop)


def publish_for_local_actor(publish):
    def raw_only(net,path,version,progress,shaping,extra=None,*,actor_weights_only=False):
        assert not actor_weights_only
        actor_extra={k:v for k,v in (extra or {}).items() if k!="ema_state"}
        return publish(net,path,version,progress,shaping,actor_extra,actor_weights_only=False)
    return raw_only


def check(plan):
    configure()
    import pickle
    import numpy as np
    import torch
    from sts2rl.config import TrainConfig
    from sts2rl.features import collate_ragged,macro_rows
    from sts2rl.model import PolicyValueNet,load_state
    torch.set_num_threads(1)
    blob=torch.load(checkpoint,mmap=True,weights_only=False,map_location="cpu")
    assert blob["version"]==plan["version"] and blob["total_steps"]==plan["steps"]
    assert [len(x) for x in (blob["state"],blob["opt"]["state"],blob["muon"]["buf"],blob["ema"])]==[163,124,38,162]
    cfg=TrainConfig.from_args(["--config",str(image/release["config_member"])])
    net=PolicyValueNet(cfg.model).eval();load_state(net,blob["state"]);del blob
    with (t/"corpus/parity-corpus.pkl").open("rb") as stream:ragged=pickle.load(stream)["data"]
    macro=macro_rows(ragged.header,ragged.modes());rng=np.random.default_rng(30755)
    chosen=np.concatenate([rng.choice(np.flatnonzero(macro==flag),min(96,sum(macro==flag)),replace=False) for flag in (False,True)])
    assert len(chosen)>=150
    original=PolicyValueNet.forward_all
    os.environ["FORESTCRAFT_MATCHED_LOGIT_TEMPERATURE"]=".6"
    transform_policy()
    max_error=0.
    with torch.no_grad():
        for i in range(0,len(chosen),8):
            batch=collate_ragged(ragged.select(chosen[i:i+8])).to("cpu")
            base,v0,p0,e0=original(net,batch)
            mu,v1,p1=net.forward_phi(batch);target,v2,p2,e2=net.forward_all(batch)
            assert torch.equal(mu,target) and torch.equal(target,base/.6)
            assert torch.equal(v0,v1) and torch.equal(v1,v2) and torch.equal(p0,p1) and torch.equal(p1,p2)
            assert e0.keys()==e2.keys()
            for k,value in e0.items():
                if isinstance(value,torch.Tensor): assert torch.equal(value,e2[k])
            for before,after in zip(base.float(),target.float()):
                m=torch.isfinite(before);assert m.any() and torch.equal(m,torch.isfinite(after))
                expected=torch.log_softmax(before[m]/.6,-1)
                actual=torch.distributions.Categorical(logits=after).logits[m]
                max_error=max(max_error,float((actual-expected).abs().max()))
    assert max_error<2e-4
    write_once(out/"probability-check.json",dict(checkpoint=plan["checkpoint"],native=plan["native"],
               combat=int((~macro[chosen]).sum()),macro=int(macro[chosen].sum()),max_logprob_error=max_error,
               learner_matches_actor=True,values_aux_and_shaping_equal=True))


def train_arm(name,plan):
    configure()
    import numpy as np
    import torch
    from sts2rl import train
    script=importlib.util.spec_from_file_location("forest_short_branch",t/"short-study.py")
    helper=importlib.util.module_from_spec(script);script.loader.exec_module(helper)
    assert read(out/"probability-check.json")["learner_matches_actor"]
    os.environ["FORESTCRAFT_MATCHED_LOGIT_TEMPERATURE"]=str(plan["temperatures"][name])
    transform_policy();train.run_actor=study_actor
    blob=torch.load(checkpoint,mmap=True,weights_only=False,map_location="cpu")
    cfg=dict(blob["config"])
    assert cfg["max_policy_lag"]==6 and cfg["epochs"]==3 and cfg["minibatch"]*cfg["grad_accum"]==2048
    cfg.update(seed=plan["seed"],actors=1,envs_per_actor=2,local_cpu_actors=0,actor_threads=1,actor_nice=0,
               actor_device="cpu",learner_device="cpu",learner_threads=4,learner_compile=False,collate_workers=1,
               queue_steps=.15,bridge_port=0,minibatch=plan["minibatch"],grad_accum=plan["grad_accum"],
               checkpoint_write_ahead=0,save_every=1)
    np.random.seed(plan["seed"]);torch.manual_seed(plan["seed"])
    directory=work/name/"train";directory.mkdir(exist_ok=True,parents=True)
    for k in ("STS2_ACTOR_ENGINE_RECYCLE_MIB","STS2_RANK_CPUS","FORESTCRAFT_STUDY_ACTOR_SEED"):
        os.environ.pop(k,None)
    args=SimpleNamespace(batch_steps=plan["batch_steps"],budget=plan["effective_steps"],epochs=plan["epochs"],
                         checkpoint=checkpoint,course=work/"course.json",collection_timeout=300)
    recovery_path=work/"matched-restart.json"
    if recovery_path.is_file() and not (directory.parent/"short-training.json").is_file():
        recovery=read(recovery_path)
        assert read(out/"publication-check.json")["raw_state_equal"]
        args.disk_actor_weights=True
        train.publish=publish_for_local_actor(train.publish)
        latest=directory/"latest.pt"
        version=torch.load(latest,mmap=True,map_location="cpu",weights_only=False)["version"] if latest.is_file() else blob["version"]
        if version<recovery["version"]:
            args.limit_version=recovery["version"]
            helper.branch(args,blob,cfg,directory)
            del args.limit_version
        split=directory.parent/"restart-verified.json"
        if not split.is_file():
            mid=torch.load(latest,mmap=True,map_location="cpu",weights_only=False)
            assert mid["version"]==recovery["version"] and mid["obs_format"]==30
            groups=[len(x) for x in (mid["state"],mid["opt"]["state"],mid["muon"]["buf"],mid["ema"])]
            assert groups==[163,124,38,162]
            digest=sha(latest)
            if name=="standard":assert digest==recovery["control_sha"]
            write_once(split,dict(version=mid["version"],steps=mid["total_steps"],sha=digest,groups=groups,
                                  sampler_seed=recovery["sampler_seed"]))
            del mid
        os.environ["FORESTCRAFT_STUDY_ACTOR_SEED"]=str(recovery["sampler_seed"])
        os.environ["STS2_ACTOR_ENGINE_RECYCLE_MIB"]=str(recovery["recycle_after_split_mib"])
        np.random.seed(recovery["sampler_seed"]);torch.manual_seed(recovery["sampler_seed"])
    helper.branch(args,blob,cfg,directory)
    result=read(directory.parent/"short-training.json")
    assert result["effective_steps"]==plan["effective_steps"] and result["start_sha256"]==plan["checkpoint"]
    assert all(1<=k<=plan["epochs"] for k in result["epochs"])
    final=directory/"latest.pt"
    state=torch.load(final,mmap=True,map_location="cpu",weights_only=False)
    assert state["total_steps"]==plan["steps"]+plan["effective_steps"] and sha(final)==result["final_sha256"]
    assert [len(x) for x in (state["state"],state["opt"]["state"],state["muon"]["buf"],state["ema"])]==[163,124,38,162]
    for mode in ("ema","raw"):
        tag=name+"-"+mode
        path=work/(tag+".pt")
        if not path.exists():os.link(final,path)
        assert sha(path)==result["final_sha256"]
        write_once(work/(tag+".json"),dict(version=state["version"],steps=state["total_steps"],weights=mode,sha=result["final_sha256"]))
    write_once(out/(name+"-training.json"),dict(result,temperature=plan["temperatures"][name],training_config=sha(directory.parent/"training.json")))


def exam(tag,plan):
    sys.path.insert(0,str(t/"macro-cuts"))
    import quality
    quality.examine(tag,plan,lab=work,report=out,spec=release,loop_log=str(work/(tag+"-loops.jsonl")))


def compare(plan):
    import numpy as np
    rng=np.random.default_rng(3075506);pairs={}
    for mode in ("ema","raw"):
        groups=[]
        for name in ("standard","both"):
            tag=name+"-"+mode;path=out/(tag+"-runs.jsonl")
            assert sha(path)==read(out/(tag+".json"))["per_seed"]
            data={r["seed"]:int(r["win"]) for l in path.open() if (r:=json.loads(l))["kind"]=="run"}
            assert set(data)==set(plan["seeds"]);groups.append(data)
        delta=np.array([groups[1][s]-groups[0][s] for s in plan["seeds"]])
        ci=rng.choice(delta,(8000,len(delta))).mean(1)
        pairs[mode]=dict(wins=[sum(g.values()) for g in groups],gains=int((delta>0).sum()),losses=int((delta<0).sum()),
                         difference=delta.mean().item(),paired_seed_95=np.quantile(ci,[.025,.975]).tolist())
    write_once(out/"result.json",dict(design=sha(out/"design.json"),games=len(plan["seeds"]),pairs=pairs))


def schedule(plan):
    def launch(action):
        with (work/(action+".log")).open("ab") as log:
            subprocess.run([sys.executable,"-u",__file__,action],check=True,stdout=log,stderr=subprocess.STDOUT)
    def train_exclusively(action):
        with (t/"boss-confirmation/native-study-slot.lock").open("a") as native,(here/"local-study-memory.lock").open("a") as memory:
            fcntl.flock(native,fcntl.LOCK_EX);fcntl.flock(memory,fcntl.LOCK_EX)
            if (work/"matched-restart.json").is_file():
                # The previous local learner peaked at 4.65 GiB. Leave space for the workstation's live training connections.
                while True:
                    available=next(int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:"))
                    if available>=6*1024**2:break
                    if read(run/"archetypes_state.json")["mastered"]:return
                    time.sleep(20)
            launch(action)
    # The standard branch is the matched control irrespective of the frozen sampling result.
    if not (out/"standard-training.json").exists() and not read(run/"archetypes_state.json")["mastered"]:
        train_exclusively("standard")
    # Use all paired frozen games before selecting the treatment for on-policy training.
    while not (frozen/"result.json").exists():
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(30)
    behavior=read(frozen/"result.json")
    gains={k:v["wins_per_10000_steps"] for k,v in behavior["arms"].items()}
    if gains["both"]<=gains["standard"]:
        write_once(out/"behavior-outcome.json",dict(evidence=sha(frozen/"result.json"),wins_per_10000_steps=gains))
        return
    if read(run/"archetypes_state.json")["mastered"]:return
    if not (out/"both-training.json").exists():
        train_exclusively("both")
    control=read(work/"standard/training.json");test=read(work/"both/training.json")
    assert {k for k in control if control[k]!=test[k]}=={"run_dir"}
    with (t/"boss-confirmation/native-study-slot.lock").open("a") as slot:
        fcntl.flock(slot,fcntl.LOCK_EX)
        for mode in ("ema","raw"):
            for name in ("standard","both"):
                tag=name+"-"+mode
                if not (out/(tag+".json")).exists():launch(tag)
    compare(plan)


if __name__=="__main__":
    plan=design();action=sys.argv[-1]
    if action=="check":check(plan)
    elif action=="schedule":schedule(plan)
    elif action in ("standard","both"):train_arm(action,plan)
    elif action in {f"{a}-{m}" for a in ("standard","both") for m in ("ema","raw")}:exam(action,plan)
    elif action=="prepare":print(plan["version"],plan["steps"],len(plan["seeds"]))
    else:raise SystemExit("Unexpected study action")
