"""Repeat the interrupted host-side fit and compare complete single-model runs on the same local CPU."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from prepare import here,t,run,spec,read,save,sha,record
from student_study import lab

work=lab/"local"
project=Path(spec["directory"])/"extracted/game-v0.114.0"
native=project/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
exam=work/"exam"

def setup():
    work.mkdir(exist_ok=True);exam.mkdir(exist_ok=True)
    original=read(lab/"student-plan.json")
    local=dict(original,boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
         runtime_stage=str(project.parent),threads=3,replicated_design=sha(lab/"student-plan.json"),
         interrupted=read(here/"student-released.json"),execution="local CPU after the TPU resumed on-policy collection")
    paths={"student-corpus.tar":lab/"positions.tar"}
    for q in local["teachers"]:
        src=here/"v25130/ema.gz" if q["version"]==25130 else lab/("v"+str(q["version"])+".gz")
        assert sha(src)==q["compressed_sha"];paths[q["archive"]]=src
    assert sha(paths["student-corpus.tar"])==local["bundle"] and sha(native)==local["native"]
    for name,src in paths.items():
        dst=work/name
        if not dst.exists():dst.symlink_to(src)
        assert dst.samefile(src)
    code=work/"student_fit_guest.py";source=here/"student_fit_guest.py"
    if not code.exists() or sha(code)!=sha(source):shutil.copyfile(source,code)
    d=work/"student-plan.json"
    if d.exists():assert read(d)==local
    else:save(d,local)
    return local

def fit():
    plan=setup();p=work/"single-student/result.json"
    env=dict(os.environ,OMP_NUM_THREADS=str(plan["threads"]),MKL_NUM_THREADS=str(plan["threads"]),OPENBLAS_NUM_THREADS="1")
    if not p.exists():
        subprocess.run([sys.executable,"-I","-u",str(work/"student_fit_guest.py")],env=env,check=True)
    f=read(p);assert f["weights"]==sha(p.parent/"student.pt") and f["plan"]==sha(work/"student-plan.json")
    record("local-student-fit",f)

def evaluate(arm):
    d=read(here/"student-exam-plan.json");local=read(work/"student-plan.json")
    assert arm in d["arms"] and local["native"]==d["native"]==sha(native)
    weights={"student":work/"single-student/student.pt","parent":here/"v25130/ema.pt","recovered":here/"standby-eval-ema.pt"}[arm]
    expected={"student":read(here/"local-student-fit.json")["weights"],"parent":read(here/"v25130/design.json")["weights"],
              "recovered":read(here/"standby-eval-design.json")["weights"]}[arm]
    assert sha(weights)==expected
    seedlist=d["seeds"]
    target=exam/(arm+".jsonl")
    rows={r["seed"]:r for line in target.open() if (r:=json.loads(line))} if target.exists() else {}
    assert set(rows)<=set(seedlist)
    order=iter(s for s in seedlist if s not in rows)
    os.environ.update(STS2_DOTNET=str(project.parent/"dotnet/dotnet"),STS2_GAME_DIR=str(project/"game/v0.114.0"),
        STS2_DLL=str(native),STS2_VOCAB=str(project/"engine/catalog/vocab.txt"),
        STS2_NO_DOWNSIDE_RELICS=str(project/"engine/catalog/no_downside_relics.txt"),
        DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0,str(project/"python"))
    import threading,torch,signal
    from sts2rl.config import TrainConfig
    from sts2rl.model import PolicyValueNet,load_state
    from sts2rl.evaluator import MODE_RUN,play
    cfg=TrainConfig.from_args(["--config",str(project.parent/spec["config_member"])])
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    net=PolicyValueNet(cfg.model).eval();ck=torch.load(weights,map_location="cpu",weights_only=False,mmap=True)
    load_state(net,ck["state"]);del ck
    stop=threading.Event();signal.signal(signal.SIGTERM,lambda *_:stop.set())
    def next_task():
        seed=next(order,None)
        if not seed:return None
        return dict(mode="run",character=cfg.character,ascension=10,seed=seed,archetypes=d["archetypes"],
                    route_summary=cfg.route_summary,snapshots=True,privileged=False,obs_format=30,**cfg.cut_flags(evaluating=True)),MODE_RUN,"run"
    def finish(r):
        assert r["seed"] in seedlist and r["seed"] not in rows and r["archetypes"]==d["archetypes"]
        row={k:r[k] for k in ("seed","win","stuck","finished","act","floor")}
        rows[r["seed"]]=row
        with target.open("a") as f:f.write(json.dumps(row)+"\n")
    with torch.inference_mode():
        play(net,"cpu",next_task,3,stop,on_result=finish,policy=dict(merge=True),time_cap=cfg.eval_time_cap,
             caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight))
    if set(rows)!=set(seedlist):
        raise RuntimeError("Local comparison interrupted; resume from the recorded complete games")
    record("local-student-exam-"+arm,dict(design=sha(here/"student-exam-plan.json"),weights=expected,
          native=sha(native),n=len(rows),wins=sum(r["win"] for r in rows.values()),stuck=sum(r["stuck"] for r in rows.values()),
          records=sha(target),at=time.time()))

def summary():
    import numpy as np
    d=read(here/"student-exam-plan.json");seeds=d["seeds"];tables={}
    for arm in d["arms"]:
        r=read(here/("local-student-exam-"+arm+".json"));f=exam/(arm+".jsonl")
        assert r["n"]==len(seeds) and sha(f)==r["records"]
        tables[arm]={r["seed"]:r for line in f.open() if (r:=json.loads(line))}
        assert set(tables[arm])==set(seeds)
    pairs={}
    for arm in ["parent","recovered"]:
        delta=np.array([int(tables["student"][s]["win"])-int(tables[arm][s]["win"]) for s in seeds])
        interval=np.random.default_rng(162073).choice(delta,(8000,len(delta))).mean(1)
        pairs[arm]=dict(gained=int(sum(delta>0)),lost=int(sum(delta<0)),difference=float(delta.mean()),
             paired_bootstrap_95=np.quantile(interval,[.025,.975]).tolist())
    record("local-student-exam-result",dict(games=len(seeds),design=sha(here/"student-exam-plan.json"),
           wins={k:sum(r["win"] for r in table.values()) for k,table in tables.items()},pairs=pairs,at=time.time()))

if __name__=="__main__":
    if len(sys.argv)>1:evaluate(sys.argv[1])
    else:
        # Each memory-intensive local study runs alone, across both previous experiment queues.
        with (t/"boss-confirmation/native-study-slot.lock").open("a") as one, (t/"forest-training-mix/local-study-memory.lock").open("a") as two:
            fcntl.flock(one,fcntl.LOCK_EX);fcntl.flock(two,fcntl.LOCK_EX)
            fit()
            for arm in ("student","parent","recovered"):
                if not (here/("local-student-exam-"+arm+".json")).is_file():
                    subprocess.run([sys.executable,"-u",__file__,arm],check=True)
            summary()
