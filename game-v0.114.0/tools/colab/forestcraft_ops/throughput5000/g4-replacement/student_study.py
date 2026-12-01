"""Run a recoverable single-policy distillation trial on the existing Colab TPU host during the G4 outage."""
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
import time
from prepare import here, t, run, spec, read, save, sha, record
from standby_exam import m

lab = here / "single-student"
lab.mkdir(exist_ok=True)
versions = (22065,23820,25130)
source_policy = run / "performance_5000/learning-diagnostics/probability-ensemble/design.json"


def stage_weights():
    import torch
    pinned = {d["version"]:d for d in read(source_policy)["members"]}
    files = (t/"macro-cuts/quality/after.pt",t/"pair-practice/checkpoints/before.pt",t/"pair-practice/checkpoints/after.pt")
    desc = []
    for v,src in zip(versions,files):
        if (here/"stop-standby-eval").exists():return
        if v==25130:
            q=read(here/"v25130/design.json")
            archive=here/"v25130/ema.gz"
            member=dict(version=v,checkpoint=q["checkpoint"],weights=q["weights"],compressed_sha=q["compressed_sha"],
                        archive="v25130-eval-ema.gz")
        else:
            assert sha(src)==pinned[v]["sha"]
            weights=lab/f"v{v}.pt";archive=lab/f"v{v}.gz"
            if not weights.is_file():
                ck=torch.load(src,map_location="cpu",mmap=True,weights_only=False)
                state={k:ck["ema"].get(k,x).to(x.dtype) for k,x in ck["state"].items()}
                assert len(state)==163 and len(ck["ema"])==162 and ck["version"]==v
                tmp=weights.with_suffix(".new");torch.save(dict(state=state,version=v,checkpoint=pinned[v]["sha"]),tmp)
                os.replace(tmp,weights);del ck,state
            if not archive.is_file():
                tmp=archive.with_suffix(".packing")
                with weights.open("rb") as inp,tmp.open("wb") as out,gzip.GzipFile(fileobj=out,mode="wb",filename="",mtime=0,compresslevel=1) as f:
                    shutil.copyfileobj(inp,f,4<<20)
                os.replace(tmp,archive)
            member=dict(version=v,checkpoint=pinned[v]["sha"],weights=sha(weights),
                        compressed_sha=sha(archive),archive="student-ema-"+str(v)+".gz")
        assert member["checkpoint"]==pinned[v]["sha"]
        m.transfer(member["archive"],archive)
        desc.append(member)
    save(lab/"teachers.json",desc)


def data():
    d=read(here/"positions-plan.json")
    # Preselected before the labels or any whole-game student outcomes are available.
    expected={r["seed"]:r for r in d["seeds"] if int(r["seed"].rsplit("-",1)[1])<64}
    docs={}
    for role in ("aws","gce"):
        path=here/"positions"/role/"receipts.json"
        if path.exists():docs.update({r["seed"]:r for r in read(path) if r["seed"] in expected})
    if set(docs)!=set(expected):return
    bundle=lab/"positions.tar";members=[]
    with tarfile.open(bundle.with_suffix(".next"),"w") as tar:
        for seed,s in sorted(docs.items()):
            assert s["split"]==expected[seed]["split"]
            if not s["n"]:continue
            src=here/"positions"/s["role"]/(seed+".pkl.gz")
            assert sha(src)==s["sha"]
            tar.add(src,arcname=src.name,recursive=False)
            members.append(dict(file=src.name,sha=s["sha"],split=s["split"],n=s["n"]))
    os.replace(bundle.with_suffix(".next"),bundle)
    cfg=read(Path(spec["directory"])/"extracted"/spec["config_member"])
    return dict(parents=sha(source_policy),checkpoint=d["checkpoint"],version=d["version"],native=d["native"],
                boot=read(here/"tpu-before.json")["boot"],runtime_stage=read(t/"closed-hand/tpu-release.json")["runtime_stage"],
                model=cfg["model"],teachers=read(lab/"teachers.json"),games=members,prescribed=len(docs),
                origin=sha(here/"positions-plan.json"),bundle=sha(bundle),steps=384,batch=128,lr=.00003,
                threads=10,seed=429786,held_n=2048,label_batch=128,
                test="Mean of the three previously identified EMA probabilities. Start the single student at v25130. Hold out entire independent games and preserve its original scalar value on the sampled observations. Compare whole-run victories on fresh unused seeds before considering any training change.")


def launch():
    stage_weights()
    while not (here/"stop-standby-eval").exists():
        d=data()
        if d:break
        time.sleep(15)
    else:return
    save(lab/"student-plan.json",d)
    for member,src in (("student-corpus.tar",lab/"positions.tar"),("student-plan.json",lab/"student-plan.json"),
                       ("student_fit_guest.py",here/"student_fit_guest.py")):
        if (here/"stop-standby-eval").exists():return
        m.transfer(member,src)
    with (here/"tpu-use.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (here/"stop-standby-eval").exists():return
        s=m.call("""
import psutil
dir=w/"single-student";dir.mkdir(exist_ok=True)
pids=dir/"start.json";entry=w/"student_fit_guest.py"
assert sha(entry)==entry_sha and sha(w/"student-plan.json")==plan_sha
if pids.exists():
 previous=json.loads(pids.read_text());pid=previous["pid"]
 if (dir/"result.json").exists() or (psutil.pid_exists(pid) and psutil.Process(pid).status()!="zombie" and str(entry) in psutil.Process(pid).cmdline()):
  print(json.dumps(previous));sys.exit()
env=dict(os.environ,OMP_NUM_THREADS="10",MKL_NUM_THREADS="10",OPENBLAS_NUM_THREADS="1",PYTHONUNBUFFERED="1")
with (dir/"fit.log").open("ab") as output:
 p=subprocess.Popen(["nice","-n","12",str(w/"xla-env312/bin/python"),"-I","-u",str(entry)],env=env,cwd=dir,stdout=output,
       stderr=output,stdin=subprocess.DEVNULL,start_new_session=True)
s=dict(pid=p.pid,birth=psutil.Process(p.pid).create_time(),entry=str(entry),boot=expected_boot,at=time.time(),plan=plan_sha)
pids.write_text(json.dumps(s));print(json.dumps(s))
""",entry_sha=sha(here/"student_fit_guest.py"),plan_sha=sha(lab/"student-plan.json"))
        record("student-started",s)


def stop_for_training():
    if not (here/"student-started.json").exists():return
    q=m.call("""
import psutil,signal
dir=w/"single-student";s=json.loads((dir/"start.json").read_text());p=s["pid"]
assert s==saved and s["entry"]==str(w/"student_fit_guest.py")
if psutil.pid_exists(p) and psutil.Process(p).status()!="zombie":
 proc=psutil.Process(p);assert proc.create_time()==s["birth"] and s["entry"] in proc.cmdline() and os.getsid(p)==p
 proc.terminate()
 try:proc.wait(10)
 except psutil.TimeoutExpired:proc.kill();proc.wait(5)
print(json.dumps(dict(boot=expected_boot,pid=p,complete=(dir/"result.json").exists(),at=time.time())))
""",saved=read(here/"student-started.json"))
    record("student-released",q)


def observe():
    q=m.call("""
import psutil
d=w/"single-student";pid=receipt["pid"]
q=lambda p:json.loads(p.read_text()) if p.is_file() else None
complete=q(d/"result.json");alive=psutil.pid_exists(pid) and psutil.Process(pid).status()!="zombie" and receipt["entry"] in psutil.Process(pid).cmdline()
lines=(d/"fit.log").read_text(errors="replace").splitlines()
print(json.dumps(dict(alive=alive,status=q(d/"status.json"),result=complete,error=lines[-1][:240] if lines else None)))
""",receipt=read(here/"student-started.json"))
    record("student-field",q)
    if not q["result"]:return q["alive"]
    result=q["result"];dest=lab/"student.pt"
    program=m.code('sys.stdout.buffer.write((w/"single-student/student.pt").read_bytes())')
    if not dest.exists():
        import shlex
        tmp=dest.with_suffix(".received")
        with tmp.open("wb") as f:
            subprocess.run(m.ssh(m.name)+[shlex.join(["python3","-c",program])],stdout=f,check=True,timeout=240)
        assert sha(tmp)==result["weights"] and tmp.stat().st_size==result["bytes"];os.replace(tmp,dest)
    assert sha(dest)==result["weights"]
    record("student-fit",result)
    return False


def main():
    if not (here/"student-started.json").exists():launch()
    while (here/"student-started.json").exists() and observe():
        if (here/"student-released.json").is_file():return
        time.sleep(20)


if __name__=="__main__":
    main()
