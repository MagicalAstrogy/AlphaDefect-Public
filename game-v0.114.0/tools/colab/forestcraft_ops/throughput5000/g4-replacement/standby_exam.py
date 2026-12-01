"""Use the existing TPU for an independent full-run exam until ordinary collection resumes."""
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import time
from prepare import here,t,c,run,spec,index,record,read,save,sha
import roles
m=roles.m
def setup():
    import torch
    weights=here/"standby-eval-ema.pt";compressed=here/"standby-eval-ema.gz"
    if not weights.exists():
        src=run.parent/".forestcraft_recovery"/f"v{index['version']}-{index['checkpoint_sha256'][:12]}"/"forestcraft/latest.pt"
        assert sha(src)==index["checkpoint_sha256"]
        ck=torch.load(src,mmap=True,weights_only=False,map_location="cpu")
        assert len(ck["state"])==163 and len(ck["ema"])==162
        data={k:ck["ema"].get(k,v).to(v.dtype) for k,v in ck["state"].items()}
        tmp=weights.with_suffix(".tmp");torch.save(dict(checkpoint=sha(src),version=ck["version"],state=data),tmp);tmp.replace(weights)
    if not compressed.exists():
        tmp=compressed.with_suffix(".tmp")
        with tmp.open("wb") as dst,gzip.GzipFile(filename="",fileobj=dst,mode="wb",compresslevel=1,mtime=0) as pack,weights.open("rb") as origin:
            shutil.copyfileobj(origin,pack,4<<20)
        tmp.replace(compressed)
    old=read(here/"tpu-before.json");source=read(t/"closed-hand/tpu-release.json")
    design=dict(native=spec["native"],version=index["version"],checkpoint=index["checkpoint_sha256"],weights=sha(weights),compressed_sha=sha(compressed),
           tpu_boot=old["boot"],runtime_stage=source["runtime_stage"],config_member=source["config_member"],device="single assigned v6e-1",
           seeds=[f"FOREST-RECOVERY-SUPPLEMENT-{n:03d}" for n in range(240)],games=240,ascension=10,
           purpose="Independent performance of the last portable single-model EMA while the G4 is unavailable. Count every prescribed seed if complete. Never count these games as formal mastery or PPO updates.")
    record("standby-eval-design",design)
    for file in ("standby-eval-ema.gz","standby-eval-design.json","standby_eval_guest.py"):
        if (here/"stop-standby-eval").exists():return
        m.transfer(file,here/file)
    with (here/"tpu-use.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (here/"stop-standby-eval").exists() or (here/"tpu-resumed.json").exists():return
        started=m.call('''
import importlib.util,psutil
assert expected_boot==design["tpu_boot"] and sha(w/"standby_eval_guest.py")==script
assert not any(p.name()=="dotnet" and any("Sts2Headless" in x for x in p.cmdline()) for p in psutil.process_iter() if p.is_running() and p.status()!="zombie")
entry=w/"standby_eval_guest.py";prev=w/"standby-exam-pid.json"
if prev.exists():
 prior=json.loads(prev.read_text())
 if psutil.pid_exists(prior["pid"]) and str(entry) in psutil.Process(prior["pid"]).cmdline():
  print(json.dumps(prior));sys.exit()
hostspec=importlib.util.spec_from_file_location("host",w/"tpu_host.py");host=importlib.util.module_from_spec(hostspec);hostspec.loader.exec_module(host)
host.rt=w/design["runtime_stage"];host.game=host.rt/"game-v0.114.0"
env=host.env_base();env["STS2_DLL"]=str(host.game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll");assert sha(Path(env["STS2_DLL"]))==design["native"]
with (w/"standby-exam.log").open("ab") as log:
 p=subprocess.Popen([str(w/"xla-env312/bin/python"),"-I","-u",str(entry)],cwd=w,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
data=dict(pid=p.pid,entry=str(entry),birth=psutil.Process(p.pid).create_time(),boot=expected_boot,at=time.time())
prev.write_text(json.dumps(data));print(json.dumps(data))
''',design=design,script=sha(here/"standby_eval_guest.py"))
        record("standby-eval-started",started)
def harvest():
    d=m.call('''
f=w/"standby-eval-results.jsonl"
rows=[json.loads(l) for l in f.open("rb") if l.endswith(bytes([10]))] if f.is_file() else []
live=w/"standby-eval-live.json";end=w/"standby-eval-end.json";print(json.dumps(dict(rows=rows,live=json.loads(live.read_text()) if live.exists() else None,end=json.loads(end.read_text()) if end.exists() else None)))
''')
    rows=d.pop("rows");design=read(here/"standby-eval-design.json")
    assert len(rows)==len({x["seed"] for x in rows}) and all(x["seed"] in design["seeds"] for x in rows)
    save(here/"standby-eval-runs.json",rows)
    record("standby-eval-field",dict(d,n=len(rows),full=len(rows)==len(design["seeds"]),wins=sum(x["win"] for x in rows),
             stuck=sum(x["stuck"] for x in rows),finished=sum(x["finished"] for x in rows),records=sha(here/"standby-eval-runs.json"),at=time.time()))
    return d.get("end") is not None or len(rows)==len(design["seeds"])
def stop_for_training():
    (here/"stop-standby-eval").touch()
    with (here/"tpu-use.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import student_study
        student_study.stop_for_training()
        if not (here/"standby-eval-started.json").is_file():return
        s=read(here/"standby-active.json") if (here/"standby-active.json").exists() else read(here/"standby-eval-started.json")
        r=m.call('''
import signal,psutil
pid=prior["pid"];entry=prior["entry"]
allowed=[w/"standby_eval_guest.py",*(w/("standby-assessment-v"+str(v))/"standby_eval_guest.py" for v in (25130,24444))]
allowed.extend(w/("student-evaluation-"+arm)/"standby_eval_guest.py" for arm in ("parent","recovered","student"))
assert Path(entry) in allowed
assert prior["boot"]==expected_boot and prior["entry"]==entry
if psutil.pid_exists(pid):
 p=psutil.Process(pid)
 if p.status()!="zombie":
  assert p.create_time()==prior["birth"] and os.getsid(pid)==pid and entry in p.cmdline()
  os.kill(pid,signal.SIGTERM)
def members():
 a=[]
 for p in psutil.process_iter(["pid","status"]):
  try:
   if p.status()!="zombie" and os.getsid(p.pid)==pid:a.append(p)
  except (OSError,psutil.Error):pass
 return a
until=time.monotonic()+22
while members() and time.monotonic()<until:time.sleep(.3)
left=members()
if left:
 for p in left:
  assert p.pid==pid or any("Sts2Headless.dll" in x for x in p.cmdline())
 for p in reversed(left):
  try:p.kill()
  except psutil.NoSuchProcess:pass
 time.sleep(.4)
print(json.dumps(dict(boot=expected_boot,empty=not members(),at=time.time())))
''',prior=s)
        assert r["empty"];record("standby-eval-released",r);harvest()
        if "assessment_arm" in s:
            import student_exam
            student_exam.harvest(s["assessment_arm"])
        elif "version" in s:
            import earlier_emas
            earlier_emas.harvest(s["version"])
def main():
    if not (here/"standby-eval-started.json").exists():setup()
    while (here/"standby-eval-started.json").exists() and not (here/"stop-standby-eval").exists():
        if harvest():return
        time.sleep(25)
if __name__=="__main__":main()
