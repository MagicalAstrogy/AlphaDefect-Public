"""Start and inspect the calibrated replacement using its verified provider and campaign identities."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

h=Path(__file__).resolve().parent;c=h.parent.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,remote,save
from provider import gate,name
from window import native
out=root/"python/runs/forestcraft_colab/performance_5000/hardware"

def read(path):
    return json.loads(path.read_text())

def invoke(task, *, name=name, h=h, out=out, unit="forestcraft-colab-monitor-gpu1"):
    gate()
    owner=read(c/"campaign-ownership.json")
    runtime=read(out/"candidate-runtime.json")
    assert runtime["bundle"]==owner["colab"][name]["release"]
    cutoff=None;rank0=None
    if task=="collect":
        anchor=h/"candidate-intent.json"
        if not anchor.exists():
            primary=native(2**31)
            assert primary["native"] and primary["audit"]
            used=set()
            with (out.parent.parent/"log.jsonl").open("rb") as f:
                for line in f:
                    if line.endswith(b"\n"):used.update(map(int,json.loads(line)["rank_lag"]))
            recent=native(max(0,primary["version"]-100))
            for update in recent["records"]:
                used.update(map(int,update["ranks"]))
            rank0=next(r for r in range(700,797,2) if r not in used and r+1 not in used)
            choice=read(out/"calibration.json")["chosen"]
            save(anchor,dict(rank0=rank0,cutoff=primary["version"],primary_pid=primary["pid"],choice=choice["device"],
                             envs=choice["envs_per_actor"],boot=owner["colab"][name]["boot"]))
        intent=read(anchor)
        assert intent["boot"]==owner["colab"][name]["boot"]
        rank0=intent["rank0"];cutoff=intent["cutoff"]
    script=r"""
from pathlib import Path
import fcntl,hashlib,json,os,subprocess,sys,time
b=Path('/content/sv_rl');w=b/'candidate'
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
assert (b/'.forestcraft-campaign-id').read_text().strip()==owner_tag and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
assert (b/'.forestcraft-weight-revision').read_text().strip()==digest
assert hashlib.sha256((w/'candidate-job.py').read_bytes()).hexdigest()==job_hash
def doc(p):return json.loads(p.read_text()) if p.is_file() else None
def put(p,v):
 tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(v,indent=2)+'\n');os.replace(tmp,p)
def live(pid,markers):
 cmd=Path('/proc')/str(pid)/'cmdline'
 if not cmd.is_file():return False
 args=[os.fsdecode(v) for v in cmd.read_bytes().split(bytes(1)) if v]
 return any(v in args for v in markers)
paths=[str(w/'candidate-job.py'),str(w/'calibrate-collector.py'),str(w/'release/game-v0.114.0/tools/remote/remote_actors.py')]
with (w/'pilot-start.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 result=doc(w/'pilot/calibration.json')
 if task=='status':
  pilot=doc(w/'pilot-start.json') or {};prod=doc(w/'collect-start.json') or {}
  partial={p.parent.name:doc(p) for p in sorted((w/'pilot').glob('*/measured.json'))}
  print(json.dumps(dict(pilot_live=live(pilot.get('pid',0),paths[:2]),pilot_start=pilot,production_live=live(prod.get('pid',0),[paths[0],paths[2]]),
        production_start=prod,preflight=doc(w/'preflight.json'),calibration=result,measurements=partial,
        current=doc(b/'runs/collector/collector.json'))));sys.exit()
 if task=='collect':assert result and rank0 is not None and cutoff is not None
 receipt=w/('pilot-start.json' if task=='calibrate' else 'collect-start.json');previous=doc(receipt)
 if previous:
  if task=='collect':assert rank0==previous['rank0'] and cutoff==previous['cutoff']
  if live(previous['pid'],paths) or (task=='calibrate' and result):
   print(json.dumps(previous));sys.exit()
 if task=='collect':
  pilot=doc(w/'pilot-start.json');assert not live(pilot['pid'],paths[:2])
  current_pid=b/'collector.pid'
  if current_pid.exists():assert not live(int(current_pid.read_text()),[paths[0],paths[2]])
 args=[sys.executable,'-I','-u',str(w/'candidate-job.py'),task]
 if task=='collect':args+=['--rank0',str(rank0)]
 logfile=w/('pilot.log' if task=='calibrate' else 'collector.log')
 with logfile.open('ab') as log:
  worker=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=log,cwd=b,start_new_session=True)
 rec=dict(pid=worker.pid,started=time.time(),boot=boot,release=digest,rank0=rank0,cutoff=cutoff,task=task)
 put(receipt,rec)
 if task=='collect':
  tmp=b/'collector.pid.next';tmp.write_text(str(worker.pid)+'\n');os.replace(tmp,b/'collector.pid')
 print(json.dumps(rec))
"""
    import hashlib
    options=dict(owner_tag=owner["tag"],boot=owner["colab"][name]["boot"],digest=runtime["bundle"],task=task,
                 rank0=rank0,cutoff=cutoff,job_hash=hashlib.sha256((h/"candidate-job.py").read_bytes()).hexdigest())
    value=json.loads(remote(name,"\n".join(k+"="+repr(v) for k,v in options.items())+"\n"+script,timeout=45))
    if task=="status":
        save(h/"candidate-status.json",value)
        if value.get("preflight"):save(out/"candidate-native-preflight.json",value["preflight"])
        if value.get("calibration"):save(out/"calibration.json",value["calibration"])
    else:
        save(out/(task+"-start.json"),value)
        if task=="collect":
            if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:
                subprocess.run(["systemd-run","--user","--unit="+unit,"--property=Restart=on-failure","--property=RestartSec=15",
                                sys.executable,str(c/"collector-monitor.py"),name],check=True)
    return value


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("task",choices=["calibrate","collect","status"]);a=ap.parse_args()
    v=invoke(a.task)
    if a.task=="status":
        print({k:v[k] for k in ("pilot_live","production_live")},list(v["measurements"]),bool(v["calibration"]))
    else:print(json.dumps(v))
