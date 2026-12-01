"""Retire buffered trajectories from the interrupted learner and re-open ordinary collector sessions."""
import fcntl
import importlib
import json
import subprocess
import sys
import time
from prepare import here,t,c,old,record,read,origin,run
sys.path.insert(0,str(t/"glade-lesson"))
import tpu_roll
m=tpu_roll.m
def cpu(role,action):
    proof=read(old/(role+"-process.json"))
    body="""
import hashlib,json,os,subprocess,time
from pathlib import Path
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert boot==proof["boot"]==physical["boot"]
with (Path(physical["remote_directory"])/"Sts2Headless.dll").open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==proof["native"]
unit=proof["service"]
def mainpid():return int(subprocess.check_output(["systemctl","show",unit,"-p","MainPID","--value"],text=True).strip())
pid=mainpid();rank=500 if role=="gce" else 600
if pid:
 args=[os.fsdecode(x) for x in (Path("/proc")/str(pid)/"cmdline").read_bytes().split(bytes([0])) if x]
 assert any(x.endswith('/remote_actors.py') for x in args) and int(args[args.index('--rank0')+1])==rank
 assert int(args[args.index('--actors')+1])*int(args[args.index('--envs')+1])==proof["worlds"]
if action=="hold":
 if pid:subprocess.run(["sudo","-n","systemctl","stop",unit],check=True,timeout=110)
 assert mainpid()==0
elif action=="resume":
 if not pid:subprocess.run(["sudo","-n","systemctl","start",unit],check=True,timeout=90)
 assert mainpid()>0 and mainpid()!=held["old"]
print(json.dumps(dict(boot=boot,unit=unit,old=pid,now=mainpid(),rank=rank,at=time.time())))
"""
    held=read(here/(role+'-held.json')) if (here/(role+'-held.json')).exists() else {}
    params=dict(role=role,proof=proof,physical=read(old/(role+"-preflight.json")),action=action,held=held)
    code='\n'.join(k+'='+repr(v) for k,v in params.items())+'\n'+body
    return json.loads(m.remote(role,code,timeout=155))
def one(role,action):
    tag=role+("-held" if action=="hold" else "-resumed")
    if (here/(tag+".json")).exists():return
    if role in ("gce","aws"):
        record(tag,cpu(role,action));return
    if action=="hold":
        tpu_roll.management()
        actual=tpu_roll.current()
        assert actual["boot"]==read(old/"tpu-admission.json")["native_mappings"].get("boot",read(t/"tpu-v6e1/host.json")["boot"])
        if not (here/"tpu-before.json").exists():
            assert actual["entry"] and actual["release"]==read(old/"tpu-release.json")["bundle"]
            record("tpu-before",actual)
        saved=read(here/"tpu-before.json")
        # Idempotent if the normal TERM already completed after a lost acknowledgement.
        assert saved["pid"]==actual["pid"] and saved["boot"]==actual["boot"]
        proof=tpu_roll.adaptive.wait_empty(saved["pid"],saved["entry"])
        assert proof["old_session_empty"];record(tag,proof)
    else:
        saved=read(here/"tpu-before.json")
        actual=tpu_roll.current()
        if actual["entry"]:
            assert actual["pid"]!=saved["pid"] and actual["release"]==saved["release"]
            record(tag,dict(pid=actual["pid"],time=time.time()));return
        start=read(here/"g4-started.json")
        plan=dict(saved["shape"],baseline_version=start["version"],time=time.time())
        record(tag,tpu_roll.pipeline.activate(plan,read(old/"tpu-release.json")["package"]))
if __name__=="__main__":
    role,action=sys.argv[1:]
    assert role in ("tpu","gce","aws") and action in ("hold","resume")
    with (here/(role+"-action.lock")).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX);one(role,action)
