"""Pin the exact committed generation of the stopped canonical G4 before a simulator lifecycle update."""
import importlib,json,os,subprocess,sys
from pathlib import Path
from controller import d,c,name,out,read,remote_program,remote,save
q=remote_program(r'''
import psutil
r=b/"runs/forestcraft";p=psutil.Process(int((b/"forestcraft-job.pid").read_text()));alarm=json.loads((w/"paused-for-memory.json").read_text())
assert alarm["pid"]==p.pid==101509 and p.status()==psutil.STATUS_STOPPED and os.getpgid(p.pid)==p.pid
s=json.loads((r/"status.json").read_text());prog=json.loads((r/"eval_progress.json").read_text());course=json.loads((r/"archetypes_state.json").read_text())
with (r/"log.jsonl").open("rb") as f:f.seek(-300000,2);last=json.loads(f.read().splitlines()[-1])
assert last["version"]==s["version"]==5580 and last["total_steps"]==s["total_steps"]==91598079
assert not course["mastered"] and not (r/".eval_pending.json").exists()
with (r/"eval.jsonl").open("rb") as f:f.seek(-240000,2);completed=json.loads(f.read().splitlines()[-1])["version"]
if prog["done"]!=prog["total"]:
 assert prog["version"]==s["version"] and prog["done"]==0 and (r/".eval_snapshot.pt").is_file()
 snap=w/"memory-eval-v5580.pt"
 if not snap.exists():os.link(r/".eval_snapshot.pt",snap)
 eval_sha=sha(snap)
else:eval_sha=None
pin=w/"memory-boundary-v5580.pt"
if not pin.exists():os.link(r/"latest.pt",pin)
assert pin.samefile(r/"latest.pt")
doc=dict(boot=boot,pid=p.pid,version=s["version"],total_steps=s["total_steps"],checkpoint=sha(pin),course=course,
 evaluation=completed,scheduled_exam=dict(version=prog["version"],done=prog["done"],total=prog["total"],snapshot=eval_sha),config_sha=sha(b/"memory-update/train-config.json"),pid_start=p.create_time(),at=time.time())
profile=b/"recovery/profile.json";prev=w/"pre-memory-profile.json"
if not prev.exists():shutil.copyfile(profile,prev)
print(json.dumps(doc))
''')
v=json.loads(remote(name,q,timeout=50));save(out/"memory-fenced.json",v);print("Fenced",v["version"],v["checkpoint"],flush=True)
m=importlib.import_module("verify-handoff");m.force_sync()
subprocess.run([sys.executable,str(c/"freeze-recovery.py")],check=True,timeout=150)
generation=read(m.run.parent/".forestcraft_recovery/current/recovery.json")
assert generation["version"]==v["version"] and generation["sha256"]==v["checkpoint"]
import torch
ck=torch.load(m.run/"latest.pt",weights_only=False,map_location="cpu",mmap=True)
assert ck["version"]==v["version"] and ck["total_steps"]==v["total_steps"] and ck["obs_format"]==30
v.update(model=len(ck["state"]),adam=len(ck["opt"]["state"]),muon=len(ck["muon"]["buf"]),ema=len(ck["ema"]))
assert all(v[k]>0 for k in ("model","adam","muon","ema"))
pin=d/"source-generations"/"g4-memory-boundary-v5580.pt"
if not pin.is_file():
 import errno,hashlib,shutil
 try:os.link(m.run/"latest.pt",pin)
 except OSError as exc:
  if exc.errno!=errno.EXDEV:raise
  part=pin.with_suffix(".partial");shutil.copyfile(m.run/"latest.pt",part)
  with part.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==v["checkpoint"]
  os.replace(part,pin)
save(out/"memory-fenced-local.json",v);print("Locally verified committed policy and optimizer",v["version"],flush=True)
