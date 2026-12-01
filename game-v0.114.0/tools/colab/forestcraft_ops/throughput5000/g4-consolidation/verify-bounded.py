import json,sys,time,hashlib
from pathlib import Path
from controller import c,d,name,out,read,remote,remote_program,save,upload
sys.path.insert(0,str(d.parent/"hardware"))
from window import native
s=read(out/"bounded-engine-start.json");original=read(out/"memory-fenced-local.json")
f=d/"engine-memory-telemetry.py";upload(f.name,f,hashlib.sha256(f.read_bytes()).hexdigest())
q=remote_program(r'''
import psutil
r=b/"runs/forestcraft";scope=b/stage
p=psutil.Process(pid);assert pid==int((b/"forestcraft-job.pid").read_text()) and p.environ()["STS2_ACTOR_ENGINE_RECYCLE_MIB"]=="520"
f=scope/"memory-telemetry-launch.json"
if not f.exists():
 with (scope/"memory-telemetry.log").open("ab") as log:
  ch=subprocess.Popen([sys.executable,"-I","-u",str(w/"engine-memory-telemetry.py"),str(pid),boot,stage],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 tmp=f.with_suffix(".tmp");tmp.write_text(json.dumps(dict(pid=ch.pid,time=time.time())));os.replace(tmp,f)
loaded=json.loads((scope/"loaded-checkpoint.json").read_text());assert loaded["version"]==cut and all(loaded[k] for k in ("model_equal","optimizer_state_equal","ema_equal","muon_equal"))
actual=json.loads((r/"eval_progress.json").read_text());assert actual["version"]==cut
old=w/"memory-eval-v5580.pt";current=r/".eval_snapshot.pt"
a,h=sha(old),sha(current);tensor_check=(a==h)
if not tensor_check:
 import torch
 x=torch.load(old,weights_only=True,mmap=True,map_location="cpu");y=torch.load(current,weights_only=True,mmap=True,map_location="cpu")
 tensor_check=x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x)
assert tensor_check
print(json.dumps(dict(boot=boot,pid=pid,loaded=loaded,telemetry=json.loads(f.read_text()),exam_version=actual["version"],
 original_eval_sha=a,resumed_eval_sha=h,eval_tensors_equal=tensor_check,at=time.time())))
''',cut=s["version"],pid=s["pid"],stage=s["stage"])
receipt=json.loads(remote(name,q,timeout=80));save(out/"bounded-restoration.json",receipt)
expected=[*map(str,range(8)),"500","501","502","600","601"];firsts={}
deadline=time.monotonic()+640
while time.monotonic()<deadline:
 n=native(s["version"]+1,node=name);assert n["pid"]==s["pid"]
 for v in n["records"]:
  if v["epochs"]<=0 or v["skipped"] or v["rows"]!=sum(rr[0] for rr in v["ranks"].values()):continue
  for k,rr in v["ranks"].items():
   if rr[0]>0 and rr[1]>s["version"]:firsts.setdefault(k,dict(version=v["version"],used=rr[0],min_policy=rr[1]))
 if all(k in firsts for k in expected):break
 time.sleep(7)
else:raise RuntimeError("Some sources have not contributed fresh rows after the simulator lifecycle fix")
receipt.update(ranks=firsts,version=n["version"]);save(out/"bounded-engine-admission.json",receipt)
print("Restored all policy and optimizer tensors, exact fixed exam, all 13 PPO sources",n["version"],flush=True)
