"""Move the verified G4 learner to two complete physical cores without restarting a game or PPO update."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from controller import c,d,name,out,read,remote,remote_program,save

def main():
    accepted=read(out/"canonical-accepted.json");choice=read(d/"handoff-choice.json")
    baseline=read(out/"canonical-throughput.json");assert baseline["reserved_physical_cores"]==4 and baseline["wall_seconds"]>=600
    assert read(out/"canonical-cold-recovery.json")["version"]>accepted["boundary"]
    assert read(out/"canonical-evaluation.json")["version"]>accepted["boundary"]
    assert read(c/"campaign-ownership.json")["learner_session"]==name
    code=remote_program(r'''
import collections,psutil
r=b/"runs/forestcraft";cfg=json.loads((b/"memory-update/train-config.json").read_text())
p=psutil.Process(pid);assert int((b/"forestcraft-job.pid").read_text())==pid and os.getsid(pid)==pid
entry=next(Path(a) for a in p.cmdline() if a.endswith("/train_defect.py"))
assert str(entry).startswith(str(b/stage)+"/release/")
sys.path.insert(0,str(entry.parent))
from sts2rl.affinity import partition_cores
learner,sampler=partition_cores(os.sched_getaffinity(0),2)
assert len(learner)==4 and len(sampler)==44 and not set(learner)&set(sampler)
assert cfg["actors"]*cfg["envs_per_actor"]==240
path=b/"recovery/profile.json";profile=json.loads(path.read_text());assert profile["reserved_physical_cores"] in (2,4)
backup=w/"four-core-profile.json"
if not backup.is_file():
 assert profile["reserved_physical_cores"]==4
 shutil.copyfile(path,backup)
before=json.loads((r/"status.json").read_text())
def set_threads(proc,cpus):
 for thread in proc.threads():
  try:
   if set(os.sched_getaffinity(thread.id))!=set(cpus):os.sched_setaffinity(thread.id,cpus)
  except ProcessLookupError:pass
def check(proc,cpus):
 for thread in proc.threads():
  try:
   if set(os.sched_getaffinity(thread.id))!=set(cpus):return False
  except ProcessLookupError:pass
 return True
for _ in range(15):
 roots=[ch for ch in p.children() if any("spawn_main" in a for a in ch.cmdline())]
 assert len(roots)==cfg["actors"]+1
 sampled={ch.pid for ch in roots};desc=p.children(recursive=True)
 for ch in roots:sampled.update(q.pid for q in ch.children(recursive=True))
 games=0
 for proc in [p,*desc]:
  try:
   if proc.name()=="dotnet" and any(x.endswith("/Sts2Headless.dll") for x in proc.cmdline()):
    assert proc.pid in sampled;games+=1
   set_threads(proc,sampler if proc.pid in sampled else learner)
  except psutil.NoSuchProcess:pass
 if games<240:time.sleep(.3);continue
 try:
  if all(check(ch,sampler if ch.pid in sampled else learner) for ch in [p,*desc]):break
 except psutil.NoSuchProcess:pass
else:raise RuntimeError("Process/thread placement was not stable")
profile["reserved_physical_cores"]=2
tmp=path.with_suffix(".twocores");tmp.write_text(json.dumps(profile,indent=2)+"\n");os.replace(tmp,path)
doc=dict(boot=boot,pid=pid,stage=stage,starting_version=before["version"],starting_steps=before["total_steps"],
 learner_logical_cpus=learner,sampler_logical_cpus=sampler,physical_cores=2,workers=len(roots),engine_count=games,
 runtime_profile_sha=sha(path),prior_profile_sha=sha(backup),time=time.time())
print(json.dumps(doc))
''',pid=accepted["pid"],stage=choice["runtime_stage"])
    proof=json.loads(remote(name,code,timeout=90))
    data=remote(name,remote_program('sys.stdout.buffer.write((b/"recovery/profile.json").read_bytes())'),timeout=30)
    assert hashlib.sha256(data).hexdigest()==proof["runtime_profile_sha"]
    path=c/"recover-primary"/("profile-"+Path(choice["runtime_stage"]).name+".json")
    if not (d/"four-core-recovery-profile.json").is_file():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==proof["prior_profile_sha"]
        (d/"four-core-recovery-profile.json").write_bytes(path.read_bytes())
    tmp=path.with_suffix(".two-cores");tmp.write_bytes(data);os.replace(tmp,path)
    save(out/"two-core-placement.json",proof)
    print("Reserved two physical cores for the running G4 learner",proof["starting_version"],flush=True)
if __name__=="__main__":main()
