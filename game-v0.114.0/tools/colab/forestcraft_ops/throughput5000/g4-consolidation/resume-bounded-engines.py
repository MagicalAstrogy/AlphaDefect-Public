"""Resume the fenced G4 update with the same 240 simulations, 2 learner cores and episode-boundary engine recycling."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
from controller import c,d,name,out,read,remote,remote_program,save
def main():
 for n,count in (("memory-source-tests.log",46),("memory-packaged-tests.log",44)):
  tail=(d/n).read_text().strip().splitlines()[-1];assert f"{count} passed" in tail and "failed" not in tail and "skipped" not in tail,tail
 src=read(out/"memory-fenced-local.json");release=read(d/"memory-runtime.json");old=read(d/"production-runtime.json")
 assert read(out/"memory-finished-scheduled-save.json")["new_hash"]==src["checkpoint"]
 assert release["manifest"]["previous_primary"]==old["manifest"]["bundle"]
 # Keep a full pre-switch cold-recovery archive for this exact generation.
 fallback=d/"source-generations"/"memory-v5580";fallback.mkdir(exist_ok=True)
 if not (fallback/"index.json").is_file():
  subprocess.run([sys.executable,str(c/"recover-primary/prepare.py")],check=True,timeout=165)
  ix=read(c/"recover-primary/index.json");assert ix["version"]==src["version"] and ix["checkpoint_sha256"]==src["checkpoint"]
  archive=fallback/"state.tar"
  if not archive.exists():os.link(c/"recover-primary/state.tar",archive)
  with archive.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==ix["state_sha256"]
  save(fallback/"index.json",ix)
 state=read(fallback/"index.json")
 code=remote_program(r'''
import fcntl,signal,psutil
lock=(w/"memory-roll.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
r=b/"runs/forestcraft";prior=b/previous;dest=b/stage;ck=r/"latest.pt"
def get(path):return json.loads(path.read_text())
def put(path,doc):
 tmp=path.with_suffix(".candidate");tmp.write_text(json.dumps(doc,indent=2)+"\n");os.replace(tmp,path)
if (w/"memory-start.json").is_file():print((w/"memory-start.json").read_text());sys.exit()
assert sha(ck)==proof["checkpoint"] and ck.samefile(w/"memory-boundary-v5580.pt")
assert get(r/"status.json")["version"]==proof["version"] and get(r/"archetypes_state.json")==proof["course"]
assert not (r/".eval_pending.json").exists() and get(dest/"manifest.json")["bundle"]==release
assert get(dest/"manifest.json")["previous_primary"]==get(prior/"manifest.json")["bundle"]
argv_file=b/"memory-update/train-config.json";assert sha(argv_file)==proof["config_sha"]
old_profile=get(w/"pre-memory-profile.json");assert old_profile["reserved_physical_cores"]==2
profile=json.loads(json.dumps(old_profile).replace(str(prior),str(dest)))
profile["audit_directory"]=stage;profile["env"]["STS2_ACTOR_ENGINE_RECYCLE_MIB"]=str(limit)
profpath=b/"recovery/profile.json";recfile=b/"recovery/restored.json";record=get(recfile)
backup=w/"memory-pre-switch-restored.json"
if not backup.exists():shutil.copyfile(recfile,backup)
assert get(argv_file)["actors"]==8 and get(argv_file)["envs_per_actor"]==30
assert str(dest/"ppo-audit.py") in profile["argv"]
shutil.copyfile(prior/"ppo-audit.py",dest/"ppo-audit.py")
permit=w/"memory-verified-retirement.json"
if not permit.is_file():
 p=psutil.Process(proof["pid"]);assert p.create_time()==proof["pid_start"] and p.status()==psutil.STATUS_STOPPED and os.getsid(p.pid)==os.getpgid(p.pid)==p.pid
 assert any(x.startswith(str(prior/"release")+"/") and x.endswith("/train_defect.py") for x in p.cmdline())
 members={ch.pid for ch in p.children(recursive=True)}|{p.pid};group={}
 for proc in psutil.process_iter():
  try:
   if os.getpgid(proc.pid)==p.pid and proc.status()!=psutil.STATUS_ZOMBIE:group[str(proc.pid)]=proc.create_time()
  except (ProcessLookupError,psutil.NoSuchProcess):pass
 assert {int(i) for i in group}<=members and len(group)>=245
 put(permit,dict(boot=boot,pid=p.pid,stamp=p.create_time(),group=group,checkpoint=proof["checkpoint"],destination=stage,at=time.time()))
ticket=get(permit);assert (ticket["boot"],ticket["checkpoint"],ticket["destination"],ticket["stamp"])==(boot,proof["checkpoint"],stage,proof["pid_start"])
def same_live(pid,stamp):
 try:
  p=psutil.Process(pid);return p.create_time()==stamp and p.status()!=psutil.STATUS_ZOMBIE
 except psutil.NoSuchProcess:return False
if same_live(ticket["pid"],ticket["stamp"]):
 p=psutil.Process(ticket["pid"]);assert p.status()==psutil.STATUS_STOPPED and os.getpgid(p.pid)==p.pid
 os.killpg(p.pid,signal.SIGKILL)
deadline=time.monotonic()+80
while time.monotonic()<deadline:
 if not any(same_live(int(i),stamp) for i,stamp in ticket["group"].items()):break
 time.sleep(.2)
else:raise RuntimeError("Some fenced simulator or learner processes did not exit")
assert sha(ck)==proof["checkpoint"]
probe=(r/".learner-gpu-sampler.lock").open("a")
for _ in range(80):
 try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB);break
 except BlockingIOError:time.sleep(.25)
else:raise RuntimeError("Old sampler is still holding its lock")
fcntl.flock(probe,fcntl.LOCK_UN);probe.close()
sw=dict(version=proof["version"],total_steps=proof["total_steps"],sha256=proof["checkpoint"],release=release,
       config_sha256=proof["config_sha"],epoch=proof["course"]["epoch"],phase=proof["course"]["phase"],source_pid=proof["pid"],
       last_eval_version=proof["evaluation"],scheduled_exam=proof["scheduled_exam"],time=time.time(),boot=boot)
put(dest/"learner-switch.json",sw);put(dest/"course-at-handoff.json",proof["course"])
put(dest/"checkpoint-file.json",dict(version=proof["version"],total_steps=proof["total_steps"],sha256=proof["checkpoint"],
     net=proof["model"],adam=proof["adam"],muon=proof["muon"],ema=proof["ema"],obs_format=30))
put(profpath,profile)
record["generation"].update(version=proof["version"],total_steps=proof["total_steps"],checkpoint_sha256=proof["checkpoint"],
 runtime_stage=stage,archive_sha256=release,state_sha256=state_hash,state_archive_format="verified-local-pre-switch-checkpoint")
record["runtime"]=dict(files=files);record["last_eval_version"]=proof["evaluation"]
put(recfile,record)
with (dest/"resume.log").open("ab") as log:
 child=subprocess.Popen([sys.executable,"-I","-u",str(b/"recovery/resume.py")],cwd=b,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
doc=dict(pid=child.pid,boot=boot,source_pid=proof["pid"],version=proof["version"],steps=proof["total_steps"],sha=proof["checkpoint"],stage=stage,
 release=release,recycle_mib=limit,cores=2,worlds=240,profile_sha=sha(profpath),at=time.time())
put(w/"memory-start.json",doc);print(json.dumps(doc))
''',proof=src,stage=release["runtime_stage"],previous=old["runtime_stage"],release=release["manifest"]["bundle"],
 files=release["manifest"]["total_files"],limit=520,state_hash=state["state_sha256"])
 launched=json.loads(remote(name,code,timeout=160));save(out/"bounded-engine-start.json",launched)
 raw=remote(name,remote_program('sys.stdout.buffer.write((b/"recovery/profile.json").read_bytes())'),timeout=25)
 assert hashlib.sha256(raw).hexdigest()==launched["profile_sha"]
 target=c/"recover-primary"/("profile-"+Path(release["runtime_stage"]).name+".json");tmp=target.with_suffix(".tmp");tmp.write_bytes(raw);os.replace(tmp,target)
 print("Resumed canonical G4 from",src["version"],"new PID",launched["pid"],flush=True)
if __name__=="__main__":main()
