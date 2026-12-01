"""Perform a same-host learner handoff only after an atomic commit, a completed exam and a verified external backup."""
import fcntl,hashlib,json,os,shutil,signal,subprocess,sys,time
from pathlib import Path
import psutil
import torch
w=Path(__file__).resolve().parent;b=Path("/content/sv_rl");run=b/"runs/forestcraft"
def read(p):return json.loads(p.read_text())
def put(p,v):
 tmp=p.with_suffix(".candidate");tmp.write_text(json.dumps(v,indent=2));os.replace(tmp,p)
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def last(p):
 with p.open("rb") as f:
  f.seek(0,2);sz=f.tell();f.seek(max(0,sz-1024*1024));return json.loads(f.read().splitlines()[-1])
def done_eval():
 try:
  ep=read(run/"eval_progress.json");ev=last(run/"eval.jsonl")
  return ep.get("total",0)>0 and ep.get("done")==ep["total"] and ep["version"]==ev["version"] and not (run/".eval_pending.json").exists()
 except (FileNotFoundError,ValueError,KeyError):return False
def verify_source(plan):
 assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==plan["boot"] and Path("/proc/self/cgroup").read_text().strip()=="0::/"
 pid=int((b/"forestcraft-job.pid").read_text());p=psutil.Process(pid);assert pid==plan["source_pid"] and p.create_time()==plan["source_birth"] and os.getpgid(pid)==os.getsid(pid)==pid
 assert plan["entry"] in p.cmdline() and p.environ()["STS2_ACTOR_ENGINE_RECYCLE_MIB"]==str(plan["source_recycle_mib"])
 return p
def group(p):
 desc={p.pid}|{q.pid for q in p.children(recursive=True)};result={}
 for q in psutil.process_iter():
  try:
   if os.getpgid(q.pid)==p.pid and q.status()!=psutil.STATUS_ZOMBIE:result[str(q.pid)]=q.create_time()
  except (psutil.Error,ProcessLookupError):pass
 assert all(int(k) in desc for k in result) and len(result)>=240
 return result
def alive(pid,stamp):
 try:
  q=psutil.Process(pid);return q.create_time()==stamp and q.status()!=psutil.STATUS_ZOMBIE
 except psutil.Error:return False
def main():
 lock=(w/"gate.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 plan=read(w/"plan.json");p=verify_source(plan);src=b/plan["previous"];dst=b/plan["stage"]
 assert sha(b/"memory-update/train-config.json")==plan["cfg_sha"] and read(dst/"manifest.json")["previous_primary"]==read(src/"manifest.json")["bundle"]==plan["previous_sha"]
 assert sha(dst/"release/game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")==plan["native"]
 assert read(dst/"manifest.json")["bundle"]==plan["bundle"] and sha(src/"ppo-audit.py")==sha(dst/"ppo-audit.py")
 profile=b/"recovery/profile.json";state=b/"recovery/restored.json";old=read(profile);old_state=read(state)
 assert old["reserved_physical_cores"]==2 and old["audit_directory"]==plan["previous"] and old["env"]["STS2_ACTOR_ENGINE_RECYCLE_MIB"]==str(plan["source_recycle_mib"])
 cfg=read(b/"memory-update/train-config.json");assert cfg["actors"]==8 and cfg["envs_per_actor"]==30
 profile_path=b/"memory-update/train-config.json";next_cfg=dst/"release"/plan["config_member"]
 assert sha(profile)==plan["source_profile_sha"] and sha(profile_path)==old["config_sha256"]==plan["cfg_sha"]
 assert sha(next_cfg)==plan["next_cfg_sha"] and read(next_cfg)==dict(cfg,total_steps=plan["next_cap"])
 assert cfg["save_every"]==5 and cfg["total_steps"]==plan["cap"] and cfg["checkpoint_write_ahead"]==8 and plan["next_cap"]==plan["cap"]
 assert plan["source_recycle_mib"]==plan["recycle_mib"]
 for source,backup in ((profile,"old-profile.json"),(state,"old-generation.json"),(profile_path,"old-config.json")):
  dest=w/backup
  if dest.exists():assert sha(dest)==sha(source)
  else:shutil.copyfile(source,dest)
 put(w/"prior-profile.json",old);put(w/"prior-generation.json",old_state)
 next_profile=json.loads(json.dumps(old).replace(str(src),str(dst)));next_profile["audit_directory"]=plan["stage"];next_profile["env"]["STS2_ACTOR_ENGINE_RECYCLE_MIB"]=str(plan["recycle_mib"])
 next_profile["config_sha256"]=plan["next_cfg_sha"]
 assert all(not str(src) in z for z in next_profile["argv"]) and next_profile["reserved_physical_cores"]==2
 checkpoint=run/"latest.pt";cand=w/"candidate.pt";pin=w/"boundary.pt";held=permitted=False
 try:
  until=time.monotonic()+1500
  while time.monotonic()<until:
   if read(run/"archetypes_state.json")["mastered"]:put(w/"mastered-before-switch.json",dict(time=time.time()));return
   if not done_eval():time.sleep(.6);continue
   logged=last(run/"log.jsonl");v=logged["version"]
   if v%5:time.sleep(.18);continue
   cand.unlink(missing_ok=True);os.link(checkpoint,cand)
   ck=torch.load(cand,map_location="cpu",weights_only=False,mmap=True);steps=ck["total_steps"]
   if (ck["version"],steps)!=(v,logged["total_steps"]):del ck;time.sleep(.15);continue
   stats=dict(model=len(ck["state"]),adam=len(ck["opt"]["state"]),muon=len(ck["muon"]["buf"]),ema=len(ck["ema"]),obs_format=ck["obs_format"])
   del ck;assert stats==dict(model=163,adam=124,muon=38,ema=162,obs_format=30)
   verify_source(plan);os.killpg(p.pid,signal.SIGSTOP);held=True
   for _ in range(80):
    if p.status()==psutil.STATUS_STOPPED:break
    time.sleep(.02)
   l=last(run/"log.jsonl");st=read(run/"status.json")
   if p.status()==psutil.STATUS_STOPPED and checkpoint.samefile(cand) and (l["version"],l["total_steps"])==(v,steps) and (st["version"],st["total_steps"])==(v,steps) and done_eval():
    os.replace(cand,pin);break
   os.killpg(p.pid,signal.SIGCONT);held=False;time.sleep(.18)
  else:raise RuntimeError("No completed exam with an exact five-version checkpoint was available")
  members=group(p);course=read(run/"archetypes_state.json");ev=last(run/"eval.jsonl")
  proof=dict(pid=p.pid,pid_start=p.create_time(),boot=plan["boot"],version=v,total_steps=steps,sha=sha(pin),course=course,
    eval_version=ev["version"],eval_runs=ev["runs"],cfg_sha=plan["cfg_sha"],source=plan["previous_sha"],group_size=len(members),at=time.time(),**stats)
  put(w/"source-group.json",members);put(w/"fenced.json",proof)
  # Restore the incumbent automatically if the workstation cannot back up and acknowledge this exact update.
  wait=time.monotonic()+510
  while not (w/"permit.json").exists() and time.monotonic()<wait:time.sleep(.4)
  if not (w/"permit.json").is_file():raise RuntimeError("Timed out awaiting the local verified checkpoint backup")
  auth=read(w/"permit.json");assert (auth["sha"],auth["version"],auth["stage"])==(proof["sha"],v,plan["stage"])
  assert verify_source(plan).status()==psutil.STATUS_STOPPED and checkpoint.samefile(pin) and sha(checkpoint)==proof["sha"] and course==read(run/"archetypes_state.json")
  assert not (run/".eval_pending.json").exists() and done_eval()
  sw=dict(version=v,total_steps=steps,sha256=proof["sha"],release=plan["bundle"],config_sha256=plan["next_cfg_sha"],epoch=course["epoch"],phase=course["phase"],
          source_pid=p.pid,last_eval_version=ev["version"],time=time.time(),boot=plan["boot"])
  put(dst/"learner-switch.json",sw);put(dst/"course-at-handoff.json",course)
  put(dst/"checkpoint-file.json",dict(version=v,total_steps=steps,sha256=proof["sha"],net=stats["model"],adam=stats["adam"],muon=stats["muon"],ema=stats["ema"],obs_format=30))
  # All data and both old and new launch descriptions are available before retiring the old process group.
  new_state=json.loads(json.dumps(old_state));new_state["generation"].update(version=v,total_steps=steps,checkpoint_sha256=proof["sha"],runtime_stage=plan["stage"],
       archive_sha256=plan["bundle"],state_sha256=auth["state_sha"],state_archive_format="verified-local-pre-switch-checkpoint")
  new_state["runtime"]=dict(files=plan["file_count"]);new_state["last_eval_version"]=ev["version"]
  put(w/"prepared-profile.json",next_profile);put(w/"prepared-generation.json",new_state)
  permitted=True;os.killpg(p.pid,signal.SIGKILL);held=False
  until=time.monotonic()+75
  while any(alive(int(k),stamp) for k,stamp in members.items()) and time.monotonic()<until:time.sleep(.22)
  assert not any(alive(int(k),stamp) for k,stamp in members.items()) and sha(checkpoint)==proof["sha"]
  sampler=(run/".learner-gpu-sampler.lock").open("a")
  for _ in range(110):
   try:fcntl.flock(sampler,fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:time.sleep(.2)
  else:raise RuntimeError("Old learner telemetry has not released its lock")
  fcntl.flock(sampler,fcntl.LOCK_UN);sampler.close()
  assert sha(next_cfg)==plan["next_cfg_sha"] and sha(profile_path)==plan["cfg_sha"]
  cfg_tmp=profile_path.with_suffix(".handoff");shutil.copyfile(next_cfg,cfg_tmp);os.replace(cfg_tmp,profile_path)
  put(profile,next_profile);put(state,new_state)
  (dst/"memory-log-offset").write_text(str((run/"train.log").stat().st_size))
  with (dst/"resume.log").open("ab") as log:
   child=subprocess.Popen([sys.executable,"-I","-u",str(b/"recovery/resume.py")],cwd=b,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
  put(w/"started.json",dict(pid=child.pid,boot=plan["boot"],source_pid=proof["pid"],version=v,steps=steps,sha=proof["sha"],stage=plan["stage"],
    release=plan["bundle"],native=plan["native"],recycle_mib=plan["recycle_mib"],cores=2,worlds=240,cap=plan["next_cap"],write_ahead=8,config_sha=sha(profile_path),profile_sha=sha(profile),at=time.time()))
 except BaseException as exc:
  if held and not permitted and alive(p.pid,plan["source_birth"]):os.killpg(p.pid,signal.SIGCONT)
  put(w/"gate-error.json",dict(error=type(exc).__name__,reason=str(exc)[:240],permitted=permitted,resumed=held and not permitted,time=time.time()))
  raise
if __name__=="__main__":main()
