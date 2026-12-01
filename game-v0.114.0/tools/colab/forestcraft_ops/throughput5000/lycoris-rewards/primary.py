"""Restore the exact canonical learner and the evaluator course when activating the corrected native runtime."""
import sys
import fcntl,os
from roll_common import *

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

direct=t/"tpu-direct-serving"
def call(body,payload=b"",timeout=45,**params):
 program=g4.remote_program('''
work=b/"throughput5000/lycoris-primary-roll";work.mkdir(mode=0o700,exist_ok=True)
def value(p):return json.loads(p.read_text())
def atom(p,x):
 tmp=p.with_suffix(".pending");tmp.write_text(json.dumps(x,indent=2));os.replace(tmp,p)
'''+body,**params)
 return json.loads(m.remote(m.leader,program,payload,timeout=timeout))
def stage_guest():
 spec=meta("g4");old=read(m.g/"memory-runtime.json");pid=read(m.g4report/"bounded-engine-start.json")["pid"]
 files={n:(w/n).read_bytes() for n in ("primary_guest.py","resource_guard.py")}
 result=call('''
import io,tarfile,psutil
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(digests)
 for name,h in digests.items():
  v=tf.extractfile(name).read();assert hashlib.sha256(v).hexdigest()==h;compile(v,name,"exec");(work/name).write_bytes(v)
p=psutil.Process(pid);assert pid==int((b/"forestcraft-job.pid").read_text()) and os.getsid(pid)==os.getpgid(pid)==pid
args=p.cmdline();entry=next(a for a in args if a.endswith("/train_defect.py"));assert entry==str(b/previous/"release/game-v0.114.0/python/train_defect.py")
cfg=Path(args[args.index("--config")+1]);assert cfg==b/"memory-update/train-config.json"
q=dict(boot=boot,source_pid=pid,source_birth=p.create_time(),entry=entry,previous=previous,previous_sha=parent,stage=stage,bundle=bundle,native=newsha,
 file_count=files,worlds=240,recycle_mib=lim,cfg_sha=sha(cfg),at=time.time())
atom(work/"plan.json",q);print(json.dumps(q))
''',overlay(files),digests={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},pid=pid,previous=old["runtime_stage"],parent=spec["parent"],
   stage=spec["runtime_stage"],bundle=spec["bundle"],newsha=spec["native"],files=spec["files"],lim=level_trial())
 record("g4-plan",result);return result
def gate(invoke=call):
 return invoke('''
f=work/"worker.json";r=value(f) if f.is_file() else {};cmd=Path("/proc")/str(r.get("pid",-1))/"cmdline";entry=work/"primary_guest.py"
if cmd.is_file() and os.fsencode(entry) in cmd.read_bytes().split(bytes(1)):print(json.dumps(r))
elif (work/"started.json").exists():print((work/"started.json").read_text())
else:
 assert not (work/"gate-error.json").exists() and not (work/"fenced.json").exists()
 with (work/"gate.log").open("ab") as log:child=subprocess.Popen([sys.executable,"-I","-u",str(entry)],cwd=work,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 doc=dict(pid=child.pid,time=time.time());atom(f,doc);print(json.dumps(doc))
''')
def get(name,invoke=call):
 return invoke('''
f=work/name;err=work/"gate-error.json";success=work/"mastered-before-switch.json"
print(json.dumps(dict(result=value(f) if f.is_file() else None,error=value(err) if err.is_file() else None,mastered=success.is_file())))
''',name=name)
def wait_for(name,limit,invoke=call):
 until=time.monotonic()+limit
 while time.monotonic()<until:
  try:q=get(name,invoke)
  except (RuntimeError,subprocess.SubprocessError,OSError):time.sleep(4);continue
  if q["error"]:raise RuntimeError("Learner handoff worker stopped: "+str(q["error"]))
  if q["mastered"]:raise RuntimeError("Mastery occurred before this maintenance handoff")
  if q["result"] is not None:return q["result"]
  time.sleep(3)
 raise RuntimeError("The learner handoff did not publish "+name)
def backup(p,directory=w,target_stage=None,write_receipt=record):
 sys.path.insert(0,str(m.root/"tools/colab"));from sync_forestcraft import sync_once
 sync_once(m.leader,run,force=True,control_socket=c/(m.leader+".sock"))
 subprocess.run([TRAINING_PYTHON,str(c/"freeze-recovery.py")],cwd=c,check=True,timeout=130)
 cold=run.parent/".forestcraft_recovery/current";q=read(cold/"recovery.json")
 assert (q["version"],q["total_steps"],q["sha256"],q["runtime_release"])==(p["version"],p["total_steps"],p["sha"],p["source"])
 subprocess.run([sys.executable,str(c/"recover-primary/prepare.py")],cwd=c/"recover-primary",check=True,timeout=150)
 ix=read(c/"recover-primary/index.json");assert ix["version"]==p["version"] and ix["checkpoint_sha256"]==p["sha"] and ix["archive_sha256"]==p["source"]
 path=directory/"source-generation";path.mkdir(exist_ok=True)
 tf=path/"state.tar"
 if not tf.exists():os.link(c/"recover-primary/state.tar",tf)
 assert sha(tf)==ix["state_sha256"];m.save(path/"index.json",ix)
 result=dict(sha=p["sha"],version=p["version"],total_steps=p["total_steps"],state_sha=ix["state_sha256"],stage=target_stage or meta("g4")["runtime_stage"],course=p["course"],at=time.time())
 write_receipt("g4-fenced-local",result);return result
def admit(start,spec=None,save_proof=None):
 spec=spec or meta("g4");since=start["version"];limit=time.monotonic()+1300;required=list(map(str,range(8)))+["500","501","502","600","601","900"]
 while time.monotonic()<limit:
  try:
   n=m.native(since+1,node=m.leader);assert n["pid"]==start["pid"] and n["native"]
   proofs={}
   for r in n["records"]:
    if not r["epochs"] or r["skipped"] or r["rows"]!=sum(a[0] for a in r["ranks"].values()):continue
    for k,z in r["ranks"].items():
     if k in required and k not in proofs and z[0]>0 and z[1]>since:proofs[k]=dict(commit=r["version"],used=z[0],oldest=z[1])
   detail=call('''
import psutil
p=psutil.Process(pid);root=b/stage;loaded=root/"loaded-checkpoint.json";q=value(loaded) if loaded.is_file() else None
expected=root/"release"/native;rt=root/"release/game-v0.114.0/game/v0.114.0/mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll"
def has(m,f):return any(len(parts:=l.split(maxsplit=5))==6 and parts[-1]==str(f) and int(parts[4])==f.stat().st_ino for l in m.splitlines())
eng={};native_mapped=0;runtime_mapped=0
for ch in p.children(recursive=True):
 try:
  if ch.name()!="dotnet" or not any(a.endswith("/Sts2Headless.dll") for a in ch.cmdline()):continue
  assert str(expected) in ch.cmdline()
  code=(Path("/proc")/str(ch.pid)/"maps").read_text()
  native_mapped+=has(code,expected);runtime_mapped+=has(code,rt);eng[ch.ppid()]=eng.get(ch.ppid(),0)+1
 except (FileNotFoundError,ProcessLookupError,psutil.Error):pass
allowed=set(os.sched_getaffinity(pid));cores=set()
for cpu in allowed:
 base=Path("/sys/devices/system/cpu")/f"cpu{cpu}"/"topology";cores.add(((base/"physical_package_id").read_text().strip(),(base/"core_id").read_text().strip()))
print(json.dumps(dict(pid=pid,loaded=q,groups=eng,native_mapped=native_mapped,runtime_mapped=runtime_mapped,native_sha=sha(expected),runtime_sha=sha(rt),
 cores=len(cores),learner_affinity=sorted(allowed),recycle=p.environ().get("STS2_ACTOR_ENGINE_RECYCLE_MIB"),time=time.time())))
''',pid=start["pid"],stage=spec["runtime_stage"],native=native_key,timeout=50)
   loaded=detail["loaded"]
   if len(proofs)==len(required) and loaded and all(loaded.get(k) for k in ("model_equal","optimizer_equal","optimizer_state_equal","muon_equal","ema_equal")):
    assert loaded["version"]==since and loaded["total_steps"]==start["steps"] and detail["native_sha"]==spec["native"] and detail["runtime_sha"]=="4ea213c4eb6c77966ec784a6b6c02d2e34d720f7f6ebc5cb6264b9013a529ac2"
    # Exactly eight registered actors each own 30 native games. The evaluator owns additional engines.
    if list(detail["groups"].values()).count(30)==8 and detail["native_mapped"]>=240 and detail["runtime_mapped"]>=240 and detail["cores"]==2:
     detail.update(ranks=proofs,version=n["version"],initial=since,at=time.time())
     if save_proof:save_proof(detail)
     else:record("g4-admission",detail)
     print("Verified restored learner; all fourteen sources",n["version"],flush=True);return
  except (OSError,RuntimeError,subprocess.SubprocessError,ValueError):pass
  time.sleep(9)
 raise RuntimeError("The new learner lacks complete restored-state/native/optimizer evidence")
def monitor(start,invoke=call):
 return invoke('''
import fcntl,psutil
target=b/stage;r=target/"guard-process.json";entry=work/"resource_guard.py"
tail=[str(entry),str(pid),boot,stage,str(limit)]
with (target/"guard-register.lock").open("a") as registration:
 fcntl.flock(registration,fcntl.LOCK_EX)
 matches=[p.pid for p in psutil.process_iter(["cmdline"]) if (p.info.get("cmdline") or [])[-5:]==tail]
 assert len(matches)<=1
 if matches:
  guard_pid=matches[0]
 else:
  with (target/"engine-memory-guard.log").open("ab") as log:
   guard_pid=subprocess.Popen([sys.executable,"-I","-u",*tail],cwd=work,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True).pid
 prior=value(r) if r.is_file() else {}
 if prior.get("pid")!=guard_pid or prior.get("learner")!=pid:
  prior=dict(pid=guard_pid,learner=pid,time=time.time());atom(r,prior)
 print(json.dumps(prior))
''',stage=start["stage"],pid=start["pid"],limit=start["recycle_mib"])
def main():
 lock=(w/"primary.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if not (w/"g4-plan.json").exists():stage_guest()
 while not (direct/"live-520-result.json").exists() or not all((w/(role+"-admission.json")).exists() for role in ("gce","aws","tpu")):time.sleep(5)
 if read(run/"archetypes_state.json")["mastered"]:return
 ready();plan=read(w/"g4-plan.json")
 if not (w/"g4-started.json").exists():
  record("g4-gate-process",gate());proof=wait_for("fenced.json",1550);record("g4-fenced",proof)
  local=read(w/"g4-fenced-local.json") if (w/"g4-fenced-local.json").is_file() else backup(proof)
  call('''
assert value(work/"fenced.json")["sha"]==doc["sha"] and not (work/"gate-error.json").is_file()
atom(work/"permit.json",doc);print(json.dumps(True))
''',doc=local)
  start=wait_for("started.json",150);record("g4-started",start)
 start=read(w/"g4-started.json")
 # Keep the correct launch profile available for the next complete offline cold restoration.
 saved=m.remote(m.leader,g4.remote_program('sys.stdout.buffer.write((b/"recovery/profile.json").read_bytes())'))
 assert hashlib.sha256(saved).hexdigest()==start["profile_sha"]
 profile=c/"recover-primary"/("profile-"+Path(start["stage"]).name+".json");tmp=profile.with_suffix(".pending");tmp.write_bytes(saved);os.replace(tmp,profile)
 if not (w/"g4-admission.json").is_file():
  live=False;limit=time.monotonic()+130
  while time.monotonic()<limit:
   try:
    n=m.native(2**31,node=m.leader)
    if n["pid"]==start["pid"] and n["native"]:live=True;break
   except (RuntimeError,OSError,subprocess.SubprocessError):pass
   time.sleep(3)
  assert live;record("g4-memory-guard",monitor(start));admit(start)
if __name__=="__main__":main()
