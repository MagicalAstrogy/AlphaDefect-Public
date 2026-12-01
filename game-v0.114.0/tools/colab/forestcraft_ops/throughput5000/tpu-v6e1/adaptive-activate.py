"""Compare a larger on-chip batch and more host games on the same owned TPU and learner."""
import fcntl,importlib,json,os,subprocess,sys,time
import importlib.util
from pathlib import Path

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

m=importlib.import_module("tpu-control");telemetry=importlib.import_module("telemetry-audit")
spec=importlib.util.spec_from_file_location("tpu_field_admission",m.w/"admission.py");adm=importlib.util.module_from_spec(spec);spec.loader.exec_module(adm)
def wait_empty(pid,entry=None):
 code='''
import signal
p=Path("/proc")/str(pid);cmd=p/"cmdline";old=Path(entry) if entry else w/"release/game-v0.114.0/tools/remote/remote_actors.py"
if cmd.is_file() and os.fsencode(old) in cmd.read_bytes().split(bytes(1)):
 assert os.getsid(pid)==pid==os.getpgid(pid) and int((b/"collector.pid").read_text())==pid
 os.kill(pid,signal.SIGTERM)
def members():
 out=[]
 for pr in Path("/proc").glob("[0-9]*"):
  try:
   n=int(pr.name)
   if os.getsid(n)!=pid:continue
   a=(pr/"cmdline").read_bytes().split(bytes(1))
   if any(a):out.append(n)
  except (ProcessLookupError,FileNotFoundError):pass
 return out
stop=time.monotonic()+42
while members() and time.monotonic()<stop:time.sleep(.4)
left=members()
if left:
 for n in left:
  args=(Path("/proc")/str(n)/"cmdline").read_bytes().split(bytes(1))
  assert any(a.endswith((b"/Sts2Headless.dll",b"/remote_actors.py")) or b"multiprocessing" in a for a in args),n
  if os.getsid(n)==pid:os.kill(n,signal.SIGTERM)
 stop=time.monotonic()+9
 while members() and time.monotonic()<stop:time.sleep(.3)
assert not members()
print(json.dumps(dict(pid=pid,old_session_empty=True,boot=expected_boot,at=time.time())))
'''
 return m.call(code,pid=pid,entry=entry)
def validation(stage):
 m.transfer("parity-adaptive.py",m.w/"parity.py")
 res=m.call('''
import importlib.util
spec=importlib.util.spec_from_file_location("host",w/"tpu_host.py");host=importlib.util.module_from_spec(spec);spec.loader.exec_module(host)
path=Path(directory)/"game-v0.114.0/python";assert sha(path/"sts2rl/tpu_actor.py")==actor
args=[str(w/"xla-env312/bin/python"),"-I","-u",str(w/"parity-adaptive.py"),"--backend","TPU","--native-smoke","--wide","--collector-cache",str(b/"runs/collector"),
 "--source",str(path),"--config",str(w/"train-config.json"),"--corpus",str(w/"parity-corpus.pkl"),"--weights",str(w/"parity-weight-1305.pt"),str(w/"parity-weight.pt"),"--report",str(w/"adaptive-device-parity.json")]
with (w/"adaptive-device-parity.log").open("ab") as log:
 p=subprocess.Popen(args,cwd=w,env=host.env_base(),stdin=subprocess.DEVNULL,stderr=log,stdout=log,start_new_session=True)
print(json.dumps(dict(pid=p.pid)))
''',directory=stage["directory"],actor=m.read(m.w/"adaptive-release/release.json")["changed"]["game-v0.114.0/python/sts2rl/tpu_actor.py"])
 limit=time.monotonic()+200
 while time.monotonic()<limit:
  v=m.call('''
p=Path("/proc")/str(pid)/"cmdline";r=w/"adaptive-device-parity.json"
print(json.dumps(dict(live=p.is_file() and os.fsencode(w/"parity-adaptive.py") in p.read_bytes().split(bytes(1)),data=json.loads(r.read_text()) if r.exists() else None)))
''',pid=res["pid"])
  if not v["live"]:
   data=v["data"];assert data and len(data["rows"])==14 and not data["aten_fallbacks"] and data["backend"]=="TPU"
   assert data["native_policy_preflight"]["real_frames"]==32 and max(r[k] for r in data["rows"] for k in ("probability","value","phi"))<2e-4
   m.record("adaptive-device-parity",data);return
  time.sleep(5)
 raise RuntimeError("Adaptive TPU device validation exceeded its deadline")
def main():
 lock=(m.w/"adaptive-field.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while not (m.w/"accepted.json").exists():time.sleep(8)
 stage=m.read(m.w/"adaptive-staged.json");old=m.read(m.w/"first-ppo.json")
 assert old["boot"]==stage["boot"] and old["native_engines"]==64 and old["field_shape"]["envs"]==64
 origin=m.read(m.report/"two-core-after.json");assert origin["rank_rows"]["900"]>0 and origin["wall_seconds"]>=600
 stats=telemetry.capture("fixed8","g4-two-cores-with-tpu",old["ppid"])
 assert stats["min_host_available_gib"]>=45
 if m.read(m.root/"python/runs/forestcraft_colab/archetypes_state.json").get("mastered"):return
 new=m.w/"adaptive-shape.json"
 if not (m.w/"adaptive-first-ppo.json").exists():
  if not (m.w/"adaptive-old-drained.json").exists():
   actual=adm.actual();assert actual["ppid"]==old["ppid"] and actual["native_engines"]==64
   health=m.native(2**31,node=m.leader);assert health["pid"]==m.current_learner()["pid"]
   m.record("adaptive-old-drained",wait_empty(old["ppid"]))
  try:
   if not (m.w/"adaptive-device-parity.json").is_file():validation(stage)
  except Exception:
   m.transfer("shape.json",m.w/"shape.json");m.spawn("collect");raise
  if not new.is_file():
   now=m.native(2**31,node=m.leader);assert now["pid"]==m.current_learner()["pid"]
   # Use the same 240 native simulation slots as the canonical G4.
   worlds=240
   m.record("adaptive-shape",dict(envs=worlds,actors=1,rank=900,baseline_version=now["version"],time=time.time(),release_field=stage["bundle"]))
  plan=m.read(new);m.transfer("shape.json",new);proc=m.spawn("collect");m.record("adaptive-collector-process",proc)
  limit=time.monotonic()+900;cut=plan["baseline_version"]
  while time.monotonic()<limit:
   try:
    p=adm.actual();m.record("adaptive-collector-latest",p);rows=m.native(cut+1,node=m.leader)
    assert rows["pid"]==m.current_learner()["pid"] and p["ppid"]==proc["pid"]
    first=next((r for r in rows["records"] if r["ranks"].get("900",[0,-1])[0]>0 and r["ranks"]["900"][1]>cut and
              r["epochs"]>0 and not r["skipped"] and sum(v[0] for v in r["ranks"].values())==r["rows"]),None)
    if first and p["libtpu_mapped"] and p["native_engines"]==plan["envs"] and p["real_game_inference"] and p["sent"]>0 and p["mode"]=="tpu":
     p.update(first_ppo=first,learner_pid=rows["pid"],rank=900,field_shape=plan,cu_h=m.read(m.w/"allocation.json")["cu_per_hour"])
     m.record("adaptive-first-ppo",p)
     owner=m.read(m.c/"campaign-ownership.json");entry=owner["colab"][m.name]
     assert entry["boot"]==stage["boot"] and entry["release"] in (stage["parent"],stage["bundle"])
     entry["release"]=stage["bundle"];m.save(m.c/"campaign-ownership.json",owner)
     print("Admitted adaptive TPU PPO",first["version"],first["ranks"]["900"],flush=True);break
   except (OSError,subprocess.SubprocessError,RuntimeError,ValueError):pass
   time.sleep(10)
  else:raise RuntimeError("Adaptive rank 900 has not reached the G4 PPO optimizer")
 proof=m.read(m.w/"adaptive-first-ppo.json")
 if not (m.report/"two-core-adaptive.json").is_file():
  subprocess.run([TRAINING_PYTHON,"-u",str(m.w/"measure.py"),"adaptive"],cwd=m.w,check=True)
 field=m.read(m.report/"two-core-adaptive.json");assert field["rank_rows"]["900"]>0 and field["wall_seconds"]>=600
 host=telemetry.capture("adaptive","g4-two-cores-with-240-tpu",proof["ppid"])
 m.record("adaptive-accepted",dict(pid=proof["ppid"],boot=proof["boot"],bundle=stage["bundle"],group_sps=field["valid_sps"],rank_sps=field["tpu_sps"],
   net_sps=field["net_sps_gain"],cu_million=field["cu_per_million"],host_cpu=host["host_cpu_percent"],hardware_duty=host["mean_duty_percent"],time=time.time()))
if __name__=="__main__":main()
