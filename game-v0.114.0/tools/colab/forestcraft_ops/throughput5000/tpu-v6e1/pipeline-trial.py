"""Evaluate early chip batch dispatch on the original desktop transport after the bounded Colab link closes."""
import fcntl,importlib,json,os,subprocess,sys,time
from pathlib import Path

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

m=importlib.import_module("tpu-control")
s=importlib.import_module("field-stream")
official=importlib.import_module("official-trial")
stage=m.read(m.w/"pipeline-staged.json")
old=m.read(m.w/"adaptive-staged.json")
def validate():
 oldpar=m.w/"parity.py";m.transfer("parity-pipeline.py",oldpar)
 oldspec=m.read(m.w/"pipeline-release/release.json");newdir=stage["directory"]
 job=m.call('''
import importlib.util
module=importlib.util.spec_from_file_location("host",w/"tpu_host.py");host=importlib.util.module_from_spec(module);module.loader.exec_module(host)
host.rt=Path(directory);host.game=host.rt/"game-v0.114.0";path=host.game/"python";assert sha(path/"sts2rl/tpu_actor.py")==digest
target=w/"pipeline-device-parity.json";assert not target.exists()
entry=w/"parity-pipeline.py";args=[str(w/"xla-env312/bin/python"),"-I","-u",str(entry),"--backend","TPU","--native-smoke","--wide","--collector-cache",str(b/"runs/collector"),
 "--source",str(path),"--config",str(w/"train-config.json"),"--corpus",str(w/"parity-corpus.pkl"),"--weights",str(w/"parity-weight-1305.pt"),str(w/"parity-weight.pt"),"--report",str(target)]
with (w/"pipeline-device-parity.log").open("ab") as f:child=subprocess.Popen(args,cwd=w,env=host.env_base(),stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
print(json.dumps(dict(pid=child.pid,time=time.time())))
''',directory=newdir,digest=oldspec["changed"]["game-v0.114.0/python/sts2rl/tpu_actor.py"])
 m.record("pipeline-parity-process",job)
 try:
  limit=time.monotonic()+230
  while time.monotonic()<limit:
   v=m.call('''
p=Path("/proc")/str(pid)/"cmdline";r=w/"pipeline-device-parity.json"
print(json.dumps(dict(live=p.is_file() and os.fsencode(w/"parity-pipeline.py") in p.read_bytes().split(bytes(1)),data=json.loads(r.read_text()) if r.exists() else None)))
''',pid=job["pid"])
   if not v["live"]:
    data=v["data"];assert data and len(data["rows"])==14 and not data["aten_fallbacks"] and data["backend"]=="TPU"
    assert data["native_policy_preflight"]["real_frames"]==32 and max(r[k] for r in data["rows"] for k in ("probability","value","phi"))<2e-4
    m.record("pipeline-device-parity",data);return
   time.sleep(5)
  raise RuntimeError("Native TPU policy parity proof exceeded its bounded run")
 finally:
  m.call('''
import signal
p=Path("/proc")/str(pid)/"cmdline";entry=os.fsencode(w/"parity-pipeline.py")
if p.is_file() and entry in p.read_bytes().split(bytes(1)):
 assert os.getsid(pid)==pid;os.killpg(pid,signal.SIGTERM)
 for _ in range(70):
  if not p.is_file() or entry not in p.read_bytes().split(bytes(1)):break
  time.sleep(.1)
 assert not p.is_file() or entry not in p.read_bytes().split(bytes(1))
print(json.dumps(True))
''',pid=job["pid"])
def compiled_probe():
 m.transfer("compiled-shapes.py",m.w/"compiled-shapes.py")
 runner=m.code("""
import importlib.util
mod=importlib.util.spec_from_file_location("host",w/"tpu_host.py");host=importlib.util.module_from_spec(mod);mod.loader.exec_module(host)
host.rt=Path(directory);host.game=host.rt/"game-v0.114.0"
with (w/"compiled-shapes.log").open("ab") as log:
 try:
  proc=subprocess.run([str(w/"xla-env312/bin/python"),"-I","-u",str(w/"compiled-shapes.py"),directory],cwd=w,env=host.env_base(),stdout=log,stderr=log,stdin=subprocess.DEVNULL,timeout=95)
  f=w/"compiled-shapes-physical.json";result=json.loads(f.read_text()) if proc.returncode==0 and f.is_file() else dict(returncode=proc.returncode)
 except subprocess.TimeoutExpired:result=dict(timed_out=True)
print(json.dumps(result))
""",directory=stage["directory"])
 try:r=json.loads(m.remote(m.name,runner,timeout=116))
 except (OSError,RuntimeError,subprocess.SubprocessError,ValueError) as exc:r=dict(transport_error=type(exc).__name__)
 m.record("compiled-shapes-physical",r)
def activate(plan,package):
 assert plan["release_field"]==m.read(m.w/package/"release.json")["bundle"]
 m.transfer("adaptive-release.json",m.w/package/"release.json")
 m.save(m.w/("plan-"+plan["release_field"][:12]+".json"),plan)
 m.transfer("shape.json",m.w/("plan-"+plan["release_field"][:12]+".json"))
 rec=m.spawn("collect")
 # A collector monitor exits on a real process change and is safe to reattach before or after a new PID comes up.
 mon="forestcraft-zone-tpu-monitor.service" if m.name=="sv-elf-tpu-zone" else "forestcraft-colab-monitor-tpu-v6e1.service"
 if subprocess.run(["systemctl","--user","is-active","--quiet",mon]).returncode:
  subprocess.run(["systemd-run","--user","--unit="+mon,"--collect","-p","Restart=on-failure","-p","RestartSec=12s","/usr/bin/python3",str(m.c/"collector-monitor.py"),m.name],capture_output=True,check=True)
 return rec
def live_proof(pid,cut,deadline,probe=None,worlds=240):
 limit=time.monotonic()+deadline
 while time.monotonic()<limit:
  try:
   p=s.ops.adm.actual(probe=probe)
   if p["ppid"]==pid and p["native_engines"]==worlds and p["libtpu_mapped"] and p["real_game_inference"] and p["connected"] and p["sent"] and p["restarts"]==0:
    hit=official.fresh_row(cut)
    if hit:p.update(first_ppo=hit,cut=cut,learner=m.current_learner()["pid"]);return p
  except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):pass
  time.sleep(8)
 raise RuntimeError("The collector did not prove a fresh on-policy contribution")
def roll_back(original):
 active=m.call('''
f=w/"collector-start.json";r=json.loads(f.read_text()) if f.is_file() else {};p=Path("/proc")/str(r.get("pid",-1))/"cmdline"
print(json.dumps(dict(release=r.get("release"),pid=r.get("pid"),args=[os.fsdecode(a) for a in p.read_bytes().split(bytes(1)) if a.endswith(b"/remote_actors.py")] if p.is_file() else [])))
''')
 if active["args"]:
  assert len(active["args"])==1
  if active["release"]==old["bundle"]:return
  assert active["release"]==stage["bundle"]
  s.ops.wait_empty(active["pid"],active["args"][0])
 cut=m.native(2**31,node=m.leader)["version"];original=dict(original,baseline_version=cut,time=time.time())
 p=activate(original,"adaptive-release");actual=live_proof(p["pid"],cut,660)
 m.record("pipeline-rollback",actual)
def finalize(keep,plan,current,field):
 if not keep:return
 cfg=m.read(m.w/"active-collector.json");assert cfg["release_field"] in (old["bundle"],stage["bundle"])
 cfg.update(package="pipeline-release",release_field=stage["bundle"],first_ppo=current["first_ppo"]["version"],verified_effective_ppo=field["tpu_sps"],selection_time=time.time())
 m.record("active-collector",cfg)
 owner=m.read(m.c/"campaign-ownership.json");entry=owner["colab"][m.name]
 assert entry["rank"]==900 and entry["release"] in (old["bundle"],stage["bundle"])
 entry["release"]=stage["bundle"];m.save(m.c/"campaign-ownership.json",owner)
def main():
 lock=(m.w/"pipeline-trial.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 # The official comparison includes telemetry from the original PID after restoring its management path.
 while not (m.w/"official-result.json").exists():
  if (m.w/"official-closed.json").exists() and (m.w/"official-restored.json").exists():
   unit="forestcraft-tpu-official-single-field.service"
   if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:break
  time.sleep(7)
 if m.read(m.root/"python/runs/forestcraft_colab/archetypes_state.json")["mastered"]:return
 if (m.w/"pipeline-selection.json").exists():return
 assert m.read(m.w/"official-closed.json")["broker_gone"] and m.read(m.w/"official-restored.json")["actor"]["native_engines"]==240
 route=m.read(s.override);assert route["guest_port"]==47327 and route["route"]=="origin" and route["trajectory_compression"]==6
 if not (m.w/"pipeline-original-collector.json").exists():
  inp=m.call('''
shape=json.loads((w/"shape.json").read_text());cid=int((b/"collector.pid").read_text());cmd=(Path("/proc")/str(cid)/"cmdline").read_bytes().split(bytes(1));entry=next(q.decode() for q in cmd if q.endswith(b"/remote_actors.py"))
level=int(cmd[cmd.index(b"--trajectory-compression-level")+1]) if b"--trajectory-compression-level" in cmd else 1
print(json.dumps(dict(shape=shape,entry=entry,pid=cid,level=level)))
''')
  assert inp["shape"]["release_field"]==old["bundle"] and inp["entry"]==old["directory"]+"/game-v0.114.0/tools/remote/remote_actors.py" and inp["shape"]["envs"]==240
  m.record("pipeline-original-collector",inp)
 if (m.w/"pipeline-rollback.json").exists():return
 inp=m.read(m.w/"pipeline-original-collector.json")
 try:
  if not (m.w/"pipeline-drained.json").exists():m.record("pipeline-drained",s.ops.wait_empty(inp["pid"],inp["entry"]))
  if not (m.w/"pipeline-device-parity.json").exists():validate()
  if not (m.w/"compiled-shapes-physical.json").exists():compiled_probe()
  if not (m.w/"pipeline-plan.json").exists():
   n=m.native(2**31,node=m.leader);assert n["pid"]==m.current_learner()["pid"]
   m.record("pipeline-plan",dict(inp["shape"],baseline_version=n["version"],time=time.time(),release_field=stage["bundle"],trajectory_compression_level=inp["level"]))
  plan=m.read(m.w/"pipeline-plan.json")
  if not (m.w/"pipeline-collector.json").exists():m.record("pipeline-collector",activate(plan,"pipeline-release"))
  if not (m.w/"pipeline-first-ppo.json").exists():m.record("pipeline-first-ppo",live_proof(m.read(m.w/"pipeline-collector.json")["pid"],plan["baseline_version"],770))
  current=m.read(m.w/"pipeline-first-ppo.json");assert current["native_sha"]==m.read(m.w/"pipeline-release/release.json")["native"] and current["ppid"]==m.read(m.w/"pipeline-collector.json")["pid"] and current["ppid"]!=inp["pid"]
  if not (m.report/"two-core-pipeline240.json").is_file():
   subprocess.run([TRAINING_PYTHON,"-u",str(m.w/"measure.py"),"pipeline240"],cwd=m.w,check=True,timeout=1250)
  field=m.read(m.report/"two-core-pipeline240.json");base=m.read(m.report/"two-core-gce240.json")
  host=s.probe.capture("wide240-pipeline",field["label"],current["ppid"])
  # Recycling starts the replacement before retiring its predecessor. One sample can briefly count both.
  assert plan["envs"]==240 and 240 in host["native_counts"] and min(host["native_counts"])>=200
  assert host["restarts"]==[0] and field["wall_seconds"]>=600
  s.fresh.audit("two-core-pipeline240.json","wide240-pipeline")
  keep=field["valid_sps"]>base["valid_sps"] and field["tpu_sps"]>base["tpu_sps"]
  if keep:finalize(True,plan,current,field)
  else:roll_back(inp["shape"])
  m.record("pipeline-selection",dict(selected=keep,original=base["valid_sps"],candidate=field["valid_sps"],original_tpu=base["tpu_sps"],
     candidate_tpu=field["tpu_sps"],sha=stage["bundle"] if keep else old["bundle"],physical_parity=len(m.read(m.w/"pipeline-device-parity.json")["rows"]),time=time.time()))
 except BaseException:
  # Report-read failures after validated admission can be retried with the running collector and its original anchor.
  if not (m.w/"pipeline-first-ppo.json").exists() and not (m.w/"pipeline-rollback.json").exists():roll_back(inp["shape"])
  raise
if __name__=="__main__":main()
