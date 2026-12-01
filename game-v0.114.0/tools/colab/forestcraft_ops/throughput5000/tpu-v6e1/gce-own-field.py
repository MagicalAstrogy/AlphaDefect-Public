"""Offload the GCE collector's own weights while measuring all 240 TPU worlds and all other real PPO sources."""
import datetime,fcntl,importlib,json,os,subprocess,sys,time

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

m=importlib.import_module("tpu-control");x=importlib.import_module("gce-own-weights");s=importlib.import_module("field-stream")
def probe():
 code=(m.w/"tpu-origin-probe.py").read_text()
 code=code.replace('w=Path("/content/sv_rl/tpu-v6e1");b=w.parent','w=Path('+repr(x.gd)+');b=Path("/content/sv_rl")')
 code=code.replace('str(w/"release/game-v0.114.0/python")',repr(x.gce.stage["updated_project"]+"/python")).replace('for port in (47326,47321,47326):','for port in (47324,):')
 code=code.replace('w/"origin-body-canary.json"','w/"g4-new-origin-canary.json"')
 result=x.gce.node(x.gce.inspect_code+'''
p=process();f=Path(directory)/"g4-new-origin-canary.json";before=time.time();env=os.environ.copy()
r=subprocess.run([p["args"][0],"-I","-u","-c",payload],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=115)
if r.returncode:raise RuntimeError(r.stderr.decode(errors="replace")[-350:])
assert f.stat().st_mtime>=before
print(f.read_text())
''',directory=x.gd,payload=code)
 assert len(result)==1 and result[0]["port"]==47324 and result[0]["size"]>1 and result[0]["version"]>0
 m.record("gce-own-verified-weight",result)
def admit(stage):
 cut=stage["cutoff"];limit=time.monotonic()+600
 while time.monotonic()<limit:
  try:
   q=x.gce.status();st=q.get("status",{})
   if q["pid"]==stage["pid"] and st.get("alive")==3 and st.get("weight_route")=="direct" and st.get("weight_port")==47324 and st.get("version",-1)>cut:
    n=m.native(cut+1,node=m.leader);assert n["pid"]==m.current_learner()["pid"]
    firsts={}
    for row in n["records"]:
     if not row["epochs"] or row["skipped"] or row["rows"]!=sum(v[0] for v in row["ranks"].values()):continue
     for k in ("500","501","502","900"):
      a=row["ranks"].get(k,[0,-1])
      if a[0]>0 and a[1]>cut:firsts.setdefault(k,dict(version=row["version"],rows=a[0],min_policy=a[1]))
    if len(firsts)==4:
     tp=s.ops.adm.actual();assert tp["ppid"]==m.read(m.w/"adaptive-first-ppo.json")["ppid"] and tp["native_engines"]>=200 and tp["restarts"]==0
     m.record("gce-own-admission",dict(learner=n["pid"],gce_pid=q["pid"],tpu_pid=tp["ppid"],tpu_envs=tp["native_engines"],firsts=firsts,weight_transfer_s=st["weight_transfer_s"],time=time.time()))
     return
  except (OSError,RuntimeError,subprocess.SubprocessError,ValueError):pass
  time.sleep(8)
 raise RuntimeError("The renewed GCE weight path did not demonstrate fresh committed samples from all three ranks")
def main():
 lock=(m.w/"gce-own-field.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while not (m.w/"packed-result.json").exists():time.sleep(8)
 # Avoid overlapping the optional chip-to-chip network probe with this roll-out or its measurement.
 deadline=time.monotonic()+330
 while time.monotonic()<deadline and subprocess.run(["systemctl","--user","is-active","--quiet","forestcraft-tpu-data-peer-recheck.service"]).returncode==0:time.sleep(6)
 if m.read(m.root/"python/runs/forestcraft_colab/archetypes_state.json")["mastered"]:return
 if not (m.w/"gce-own-admission.json").exists():
  prior=None
  try:
   lease=m.w/"gce-own-weight-lease.json";revoked=m.w/"gce-own-revocation.json"
   if not lease.is_file() or revoked.is_file() and revoked.stat().st_mtime>=lease.stat().st_mtime:x.enroll()
   m.record("gce-own-channel",x.start_link())
   if not (m.w/"gce-own-verified-weight.json").exists():
    # After the source connects, the forced GCE command opens its private receiver port.
    until=time.monotonic()+50
    while time.monotonic()<until:
     ok=x.gce.node(x.gce.inspect_code+'''
print(json.dumps(any(c.split()[1]=="0100007F:"+format(47324,"04X") and c.split()[3]=="0A" for c in Path("/proc/net/tcp").read_text().splitlines()[1:])))
''')
     if ok:break
     time.sleep(2)
    probe()
   if not (m.w/"gce-own-activation.json").exists():
    n=m.native(2**31,node=m.leader);assert n["pid"]==m.current_learner()["pid"]
    prior=x.change_route(True);m.record("gce-own-activation",dict(cutoff=n["version"],**prior))
   admit(m.read(m.w/"gce-own-activation.json"))
  except Exception:
   if prior is not None or (m.w/"gce-own-activation.json").exists():x.change_route(False)
   x.revert_key();raise
 if not (m.report/"two-core-gce240.json").exists():
  subprocess.run([TRAINING_PYTHON,"-u",str(m.w/"measure.py"),"gce240"],check=True,cwd=m.w)
 report=m.read(m.report/"two-core-gce240.json");assert report["wall_seconds"]>=600 and report["gce_sps"]>0
 s.fresh.audit("two-core-gce240.json","wide240-gce-own")
 s.probe.capture("wide240-gce-own","g4-240-tpu-gce-own-weights",m.read(m.w/"adaptive-first-ppo.json")["ppid"])
 m.record("gce-own-result",dict(group_sps=report["valid_sps"],tpu_sps=report["tpu_sps"],gce_sps=report["gce_sps"],group_gain=report["group_gain"],at=time.time()))
if __name__=="__main__":main()
