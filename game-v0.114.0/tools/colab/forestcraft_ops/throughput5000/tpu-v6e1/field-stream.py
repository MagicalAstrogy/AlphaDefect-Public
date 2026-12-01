"""Test the direct G4 source over existing local SSH forwards on the same live 240-game TPU process."""
import bisect,fcntl,importlib,importlib.util,json,os,subprocess,sys,time
from pathlib import Path

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

m=importlib.import_module("tpu-control");ops=importlib.import_module("adaptive-activate");route=importlib.import_module("tpu-weight-route");fresh=importlib.import_module("field-freshness")
probe=importlib.import_module("telemetry-audit")
override=m.c/("collector-upstream-"+m.name+".json")
def guest_course(port):
 return m.call('''
import socket
sys.path.insert(0,str(w/"release/game-v0.114.0/python"))
from sts2rl.bridge import recv_frame
with socket.create_connection(("127.0.0.1",port),timeout=12) as s:
 s.sendall(bytes.fromhex((b/".bridge-token").read_text().strip())+b"C?");v,_=recv_frame(s)
assert v["nostalgic_cards"] and v["full_card_pool"] and "FORESTCRAFT" in v["character"]
print(json.dumps(dict(epoch=v["epoch"],phase=v["phase"])))
''',port=port)
def switch(which):
 t=route.ports()[which]
 # Only this TPU changes upstream. All authentication remains in the previously established application and SSH clients.
 m.save(override,dict(session=m.name,local_port=t,route=which,primary=m.leader,at=time.time()))
 subprocess.run(["systemctl","--user","restart",route.unit],check=True,timeout=55)
 m.tunnel()
 deadline=time.monotonic()+75
 while time.monotonic()<deadline:
  status=m.read(m.c/("tunnel_status"+m.name+".json"))
  p=status["processes"].get(m.name,{})
  s=Path("/proc")/str(p.get("pid",-1))/"cmdline"
  if s.is_file() and f"127.0.0.1:47321:127.0.0.1:{t}".encode() in s.read_bytes().split(bytes(1)):
   return dict(route=which,target=t,ssh_pid=p["pid"],course=guest_course(47321),at=time.time())
  time.sleep(2)
 raise RuntimeError("The requested private forwarding destination was not observed")
def canary():
 record=m.w/"origin-body-canary.json"
 if record.is_file():return m.read(record)
 if not (m.w/"origin-course-canary.json").is_file():route.canary()
 p=m.call('''
entry=w/"tpu-origin-probe.py";log=(w/"origin-body-check.log").open("ab");child=subprocess.Popen([str(w/"xla-env312/bin/python"),"-I","-u",str(entry)],cwd=w,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps(dict(pid=child.pid)))
''')
 deadline=time.monotonic()+240
 while time.monotonic()<deadline:
  v=m.call('''
p=Path("/proc")/str(pid)/"cmdline";r=w/"origin-body-canary.json"
print(json.dumps(dict(live=p.is_file() and os.fsencode(w/"tpu-origin-probe.py") in p.read_bytes().split(bytes(1)),body=json.loads(r.read_text()) if r.is_file() else None)))
''',pid=p["pid"])
  if not v["live"]:
   assert v["body"] and len(v["body"])==3 and all(x["size"]>0 and x["sha256"] for x in v["body"])
   m.record("origin-body-canary",v["body"]);return v["body"]
  time.sleep(5)
 raise RuntimeError("The G4 origin test did not return the verified real actor snapshots")
def get_admission(plan):
 start=plan["baseline_version"];limit=time.monotonic()+360
 while time.monotonic()<limit:
  try:
   p=ops.adm.actual();n=m.native(start+1,node=m.leader)
   assert p["ppid"]==plan["ppid"] and p["actor"]==plan["actor"] and n["pid"]==m.current_learner()["pid"]
   hit=next((r for r in n["records"] if r["ranks"].get("900",[0,-1])[0]>0 and r["ranks"]["900"][1]>start and r["epochs"]>0 and not r["skipped"] and
               r["rows"]==sum(v[0] for v in r["ranks"].values())),None)
   if hit and p["native_engines"]==240 and p["connected"] and p["latest_version"] and p["latest_version"]>start and p["restarts"]==0 and p["libtpu_mapped"]:
    p.update(first_ppo=hit,cut=start,route=plan["route"]);m.record("stream-first-ppo",p);return
  except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):pass
  time.sleep(8)
 raise RuntimeError("240-world source switch lacked fresh canonical PPO evidence")
def main():
 lock=(m.w/"stream-field.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while not (m.w/"adaptive-accepted.json").exists():time.sleep(8)
 if m.read(m.root/"python/runs/forestcraft_colab/archetypes_state.json")["mastered"]:return
 cached=m.read(m.report/"two-core-adaptive.json");pre=m.read(m.w/"adaptive-first-ppo.json")
 assert pre["field_shape"]["envs"]==240 and cached["rank_rows"]["900"]>0
 fresh.audit("two-core-adaptive.json","wide240-cache")
 body=canary()
 print("Verified weights on both transports",[(q["port"],q["version"],round(q["finish"]-q["start"],2)) for q in body],flush=True)
 planfile=m.w/"stream-selection.json"
 if not planfile.exists():
  old=ops.adm.actual();assert old["ppid"]==pre["ppid"] and old["actor"]==pre["actor"] and old["native_engines"]>=200
  n=m.native(2**31,node=m.leader);assert n["pid"]==m.current_learner()["pid"]
  try:change=switch("origin")
  except Exception:switch("cache");raise
  m.record("stream-selection",dict(baseline_version=n["version"],ppid=old["ppid"],actor=old["actor"],envs=240,**change))
 plan=m.read(planfile)
 if not (m.w/"stream-first-ppo.json").exists():
  try:get_admission(plan)
  except Exception:switch("cache");raise
 if not (m.report/"two-core-stream240.json").is_file():
  proc=subprocess.Popen([TRAINING_PYTHON,"-u",str(m.w/"measure.py"),"stream240"],cwd=m.w)
  bad_since=None
  while proc.poll() is None:
   try:
    n=m.native(2**31,node=m.leader);head=m.read(m.t/"weight-distribution/management/head.json")
    if n["version"]-head["version"]>10 and time.time()-head["at"]>32:
     if bad_since is None:bad_since=time.monotonic()
     if time.monotonic()-bad_since>70:
      proc.terminate();proc.wait(timeout=20);m.record("stream-restored",dict(reason="Canonical donor cache stopped keeping up",**switch("cache")));return
    else:bad_since=None
   except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):pass
   time.sleep(12)
  if proc.returncode:raise RuntimeError("The streamed 240-world measurement failed")
 doc=m.read(m.report/"two-core-stream240.json");assert doc["wall_seconds"]>=600 and doc["rank_rows"]["900"]>0
 fresh.audit("two-core-stream240.json","wide240-stream");probe.capture("wide240-stream","g4-240-tpu-streamed-weights",pre["ppid"])
 m.record("stream-result",dict(pid=pre["ppid"],envs=240,valid_sps=doc["valid_sps"],tpu_sps=doc["tpu_sps"],net_gain_over_cached=doc["cache_240_net_gain"],time=time.time()))
if __name__=="__main__":main()
