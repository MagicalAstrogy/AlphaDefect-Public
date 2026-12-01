"""Recompress live trajectory frames on the existing TPU without restarting any game or the PJRT actor."""
import fcntl,importlib,json,os,subprocess,sys,time

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

m=importlib.import_module("tpu-control");up=importlib.import_module("field-stream");route=up.route
def listener(port,destination):
 return m.call('''
entry=w/"frame_repack.py";tag=str(port);record=w/("compressor-"+tag+".json");old=json.loads(record.read_text()) if record.is_file() else {}
pr=Path("/proc")/str(old.get("pid",-1))/"cmdline"
if pr.exists() and os.fsencode(entry) in pr.read_bytes().split(bytes(1)):
 print(json.dumps(old))
else:
 out=w/("trajectory-relay-"+tag+".jsonl");args=[sys.executable,"-I","-u",str(entry),"--listen",tag,"--upstream",str(destination),"--token-file",str(b/".bridge-token"),"--stats",str(out),"--wait-for-port","120"]
 with (w/("trajectory-relay-"+tag+".log")).open("ab") as log:
  p=subprocess.Popen(args,cwd=w,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
 doc=dict(pid=p.pid,listen=port,upstream=destination,boot=expected_boot,at=time.time())
 record.write_text(json.dumps(doc));print(json.dumps(doc))
''',port=port,destination=destination)
def stop_one(port):
 return m.call('''
import signal
r=w/("compressor-"+str(port)+".json");p=json.loads(r.read_text());pid=p["pid"];q=Path("/proc")/str(pid)/"cmdline"
if q.is_file() and os.fsencode(w/"frame_repack.py") in q.read_bytes().split(bytes(1)):
 args=q.read_bytes().split(bytes(1));assert args[args.index(b"--listen")+1]==str(port).encode() and pid==os.getsid(pid)
 os.kill(pid,signal.SIGTERM)
 for _ in range(60):
  if not q.is_file() or not q.read_bytes():break
  time.sleep(.1)
 assert not q.is_file() or not q.read_bytes()
print(json.dumps(dict(pid=pid,stopped=True)))
''',port=port)
def shadow():
 m.transfer("frame_repack.py",m.w/"frame_repack.py");one=listener(47328,47321);deadline=time.monotonic()+42
 try:
  while time.monotonic()<deadline:
   try:course=up.guest_course(47328);break
   except (RuntimeError,OSError,subprocess.SubprocessError):time.sleep(1)
  else:raise RuntimeError("The candidate trajectory relay did not pass the real course request")
 finally:stop_one(47328)
 m.record("trajectory-guest-shadow",dict(course=course,guest=one,source=m.sha(m.w/"frame_repack.py"),at=time.time()))
def activate(which,prior):
 dest=route.ports()[which];wport=47327
 guest=listener(47321,wport)
 try:
  m.save(up.override,dict(session=m.name,local_port=dest,guest_port=wport,route=which,primary=m.leader,trajectory_compression=6,at=time.time()))
  subprocess.run(["systemctl","--user","restart",route.unit],check=True,timeout=55);m.tunnel()
  limit=time.monotonic()+90
  while time.monotonic()<limit:
   status=m.read(m.c/("tunnel_status"+m.name+".json"));p=status["processes"].get(m.name,{})
   cmd=__import__("pathlib").Path("/proc")/str(p.get("pid",-1))/"cmdline"
   if cmd.exists() and f"127.0.0.1:{wport}:127.0.0.1:{dest}".encode() in cmd.read_bytes().split(bytes(1)):
    direct=up.guest_course(wport);edge=up.guest_course(47321);assert direct==edge
    return dict(guest=guest,upstream=which,ssh_pid=p["pid"],loopback=wport,course=edge,at=time.time())
   time.sleep(2)
  raise RuntimeError("The private trajectory relay was not active on the existing collector port")
 except Exception:
  stop_one(47321);up.switch(prior);raise
def summary(pid):
 raw=m.read(m.report.parent/"hardware/g4-240-tpu-trajectory-zlib6.json")["window"]
 v=m.call('''
rows=[json.loads(x) for x in (w/"trajectory-relay-47321.jsonl").read_text().splitlines()]
rows=[r for r in rows if r["pid"]==pid and start<=r["time"]<=end];first,last=rows[0],rows[-1]
print(json.dumps(dict(first=first,last=last,n=len(rows))))
''',pid=pid,start=raw["first_time"],end=raw["last_time"])
 assert v["n"]>=60
 a=v["first"];z=v["last"];ret={k:z[k]-a[k] for k in ("input_bytes","output_bytes","verified","frames","encode_wall")}
 assert ret["frames"]>0 and 0<ret["output_bytes"]<=ret["input_bytes"] and ret["verified"]>0
 ret.update(ratio=ret["output_bytes"]/ret["input_bytes"],seconds=z["time"]-a["time"],at=time.time())
 m.record("packed-traffic",ret);return ret
def main():
 lock=(m.w/"compression-field.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if not (m.w/"trajectory-guest-shadow.json").is_file():shadow()
 while not ((m.w/"stream-result.json").is_file() or (m.w/"stream-restored.json").is_file()):time.sleep(7)
 if m.read(m.root/"python/runs/forestcraft_colab/archetypes_state.json")["mastered"]:return
 selected="cache";ref="two-core-adaptive.json"
 if (m.w/"stream-result.json").is_file():
  active=m.read(m.report/"two-core-stream240.json");cached=m.read(m.report/ref)
  if active["valid_sps"]>=cached["valid_sps"]:
   selected="origin";ref="two-core-stream240.json"
 if not (m.w/"packed-selection.json").is_file():
  proof=m.read(m.w/"adaptive-first-ppo.json");current=up.ops.adm.actual()
  assert current["ppid"]==proof["ppid"] and current["actor"]==proof["actor"] and current["native_engines"]>=200
  prior=m.read(up.override)["route"];n=m.native(2**31,node=m.leader)
  moved=activate(selected,prior)
  m.record("packed-selection",dict(baseline_version=n["version"],ppid=proof["ppid"],actor=proof["actor"],reference=ref,prior=prior,envs=240,**moved))
 plan=m.read(m.w/"packed-selection.json");cut=plan["baseline_version"]
 if not (m.w/"packed-first-ppo.json").exists():
  limit=time.monotonic()+360
  while time.monotonic()<limit:
   try:
    current=up.ops.adm.actual();n=m.native(cut+1,node=m.leader);assert n["pid"]==m.current_learner()["pid"]
    assert plan["ppid"]==current["ppid"] and plan["actor"]==current["actor"]
    hit=next((r for r in n["records"] if r["ranks"].get("900",[0,-1])[0]>0 and r["ranks"]["900"][1]>cut and r["epochs"] and not r["skipped"]
              and r["rows"]==sum(s[0] for s in r["ranks"].values())),None)
    status=m.call('print(json.dumps(json.loads((w/"trajectory-relay-47321.jsonl").read_text().splitlines()[-1])))')
    if hit and status["frames"]>0 and status["verified"] and status["clients"]["T"] and current["native_engines"]==240 and current["connected"] and current["restarts"]==0:
     current.update(first_ppo=hit,traffic=status,cut=cut);m.record("packed-first-ppo",current);break
   except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):pass
   time.sleep(8)
  else:
   stop_one(47321);up.switch(plan["prior"]);raise RuntimeError("The unchanged actor did not admit fresh compressed PPO trajectories")
 if not (m.report/"two-core-packed240.json").is_file():
  subprocess.run([TRAINING_PYTHON,"-u",str(m.w/"measure.py"),"packed240"],cwd=m.w,check=True)
 doc=m.read(m.report/"two-core-packed240.json");traffic=summary(plan["guest"]["pid"]);up.fresh.audit("two-core-packed240.json","wide240-packed")
 up.probe.capture("wide240-packed","g4-240-tpu-trajectory-zlib6",plan["ppid"])
 m.record("packed-result",dict(pid=plan["ppid"],actor=plan["actor"],envs=240,valid_sps=doc["valid_sps"],tpu_sps=doc["tpu_sps"],net_gain=doc["raw_240_net_gain"],
     ratio=traffic["ratio"],upstream=plan["upstream"],at=time.time()))
if __name__=="__main__":main()
