"""Keep only the existing GCE sampler's measured, source-restricted weight link during its funded assignment."""
import datetime,fcntl,importlib,json,os,subprocess,sys,time
m=importlib.import_module("tpu-control");x=importlib.import_module("gce-own-weights")
def start_guard():
 return x.g4('''
entry=loc/"gce-lease-guard.py";tmp=entry.with_suffix(".pending");tmp.write_text(source);tmp.chmod(0o600);os.replace(tmp,entry)
record=loc/"guard-pid.json";old=json.loads(record.read_text()) if record.exists() else {};pid=old.get("pid",-1)
cmd=Path("/proc")/str(pid)/"cmdline"
if cmd.is_file() and os.fsencode(entry) in cmd.read_bytes().split(bytes(1)):print(json.dumps(old))
else:
 assert (loc/"link_ed25519").is_file()
 with (loc/"guard.log").open("ab") as log:p=subprocess.Popen([sys.executable,"-I","-u",str(entry)],cwd=loc,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 r=dict(pid=p.pid,boot=boot,time=time.time());record.write_text(json.dumps(r));print(json.dumps(r))
''',source=(m.w/"gce-lease-guard.py").read_text())
def extend(state,limit,directory=None,report=None):
 old=state["until"];until=min(int(time.time()+7200),limit);assert until>old
 # The pre-existing identity stays bound to exactly the previously measured IP and forced weight command.
 res=x.lease(state["pub"],until,peer=state["peer"])
 assert res["source_restricted"] and res["forced_command"] and res["installed"]
 try:
  confirmed=x.g4('''
p=loc/"link.json";q=json.loads(p.read_text());assert q["learner_boot"]==boot and q["node"]=="gce" and q["expires_at"] in (old,new) and q["source_port"]==47325
assert (loc/"link_ed25519.pub").read_text().strip()==pub and not (loc/"link_ed25519").stat().st_mode&0o077
q["expires_at"]=new;temp=p.with_suffix(".pending");temp.write_text(json.dumps(q));temp.chmod(0o600);os.replace(temp,p)
print(json.dumps(json.loads(p.read_text())["expires_at"]))
''',old=old,new=until,pub=state["pub"]);assert confirmed==until
 except Exception:
  x.lease(state["pub"],old,peer=state["peer"]);raise
 state=dict(state,until=until);private=(m.w if directory is None else directory)/"gce-own-link-state.json"
 m.save(private,state);private.chmod(0o600)
 (report or m.record)("gce-own-retained",dict(expires=until,limit=limit,same_existing_principal=True,source_restricted=True,allowed_roles=["W","D","Z"],at=time.time()))
def recover_expired(limit):
 west=m.c/"gce-west4"
 admitted=m.read(west/"admission.json");created=m.read(west/"created.json")
 owner=m.read(m.c/"campaign-ownership.json");lease=m.read(m.w/"gce-own-weight-lease.json")
 expected=owner["gce"]
 assert owner["learner_session"]==m.leader and expected["id"]==created["id"]==admitted["instance_id"]
 assert expected["zone"]==created["zone"]==admitted["zone"]=="europe-west4-a"
 assert limit==int(datetime.datetime.fromisoformat(created["scheduling"]["terminationTime"]).timestamp())
 assert time.time()<limit-1800 and not m.read(m.root/"python/runs/forestcraft_colab/archetypes_state.json")["mastered"]
 assert x.host==created["public_address"] and x.gce.stage["boot"]==lease["collector_boot"]==admitted["host"]["boot"]
 assert x.prof["boot"]==lease["learner_boot"]==m.current_learner()["boot"]
 registered=x.gce.status()["status"];assert registered["alive"]==3 and registered["envs"]==10
 clean=x.g4('print(json.dumps(not (loc/"link_ed25519").exists() and not (loc/"link_ed25519.pub").exists()))')
 assert clean,"The previous runtime identity has not completed its expiry cleanup"
 x.enroll()
 channel=x.start_link();guard=start_guard();fresh=m.read(m.w/"gce-own-weight-lease.json")
 assert fresh["collector_boot"]==lease["collector_boot"] and fresh["learner_boot"]==channel["boot"]==guard["boot"]
 assert fresh["receipt"]["source_restricted"] and fresh["receipt"]["forced_command"]
 m.record("gce-west4-link-recovered",dict(collector_boot=fresh["collector_boot"],learner_boot=fresh["learner_boot"],guard_pid=guard["pid"],
      same_assigned_instances=True,prior_expired=True,source_restricted=True,at=time.time()))
 return guard

def main():
 lock=(m.w/"gce-retention.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 field=m.read(m.w/"gce-own-result.json");assert field["group_gain"]>0 and field["gce_sps"]>0
 limit=int(datetime.datetime.fromisoformat(m.read(m.c/"gce-credit/estimate.json")["termination_utc"]).timestamp())
 guard=None
 while time.time()<limit:
  state=m.read(m.w/"gce-own-link-state.json");owner=m.read(m.c/"campaign-ownership.json");course=m.read(m.root/"python/runs/forestcraft_colab/archetypes_state.json")
  if course["mastered"] or owner["learner_session"]!=m.leader:break
  try:
   if time.time()>=state["until"]:
    if limit-time.time()<1800:break
    guard=recover_expired(limit);state=m.read(m.w/"gce-own-link-state.json")
   if guard is None:guard=start_guard()
   existing=m.read(m.w/"gce-own-guard.json") if (m.w/"gce-own-guard.json").is_file() else {}
   if existing.get("pid")!=guard["pid"]:m.record("gce-own-guard",dict(**guard,auto_termination=limit,measured_group_gain=field["group_gain"]))
   # Local control remains available even if the TPU's monitoring route changes.
   chan=x.start_link();assert chan["boot"]==m.current_learner()["boot"]
   if time.time()>=state["until"]-1800 and state["until"]<limit:
    if time.time()>=state["until"]:break
    q=x.gce.status();assert q.get("status",{}).get("alive")==3 and q["status"].get("weight_port")==47324
    n=m.native(2**31,node=m.leader);status=m.read(m.root/"python/runs/forestcraft_colab/status.json")
    assert n["pid"]==status["pid"] and time.time()-status["time"]<150
    extend(state,limit)
  except (OSError,RuntimeError,subprocess.SubprocessError,ValueError,AssertionError) as exc:
   print("GCE link health retry",type(exc).__name__,flush=True)
  time.sleep(50)
 # The private key on G4 is separately time-bounded if either control host becomes unreachable.
 try:x.revert_key()
 except (OSError,RuntimeError,subprocess.SubprocessError):pass
if __name__=="__main__":main()
