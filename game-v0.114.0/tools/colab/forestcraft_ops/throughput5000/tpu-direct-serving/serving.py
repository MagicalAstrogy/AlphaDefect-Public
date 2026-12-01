"""Keep the two explicitly authorized Colab assignments connected through one provider SSH slot with desktop recovery."""
import fcntl,hashlib,importlib,json,os,re,secrets,signal,subprocess,sys,time
from pathlib import Path

source_dir=Path(__file__).resolve().parent
d=Path(os.environ.get("FORESTCRAFT_DIRECT_ASSIGNMENT_STATE",source_dir)).resolve()
assert d.parent==source_dir.parent
u=source_dir.parent/"tpu-v6e1";a=json.loads((d/"authorization.json").read_text());sys.path.insert(0,str(u))
o=importlib.import_module("official-trial");m=o.m;s=o.s
assert (a["source"],a["collector"])==(o.leader,o.peer) and o.leader!=o.peer
assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",n) for n in (o.leader,o.peer))
o.bound_source_boot=a["source_boot"]
sys.path.insert(0,str(m.c))
from direct_routing import collector_is_warm, direct_data_only
out=m.report.parent/d.name;out.mkdir(exist_ok=True)
cli=str(Path.home()/".local/bin/colab");interpreter=str(Path.home()/".local/share/uv/tools/google-colab-cli/bin/python")
def rec(name,data):
 m.save(d/(name+".json"),data);m.save(out/(name+".json"),data)
def read(p):return json.loads(p.read_text())
def course_done():
 p=m.root/"python/runs/forestcraft_colab/archetypes_state.json"
 return p.is_file() and bool(read(p)["mastered"])
def assignments():
 owner=read(m.c/"campaign-ownership.json")
 if (owner.get("learner_session"),owner.get("tpu_session"))!=(o.leader,o.peer):return False
 for name,boot in ((o.leader,a["source_boot"]),(o.peer,a["collector_boot"])):
  if owner.get("colab",{}).get(name,{}).get("boot")!=boot:return False
 script="""
import hashlib,json,logging,sys
from colab_cli.common import state
from colab_cli.auth import AuthProvider
logging.disable(logging.CRITICAL);state.auth_provider=AuthProvider.ADC
names=sys.argv[1:];live={s.endpoint for s in state.client.list_assignments()};result={}
for name in names:
 s=state.store.get(name)
 result[name]=hashlib.sha256(s.endpoint.encode()).hexdigest() if s and s.endpoint in live else None
print(json.dumps(result))
"""
 p=subprocess.run([interpreter,"-I","-c",script,o.leader,o.peer],capture_output=True,timeout=35,env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT="23"))
 if p.returncode:raise RuntimeError("Assigned-session inventory temporarily unavailable")
 reg=json.loads(p.stdout)
 return reg.get(o.leader)==a["source_endpoint_sha256"] and reg.get(o.peer)==a["collector_endpoint_sha256"]
def device_status(output):
 if isinstance(output,bytes):output=output.decode(errors="replace")
 data=next(json.loads(x.partition("FORESTCRAFT_DEVICE ")[2]) for x in output.splitlines() if "FORESTCRAFT_DEVICE {" in x)
 assert data["boot"]==a["collector_boot"] and data["role"]==o.peer and data["rank"]==900 and data["worlds"]>=200
 return data
def monitor_status(managed=False):
 # The backup already has a managed connection while its weights and trajectories are flowing.
 # Read exactly the same numeric status there and avoid a second kernel request during recovery.
 began=time.monotonic()
 if managed:
  try:
   master=o.master(o.peer)
   output=m.remote(o.peer,(source_dir/"read_status.py").read_text(),timeout=8)
   if o.master(o.peer)==master:
    data=device_status(output)
    data.update(read_method="managed_ssh",read_seconds=round(time.monotonic()-began,3));return data
  except (OSError,RuntimeError,subprocess.SubprocessError,ValueError,StopIteration):pass
 p=subprocess.run([cli,"--auth=adc","exec","-s",o.peer,"--timeout","20","-f",str(source_dir/"read_status.py")],env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT="24"),capture_output=True,timeout=38)
 if p.returncode:raise RuntimeError("TPU status read is temporarily unavailable")
 data=device_status(p.stdout)
 data.update(read_method="official_kernel",read_seconds=round(time.monotonic()-began,3))
 return data
def collector_ready():
 # A freshly started remote_actors process waits for its first direct weight
 # before launching worlds or writing collector.json. Its registered process
 # and port are sufficient to open the link; PPO rows prove actual admission.
 if not direct_data_only(m.c,o.peer):
  monitor_status(managed=True)
  return False
 program="""
import json,os,sys,time
from pathlib import Path
camp=Path('/content/sv_rl');w=camp/'tpu-v6e1'
assert (camp/'.forestcraft-campaign-id').read_text().strip()==tag
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==expected
rec=json.loads((w/'collector-start.json').read_bytes())
args=(Path('/proc')/str(rec['pid'])/'cmdline').read_bytes().split(bytes(1))
assert rec['boot']==expected and rec['rank']==900 and rec['envs']>=200
assert any(a.endswith(b'/tools/remote/remote_actors.py') for a in args)
assert args[args.index(b'--rank0')+1]==b'900' and args[args.index(b'--device')+1]==b'tpu'
assert args[args.index(b'--envs')+1]==str(rec['envs']).encode()
path=camp/'runs/collector/collector.json'
status=json.loads(path.read_bytes()) if path.exists() else {}
print(json.dumps(dict(registered_at=rec["time"],now=time.time(),
                      status={k:status.get(k) for k in ("started","time","alive","sent","version")})))
"""
 tag=read(m.c/"campaign-ownership.json")["tag"]
 prefix="expected="+repr(a["collector_boot"])+"\ntag="+repr(tag)+"\n"
 state=json.loads(m.remote(o.peer,prefix+program,timeout=18))
 return not collector_is_warm(state["registered_at"],state["status"],state["now"])

def check_primary():
 result=json.loads(m.remote(o.leader,o.g4.remote_program('''
r=b/"runs/forestcraft";s=json.loads((r/"status.json").read_text());p=int((b/"forestcraft-job.pid").read_text());args=(Path("/proc")/str(p)/"cmdline").read_bytes().split(bytes(1))
assert any(x.endswith(b"/train_defect.py") for x in args)
print(json.dumps(dict(boot=boot,pid=p,version=s["version"],mastered=s.get("mastered",False),time=time.time())))
''',assignment_boot=a["source_boot"]),timeout=18))
 assert result["boot"]==a["source_boot"]
 return result
def installed(pair):
 alias="forestcraft-"+o.peer;lookup=alias;gen=m.c/("host-generation-"+o.peer+".json")
 if gen.is_file():
  stamp=read(gen);assert stamp["session"]==o.peer and stamp["endpoint_sha"]==a["collector_endpoint_sha256"]
  lookup+="-"+stamp["endpoint_sha"][:16]
 pins=subprocess.run(["ssh-keygen","-F",lookup,"-f",str(m.c/"tunnel_hosts")],capture_output=True,check=True,timeout=8)
 keys=[x.split() for x in pins.stdout.splitlines() if x and not x.startswith(b"#")];assert keys and all(len(x)>=3 for x in keys)
 rows=[b" ".join((alias.encode(),key[1],key[2])) for key in keys]
 body=(source_dir/"serving-channel.py").read_bytes()
 return o.call(pair,'''
import socket,websocket
assert boot==expected_boot and not trial.exists()
for port in (47321,47325):
 with socket.create_connection(("127.0.0.1",port),timeout=5):pass
trial.mkdir(parents=True,mode=0o700);(trial/"known_hosts").write_text(pins)
buf=sys.stdin.buffer.read();assert hashlib.sha256(buf).hexdigest()==digest;compile(buf,"channel.py","exec");(trial/"channel.py").write_bytes(buf)
print(json.dumps(dict(boot=boot,sha=digest,at=time.time())))
''',body,pins=b"\n".join(rows).decode()+"\n",expected_boot=a["source_boot"],digest=hashlib.sha256(body).hexdigest())
def handoff_descriptor(pair):
 master=o.master(o.peer);g4=o.master(o.leader)
 supervisor=int(next(line.split()[1] for line in Path(f"/proc/{master}/status").read_text().splitlines() if line.startswith("PPid:")))
 argv=Path(f"/proc/{supervisor}/cmdline").read_bytes().split(bytes(1));assert os.fsencode(m.c/"tunnels.py") in argv and o.peer.encode() in argv
 assert any(l.split()==["PPid:",str(supervisor)] for l in Path(f"/proc/{master}/status").read_text().splitlines())
 options=Path(f"/proc/{master}/cmdline").read_bytes().split(bytes(1))
 if direct_data_only(m.c,o.peer):
  assert b"-R" not in options
 else:
  spec=m.read(s.override);assert spec["guest_port"]==47327 and spec["route"]=="origin"
  assert f"127.0.0.1:47327:127.0.0.1:{spec['local_port']}".encode() in options
 return dict(pair=pair,master=master,g4=g4,g4_birth=o.birth(g4),supervisor=supervisor,supervisor_birth=o.birth(supervisor),driver=os.getpid(),
             driver_birth=o.birth(os.getpid()),deadline=time.time()+7200,started=time.time())
def connect_once(pair):
 # Every connection resolves a fresh authorized ticket via the workstation client, verifying both assigned endpoint identities.
 code="""
import contextlib,ctypes,io,json,logging,resource,sys,time,urllib.parse,hashlib
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.commands.ssh import _build_ws_url
from colab_cli.client import COLAB_CLIENT_AGENT_HEADER
resource.setrlimit(resource.RLIMIT_CORE,(0,0));ctypes.CDLL(None).prctl(4,0,0,0,0);logging.disable(logging.CRITICAL)
name,source,dst_hash,src_hash,source_boot,pair=sys.argv[1:];assert name!=source
with contextlib.redirect_stdout(io.StringIO()):
 state.auth_provider=AuthProvider.ADC
 live={x.endpoint for x in state.client.list_assignments()}
 local=state.store.get(source);assert local and local.accelerator=="G4" and local.endpoint in live and hashlib.sha256(local.endpoint.encode()).hexdigest()==src_hash
 s=state.get_session(name,ignore_missing_session=True);assert s and s.accelerator=="V6E1" and s.name==name and s.endpoint in live and hashlib.sha256(s.endpoint.encode()).hexdigest()==dst_hash
 assert s.token_expires_at and s.token
 url=_build_ws_url(s,"proxy");host=urllib.parse.urlsplit(s.url).hostname;now=time.time()
 assert s.url.startswith("https://") and urllib.parse.urlsplit(url).hostname==host
 expires=s.token_expires_at.timestamp();deadline=min(now+7100,expires-8)
 assert deadline-now>=65
sys.stdout.buffer.write(json.dumps(dict(node=name,boot=source_boot,issued_at=now,deadline=deadline,expiry=expires,url=url,expected_host=host,
 purpose="current-pair-training",connection=pair,agent_key=COLAB_CLIENT_AGENT_HEADER["key"],agent_value=COLAB_CLIENT_AGENT_HEADER["value"])).encode())
"""
 client=subprocess.run([interpreter,"-I","-c",code,o.peer,o.leader,a["collector_endpoint_sha256"],a["source_endpoint_sha256"],a["source_boot"],pair],
                       stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=38,env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT="23"))
 if client.returncode:raise RuntimeError("Provider did not issue a usable ticket for the approved pair")
 try:
  return o.call(pair,'''
import ctypes
ctypes.CDLL(None).prctl(4,0,0,0,0);assert boot==expected_boot
data=sys.stdin.buffer.read(65536);assert 0<len(data)<65536 and not (trial/"process.json").exists()
with (trial/"channel.log").open("ab") as log:
 child=subprocess.Popen([sys.executable,"-I","-u",str(trial/"channel.py"),peer,str(trial)],stdin=subprocess.PIPE,stdout=log,stderr=log,start_new_session=True)
 try:child.stdin.write(data);child.stdin.close()
 finally:del data
result=dict(pid=child.pid,at=time.time());(trial/"process.json").write_text(json.dumps(result));print(json.dumps(result))
''',client.stdout,expected_boot=a["source_boot"])
 finally:del client
def fresh(after):
 n=m.native(after+1,node=o.leader)
 return next((r for r in n["records"] if r["epochs"] and not r["skipped"] and r["rows"]==sum(q[0] for q in r["ranks"].values()) and
              r["ranks"].get("900",[0,-1])[0] and r["ranks"]["900"][1]>after),None)
def manager_handoff(cfg):
 f=d/"manager-handoff.json"
 if not f.is_file():return False
 q=read(f)
 return (q["pair"]==cfg["pair"] and q["driver"]==cfg["driver"] and q["birth"]==cfg["driver_birth"]
         and time.time()<=q["until"]<=q["at"]+45)
def fallback(cfg,*,require_rows):
 p=d/"active.json"
 try:
  try:clean=o.stop(cfg["pair"]);rec("clean-"+cfg["pair"],clean)
  except (RuntimeError,OSError,subprocess.SubprocessError):pass
 finally:o.resume(cfg)
 if p.is_file() and read(p)["pair"]==cfg["pair"]:p.unlink()
 if not require_rows or direct_data_only(m.c,o.peer):return
 until=time.monotonic()+200;cut=None
 while time.monotonic()<until:
  try:
   master=o.master(o.peer)
   if master!=cfg["master"]:
    if cut is None:
     course=s.guest_course(47327);cut=check_primary()["version"]
    row=fresh(cut)
    if row:
     status=monitor_status(managed=True);rec("fallback-"+cfg["pair"],dict(at=time.time(),master=master,course=course,cut=cut,fresh_ppo=row,device=status));return
  except (OSError,RuntimeError,AssertionError,subprocess.SubprocessError,ValueError,StopIteration):pass
  time.sleep(4)
 raise RuntimeError("Original managed route is still recovering")
def fallback_watch():
 while not any((d/n).exists() for n in ("assignment-ended.json","training-complete.json")):
  file=d/"active.json"
  # If the desktop briefly loses G4 control, its original TPU data tunnel still returns as soon as the abandoned broker is retired.
  active=read(file)["pair"] if file.is_file() else None
  for attempt in sorted([*d.glob("connection-one-*.json"),*d.glob("attempt-one-*.json")]):
   prior=read(attempt);pair=prior["pair"]
   if pair==active or (d/("clean-"+pair+".json")).exists() or time.time()-attempt.stat().st_mtime<16:continue
   try:
    if file.is_file() and read(file)["pair"]==pair:continue
    rec("clean-"+pair,o.stop(pair))
   except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):pass

  if file.is_file():
   try:
    cfg=read(file);lost=(not o.same(cfg["driver"],cfg["driver_birth"]) and not manager_handoff(cfg)
                         or time.time()>cfg["deadline"]+5)
    if lost:fallback(cfg,require_rows=False)
   except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):pass
  time.sleep(3)
def confirm_intake(pair,cfg,cut):
 until=time.monotonic()+(570 if cfg.get("cold_start") else 145)
 first=None
 last_ack=last_sent=0
 while time.monotonic()<until and time.time()<cfg["deadline"]-3:
  if course_done() or (d/"maintenance").is_file():return None
  try:
   q=o.info(pair)
  except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
   print(time.time(),"Transient broker admission read",type(exc).__name__,flush=True)
  else:
   if not q["live"]:raise RuntimeError("Provider connection closed before the intake check")
   if q["ready"]:
    cfg["deadline"]=q["ready"]["trial_ends"];m.save(d/"active.json",cfg)
    if q["ack_count"] and "T" in q["roles"]:
     try:
      if first is None:
       first=fresh(cut)
       if first:until=max(until,time.monotonic()+180)
      if first:
       status=monitor_status()
       return q,first,status
      if time.monotonic()>=until-30 and q["ack_count"]>last_ack:
       # A missing optimizer receipt does not invalidate a live provider link. Keep the
       # session only while both verified weight ACKs and the collector's send count grow.
       if not assignments():raise AssertionError("The authorized assignments changed during admission")
       status=monitor_status()
       device=status["status"]
       if device["connected"] and device["version"]>cut and device["sent"]>last_sent:
        last_ack,last_sent=q["ack_count"],device["sent"]
        until=max(until,time.monotonic()+145)
        rec("awaiting-ppo",dict(pair=pair,cut=cut,actor_pid=status["pid"],actor_version=device["version"],
            trajectories_sent=last_sent,ack_count=last_ack,deadline=cfg["deadline"],at=time.time()))
     except (OSError,ValueError,RuntimeError,subprocess.SubprocessError,StopIteration) as exc:
      print(time.time(),"Transient collector admission read" if first else "Transient PPO admission read",type(exc).__name__,flush=True)
  time.sleep(4)
 raise RuntimeError("Data path did not confirm its actor snapshot, fresh PPO rows and collector status before expiry")

def session(pair,cfg,cut,existing_broker=None):
 launch=connect_once(pair) if existing_broker is None else {"pid":existing_broker}
 proof=confirm_intake(pair,cfg,cut)
 if proof is None:return
 q,first,status=proof
 info=dict(pair=pair,broker=launch["pid"],first_ppo=first,cut=cut,device=status,ready=q["ready"],connected=time.time(),deadline=cfg["deadline"])
 rec("connection-"+pair,info)
 if a.get("controlled_fallback_drill",True) and not (d/"recovery-tested.json").is_file():
  # Exercise a controlled loss of this data-only broker once. The detection path below handles it as any disconnect.
  if not (d/"drill-start.json").is_file():
   rec("drill-start",dict(pair=pair,at=time.time()));o.stop(pair)
  else:
   before=read(d/"drill-start.json");restored=d/("fallback-"+before["pair"]+".json")
   if restored.is_file() and before["pair"]!=pair:
    rec("recovery-tested",dict(first=before["pair"],fallback=read(restored)["fresh_ppo"]["version"],reconnected=pair,commit=first["version"],at=time.time()))
 if not a.get("controlled_fallback_drill",True) or (d/"recovery-tested.json").is_file():rec("serving",info)
 if cfg.get("previous_pair"):
  rec("renewed-"+pair,dict(previous=cfg["previous_pair"],pair=pair,previous_ack=cfg.get("previous_ack"),
      new_snapshot=q["last_ack"],first_ppo=first,verified=time.time(),desktop_fallback_between=False,
      previous_deadline=cfg["previous_deadline"],new_deadline=cfg["deadline"]))
 return supervise(pair,cfg,q)

def supervise(pair,cfg,q):
 next_inventory=next_health=0;last_ack=q["ack_count"];last_activity=time.monotonic()
 inventory_ok=control_ok=peer_ok=last_activity
 next_peer_probe=0
 while time.time()<cfg["deadline"]-3:
  if course_done() or (d/"maintenance").is_file():return
  if time.monotonic()>=next_inventory:
   try:assigned=assignments()
   except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
    print(time.time(),"Transient provider inventory read",type(exc).__name__,flush=True)
    if time.monotonic()-inventory_ok>180:return
    next_inventory=time.monotonic()+10
   else:
    if not assigned:rec("assignment-ended",dict(at=time.time(),reason="An authorized assignment ended or changed"));return
    inventory_ok=time.monotonic();next_inventory=inventory_ok+85
  try:
   q=o.info(pair)
   if not o.same(cfg["g4"],cfg["g4_birth"]):
    ctl=o.master(o.leader);primary=check_primary()
    if primary["boot"]!=a["source_boot"] or not assignments():return
    cfg.update(g4=ctl,g4_birth=o.birth(ctl));m.save(d/"active.json",cfg)
   control_ok=peer_ok=time.monotonic()
  except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
   # The workstation also downloads large checkpoints. Its management RPC timeout alone does not mean the
   # private G4/TPU stream stopped. Keep the already-bounded connection while the named collector gets new weights.
   print(time.time(),"Transient G4 broker status read",type(exc).__name__,flush=True)
   age=time.monotonic()-control_ok
   if age>55 and time.monotonic()>=next_peer_probe:
    try:
     peer=monitor_status();weights_time=peer["status"].get("weights_t") or 0
     if peer["at"]-weights_time>90:return
     peer_ok=time.monotonic();next_peer_probe=peer_ok+30
    except (OSError,RuntimeError,subprocess.SubprocessError,ValueError,StopIteration):
     next_peer_probe=time.monotonic()+8
   if time.monotonic()-max(control_ok,peer_ok)>150:return
   time.sleep(3);continue
  if not q["live"]:return "renew" if time.time()>=cfg["deadline"]-5 else None
  request=d/"renew-request.json"
  if request.is_file():
   change=read(request)
   if change["pair"]!=pair and (d/("clean-"+change["pair"]+".json")).is_file():
    change.update(deferred_from=change["pair"],pair=pair,at=max(time.time()+75,change["at"]));m.save(request,change)
    rec("reassigned-validation-"+pair,change)
   if change["pair"]==pair and time.time()>=change["at"]:
    request.unlink();rec("scheduled-validation-"+pair,dict(requested=change["at"],started=time.time()))
    return "renew"
  if q["ack_count"]!=last_ack:last_activity=time.monotonic();last_ack=q["ack_count"]
  if time.monotonic()-last_activity>105:return
  if time.monotonic()>=next_health:
   try:
    h=monitor_status()
    with (d/"health.jsonl").open("a") as f:f.write(json.dumps(dict(pair=pair,reported_at=time.time(),device=h,ack_count=last_ack))+"\n")
    rec("health",dict(pair=pair,device=h,ack_count=last_ack,latest_sha=q["last_ack"]["sha256"] if q["last_ack"] else None,at=time.time()))
   except (OSError,RuntimeError,subprocess.SubprocessError,ValueError,StopIteration) as exc:
    print(time.time(),"Transient TPU telemetry read",type(exc).__name__,flush=True);next_health=time.monotonic()+10
   else:next_health=time.monotonic()+38
  time.sleep(7)
 return "renew"

def renew_slot(cfg):
 if not assignments():
  rec("assignment-ended",dict(at=time.time(),reason="An authorized assignment ended or changed"));return None
 if course_done() or (d/"maintenance").is_file():return None
 head=check_primary();assert not head["mastered"] and o.same(cfg["g4"],cfg["g4_birth"])
 pair="one-"+secrets.token_hex(8);installed(pair)
 previous=cfg["pair"];last=o.info(previous);closed=o.stop(previous)
 assert closed["broker_gone"] and closed["ssh_gone"] and not closed["ephemeral_material_left"]
 rec("clean-"+previous,closed)
 # Only one provider slot is ever held. The independent local supervisor remains available on any failed renewal.
 successor=dict(cfg,pair=pair,previous_pair=previous,previous_ack=last.get("last_ack"),previous_deadline=cfg["deadline"],
                deadline=time.time()+7200,started=time.time())
 m.save(d/"active.json",successor);rec("attempt-"+pair,dict(pair=pair,previous=previous,at=time.time()))
 return successor,head["version"]
def main():
 lock=(d/"manager.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 adopted=None
 if (d/"active.json").is_file():
  cfg=read(d/"active.json")
  # A local service upgrade can adopt the already authenticated broker on the same live machines.
  if (manager_handoff(cfg) and not course_done() and not (d/"maintenance").is_file() and not (d/"assignment-ended.json").exists()
      and not o.same(cfg["driver"],cfg["driver_birth"]) and o.same(cfg["g4"],cfg["g4_birth"]) and assignments()):
   current=o.info(cfg["pair"])
   if current["live"] and current["ready"] and current["ack_count"] and "T" in current["roles"]:
    serving=d/"serving.json"
    admitted=serving.is_file() and read(serving)["pair"]==cfg["pair"]
    prior=cfg["driver"];cfg.update(driver=os.getpid(),driver_birth=o.birth(os.getpid()))
    m.save(d/"active.json",cfg);(d/"manager-handoff.json").unlink(missing_ok=True)
    rec("manager-adopted",dict(old_driver=prior,driver=os.getpid(),pair=cfg["pair"],ack_count=current["ack_count"],admitted=admitted,time=time.time()))
    adopted=(cfg,current,admitted)
  if adopted is None:fallback(cfg,require_rows=False)
 delay=8
 while not course_done() and not (d/"assignment-ended.json").exists():
  cfg=None
  try:
   if (d/"maintenance").is_file():time.sleep(5);continue
   if not assignments():
    rec("assignment-ended",dict(at=time.time(),reason="An authorized assignment ended or changed"));break
   if adopted is not None:
    cfg,current,admitted=adopted;adopted=None
    if admitted:outcome=supervise(cfg["pair"],cfg,current)
    else:outcome=session(cfg["pair"],cfg,check_primary()["version"],existing_broker=current["ready"]["pid"])
   else:
    cold=collector_ready()
    h=check_primary();assert not h["mastered"]
    if (d/"maintenance").is_file():continue
    pair="one-"+secrets.token_hex(8);installed(pair);cfg=dict(handoff_descriptor(pair),cold_start=cold);m.save(d/"active.json",cfg)
    rec("attempt-"+pair,dict(pair=pair,at=time.time()));o.release(cfg);outcome=session(pair,cfg,h["version"])
   while outcome=="renew":
    successor=renew_slot(cfg)
    if successor is None:break
    cfg,cut=successor
    outcome=session(cfg["pair"],cfg,cut)
   delay=8
  except (OSError,RuntimeError,subprocess.SubprocessError,AssertionError,ValueError,StopIteration) as exc:
   print(time.time(),"Direct path retry",type(exc).__name__,flush=True);delay=min(90,max(8,delay*1.5))
  finally:
   if cfg:
    try:fallback(cfg,require_rows=not course_done() and not (d/"assignment-ended.json").exists() and not (d/"maintenance").is_file())
    except (OSError,RuntimeError,subprocess.SubprocessError,AssertionError,ValueError,StopIteration) as exc:print("Managed fallback retry",type(exc).__name__,flush=True)
  if not course_done() and not (d/"assignment-ended.json").exists():time.sleep(delay)
 if course_done():rec("training-complete",dict(at=time.time()))
if __name__=="__main__":
 if sys.argv[1:]==["watch"]:fallback_watch()
 else:main()
