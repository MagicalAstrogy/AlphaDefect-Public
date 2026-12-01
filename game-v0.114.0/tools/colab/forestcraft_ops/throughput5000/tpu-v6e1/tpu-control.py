"""A single Colab TPU collector on the existing authenticated G4 bridge."""
import argparse
import fcntl
import hashlib
import importlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

w=Path(__file__).resolve().parent
t=w.parent;c=t.parent;g=t/"g4-consolidation"
sys.path[:0]=[str(g),str(t/"hardware"),str(c/"ritsu-06161")]
from stage import root,ssh,remote,save
from provision import list_now,live_rates
import provider
from window import native
report=root/"python/runs/forestcraft_colab/performance_5000/tpu-v6e1"
g4report=report.parent/"g4-consolidation"
_roles=json.loads((c/"campaign-ownership.json").read_text()) if (c/"campaign-ownership.json").is_file() else {}
name=_roles.get("tpu_session","sv-elf-tpu-v6e1");leader=_roles.get("learner_session","sv-elf-g4-one")

def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def record(key,obj):
 save(w/(key+".json"),obj);save(report/(key+".json"),obj)
def learner_generations():
 current=read(g4report/"canonical-accepted.json")
 owners=[current]
 paths=[g4report/"bounded-engine-start.json",report.parent/"step-continuation/started.json",
        *report.parent.glob("*/g4-started.json")]
 # Each handoff identifies the incumbent it actually retired on this assignment.
 # Staged releases and starts on another boot cannot become the TPU's learner.
 for path,nxt in sorted(((p,read(p)) for p in paths if p.is_file()),key=lambda row:row[1]["at"]):
  boot_ok=nxt["boot"]==current["boot"]
  replacement=path.parent
  if (not boot_ok and nxt.get("restored_assignment") and (replacement/"g4-loaded.json").is_file()
      and nxt["source_boot"]==current["boot"] and nxt["release"]==current["release"]):
   link=replacement/"source-transfer.json";released=read(link if link.is_file() else replacement/"released.json");loaded=read(replacement/"g4-loaded.json")
   boot_ok=(released["prior_boot"]==current["boot"] and released["recovery"]["checkpoint_sha256"]==nxt["sha"]
       and (loaded["boot"],loaded["pid"],loaded["version"])==(nxt["boot"],nxt["pid"],nxt["version"])
       and loaded["model_equal"] and loaded["optimizer_equal"] and loaded["muon_equal"] and loaded["ema_equal"])
  if (boot_ok and nxt["source_pid"]==current["pid"]
      and nxt["version"]>=current["version"] and nxt["at"]>current["at"]):
   current=nxt
   owners.append(nxt)
 return owners
def current_learner():
 return learner_generations()[-1]
def identity():
 code="""from colab_cli.common import state
from colab_cli.auth import AuthProvider
import json,hashlib,sys
state.auth_provider=AuthProvider.ADC;s=state.store.get(sys.argv[1]);assert s and s.name==sys.argv[1]
print(json.dumps(dict(name=s.name,endpoint_sha=hashlib.sha256(s.endpoint.encode()).hexdigest(),accelerator=s.accelerator,variant=s.variant)))"""
 return json.loads(subprocess.check_output([provider.cli_python,"-I","-c",code,name],timeout=20,stderr=subprocess.PIPE))
def allocate():
 lock=(w/"allocation.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
 assert (g4report/"old-colabs-released/sv-elf.json").is_file() and read(g4report/"single-colab-confirmed.json")["new_primary"]==leader
 survivors=list_now();assert "sv-elf" not in survivors and leader in survivors
 if "?" in survivors:raise RuntimeError("There is an untracked live assignment; reconcile it before requesting another accelerator")
 assert read(c/"campaign-ownership.json")["learner_session"]==leader
 retired=g4report/"old-colabs-released";assert all(read(p)["confirmed_absent"] for p in retired.glob("*.json"))
 if (w/"allocation.json").is_file():
  old=read(w/"allocation.json")
  assert name in survivors and identity()["endpoint_sha"]==old["endpoint_sha"]
  if old.get("cu_per_hour",0)>0:return
 intent=w/"allocation-intent.json"
 if name in survivors:
  prior=read(intent);assert name not in prior["before_names"]
 else:
  requests=report/"requests.jsonl"
  if requests.is_file():
   last=json.loads(requests.read_text().splitlines()[-1])
   mandated=max([0]+[a.get("retry_after_s") or 0 for a in last.get("provider_codes",[]) if isinstance(a,dict)])
   wait=max(110,mandated)-(time.time()-last["at"])
   if wait>0:time.sleep(wait)
   survivors=list_now()
   if name in survivors or "?" in survivors:raise RuntimeError("The assignment inventory changed during provider backoff; reconcile before requesting a TPU")
  before=live_rates();assert before["count"]==len(survivors) and before["balance"]>0
  prior=dict(before=before,before_names=survivors,requested="V6E1",at=time.time())
  save(intent,prior)
  env=dict(provider.env,COLAB_CLI_ASSIGN_RETRIES="0",COLAB_CLI_REQUEST_TIMEOUT="180")
  try:
   p=subprocess.run([provider.cli_python,str(w/"request-tpu.py"),"--auth=adc","new","-s",name,"--tpu","V6E1"],env=env,capture_output=True,text=True,timeout=385)
   status=p.returncode
   status_codes=[json.loads(line.partition(" ")[2]) for line in (p.stdout+"\n"+p.stderr).splitlines() if line.startswith("FORESTCRAFT_PROVIDER ")]
   if not status_codes and status:
    public=p.stderr.lower()
    status_codes=[{"client_class":s} for s in ("precondition failed","not entitled","rejected accelerator","timed out","unavailable","access denied") if s in public]
  except subprocess.TimeoutExpired:status=124;status_codes=[{"network":"local-client-timeout"}]
  survivors=list_now()
  with (report/"requests.jsonl").open("a") as f:f.write(json.dumps(dict(at=time.time(),status=status,provider_codes=status_codes,allocated=name in survivors))+"\n")
  if name not in survivors:raise RuntimeError(f"Colab did not assign V6E1 (client {status}, provider responses {status_codes})")
 ident=identity()
 first=dict(**ident,before=prior["before"],requested=prior["requested"],allocated_at=time.time(),baseline=prior["before_names"])
 record("allocation",first)
 assert ident["accelerator"].upper()=="V6E1" and ident["variant"].upper()=="TPU",ident
 live=provider.official(["sessions"])
 line=next(l for l in live.splitlines() if "["+name+"]" in l)
 assert re.search(r"V6E1\b",line,re.I), "Live assignment did not match V6E1"
 for _ in range(12):
  now=list_now();after=live_rates()
  if set(now)==set(prior["before_names"])|{name} and after["count"]==len(now) and after["rate"]>prior["before"]["rate"]:break
  time.sleep(3)
 else:raise RuntimeError("The official marginal CU rate for this single new assignment is not yet confirmed")
 first.update(after=after,cu_per_hour=round(after["rate"]-prior["before"]["rate"],4),actual_accelerator="V6E1")
 record("allocation",first);print("Allocated Colab V6E1",first["cu_per_hour"],"CU/h",flush=True)
def tunnel():
 unit="forestcraft-colab-tunnels-tpu-v6e1.service"
 if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:
  subprocess.run(["systemd-run","--user","--unit="+unit,"--collect","-p","Restart=on-failure","-p","RestartSec=8s",
   "/usr/bin/python3","-u",str(c/"tunnels.py"),name],capture_output=True,check=True,timeout=30)
 deadline=time.monotonic()+260
 while time.monotonic()<deadline:
  try:
   if remote(name,'from pathlib import Path;print(Path("/proc/self/cgroup").read_text().strip())',timeout=10).strip()==b"0::/":return
  except (RuntimeError,subprocess.SubprocessError,OSError):pass
  time.sleep(5)
 raise RuntimeError("The assigned TPU did not establish its SSH workload tunnel")
def code(s,*,root_required=True,**kwargs):
 tag=read(c/"campaign-ownership.json")["tag"]
 q=dict(tag=tag,root_required=root_required,**kwargs)
 roles=read(c/"campaign-ownership.json")
 if roles.get("tpu_session")==name and name in roles.get("colab",{}):q["expected_boot"]=roles["colab"][name]["boot"]
 elif (w/"host.json").is_file():q["expected_boot"]=read(w/"host.json")["boot"]
 else:q["expected_boot"]=None
 return "\n".join(k+"="+repr(v) for k,v in q.items())+"\n"+'''
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time
b=Path("/content/sv_rl");w=b/"tpu-v6e1";owner=b/".forestcraft-campaign-id"
assert owner.is_file() and owner.read_text().strip()==tag
assert not root_required or Path("/proc/self/cgroup").read_text().strip()=="0::/"
assert expected_boot is None or Path("/proc/sys/kernel/random/boot_id").read_text().strip()==expected_boot
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
'''+s
def call(s,**kwargs):return json.loads(remote(name,code(s,**kwargs),timeout=70))
def inspect_direct(s,*,probe_timeout=25,**kwargs):
 # Post-rollout device and library checks use the notebook's read-only probe
 # while the single provider SSH connection carries the training data.
 body=code(s,root_required=False,**kwargs)
 probe=("import contextlib,io,json,traceback\n_sink=io.StringIO()\ntry:\n"
        " with contextlib.redirect_stdout(_sink):exec("+repr(body)+",{})\n"
        " print('FORESTCRAFT_INSPECT '+json.dumps(json.loads(_sink.getvalue())))\n"
        "except Exception as _error:\n"
        " _frames=traceback.extract_tb(_error.__traceback__)\n"
        " _guest=[frame.lineno for frame in _frames if frame.filename=='<string>']\n"
        " print('FORESTCRAFT_INSPECT_ERROR '+json.dumps([type(_error).__name__,_guest[-1] if _guest else _frames[-1].lineno]))\n")
 with tempfile.NamedTemporaryFile(mode="w",suffix=".py") as f:
  f.write(probe);f.flush()
  cp=subprocess.run([str(Path.home()/".local/bin/colab"),"--auth=adc","exec","-s",name,"--timeout",str(probe_timeout),"-f",f.name],
      capture_output=True,text=True,timeout=probe_timeout+17,env=dict(os.environ,COLAB_CLI_REQUEST_TIMEOUT=str(probe_timeout+2)))
 if cp.returncode:raise RuntimeError("TPU read-only inspection is temporarily unavailable")
 for line in cp.stdout.splitlines():
  if "FORESTCRAFT_INSPECT_ERROR " in line:
   kind,num=json.loads(line.partition("FORESTCRAFT_INSPECT_ERROR ")[2])
   raise RuntimeError(f"TPU guest {kind} at probe line {num}")
  if "FORESTCRAFT_INSPECT " in line:return json.loads(line.partition("FORESTCRAFT_INSPECT ")[2])
 raise RuntimeError("The TPU inspection returned no result")

def claim():
 a=read(w/"allocation.json");ident=identity();assert ident["endpoint_sha"]==a["endpoint_sha"] and ident["accelerator"].upper()=="V6E1"
 tag=read(c/"campaign-ownership.json")["tag"]
 program=r'''
from pathlib import Path
import os
b=Path("/content/sv_rl");owner=b/".forestcraft-campaign-id"
assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
if b.exists():assert owner.is_file() and owner.read_text().strip()==tag
else:
 b.mkdir(mode=0o700)
 with owner.open("x") as f:f.write(tag+"\n")
(b/"tpu-v6e1").mkdir(exist_ok=True,mode=0o700)
'''
 remote(name,"tag="+repr(tag)+"\n"+program,timeout=30)
def transfer(member,src):
 from verified_upload import transfer_file
 return transfer_file(member,src,call=call,code=code,connection=ssh(name))
def host_setup():
 tunnel();claim()
 transfer("tpu_host.py",w/"tpu_host.py")
 h=call('''print(subprocess.check_output([sys.executable,"-I",str(w/"tpu_host.py"),"hardware"],text=True))''')
 quota=h.get("cpu_quota")
 usable=float(h["affinity_count"])
 if quota and not quota.startswith("max"):
  n,p=map(int,quota.split());usable=min(usable,n/p)
 h.update(provider_accelerator=identity()["accelerator"],cu_per_hour=read(w/"allocation.json")["cu_per_hour"],usable_vcpus=usable)
 record("host",h)
 if h["usable_vcpus"]<40:
  record("insufficient-cpus",dict(host=h,requested_min=40,at=time.time()))
  release("The measured usable CPU allocation was under 40 vCPUs")
  raise RuntimeError("This TPU did not meet the requested CPU size")
 assert h["architecture"]=="x86_64" and h["root_cgroup"]=="0::/"
 owner=read(c/"campaign-ownership.json");assert owner["learner_session"]==leader
 profile=read(w/"active-collector.json") if (w/"active-collector.json").is_file() else {}
 entry=dict(boot=h["boot"],release=profile.get("release_field",read(w/"release.json")["bundle"]),rank=900,role="tpu_collector")
 if name in owner["colab"]:assert owner["colab"][name]==entry
 owner["colab"][name]=entry;save(c/"campaign-ownership.json",owner)
 if h["tpu_v6e_pci"]:assert len(h["tpu_v6e_pci"])==1
 assert read(w/"release.json")["parent"] in {read(g/n)["manifest"]["bundle"] for n in ("production-runtime.json","memory-runtime.json")}
 for member,file in [("file-hashes.json",w/"file-hashes.json"),("release.json",w/"release.json"),("tpu-collector.tar.gz",w/"tpu-collector.tar.gz"),
                     ("runtime-probe.py",w/"runtime-probe.py"),("parity.py",w/"parity.py"),("parity-corpus.pkl",t/"corpus/parity-corpus.pkl"),
                     ("parity-weight.pt",t/"corpus/actor-1306.pt"),("parity-weight-1305.pt",t/"corpus/actor-1305.pt"),("train-config.json",c/"recover-primary/train-config.json")]:
  transfer(member,file)
 # Hand this simulation worker only the scoped application bridge credential under a private guest file.
 token=(c/"bridge-token").read_bytes();assert len(bytes.fromhex(token.decode().strip()))==32
 remote(name,code('''
p=b/".bridge-token";raw=sys.stdin.buffer.read();assert len(bytes.fromhex(raw.decode().strip()))==32
if p.exists():assert bytes.fromhex(p.read_text().strip())==bytes.fromhex(raw.decode().strip())
else:
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 with os.fdopen(fd,"wb") as f:f.write(raw)
assert p.stat().st_mode&0o077==0
'''),token,timeout=30)
 del token
 q=spawn("setup");record("setup-process",q)
def spawn(role):
 return call('''
f=w/(role+"-pid.json");prior=json.loads(f.read_text()) if f.is_file() else {}
pr=Path("/proc")/str(prior.get("pid",-1))/"cmdline";cmd=pr.read_bytes().split(bytes(1)) if pr.is_file() else []
entry=w/"tpu_host.py";collector=w/"release/game-v0.114.0/tools/remote/remote_actors.py"
if role=="setup" and (w/"ready.json").is_file() or (os.fsencode(entry) in cmd and os.fsencode(role) in cmd) or (role=="collect" and any(a.startswith(os.fsencode(w)+b"/") and a.endswith(b"/remote_actors.py") for a in cmd)):
 print(json.dumps(prior))
else:
 with (w/(role+".log")).open("ab") as log:
  p=subprocess.Popen([sys.executable,"-I","-u",str(entry),role],cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 doc=dict(pid=p.pid,at=time.time());tmp=f.with_suffix(".tmp");tmp.write_text(json.dumps(doc));os.replace(tmp,f);print(json.dumps(doc))
''',role=role)
def readiness():
 return call('''
def val(n):return json.loads((w/n).read_text()) if (w/n).is_file() else None
p=val("setup-pid.json");cmd=Path("/proc")/str(p["pid"])/"cmdline"
print(json.dumps(dict(boot=expected_boot,live=cmd.is_file() and os.fsencode(w/"tpu_host.py") in cmd.read_bytes().split(bytes(1)),ready=val("ready.json"),
 runtime=val("runtime-probe.json"),parity=val("device-parity.json"),installed=val("installed.json"))))
''')
def ensure_field_runtime(profile):
 manifest=read(w/profile["package"]/"release.json");digest=manifest["bundle"];assert digest==profile["release_field"]
 if call('''
rt=w/("standby-"+digest[:12]);v=w/"adaptive-release.json"
ok=rt.is_dir() and v.is_file() and json.loads(v.read_text())["bundle"]==digest and all((rt/n).is_file() and sha(rt/n)==h for n,h in changed.items())
print(json.dumps(ok))
''',digest=digest,changed=manifest["changed"]):return
 for member,file in (("recovery-field.tar.gz","tpu-collector.tar.gz"),("recovery-field-index.json","file-hashes.json"),("adaptive-release.json","release.json")):
  transfer(member,w/profile["package"]/file)
 receipt=call('''
import tarfile,tempfile
archive=w/"recovery-field.tar.gz";assert sha(archive)==digest
rt=w/("standby-"+digest[:12]);index=json.loads((w/"recovery-field-index.json").read_text())
if not rt.exists():
 with tempfile.TemporaryDirectory(dir=w) as tmp:
  dest=Path(tmp)/"root";dest.mkdir()
  with tarfile.open(archive,"r:gz") as tf:tf.extractall(dest,filter="data")
  for name,(h,mode) in index.items():assert sha(dest/name)==h and (dest/name).stat().st_mode&0o111==mode&0o111,name
  dest.rename(rt)
for name,(h,mode) in index.items():assert sha(rt/name)==h,name
print(json.dumps(dict(bundle=digest,files=len(index),time=time.time(),boot=expected_boot)))
''',digest=digest)
 record("serving-cold-runtime",receipt)
def start():
 proof=readiness();assert proof["ready"] and proof["parity"] and proof["runtime"]["backend"]=="TPU"
 record("device-verification",proof)
 prof=read(w/"active-collector.json") if (w/"active-collector.json").is_file() else {}
 worlds=prof.get("envs") or current_learner().get("worlds") or 240
 n=native(2**31,node=leader)
 assert n["native"] and n["pid"]==current_learner()["pid"]
 plan=dict(envs=worlds,actors=1,rank=900,baseline_version=n["version"],time=time.time())
 if prof:
  plan.update(release_field=prof["release_field"],trajectory_compression_level=prof.get("trajectory_compression_level",1))
  if "lesson_enabled" in prof:plan["lesson_enabled"]=prof["lesson_enabled"]
  if "repack_input_compression" in prof:
   repacking=call('''
record=w/"compressor-47321.json";p=json.loads(record.read_text()) if record.is_file() else {}
cmd=Path("/proc")/str(p.get("pid",-1))/"cmdline";argv=cmd.read_bytes().split(bytes(1)) if cmd.is_file() else []
print(json.dumps(p.get("boot")==expected_boot and p.get("upstream")==47327 and os.fsencode(w/"frame_repack.py") in argv))
''')
   if repacking:plan["trajectory_compression_level"]=prof["repack_input_compression"]
  ensure_field_runtime(prof)
 label="serving-shape" if (w/"shape.json").is_file() else "shape"
 record(label,plan);transfer("shape.json",w/(label+".json"))
 result=spawn("collect");record("serving-process" if prof else "collector-process",result)
 print("TPU collector",result["pid"],"configured for",worlds,"native games with rank 900",flush=True)
def release(reason):
 a=read(w/"allocation.json");assert name not in a["baseline"] and a["name"]==name
 now=list_now()
 if name in now:
  assert identity()["endpoint_sha"]==a["endpoint_sha"]
  if (w/"host.json").exists():assert call('print(json.dumps(Path("/proc/sys/kernel/random/boot_id").read_text().strip()))')==read(w/"host.json")["boot"]
  provider.official(["stop","-s",name],timeout=115)
 after=list_now();assert name not in after and leader in after
 record("released",dict(reason=reason,survivors=after,time=time.time()))
 owner=read(c/"campaign-ownership.json")
 if name in owner["colab"]:
  owner.setdefault("retired_colab",{})[name]=owner["colab"].pop(name);save(c/"campaign-ownership.json",owner)
 subprocess.run(["systemctl","--user","stop","forestcraft-colab-tunnels-tpu-v6e1.service","forestcraft-colab-monitor-tpu-v6e1.service"],capture_output=True)
if __name__=="__main__":
 parser=argparse.ArgumentParser();parser.add_argument("op",choices=["allocate","setup","inspect","start","release","expire"]);parser.add_argument("--reason")
 args=parser.parse_args()
 if args.op=="allocate":allocate()
 if args.op=="setup":host_setup()
 if args.op=="inspect":print(json.dumps(readiness()))
 if args.op=="start":start()
 if args.op=="release":
  assert args.reason;release(args.reason)

 if args.op=="expire" and (w/"allocation.json").exists() and not (w/"released.json").exists() and not (w/"accepted.json").exists():
  if time.time()-read(w/"allocation.json")["allocated_at"]>85*60:
   release("Bounded collector trial expired before verified G4 PPO acceptance")
