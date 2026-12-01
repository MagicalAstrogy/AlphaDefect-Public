from pathlib import Path
import fcntl,hashlib,importlib,json,os,re,shlex,subprocess,sys,time
w=Path(__file__).resolve().parent;t=w.parent;c=t.parent;u=t/"tpu-v6e1";g=t/"g4-consolidation"
sys.path[:0]=[str(g),str(c/"ritsu-06161"),str(t/"hardware"),str(u)]
from provision import list_now,live_rates
from stage import root,remote,ssh,save
import provider
from window import native
from importlib import import_module
name="sv-elf-g4-sampler";primary="sv-elf-g4-one"
out=root/"python/runs/forestcraft_colab/performance_5000/wide-collector";out.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def record(n,v):
 save(w/(n+".json"),v);save(out/(n+".json"),v)
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def client_identity():
 code="""from colab_cli.common import state
from colab_cli.auth import AuthProvider
import hashlib,json,sys
state.auth_provider=AuthProvider.ADC;s=state.store.get(sys.argv[1]);assert s
print(json.dumps(dict(name=s.name,accelerator=s.accelerator,variant=s.variant,endpoint=hashlib.sha256(s.endpoint.encode()).hexdigest())))"""
 result=subprocess.run([provider.cli_python,"-I","-c",code,name],env=provider.env,capture_output=True,text=True,check=True,timeout=25)
 return json.loads(result.stdout.splitlines()[-1])
def reserve():
 if (w/"g4-sampler-disabled.json").exists():raise RuntimeError("Extra GPU requests are disabled by the current TPU preference")
 lock=(w/"allocation.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
 active=list_now();assert primary in active and "sv-elf" not in active
 intent=w/"g4-intent.json"
 if name not in active:
  if (w/"allocation.json").is_file():raise RuntimeError("Reconcile the end of the previously owned G4 before requesting another")
  late=read(u/"allocation-reconciliation.json")
  if late["confirmed_tpu"]:raise RuntimeError("The earlier TPU has now been assigned; qualify that instance first")
  # An authoritative fresh assignment inventory covers all hardware and all previous notebook handles.
  # A second GET for a timed-out TPU handle is unnecessary when the G4 is the only billed assignment.
  if set(active)!={primary}:raise RuntimeError("Another assignment is present; check ownership before requesting a sampler")
  before=live_rates();assert before["count"]==1 and before["balance"]>0
  data=dict(request="G4",session=name,before=before,names=active,at=time.time())
  save(intent,data)
  env=dict(provider.env,COLAB_CLI_REQUEST_TIMEOUT="165",COLAB_CLI_ASSIGN_RETRIES="0")
  try:
   p=subprocess.run([provider.cli_python,str(w/"gpu-request.py"),"--auth=adc","new","-s",name,"--gpu","G4"],env=env,capture_output=True,text=True,timeout=360)
   errs=[json.loads(l.partition(" ")[2]) for l in (p.stdout+"\n"+p.stderr).splitlines() if l.startswith("FORESTCRAFT_PROVIDER ")]
   status=p.returncode
  except subprocess.TimeoutExpired:status=124;errs=[dict(network="client-timeout")]
  active=list_now()
  if name not in active and "?" in active:
   # GET-only attach can recover the session name only for our persistent notebook handle.
   subprocess.run([provider.cli_python,str(w/"gpu-request.py"),"--auth=adc","new","-s",name,"--gpu","G4"],env=dict(env,FORESTCRAFT_GET_ONLY="1"),capture_output=True,timeout=65)
   active=list_now()
  result=dict(time=time.time(),variant="G4",status=status,assigned=name in active,provider=errs)
  with (out/"requests.jsonl").open("a") as f:f.write(json.dumps(result)+"\n")
  if name not in active:print(json.dumps(result),flush=True);return False
 if not intent.is_file():raise RuntimeError("Existing sampler name has no inventory of our original request")
 data=read(intent);ident=client_identity();assert ident["name"]==name and ident["accelerator"]=="G4" and ident["variant"]=="GPU"
 run=dict(**ident,before=data["before"],before_names=data["names"],allocated_at=time.time())
 if (w/"allocation.json").is_file():
  prior=read(w/"allocation.json");assert prior["endpoint"]==ident["endpoint"];run["allocated_at"]=prior["allocated_at"]
 record("allocation",run)
 for attempt in range(12):
  now=list_now();after=live_rates()
  if set(now)==set(data["names"])|{name} and after["count"]==len(now) and after["rate"]>data["before"]["rate"]:break
  time.sleep(2)
 else:raise RuntimeError("Waiting for a matched before/after official CU reading")
 run.update(after=after,cu_h=round(after["rate"]-data["before"]["rate"],4));record("allocation",run)
 print("Owned extra G4; marginal CU/h",run["cu_h"],flush=True);return True
def release(reason):
 a=read(w/"allocation.json");assert name not in a["before_names"] and a["name"]==name
 if name in list_now():
  assert client_identity()["endpoint"]==a["endpoint"]
  provider.official(["stop","-s",name],timeout=90)
 remaining=list_now();assert name not in remaining and primary in remaining
 record("released",dict(reason=reason,at=time.time(),remaining=remaining))
 for n in ("forestcraft-colab-tunnels-wide.service","forestcraft-colab-monitor-wide.service"):
  if subprocess.run(["systemctl","--user","is-active","--quiet",n]).returncode==0:subprocess.run(["systemctl","--user","stop",n],check=True)
 owner=read(c/"campaign-ownership.json")
 if name in owner["colab"]:owner.setdefault("retired_colab",{})[name]=owner["colab"].pop(name);save(c/"campaign-ownership.json",owner)
if __name__=="__main__":
 if sys.argv[1]=="reserve":raise SystemExit(0 if reserve() else 2)
 if sys.argv[1]=="expire" and (w/"allocation.json").is_file() and not (w/"released.json").is_file() and not (w/"accepted.json").is_file():
  if time.time()-read(w/"allocation.json")["allocated_at"]>95*60:release("The bounded 40-vCPU pilot did not produce an accepted steady PPO window")
