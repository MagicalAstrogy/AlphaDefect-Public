"""Reconcile the single cancelled sampler GPU handle without issuing any new GPU POST."""
from pathlib import Path
import json,os,subprocess,time
import wide as m
assert (m.w/"g4-sampler-disabled.json").is_file()
if not (m.w/"g4-notebook-id").is_file():raise SystemExit()
query=r'''
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.commands.session import resolve_runtime_options
from colab_cli.client import Assignment
from pathlib import Path
import hashlib,json,uuid,sys
state.auth_provider=AuthProvider.ADC
v,a,shape=resolve_runtime_options("G4",None)
match=state.client._get_assignment(uuid.UUID(Path(sys.argv[1]).read_text().strip()),v,a,shape)
sessions,live=state.sync_sessions()
known={s.endpoint:s.name for s in sessions.values()}
def fingerprint(s):return hashlib.sha256(s.encode()).hexdigest()
print(json.dumps(dict(matched=fingerprint(match.endpoint) if isinstance(match,Assignment) else None,
 active=[dict(name=known.get(x.endpoint),hardware=x.accelerator.value,digest=fingerprint(x.endpoint)) for x in live])))
'''
def reconcile():
 env=dict(m.provider.env,COLAB_CLI_REQUEST_TIMEOUT="20",FORESTCRAFT_GET_ONLY="1",COLAB_CLI_ASSIGN_RETRIES="0")
 p=subprocess.run([m.provider.cli_python,"-I","-c",query,str(m.w/"g4-notebook-id")],capture_output=True,text=True,env=env,timeout=65,check=True)
 found=json.loads(p.stdout.splitlines()[-1]);primary=next((x for x in found["active"] if x["name"]==m.primary),None)
 assert primary and primary["digest"]!=found["matched"]
 linked=next((x for x in found["active"] if x["digest"]==found["matched"]),None)
 if linked:
  assert linked["hardware"]=="G4" and linked["name"] in (None,m.name) and not (m.w/"collector-start.json").exists()
  # A named, assigned request can only be attached (the wrapper forbids all allocation POSTs).
  if not linked["name"]:
   subprocess.run([m.provider.cli_python,str(m.w/"gpu-request.py"),"--auth=adc","new","-s",m.name,"--gpu","G4"],
       env=env,check=True,capture_output=True,timeout=65)
  assert m.client_identity()["endpoint"]==linked["digest"]
  m.provider.official(["stop","-s",m.name],timeout=100)
  assert m.name not in m.list_now()
  found["released_unused_cancelled_gpu"]=True
 m.record("cancelled-request-reconciled",dict(time=time.time(),**found))
 return bool(linked)
if __name__=="__main__":print("Late owned extra GPU released:",reconcile())
