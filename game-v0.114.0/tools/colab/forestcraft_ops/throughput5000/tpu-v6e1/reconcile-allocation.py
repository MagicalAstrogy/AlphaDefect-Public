"""Read the same assigned notebook and account inventory after a failed TPU reservation, without issuing a POST."""
from pathlib import Path
import json,os,subprocess,sys,time
import importlib
m=importlib.import_module("tpu-control")
q=r'''
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.client import Assignment
from colab_cli.commands.session import resolve_runtime_options
import json,uuid,hashlib,sys
state.auth_provider=AuthProvider.ADC
v,a,s=resolve_runtime_options(None,"V6E1");handle=uuid.UUID(open(sys.argv[1]).read().strip())
result=state.client._get_assignment(handle,v,a,s)
sessions,live=state.sync_sessions()
names={o.endpoint:o.name for o in sessions.values()}
entries=[dict(name=names.get(o.endpoint),hardware=o.accelerator.value,variant=o.variant.name,
              endpoint_sha=hashlib.sha256(o.endpoint.encode()).hexdigest()) for o in live]
linked=hashlib.sha256(result.endpoint.encode()).hexdigest() if isinstance(result,Assignment) else None
print(json.dumps(dict(handle_result=type(result).__name__,assigned=linked,active=entries,requested=a.value)))
'''
def verify():
 raw=subprocess.run([m.provider.cli_python,"-I","-c",q,str(m.w/"notebook-id")],env=dict(m.provider.env,COLAB_CLI_REQUEST_TIMEOUT="30"),capture_output=True,text=True,check=True,timeout=80)
 inventory=json.loads(raw.stdout.splitlines()[-1]);cost=m.live_rates()
 attempts=[json.loads(s) for s in (m.report/"requests.jsonl").read_text().splitlines() if s]
 authoritative=bool(inventory["assigned"] and any(o["hardware"]=="V6E1" and o["endpoint_sha"]==inventory["assigned"] for o in inventory["active"]))
 doc=dict(at=time.time(),attempt_count=len(attempts),requests=attempts,inventory=inventory,official_cost=cost,confirmed_tpu=authoritative,
  existing_g4_only=(len(inventory["active"])==1 and inventory["active"][0]["name"]==m.leader),
  public_report="https://github.com/googlecolab/colabtools/issues/6282",cli_docs="https://github.com/googlecolab/google-colab-cli/blob/main/docs/01_session_management.md")
 m.record("allocation-reconciliation",doc);print(json.dumps({"confirmed_tpu":authoritative,"attempts":len(attempts),"active":[(a["name"],a["hardware"]) for a in inventory["active"]],"rate":cost["rate"]}))
 return doc
if __name__=="__main__":verify()
