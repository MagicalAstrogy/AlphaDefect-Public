"""Use one persistent notebook handle for the approved TPU assignment, including timeout reconciliation."""
from pathlib import Path
import runpy
import json
import os
import uuid
from colab_cli.client import Client

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

w=Path(__file__).resolve().parent
path=w/"notebook-id"
if not path.exists():
 with path.open("x") as f:f.write(str(uuid.uuid4()))
handle=uuid.UUID(path.read_text().strip())
receipts=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/tpu-v6e1/requests.jsonl"
if receipts.is_file():
 last=json.loads(receipts.read_text().splitlines()[-1])
 if any(isinstance(v,dict) and (v.get("network")=="ReadTimeout" or v.get("http") in (502,503,504)) for v in last.get("provider_codes",[])):
  os.environ["COLAB_CLI_REQUEST_TIMEOUT"]="330"
assign=Client.assign
def scoped_assign(self,notebook_hash,variant=None,accelerator=None,shape=None):
 assert variant.value=="TPU" and accelerator.value=="V6E1"
 return assign(self,handle,variant,accelerator,shape)
Client.assign=scoped_assign
if os.environ.get("FORESTCRAFT_READ_EXISTING_TPU")=="1":
 def lookup_only(*args,**kwargs):
  raise RuntimeError("The read-only reconciliation found no existing TPU assignment")
 Client._post_assignment=lookup_only
runpy.run_path(str(w.parent/"g4-consolidation/observe-provider.py"),run_name="__main__")
