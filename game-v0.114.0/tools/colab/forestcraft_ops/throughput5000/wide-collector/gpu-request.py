"""Reconcile retries against the same official Colab notebook handle."""
from pathlib import Path
import os,runpy,uuid
from colab_cli.client import Client
w=Path(__file__).resolve().parent;handle_file=w/"g4-notebook-id"
if not handle_file.exists():
 with handle_file.open("x") as f:f.write(str(uuid.uuid4()))
handle=uuid.UUID(handle_file.read_text().strip());assign=Client.assign
def request(self,notebook_hash,variant=None,accelerator=None,shape=None):
 assert variant.value=="GPU" and accelerator.value=="G4"
 return assign(self,handle,variant,accelerator,shape)
Client.assign=request
if os.environ.get("FORESTCRAFT_GET_ONLY")=="1":
 def existing_only(*args,**kwargs):raise RuntimeError("No assigned G4 for the existing handle")
 Client._post_assignment=existing_only
runpy.run_path(str(w.parent/"g4-consolidation/observe-provider.py"),run_name="__main__")
