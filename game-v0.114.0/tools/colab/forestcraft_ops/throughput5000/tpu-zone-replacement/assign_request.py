"""Keep a single official Colab notebook handle per in-flight candidate so delayed replies can be reconciled."""
import os
from pathlib import Path
import runpy
import sys
import uuid

from colab_cli.client import Client

here=Path(__file__).resolve().parent
args=sys.argv[1:]
name=args[args.index("-s")+1]
choices={"sv-elf-tpu-zone":("V6E1","TPU"),"sv-elf-g4-zone":("G4","GPU")}
kind,requested_variant=choices[name]
handle_file=here/("handle-"+kind.lower())
if not handle_file.exists():
    with handle_file.open("x") as f:f.write(str(uuid.uuid4()))
handle=uuid.UUID(handle_file.read_text().strip())
ordinary=Client.assign

def assign(self,notebook_hash,variant=None,accelerator=None,shape=None):
    assert accelerator.value==kind and variant.value==requested_variant
    return ordinary(self,handle,variant,accelerator,shape)
Client.assign=assign

if os.environ.get("FORESTCRAFT_LOOKUP_PENDING")=="1":
    def lookup_only(*args,**kw):
        raise RuntimeError("There is no existing assignment for this candidate handle")
    Client._post_assignment=lookup_only
runpy.run_path(str(here.parent/"g4-consolidation/observe-provider.py"),run_name="__main__")
