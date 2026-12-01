"""Complete the G4 donor endpoint move, keeping the two-core comparison and TPU comparison distinct."""
import os
import importlib,subprocess,sys
from pathlib import Path
from time import time

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

m=importlib.import_module("tpu-control")
state=m.read(m.w/"allocation-reconciliation.json");assert not state["confirmed_tpu"] and state["existing_g4_only"]
assert m.read(m.report/"two-core-before.json")["wall_seconds"]>=600
m.record("gce-route-refresh",dict(reason="Retired L4 preferred weight port refuses new GCE requests every 15 seconds",
 relative="after the two-core baseline, before any confirmed TPU PPO rows",at=time()))
subprocess.run([sys.executable,"-u",str(m.g/"clean-gce-port.py")],cwd=m.g,check=True)
subprocess.run([TRAINING_PYTHON,"-u",str(m.w/"measure.py"),"routed"],cwd=m.w,check=True)
