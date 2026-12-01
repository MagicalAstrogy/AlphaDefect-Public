"""Reconcile an already submitted TPU request for a bounded period, without submitting a new allocation."""
from pathlib import Path
from time import monotonic,sleep,time
import importlib
import os
import subprocess
import sys
m=importlib.import_module("tpu-control")
verify=importlib.import_module("reconcile-allocation").verify
end=monotonic()+35*60
while True:
 try:info=verify()
 except (OSError,RuntimeError,subprocess.SubprocessError):
  if monotonic()>=end:break
  sleep(115);continue
 if info["confirmed_tpu"]:
  if m.name not in [x.get("name") for x in info["inventory"]["active"]]:
   env=dict(m.provider.env,COLAB_CLI_ASSIGN_RETRIES="0",COLAB_CLI_REQUEST_TIMEOUT="30",FORESTCRAFT_READ_EXISTING_TPU="1")
   got=subprocess.run([m.provider.cli_python,str(m.w/"request-tpu.py"),"--auth=adc","new","-s",m.name,"--tpu","V6E1"],
      env=env,capture_output=True,text=True,timeout=65)
   if got.returncode:raise RuntimeError("A late TPU was seen but its existing handle could not be attached")
  assert m.identity()["endpoint_sha"]==info["inventory"]["assigned"]
  # Identity was verified twice. The normal flow now finds the existing friendly session.
  ret=subprocess.run([sys.executable,"-u",str(m.w/"post-handoff.py")],cwd=m.w)
  raise SystemExit(ret.returncode)
 if any(x.get("hardware")=="V6E1" for x in info["inventory"]["active"]):
  m.record("unmatched-late-assignment",dict(time=time(),inventory=info["inventory"]))
  raise RuntimeError("An unmatched TPU appeared. Its ownership must be reconciled separately.")
 if monotonic()>=end:break
 sleep(300)
m.save(m.w/"phase.json",dict(phase="No allocated V6E1 after bounded read-only reconciliation",time=time()))
if not (m.w/"allocation.json").is_file():
 subprocess.run(["systemctl","--user","stop","forestcraft-tpu-pilot-expiry.timer"],capture_output=True)
