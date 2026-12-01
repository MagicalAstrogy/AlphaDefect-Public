"""Serial TPU-only allocation with stable-request reconciliation, official backoff and a single paid worker."""
from pathlib import Path
import fcntl,importlib,json,os,subprocess,sys,time
m=importlib.import_module("tpu-control")
w=m.w
def phase(label,**fields):
 doc=dict(phase=label,time=time.time(),**fields);m.record("acquisition-status",doc);print(json.dumps(doc),flush=True)
def occupied_late(names):
 if "?" not in names:return False
 # Attach only a previously submitted TPU notebook. This subprocess cannot issue an allocation POST.
 env=dict(m.provider.env,FORESTCRAFT_READ_EXISTING_TPU="1",COLAB_CLI_ASSIGN_RETRIES="0",COLAB_CLI_REQUEST_TIMEOUT="35")
 subprocess.run([m.provider.cli_python,str(w/"request-tpu.py"),"--auth=adc","new","-s",m.name,"--tpu","V6E1"],capture_output=True,env=env,timeout=85)
 after=m.list_now();return m.name not in after and "?" in after
def main():
 guard=(w/"continued-acquisition.lock").open("a");fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 course=m.root/"python/runs/forestcraft_colab/archetypes_state.json";schedule=[120,240,420,660,900];attempt=0
 while not (w/"stop-continued-acquisition").is_file() and not m.read(course).get("mastered"):
  try:
   names=m.list_now()
   if "sv-elf-g4-sampler" in names:
    phase("Reconciling an extra G4 from an earlier request before any TPU POST");time.sleep(40);continue
   if m.leader not in names:
    phase("Awaiting the canonical G4 assignment before allocating sampling capacity");time.sleep(60);continue
   if occupied_late(names):
    phase("An untracked assignment is present; checking identity before making another request");time.sleep(65);continue
   attempt+=1;phase("Requesting one V6E1",attempt_since_continuation=attempt,min_vcpus=40)
   m.allocate()
   phase("Allocated V6E1; validating its hardware and training contribution",attempt_since_continuation=attempt)
   # The normal post-handoff workflow detects the existing named session and does not request another.
   proc=subprocess.run([sys.executable,"-u",str(w/"post-handoff.py")],cwd=w)
   if proc.returncode:raise SystemExit(proc.returncode)
   phase("TPU accepted by the canonical G4 learner");return
  except (RuntimeError,OSError,subprocess.SubprocessError) as exc:
   if (w/"allocation.json").is_file():
    phase("An allocation needs reconciliation",error=type(exc).__name__);raise
   history=m.report/"requests.jsonl";last=json.loads(history.read_text().splitlines()[-1]) if history.is_file() else {}
   classes=last.get("provider_codes",[]);backoff=max([schedule[min(max(0,attempt-1),len(schedule)-1)]]+
       [int(x.get("retry_after_s") or 0) for x in classes if isinstance(x,dict)])
   phase("Waiting to retry the same TPU request",attempt_since_continuation=attempt,next_attempt=time.time()+backoff,classification=classes,error=type(exc).__name__)
   time.sleep(backoff)
if __name__=="__main__":main()
