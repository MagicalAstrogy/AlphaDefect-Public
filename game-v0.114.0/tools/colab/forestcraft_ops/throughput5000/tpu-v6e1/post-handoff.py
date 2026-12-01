"""Run the requested two-core learner and TPU trial after the verified G4 handoff."""
import fcntl,importlib,json,os,subprocess,sys,time
from pathlib import Path

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

m=importlib.import_module("tpu-control")
w=m.w;g=m.g
def unit(name,args,log):
 if subprocess.run(["systemctl","--user","is-active","--quiet",name+".service"]).returncode:
  subprocess.run(["systemd-run","--user","--unit="+name,"--collect","-p","StandardOutput=append:"+str(log),
   "-p","StandardError=append:"+str(log),*args],check=True,capture_output=True,timeout=25)
def phase(s):
 m.save(w/"phase.json",dict(phase=s,time=time.time()));print(s,flush=True)
def main():
 lock=(w/"post.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 venv=TRAINING_PYTHON
 phase("Awaiting canonical evaluation and cold restore")
 while not (m.g4report/"canonical-evaluation.json").is_file():time.sleep(8)
 if not (m.g4report/"two-core-placement.json").is_file():
  phase("Applying two-core affinity");subprocess.run([sys.executable,str(g/"rebind-two.py")],check=True,cwd=g)
 if not (m.report/"two-core-before.json").is_file():
  unit("forestcraft-g4-two-core-before",[venv,"-u",str(w/"measure.py"),"before"],w/"two-core-before.log")
 if not (m.g4report/"canonical-cold-recovery-2-cores.json").is_file():
  code="import importlib,sys;sys.path.insert(0,"+repr(str(g))+");m=importlib.import_module('verify-handoff');m.cold("+str(m.read(m.g4report/"two-core-placement.json")["starting_version"])+",2)"
  unit("forestcraft-g4-two-core-cold",[venv,"-u","-c",code],w/"two-core-cold.log")
 if not (m.g4report/"single-colab-confirmed.json").is_file():
  phase("Releasing the four retired Colabs");subprocess.run([sys.executable,"-u",str(g/"retire-incumbents.py")],check=True,cwd=g)
 phase("Requesting one V6E1 after confirmed L4 release")
 for attempt in range(3):
  try:m.allocate();break
  except (OSError,RuntimeError,subprocess.SubprocessError) as e:
   print("Colab allocation",str(e)[:180],flush=True)
   if attempt==2:raise
   time.sleep(55*(attempt+1))
 timer="forestcraft-tpu-pilot-expiry"
 if subprocess.run(["systemctl","--user","is-active","--quiet",timer+".timer"]).returncode:
  subprocess.run(["systemd-run","--user","--unit="+timer,"--on-active=5m","--on-unit-active=5m","--timer-property=AccuracySec=10s",
                  sys.executable,str(w/"tpu-control.py"),"expire"],check=True,capture_output=True)
 if m.read(m.root/"python/runs/forestcraft_colab/archetypes_state.json").get("mastered"):
  m.release("The Forestcraft campaign completed before sampler setup")
  return
 phase("Verifying actual TPU, host, native release and actor parity")
 m.host_setup()
 while True:
  v=m.readiness()
  if v["ready"]:break
  if not v["live"]:raise RuntimeError("TPU setup exited before device parity, inspect setup.log on the owned VM")
  time.sleep(12)
 m.record("device-verification",v)
 phase("Awaiting G4 two-core baseline")
 reference=("two-core-bounded.json" if (m.g4report/"bounded-engine-start.json").exists() else "two-core-routed.json"
            if (w/"gce-route-refresh.json").exists() else "two-core-before.json")
 while not (m.report/reference).is_file():time.sleep(6)
 phase("Starting actual TPU trajectories")
 if not (w/"first-ppo.json").is_file():
  m.start();subprocess.run([venv,"-u",str(w/"admission.py")],check=True,cwd=w)
 phase("Measuring warmed TPU contribution on the G4 learner")
 if not (m.report/"two-core-after.json").is_file():subprocess.run([venv,"-u",str(w/"measure.py"),"after"],check=True,cwd=w)
 field=m.read(m.report/"two-core-after.json");proof=m.read(w/"first-ppo.json")
 assert field["rank_rows"]["900"]>0 and field["wall_seconds"]>=600 and proof["libtpu_mapped"]
 m.record("accepted",dict(boot=proof["boot"],rank=900,first=proof["first_ppo"]["version"],true_sps=field["valid_sps"],
  tpu_sps=field["tpu_sps"],net_gain=field["net_sps_gain"],cu_h=proof["cu_h"],time=time.time()))
 phase("TPU field measurement complete")
if __name__=="__main__":main()
