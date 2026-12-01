"""Run the exact field-image regression through the bare Colab SSH environment, then collect real trajectories."""
import importlib,json,os,subprocess,sys,time
m=importlib.import_module("tpu-control")
def main():
 while not (m.w/"encounter-field-stage.json").is_file():time.sleep(5)
 spec=m.read(m.w/"encounter-field-stage.json");assert spec["parent"]==m.read(m.g/"memory-runtime.json")["manifest"]["bundle"]
 # The captured offline batch study has exclusive PJRT ownership until its process exits.
 while True:
  status=m.call('''
p=w/"physical-batch-shapes.py";procs=[]
for cmd in Path("/proc").glob("[0-9]*/cmdline"):
 try:
  if os.fsencode(p) in cmd.read_bytes().split(bytes(1)):procs.append(int(cmd.parent.name))
 except OSError:pass
print(json.dumps(dict(live=procs,data=json.loads((w/"physical-batch-shapes.json").read_text()) if (w/"physical-batch-shapes.json").is_file() else None)))
''')
  if not status["live"]:break
  time.sleep(5)
 if status["data"]:m.record("physical-batch-shapes",status["data"])
 result=m.call('''
p=w/"release/game-v0.114.0";py=w/"xla-env312/bin/python";assert sha(w/"tpu-collector.tar.gz")==digest
env={k:v for k,v in os.environ.items() if not k.startswith(("TPU_","XRT_","VBAR_","TBE_","PJRT_","CLOUD_TPU_"))}
env.update(PYTHONPATH=str(p/"python"),STS2_TEST_TPU="1",STS2_GAME_DIR=str(p/"game/v0.114.0"),
 STS2_DOTNET=str(w/"release/dotnet/dotnet"),DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
log=w/"native-tpu-regression.log"
with log.open("wb") as f:
 child=subprocess.Popen([str(py),"-m","pytest","-q",str(p/"python/tests/test_forestcraft.py")+"::test_tpu_encounter_pool_accumulation"],
     cwd=p,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
print(json.dumps(dict(pid=child.pid,started=time.time())))
''',digest=spec["bundle"])
 while True:
  status=m.call('''
p=Path("/proc")/str(pid)/"cmdline";log=(w/"native-tpu-regression.log").read_text(errors="replace")
print(json.dumps(dict(live=p.is_file() and os.fsencode("pytest") in p.read_bytes().split(bytes(1)),tail=log[-2200:])))
''',pid=result["pid"])
  if not status["live"]:break
  time.sleep(5)
 assert "1 passed" in status["tail"],status["tail"]
 m.record("hardware-regression",dict(**result,bundle=spec["bundle"],summary=status["tail"].strip(),bare_ssh=True,at=time.time()))
 subprocess.run([sys.executable,"-u",str(m.w/"post-handoff.py")],cwd=m.w,check=True)
if __name__=="__main__":main()
