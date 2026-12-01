"""Apply the requested 240 concurrent native worlds on the existing v6e-1."""
import fcntl,importlib,os,shutil,sys,time
from pathlib import Path
m=importlib.import_module("tpu-control");ops=importlib.import_module("adaptive-activate")
def main():
 lock=(m.w/"switch-240.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 stage=m.read(m.w/"adaptive-staged.json");old=m.read(m.w/"adaptive-shape.json");state=ops.adm.actual()
 if old["envs"]==240:
  assert state["native_engines"]<=240
  return
 assert old["envs"]==160 and state["ppid"]==m.read(m.w/"adaptive-collector-process.json")["pid"] and state["native_engines"]==160
 g4=m.native(old["baseline_version"]+1,node=m.leader);assert g4["pid"]==m.current_learner()["pid"]
 utilized=[r for r in g4["records"] if r["epochs"]>0 and r["skipped"]==0 and r["ranks"].get("900",[0,-1])[0] and r["ranks"]["900"][1]>old["baseline_version"]]
 pr=dict(shape=old,observed=state,actual_rank_rows=sum(r["ranks"]["900"][0] for r in utilized),last_version=g4["version"],field_finished=False,
         reason="Changed to the requested 240 games before a ten-minute 160-game measurement",at=time.time())
 m.record("superseded-160",pr)
 for name in ("adaptive-shape","adaptive-collector-process","adaptive-collector-latest","adaptive-first-ppo","adaptive-accepted"):
  f=m.w/(name+".json")
  if f.is_file():
   reserved=m.w/(name+"-160.json")
   if not reserved.is_file():shutil.copy2(f,reserved)
   partial=m.report/(name+".json")
   if partial.is_file():shutil.copy2(partial,m.report/(name+"-160.json"))
   if name in ("adaptive-first-ppo","adaptive-accepted"):
    f.rename(m.w/(name+"-160-original.json"))
    if partial.is_file():partial.rename(m.report/(name+"-160-original.json"))
 entry=stage["directory"]+"/game-v0.114.0/tools/remote/remote_actors.py"
 m.record("wide240-previous-drained",ops.wait_empty(state["ppid"],entry))
 n=m.native(2**31,node=m.leader);assert n["pid"]==m.current_learner()["pid"]
 plan=dict(old,envs=240,baseline_version=n["version"],time=time.time())
 m.record("adaptive-shape",plan);m.transfer("shape.json",m.w/"adaptive-shape.json")
 q=m.spawn("collect");m.record("adaptive-collector-process",q)
 print("Started 240 native worlds on the existing TPU",q,flush=True)
if __name__=="__main__":main()
