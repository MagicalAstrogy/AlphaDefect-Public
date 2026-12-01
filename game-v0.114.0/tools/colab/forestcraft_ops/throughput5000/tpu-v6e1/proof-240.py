"""Compare OS process I/O of the two 240-game collectors while their real training run is active."""
import concurrent.futures,importlib,json,time
m=importlib.import_module("tpu-control")
program='''
from pathlib import Path
import json,os,psutil,statistics,time
p=psutil.Process(pid);f=Path("/proc/sys/kernel/random/boot_id");assert f.read_text().strip()==boot
assert any(arg.endswith(suffix) for arg in p.cmdline())
def native_children(parent):
 result=[]
 for child in parent.children():
  try:
   if child.name()=="dotnet" and any(q.endswith("/Sts2Headless.dll") for q in child.cmdline()):result.append(child)
  except (FileNotFoundError,psutil.Error):pass
 return result
roots=[q for q in p.children() if len(native_children(q))>=20]
assert len(roots)==(8 if suffix=="/train_defect.py" else 1)
def snap():
 a={}
 for e in (native for parent in roots for native in native_children(parent)):
  try:
   if e.name()!="dotnet" or not any(q.endswith("/Sts2Headless.dll") for q in e.cmdline()):continue
   io=e.io_counters();ct=e.cpu_times();a[(e.pid,e.create_time())]=(io.read_count,io.write_count,ct.user+ct.system)
  except (FileNotFoundError,psutil.Error):pass
 return a
view=[]
for i in range(4):
 view.append((time.time(),snap()))
 if i<3:time.sleep(10)
both=set.intersection(*(set(q[1]) for q in view))
r0=view[0][1];r1=view[-1][1];active=[k for k in both if r1[k][0]>r0[k][0] and r1[k][1]>r0[k][1] and r1[k][2]>r0[k][2]]
print(json.dumps(dict(pid=pid,boot=boot,same_parent=p.is_running(),simulation_parents=[r.pid for r in roots],interval_s=view[-1][0]-view[0][0],counts=[len(z[1]) for z in view],
 surviving_ids=len(both),surviving_reading_writing_and_using_cpu=len(active),min_writes=min((r1[k][1]-r0[k][1] for k in active),default=0),
 median_writes=statistics.median(r1[k][1]-r0[k][1] for k in active) if active else 0,at=view[-1][0])))
'''
def run(node):
 if node==m.leader:
  x=m.current_learner();end="/train_defect.py"
 else:
  x=m.read(m.w/"adaptive-first-ppo.json");x=dict(pid=x["ppid"],boot=x["boot"]);end="/remote_actors.py"
 pref="pid="+str(x["pid"])+"\nboot="+repr(x["boot"])+"\nsuffix="+repr(end)+"\n"
 d=json.loads(m.remote(node,pref+program,timeout=55));assert min(d["counts"])>=200 and d["surviving_reading_writing_and_using_cpu"]>=200
 return d
with concurrent.futures.ThreadPoolExecutor(2) as pool:
 nodes=[m.leader,m.name];out=dict(zip(nodes,pool.map(run,nodes)))
m.record("simulator-activity-240",out);print(out)
