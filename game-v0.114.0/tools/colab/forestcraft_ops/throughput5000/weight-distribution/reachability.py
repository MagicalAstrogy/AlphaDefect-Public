"""Check the two existing collector SSH endpoints from the assigned learner."""
import json,sys
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/"ritsu-06161"))
from stage import remote,root,save
hosts={n:next(l.split()[1] for l in (c/(n+"-credit")/(n+".conf")).read_text().splitlines() if l.strip().startswith("HostName ")) for n in ("gce","aws")}
script='''
import concurrent.futures,json,socket,time
def trial(item):
 name,host=item;start=time.monotonic()
 try:
  with socket.create_connection((host,22),timeout=5) as s:
   s.settimeout(5);banner=s.recv(220).splitlines()[0].decode(errors="replace")
   return name,dict(port=22,reached=True,seconds=time.monotonic()-start,ssh=banner.startswith("SSH-"),banner=banner)
 except OSError as exc:return name,dict(port=22,reached=False,seconds=time.monotonic()-start,error=type(exc).__name__)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:print(json.dumps(dict(ex.map(trial,hosts.items()))))
'''
result=json.loads(remote("sv-elf","hosts="+repr(hosts)+"\n"+script,timeout=24))
save(root/"python/runs/forestcraft_colab/performance_5000/weight-distribution/direct-endpoint-probe.json",result)
print(result,flush=True)
