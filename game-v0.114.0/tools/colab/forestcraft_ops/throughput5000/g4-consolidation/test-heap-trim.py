"""Test whether a supported CLR heap-collection request returns memory in the running G4 simulators."""
from controller import d,name,out,read,remote_program,remote,save
from pathlib import Path
import hashlib,io,json,sys,tarfile
folder=d/"heap-trim/bin/Release/net9.0";paths=[*folder.glob("*.dll"),folder/"HeapTrim.runtimeconfig.json",folder/"HeapTrim.deps.json"]
hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
body=io.BytesIO()
with tarfile.open(fileobj=body,mode="w:gz") as tf:
 for p in paths:tf.add(p,arcname=p.name,recursive=False)
q=remote_program(r'''
import io,psutil,tarfile
dest=w/"memory-diagnostics";dest.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(hashes)
 for n,h in hashes.items():
  raw=tf.extractfile(n).read();assert hashlib.sha256(raw).hexdigest()==h
  f=dest/n
  if not f.is_file() or sha(f)!=h:
   tmp=f.with_suffix(".tmp");tmp.write_bytes(raw);os.replace(tmp,f)
pr=psutil.Process(int((b/"forestcraft-job.pid").read_text()))
assert pr.pid==101509 and pr.status()!=psutil.STATUS_STOPPED
children=[ch for ch in pr.children(recursive=True) if ch.name()=="dotnet" and any(a.endswith("/Sts2Headless.dll") for a in ch.cmdline())]
selected=sorted(children,key=lambda ch:ch.memory_info().rss,reverse=True)[:6]
def sample():return {str(p.pid):p.memory_full_info().uss/2**20 for p in selected}
prev=sample();start=time.time();av=psutil.virtual_memory().available/2**30
rt=Path(os.readlink(Path("/proc")/str(selected[0].pid)/"exe"))
cp=subprocess.run([str(rt),str(dest/"HeapTrim.dll"),*[str(k.pid) for k in selected]],capture_output=True,text=True,timeout=50)
assert cp.returncode==0,cp.stderr[-400:];time.sleep(1)
now=sample();print(json.dumps(dict(boot=boot,before=prev,after=now,freed_mib=sum(prev.values())-sum(now.values()),
 wall=time.time()-start,available_before=av,available_after=psutil.virtual_memory().available/2**30,at=time.time())))
''',hashes=hashes)
v=json.loads(remote(name,q,body.getvalue(),timeout=75));save(out/"live-gc-canary.json",v);print(v)
