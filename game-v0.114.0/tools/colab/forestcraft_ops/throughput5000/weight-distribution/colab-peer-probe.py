"""Exchange ephemeral ICE offers via existing SSH control connections; no TURN or management data relay."""
import concurrent.futures
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

here=Path(__file__).resolve().parent
stage=here/"colab-peer"
sys.path.insert(0,str(here.parents[1]/"ritsu-06161"))
from stage import remote,ssh,root,save
out=root/"python/runs/forestcraft_colab/performance_5000/weight-distribution"
roles=json.loads((out/"topology-initial.json").read_text())["roles"]
wheels=json.loads((stage/"wheels.json").read_text())
files={**wheels,"peer.py":hashlib.sha256((stage/"peer.py").read_bytes()).hexdigest()}
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode="w") as tar:
    for name,sha in files.items():
        b=(stage/name).read_bytes();assert hashlib.sha256(b).hexdigest()==sha
        f=tarfile.TarInfo(name);f.size=len(b);tar.addfile(f,io.BytesIO(b))
dest="/content/sv_rl/throughput5000/direct-colab-ice"
rate_probe="--rates" in sys.argv
def install(n):
    code="work="+repr(dest)+"\nfiles="+repr(files)+"\nboot="+repr(roles[n]["boot"])+"\n"+"""
import io,hashlib,os,sys,tarfile
from pathlib import Path
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
import fcntl
root=Path(work);root.mkdir(exist_ok=True,mode=0o700);lock=(root/"stage.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as archive:
 assert set(archive.getnames())==set(files)
 for name,sha in files.items():
  data=archive.extractfile(name).read();assert hashlib.sha256(data).hexdigest()==sha
  p=root/name;tmp=p.with_suffix(".upload");tmp.write_bytes(data);tmp.replace(p)
print("ready")
"""
    assert remote(n,code,buf.getvalue(),timeout=30).strip()==b"ready"
nodes=["sv-elf",sys.argv[1] if len(sys.argv)>1 else "sv-elf-gpu1"]
assert nodes[1] in ("sv-elf-gpu1","sv-elf-cpu","sv-elf-cpu3","aws")
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(install,nodes))
processes=[]
try:
    for i,n in enumerate(nodes):
        args=ssh(n)+[shlex.join(["timeout","53","python3","-I","-u",dest+"/peer.py","learner" if i==0 else "collector", "rates" if rate_probe else "challenge"])]
        processes.append(subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True))
    offers=[json.loads(p.stdout.readline()) for p in processes]
    for i,p in enumerate(processes):
        p.stdin.write(json.dumps(offers[1-i])+"\n");p.stdin.flush()
    results=[json.loads(p.stdout.readline()) for p in processes]
    for p in processes:assert p.wait(timeout=20)==0
    assert results[0]["connected"]==results[1]["connected"]
    if results[0]["connected"] and not rate_probe:assert results[0]["sha256"]==results[1]["sha256"]
    evidence=dict(at=time.time(),nodes=nodes,boot_ids=[roles[n]["boot"] for n in nodes],
        candidates=[dict(gathered=o["gathered"],routable=len(o["candidates"])) for o in offers],results=results,
        protocol="ICE with authenticated candidate checks, public-candidate pairs only, STUN retrieval, no TURN server",files=files)
    save(out/(("direct-udp-rates-" if rate_probe else "colab-direct-ice-")+nodes[1]+".json"),evidence)
    print(nodes,evidence["candidates"],results,flush=True)
finally:
    for p in processes:
        if p.poll() is None:p.terminate();p.wait(timeout=6)
        error=p.stderr.read()
        if error:print("ICE client diagnostics",error[-260:],flush=True)
