"""Add and validate a zstd-capable origin on the learner's loopback, preserving the legacy service."""
import importlib
import json
import os
import sys
import time
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/"ritsu-06161"))
from stage import remote,root,save
out=root/"python/runs/forestcraft_colab/performance_5000/weight-distribution"
stage=json.loads((out/"staged-transport-release/sv-elf.json").read_text())
def run(code,**params):
    block="\n".join(k+"="+repr(v) for k,v in dict(stage=stage,**params).items())+"\n"+"""
import fcntl,hashlib,json,os,pickletools,signal,socket,subprocess,sys,time,zipfile
from pathlib import Path
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==stage["boot"]
b=Path("/content/sv_rl");project=Path(stage["updated_project"]);w=project.parents[1];unit=w/"weight-origin";unit.mkdir(exist_ok=True,mode=0o700)
def write(path,data):
 tmp=path.with_suffix(".new");tmp.write_text(json.dumps(data));os.replace(tmp,path)
"""+code
    return json.loads(remote("sv-elf",block,timeout=190))
def start():
    rec=run('''
assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
lock=(unit/"start.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
pf=unit/"source.json"
entry=project/"tools/remote/collector_relay.py"
assert hashlib.sha256(entry.read_bytes()).hexdigest()==stage["hashes"]["tools/remote/collector_relay.py"]
if pf.is_file():
 rec=json.loads(pf.read_text());pr=Path("/proc")/str(rec["pid"])/"cmdline"
 if pr.is_file() and os.fsencode(entry) in pr.read_bytes().split(bytes(1)):print(json.dumps(rec));sys.exit()
with socket.socket() as s:s.bind(("127.0.0.1",47325))
args=["nice","-n","10",sys.executable,"-I","-u",str(entry),"--upstream-port","47321","--listen-port","47325","--token-file",str(b/".bridge-token"),"--cache-dir",str(unit/"cache")]
with (unit/"source.log").open("ab") as f:
 child=subprocess.Popen(args,cwd=b,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
rec=dict(pid=child.pid,at=time.time(),upstream=47321,port=47325,entry=str(entry),boot=stage["boot"],profile=stage["profile"],stats_dir=str(unit))
write(pf,rec);print(json.dumps(rec))
''')
    save(out/"zstd-origin-process.json",rec)
    proof=run('''
import tempfile
sys.path.insert(0,str(project/"python"))
from sts2rl.bridge import _recv_exact,_install_zstd_weights,load_token
from sts2rl.weight_delta import REQUEST,RESPONSE
with tempfile.TemporaryDirectory(dir=unit) as folder:
 path=Path(folder)/"snapshot.pt";have=-1;digest=bytes(32);records=[]
 for _ in range(15):
  try:conn=socket.create_connection(("127.0.0.1",47325),timeout=2);break
  except OSError:time.sleep(1)
 else:raise RuntimeError("staged origin did not start")
 with conn:
  conn.settimeout(120);conn.sendall(load_token(str(b/".bridge-token"))+b"Z")
  for _ in range(2):
   conn.sendall(REQUEST.pack(have,digest));v,delta,sz,n,sha=RESPONSE.unpack(_recv_exact(conn,RESPONSE.size))
   assert bool(delta)==(have!=-1) and v>have
   _install_zstd_weights(conn,path,sz,n,sha,delta)
   with path.open("rb") as f:assert hashlib.file_digest(f,"sha256").digest()==sha
   with zipfile.ZipFile(path) as z:
    ops=iter(pickletools.genops(z.read(next(k for k in z.namelist() if k.endswith("/data.pkl")))))
    next(a for a in ops if a[1]=="version");embedded=next(a[1] for a in ops if a[0].name in ("BININT","BININT1","BININT2"))
   assert embedded==v
   records.append(dict(version=v,base=have,full=not delta,wire_bytes=n,raw_bytes=sz,sha256=sha.hex()))
   have,digest=v,sha
print(json.dumps(dict(process=json.loads((unit/"source.json").read_text()),verified=records)))
''')
    save(out/"zstd-origin-verified.json",proof)
    return proof

def gce_source(port):
    assert port in (47322,47325)
    rec=run('''
import select
branch=b/"throughput5000/direct-weights-gce";cfgfile=branch/"link.json";pf=branch/"supervisor.json";entry=branch/"l4-channel.py"
lock=(branch/"enqueue.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
cfg=json.loads(cfgfile.read_text());last=json.loads(pf.read_text());pid=last["pid"]
argv=(Path("/proc")/str(pid)/"cmdline").read_bytes().split(bytes(1));assert os.fsencode(entry) in argv
assert cfg["source_port"] in (47322,47325) and cfg["expires_at"]>time.time()+900
if cfg["source_port"]==port:print(json.dumps(last));sys.exit()
fd=os.pidfd_open(pid);signal.pidfd_send_signal(fd,signal.SIGTERM);poll=select.poll();poll.register(fd,select.POLLIN)
assert poll.poll(12000);os.close(fd)
current=dict(cfg,source_port=port);write(cfgfile,current)
def spawn():
 with (branch/"link.log").open("ab") as log:return subprocess.Popen([sys.executable,"-I","-u",str(entry)],cwd=branch,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
child=spawn();time.sleep(.6)
if child.poll() is not None:
 write(cfgfile,cfg);restored=spawn();write(pf,dict(pid=restored.pid,started=time.time()));raise RuntimeError("Restored GCE channel on old source")
rec=dict(pid=child.pid,started=time.time(),previous=pid,source_port=port)
write(pf,rec);print(json.dumps(rec))
''',port=port)
    save(out/("gce-direct-origin-"+str(port)+".json"),rec);return rec
if __name__=="__main__":print(start())
