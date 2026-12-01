"""Take real policies through a dedicated WebRTC link and recover from a deliberate partial body."""
import importlib
import json
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent
p=importlib.import_module("webrtc-pair")
target=sys.argv[1];codec=sys.argv[2] if len(sys.argv)>2 else "zlib"
assert target in p.allowed and codec in ("zlib","zstd")
pair=json.loads(p.current_path(target).read_text())
stage=json.loads((p.out/"staged-transport"/(target+".json")).read_text())
key=pair["pair"]
program="""
import hashlib,io,json,os,pickletools,socket,sys,tempfile,time,zipfile
from pathlib import Path
b=Path("/content/sv_rl")
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
sys.path.insert(0,str(Path(project)/"python"))
from sts2rl.bridge import _recv_exact,load_token,_install_zstd_weights
from sts2rl.weight_delta import REQUEST,RESPONSE,unpack_weights
def open_link():
 conn=socket.create_connection(("127.0.0.1",47326),timeout=5)
 conn.settimeout(100);conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
 conn.sendall(load_token(str(b/".bridge-token"))+(b"Z" if codec=="zstd" else b"D"))
 return conn
def identify(path):
 with zipfile.ZipFile(path) as z:
  data=z.read(next(k for k in z.namelist() if k.endswith("/data.pkl")))
  ops=iter(pickletools.genops(data));next(op for op in ops if op[1]=="version")
  return next(x[1] for x in ops if x[0].name in ("BININT","BININT1","BININT2"))
got=[];have=-1;sha=bytes(32);interrupted=None
with tempfile.TemporaryDirectory(dir=Path(base)/pair) as loc:
 dst=Path(loc)/"policy.pt";conn=open_link()
 try:
  for sequence in range(4):
   began=time.monotonic();cpu=time.process_time()
   conn.sendall(REQUEST.pack(have,sha));v,delta,sz,n,h=RESPONSE.unpack(_recv_exact(conn,RESPONSE.size));head=time.monotonic()
   assert v>have and bool(delta)==(have!=-1) and 0<n<=sz<512<<20
   if sequence==2:
    partial=_recv_exact(conn,min(n//2,4<<20));assert len(partial)<n
    interrupted=dict(base=have,base_sha=sha.hex(),trying=v,partial_bytes=len(partial),whole_wire_bytes=n)
    conn.close()
    with dst.open("rb") as f:assert hashlib.file_digest(f,"sha256").digest()==sha
    time.sleep(.6);conn=open_link();continue
   if codec=="zstd":
    _install_zstd_weights(conn,dst,sz,n,h,delta)
    arrived=None
   else:
    body=_recv_exact(conn,n);arrived=time.monotonic()
    data=unpack_weights(body,sz,h,delta,dst.read_bytes() if delta else None)
    tmp=dst.with_suffix(".next");tmp.write_bytes(data);os.replace(tmp,dst);del data,body
   with dst.open("rb") as f:assert hashlib.file_digest(f,"sha256").digest()==h
   assert identify(dst)==v
   got.append(dict(sequence=sequence,version=v,base=have,wire_bytes=n,raw_bytes=sz,full=not delta,
                   wait_s=head-began,transfer_s=arrived-head if arrived is not None else None,receive_decode_and_hash_s=time.monotonic()-head,
                   receiver_cpu_s=time.process_time()-cpu,sha256=h.hex(),installed_at=time.time()))
   have,sha=v,h
 finally:conn.close()
assert interrupted["base"]==got[-1]["base"] and got[-1]["version"]>=interrupted["trying"]
print(json.dumps(dict(updates=got,interruption=interrupted,verified=True)))
"""
params=dict(boot=stage["boot"],project=stage["updated_project"],codec=codec,base=p.base,pair=key)
program="\n".join(k+"="+repr(v) for k,v in params.items())+"\n"+program
runner="import os;p="+repr(stage["python_executable"])+";os.execv(p,[p,'-I','-u','-c',"+repr(program)+"])"
report=json.loads(p.remote(target,runner,timeout=360))
pairdata={}
for n in ("sv-elf",target):
  pairdata[n]=json.loads(p.call(n,'''
w=b/id
items=[json.loads(line) for line in (w/"process.log").read_text().splitlines() if line.startswith("{")]
print(json.dumps([x for x in items if x["event"]=="weight" and x["details"]["metadata"]["Version"] in versions]))
''',id=key,versions=[x["version"] for x in report["updates"]]))
want={(a["version"],a["sha256"],a["wire_bytes"]) for a in report["updates"]}
for rows in pairdata.values():
 seen={(m["Version"],m["SHA256"],m["Wire"]) for x in rows for m in [x["details"]["metadata"]]}
 assert want.issubset(seen)
report.update(pair=key,target=target,codec=codec,official_service_unchanged=True,direct=True,endpoint_logs=pairdata)
p.save(p.out/"webrtc-live"/(target+"-"+codec+".json"),report)
print(target,codec,[(a["version"],a["wire_bytes"],round(a["receive_decode_and_hash_s"],2)) for a in report["updates"]],flush=True)
