"""Read verified full and incremental real publications over the direct SSH channel."""
import json,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/"ritsu-06161"));from stage import root,remote,save
out=root/"python/runs/forestcraft_colab/performance_5000/weight-distribution";enrol=json.loads((out/"gce-direct-enrolment.json").read_text())
src='''
import hashlib,io,json,os,pickletools,socket,struct,sys,tempfile,time,zipfile
from pathlib import Path
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
b=Path("/content/sv_rl");w=b/"throughput5000/direct-weights-gce"
pid=int(__import__("subprocess").check_output(["systemctl","show","forestcraft-gce-collector","-p","MainPID","--value"]))
p=Path("/proc")/str(pid);args=[os.fsdecode(s) for s in (p/"cmdline").read_bytes().split(bytes(1)) if s]
entry=next(Path(x) for x in args if x.endswith("/remote_actors.py"));sys.path.insert(0,str(entry.parents[2]/"python"))
from sts2rl.bridge import _recv_exact,load_token
from sts2rl.weight_delta import REQUEST,RESPONSE,unpack_weights
with tempfile.TemporaryDirectory(dir=w,prefix="direct-probe-") as folder:
 target=Path(folder)/"installed.pt";versions=[];have=-1;checksum=bytes(32)
 for retry in range(12):
  try:link=socket.create_connection(("127.0.0.1",port),timeout=4);break
  except OSError:time.sleep(1)
 else:raise RuntimeError("GCE loopback weight port did not become ready")
 with link:
  link.settimeout(75);link.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);link.sendall(load_token(str(b/".bridge-token"))+b"D")
  for i in range(4):
   began=time.monotonic();link.sendall(REQUEST.pack(have,checksum));v,delta,size,n,sha=RESPONSE.unpack(_recv_exact(link,RESPONSE.size));head=time.monotonic()
   assert v>have and (bool(delta) if have!=-1 else not delta)
   raw=_recv_exact(link,n);got=time.monotonic()
   content=unpack_weights(raw,size,sha,delta,target.read_bytes() if delta else None)
   temp=target.with_suffix(".incoming");temp.write_bytes(content);os.replace(temp,target);del content,raw
   with zipfile.ZipFile(target) as z:
    meta=next(k for k in z.namelist() if k.endswith("/data.pkl"));ops=iter(pickletools.genops(z.read(meta)));next(op for op in ops if op[1]=="version")
    inner=next(arg for op,arg,_ in ops if op.name in ("BININT","BININT1","BININT2"))
   assert v==inner
   versions.append(dict(version=v,base=have,full=not delta,raw_bytes=size,wire_bytes=n,sha256=sha.hex(),wait_for_header_s=head-began,
                        transfer_s=got-head,decode_write_verify_s=time.monotonic()-got,installed_at=time.time()))
   have,checksum=v,sha
 print(json.dumps(dict(boot=boot,port=port,normal_serving_actor_pid=pid,publications=versions)))
'''
full="boot="+repr(enrol["collector_boot"])+"\nport="+str(enrol["collector_port"])+"\n"+src
program="import os;p='/content/sv_rl/.venv/bin/python';os.execv(p,[p,'-I','-c',"+repr(full)+"])"
v=json.loads(remote("gce",program,timeout=165));save(out/"gce-direct-live-weights.json",v)
print([(x["version"],round(x["transfer_s"],3),x["wire_bytes"]) for x in v["publications"]],flush=True)
