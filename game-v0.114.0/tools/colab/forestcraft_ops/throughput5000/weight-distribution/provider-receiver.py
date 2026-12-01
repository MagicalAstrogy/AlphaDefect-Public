"""Receive two authentic policies through the trial forward. Retain only timings and SHA-256."""
import hashlib
import io
import json
import os
import pickletools
import socket
import sys
import tempfile
import time
import zipfile
from pathlib import Path

folder=Path(__file__).resolve().parent
cfg=json.loads((folder/"probe.json").read_text())
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==cfg["boot"]
project=Path(cfg["project"]);sys.path.insert(0,str(project/"python"))
from sts2rl.bridge import load_token
from sts2rl.weight_delta import REQUEST,RESPONSE,unpack_weights

def read(sock,size,end):
    data=bytearray(size);v=memoryview(data);offset=0
    while offset<size:
        left=end-time.monotonic()
        if left<=0:raise TimeoutError("measurement deadline")
        sock.settimeout(min(18,left));n=sock.recv_into(v[offset:],min(size-offset,256<<10))
        if n==0:raise EOFError("weight channel closed")
        offset+=n
    return data
def summary(name,body):
    out=folder/name;tmp=out.with_suffix(".pending");tmp.write_text(json.dumps(body));os.replace(tmp,out)
def main():
    results=[];since=time.time();wait=time.monotonic()+130
    conn=None
    while time.monotonic()<wait:
        try:conn=socket.create_connection(("127.0.0.1",47327),timeout=1);break
        except OSError:time.sleep(.3)
    if conn is None:raise TimeoutError("trial forward did not open")
    bound=time.monotonic()+89;have=-1;digest=bytes(32)
    with conn,tempfile.TemporaryDirectory(dir=folder) as tmpdir:
        conn.sendall(load_token("/content/sv_rl/.bridge-token")+b"Z")
        path=Path(tmpdir)/"installed.pt"
        for i in range(2):
            begin=time.monotonic();conn.sendall(REQUEST.pack(have,digest))
            v,delta,size,n,new_hash=RESPONSE.unpack(read(conn,RESPONSE.size,bound));head=time.monotonic()
            assert v>have and bool(delta)==bool(i) and 0<n<=size<=512<<20
            data=read(conn,n,bound);arrived=time.monotonic();cpu=time.process_time()
            raw=unpack_weights(data,size,new_hash,delta,path.read_bytes() if delta else None,codec="zstd")
            pending=path.with_suffix(".new");pending.write_bytes(raw);os.replace(pending,path);del raw,data
            with path.open("rb") as f:assert hashlib.file_digest(f,"sha256").digest()==new_hash
            with zipfile.ZipFile(path) as z:
                ops=iter(pickletools.genops(z.read(next(x for x in z.namelist() if x.endswith("/data.pkl")))))
                next(x for x in ops if x[1]=="version")
                assert next(x[1] for x in ops if x[0].name in ("BININT","BININT1","BININT2"))==v
            results.append(dict(version=v,base=have,delta=bool(delta),sha256=new_hash.hex(),raw_bytes=size,wire_bytes=n,wait_for_header_s=head-begin,
                receive_s=arrived-head,decode_disk_verify_s=time.monotonic()-arrived,decode_cpu_s=time.process_time()-cpu,at=time.time()))
            summary("progress.json",dict(updates=results,started=since))
            have,digest=v,new_hash
    summary("proof.json",dict(updates=results,passed=True,started=since,ended=time.time()))
if __name__=="__main__":
    try:main()
    except Exception as exc:
        summary("proof.json",dict(passed=False,error=type(exc).__name__,ended=time.time()))
