"""Time authenticated actor deltas without modifying the live actor's installed snapshot."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickletools
import socket
import struct
import sys
import threading
import time
import zipfile


def version_of(base):
    with zipfile.ZipFile(base) as archive:
        member, = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        meta = archive.read(member)
    ops = iter(pickletools.genops(meta))
    for op, value, _ in ops:
        if op.name in ("BINUNICODE","SHORT_BINUNICODE") and value == "version":
            for item, field, _ in ops:
                if item.name in ("BINPUT","LONG_BINPUT","MEMOIZE"):
                    continue
                if item.name not in ("BININT1","BININT2","BININT","LONG1","LONG4") or not isinstance(field,int):
                    raise ValueError("Unexpected snapshot version metadata")
                return field
    raise ValueError("Snapshot has no declared policy version")


def exact(sock,length):
    result=bytearray(length)
    view=memoryview(result)
    while view:
        n=sock.recv_into(view)
        if not n:raise EOFError("Incomplete policy response")
        view=view[n:]
    return result


def receive(port,token,base,base_version,base_hash,size,delta,rendezvous):
    with socket.create_connection(("127.0.0.1",port),timeout=8) as link:
        link.settimeout(14)
        link.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        link.sendall(token+b"Z")
        rendezvous.wait()
        sent=time.monotonic()
        link.sendall(delta.REQUEST.pack(base_version,base_hash))
        version,is_delta,raw_bytes,wire_size,target_hash=delta.RESPONSE.unpack(exact(link,delta.RESPONSE.size))
        header=time.monotonic()
        if not (version>base_version and is_delta==1 and raw_bytes==size and 0<wire_size<=32*(1<<20)):
            raise ValueError("The origin did not offer a bounded delta from the pinned actor snapshot")
        wire=exact(link,wire_size)
        end=time.monotonic()
    digest=hashlib.sha256()
    chunks=(wire[i:i+(64<<10)] for i in range(0,len(wire),64<<10))
    for block in delta.unpack_zstd_blocks(chunks,size,lambda offset,n:os.pread(base.fileno(),n,offset)):
        digest.update(block)
    if digest.digest()!=target_hash:raise ValueError("Downloaded actor snapshot failed SHA-256 verification")
    return dict(version=version,target=target_hash.hex(),wire_sha=hashlib.sha256(wire).hexdigest(),
                bytes=wire_size,sent=sent,header=header,last_byte=end,checked=time.monotonic())


def main(pid, expected_boot, streams):
    assert streams in (1,2)
    root=Path("/content/sv_rl");lab=root/"tpu-v6e1"
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==expected_boot
    rec=json.loads((lab/"collector-start.json").read_bytes())
    args=os.fsdecode((Path("/proc")/str(pid)/"cmdline").read_bytes()).rstrip(chr(0)).split(chr(0))
    assert (rec["pid"],rec["rank"],rec["envs"])==(pid,900,240)
    entry=Path(next(a for a in args if a.endswith("/tools/remote/remote_actors.py")))
    assert args[args.index("--host")+1]=="127.0.0.1" and args[args.index("--weight-codec")+1]=="zstd"
    port=int(args[args.index("--port")+1]);key=Path(args[args.index("--token-file")+1])
    assert key==root/".bridge-token" and key.stat().st_mode&0o077==0
    token=bytes.fromhex(key.read_text().strip());assert len(token)==32
    spec=importlib.util.spec_from_file_location("weight_delta",entry.parents[2]/"python/sts2rl/weight_delta.py")
    delta=importlib.util.module_from_spec(spec);spec.loader.exec_module(delta)
    assert delta.zstd_module() is not None
    weights=Path(args[args.index("--weights")+1]) if "--weights" in args else Path("/dev/shm/sts2rl_remote.pt")
    rendezvous=threading.Barrier(streams,timeout=8)
    os.nice(10)
    with weights.open("rb") as base:
        base_version=version_of(base);base.seek(0)
        base_hash=hashlib.file_digest(base,"sha256").digest();size=os.fstat(base.fileno()).st_size
        assert 0<size<=200*(1<<20)
        with ThreadPoolExecutor(max_workers=streams) as workers:
            pending=[workers.submit(receive,port,token,base,base_version,base_hash,size,delta,rendezvous)
                     for _ in range(streams)]
            rows=[job.result() for job in pending]
    assert json.loads((lab/"collector-start.json").read_bytes())["pid"]==pid
    start=min(q["sent"] for q in rows);end=max(q["last_byte"] for q in rows);total=sum(q["bytes"] for q in rows)
    same=len({(r["version"],r["target"],r["wire_sha"]) for r in rows})==1
    print(json.dumps(dict(at=time.time(),pid=pid,streams=streams,base_version=base_version,base_sha=base_hash.hex(),
                          same_response=same,rows=rows,end_to_end_mb_s=total/1e6/(end-start),
                          body_mb_s=total/1e6/(end-min(q["header"] for q in rows)),
                          verified_mb_s=total/1e6/(max(q["checked"] for q in rows)-start),bytes=total)))


if __name__=="__main__":
    main(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
