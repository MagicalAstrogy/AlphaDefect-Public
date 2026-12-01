"""Restore the compact origin package in an isolated local tree and transfer two real corpus policies."""
import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent
frozen=d/"origin-recovery"
out=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/weight-distribution"
manifest=json.loads((frozen/"manifest.json").read_text())
snaps=json.loads((d/"corpus/capture.json").read_text())["snapshots"]
plan=json.loads((out/"codec-plan.json").read_text())
versions=plan["scenarios"]["consecutive-a"][:2]
async def main(folder):
    project=folder/"project";python=project/"python"
    for n,h in manifest.items():
        f=frozen/n
        with f.open("rb") as raw:assert hashlib.file_digest(raw,"sha256").hexdigest()==h
        if n.endswith(".whl"):
            tag="cp"+str(sys.version_info.major)+str(sys.version_info.minor)
            if ("-"+tag+"-"+tag+"-") in n:
                with zipfile.ZipFile(f) as wheel:wheel.extractall(python)
        else:
            dest=project/n;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(f,dest)
    sys.path.insert(0,str(python));sys.path.insert(0,str(project/"tools/remote"))
    from collector_relay import WeightFile,weight_chunks
    from sts2rl.weight_delta import REQUEST,RESPONSE,zstd_module
    assert zstd_module() is not None
    token=os.urandom(32);tokenfile=folder/"campaign-token";tokenfile.write_text(token.hex());tokenfile.chmod(0o600)
    active=0;closing=False;change=asyncio.Condition()
    async def producer(reader,writer):
        try:
            if await reader.readexactly(33)!=token+b"W":return
            while True:
                have,=struct.unpack("<q",await reader.readexactly(8))
                async with change:
                    await change.wait_for(lambda:closing or versions[active]>have)
                    if closing:return
                    v=versions[active]
                source=Path(snaps[str(v)]["file"])
                writer.write(struct.pack("<qQ",v,source.stat().st_size))
                with source.open("rb") as f:
                    while chunk:=f.read(256<<10):writer.write(chunk);await writer.drain()
        except (EOFError,OSError):pass
        finally:writer.close()
    async with await asyncio.start_server(producer,"127.0.0.1",0) as origin:
        import socket
        with socket.socket() as sock:sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        with (folder/"subprocess.log").open("wb") as log:
            child=subprocess.Popen([sys.executable,"-I","-u",str(project/"tools/remote/collector_relay.py"),"--upstream-port",str(origin.sockets[0].getsockname()[1]),"--listen-port",str(port),"--token-file",str(tokenfile),"--cache-dir",str(folder/"cache")],stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        try:
            for _ in range(80):
                if child.poll() is not None:raise RuntimeError("Isolated source failed to start")
                try:rd,wr=await asyncio.open_connection("127.0.0.1",port);break
                except OSError:await asyncio.sleep(.05)
            else:raise RuntimeError("Source never bound its loopback listener")
            wr.write(token+b"Z");await wr.drain();have=-1;digest=bytes(32);base=None;records=[]
            for i,expected in enumerate(versions):
                async with change:active=i;change.notify_all()
                wr.write(REQUEST.pack(have,digest));await wr.drain()
                v,delta,sz,n,sha=RESPONSE.unpack(await rd.readexactly(RESPONSE.size));assert v==expected and bool(delta)==bool(i)
                wire=await WeightFile.receive(rd,n,folder)
                base=await asyncio.to_thread(wire.unpack,sz,sha,delta,base,codec="zstd")
                with Path(snaps[str(v)]["file"]).open("rb") as f:assert hashlib.file_digest(f,"sha256").digest()==sha==base.digest()
                records.append(dict(version=v,sha256=sha.hex(),raw=sz,wire=n,delta=bool(delta)))
                have,digest=v,sha
            wr.close();await wr.wait_closed()
            return dict(verified=True,files=manifest,versions=records,python=sys.version.split()[0],zstd_version=zstd_module().zstd_version,at=time.time())
        finally:
            async with change:closing=True;change.notify_all()
            child.terminate();await asyncio.to_thread(child.wait,8)
if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="forestcraft-origin-recovery-") as folder:rec=asyncio.run(asyncio.wait_for(main(Path(folder)),80))
    dest=out/"cold-origin-proof.json";tmp=dest.with_suffix(".new");tmp.write_text(json.dumps(rec,indent=2));os.replace(tmp,dest);print(rec["versions"],flush=True)
