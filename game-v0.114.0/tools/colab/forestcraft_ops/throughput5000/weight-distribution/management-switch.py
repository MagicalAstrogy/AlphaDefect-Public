"""Qualify and switch the workstation relay while preserving legacy clients and the course/trajectory path."""
import asyncio
import contextlib
import hashlib
import importlib
import json
import os
import runpy
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent
work=d/"management"
cache=d.parents[1]
sys.path[:0]=[str(cache/"ritsu-06161")]
from stage import root,save
out=root/"python/runs/forestcraft_colab/performance_5000/weight-distribution"
oldops=runpy.run_path(str(d.parent/"slow-weights/switch.py"))
prop=oldops["prop"];service=oldops["run"];course=oldops["course"]
previous="forestcraft-weight-relay-pinned.service"
new="forestcraft-weight-relay-zstd.service"
forward_unit="forestcraft-weight-zstd-forward.service"
old_dir=d.parent/"slow-weights"
ports=json.loads((cache/"ports.json").read_text())
def read(path):return json.loads(path.read_text())
def stage():
    manifest=read(out/"staged-transport-release/sv-elf.json")
    code=work/"release"
    for name in ("tools/remote/collector_relay.py","python/sts2rl/weight_delta.py"):
        src=root/name;dst=code/name;dst.parent.mkdir(exist_ok=True,parents=True)
        expected=manifest["hashes"][name];assert hashlib.sha256(src.read_bytes()).hexdigest()==expected
        if not dst.exists():shutil.copyfile(src,dst)
        assert hashlib.sha256(dst.read_bytes()).hexdigest()==expected
    binding=work/"ports.json"
    if not binding.exists():
        with socket.socket() as sock:sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        save(binding,dict(source=47325,forward=port))
    original=(cache/"upstream-delta/forward.py").read_text()
    f=work/"forward.py";f.write_text(original.replace("str(d.parent/'sv-elf.sock')",repr(str(cache/"sv-elf.sock"))))
    if prop(forward_unit,"ActiveState")!="active":
        subprocess.run(["systemd-run","--user","--unit="+forward_unit,"--collect","-p","Restart=on-failure","-p","RestartSec=3s",
            "-p","StandardOutput=append:"+str(work/"forward.log"),"-p","StandardError=append:"+str(work/"forward.log"),
            "/usr/bin/python3","-u",str(f)],capture_output=True,check=True)
    return code,read(binding)
def wait_for(path,seconds,unit=None):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        if path.is_file():
            r=read(path)
            if unit is None or r.get("pid")==int(prop(unit,"MainPID") or 0):return r
        time.sleep(.25)
    raise TimeoutError(path.name)
async def qualify(port,code):
    # Prefer the staged module even if the existing operational helper imported a tracked revision.
    sys.path.insert(0,str(code/"tools/remote"))
    import collector_relay as cr
    from sts2rl.weight_delta import REQUEST,RESPONSE
    part=work/"canary";part.mkdir(exist_ok=True,mode=0o700)
    token=bytes.fromhex((cache/"bridge-token").read_text().strip())
    async def connect(role):
        reader,writer=await asyncio.open_connection("127.0.0.1",port)
        writer.write(token+role);await writer.drain();return reader,writer
    async def get(link,version,sha,base,codec):
        reader,writer=link;writer.write(REQUEST.pack(version,sha));await writer.drain()
        v,delta,sz,n,digest=RESPONSE.unpack(await reader.readexactly(RESPONSE.size))
        assert 0<n<=cr.MAX_SIZE and 0<sz<=cr.MAX_SIZE and v>version and bool(delta)==(base is not None)
        frame=await cr.WeightFile.receive(reader,n,part);decoded=await asyncio.to_thread(frame.unpack,sz,digest,delta,base,codec=codec)
        assert decoded.digest()==digest
        return v,digest,decoded,dict(version=v,base=version,delta=bool(delta),raw=sz,wire=n,sha256=digest.hex(),codec=codec)
    zz=await connect(b"Z");legacy=await connect(b"D")
    try:
        v,sha,base,a=await get(zz,-1,bytes(32),None,"zstd")
        # Both readers acknowledge a known good base. Each frames a fresh real publication in its own codec.
        b1,b2=await asyncio.gather(get(zz,v,sha,base,"zstd"),get(legacy,v,sha,base,"zlib"))
        if b1[0]==b2[0]:assert b1[1]==b2[1]
        return [a,b1[3],b2[3]]
    finally:
        for rd,wr in (zz,legacy):
            wr.close()
            with contextlib.suppress(OSError):await wr.wait_closed()
def stop(unit):
    subprocess.run(["systemctl","--user","stop",unit],capture_output=True,timeout=25)
def rollback():
    stop(new)
    (work/"takeover").unlink(missing_ok=True)
    service(previous,old_dir/"serve.py",old_dir/"active.log")
    course(ports["relay"])
def main():
    code,binding=stage()
    if (out/"management-zstd-cutover.json").is_file():
        record=read(out/"management-zstd-cutover.json")
        if int(prop(new,"MainPID") or 0)==read(work/"serving.json")["pid"]:return record
    assert (out/"zstd-origin-verified.json").is_file()
    oldpid=int(prop(previous,"MainPID"));assert oldpid>0
    service(new,work/"serve.py",work/"serve.log")
    switched=False
    try:
        endpoint=wait_for(work/"probe.json",35,new)
        # Exercise the actual zstd origin over SSH. Request handling stays on the old listener until qualification.
        end=time.monotonic()+200
        while time.monotonic()<end:
            if (work/"serve.log").is_file() and (work/"serve.log").read_text().count("protocol=Z)")>=2:break
            time.sleep(2)
        else:raise RuntimeError("No verified compressed upstream publication across the new WAN route")
        witness=asyncio.run(asyncio.wait_for(qualify(endpoint["port"],code),180))
        state=course(ports["relay"]);assert course(endpoint["port"])==state
        save(out/"management-zstd-canary.json",dict(endpoint=endpoint,frames=witness,course=state,forward=binding))
        assert int(prop(previous,"MainPID"))==oldpid
        (work/"takeover").write_text("qualified\n")
        switched=True;begin=time.time()
        subprocess.run(["systemctl","--user","stop","--no-block",previous],check=True)
        ready=wait_for(work/"serving.json",30,new);assert ready["port"]==ports["relay"] and course(ready["port"])==state
        result=dict(previous_pid=oldpid,pid=ready["pid"],port=ready["port"],upstream_weight_port=binding["forward"],source_port=binding["source"],
            source_codec="zstd",learner_course_and_trajectory_port=ports["local"],serving_at=time.time(),handoff_s=time.time()-begin,
            sha256=hashlib.sha256((code/"tools/remote/collector_relay.py").read_bytes()).hexdigest())
        save(out/"management-zstd-cutover.json",result);print("Management relay switched",result["pid"],flush=True)
        return result
    except BaseException:
        if switched:rollback()
        else:stop(new)
        raise
if __name__=="__main__":main()
