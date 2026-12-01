"""Reuse the verified zstd-capable policy history for the legacy upstream forward, then retire the unused duplicate."""
import fcntl
import hashlib
import importlib
import json
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent;mg=importlib.import_module("management-switch");src=importlib.import_module("zstd-origin");out=mg.out;c=mg.cache
name="forestcraft-weight-forward.service";old=c/"upstream-delta";config=old/"ports.json"
def watch():
    subprocess.run(["systemd-run","--user","--unit="+name,"--collect","-p","Restart=on-failure","-p","RestartSec=3s",
        "-p","StandardOutput=append:"+str(old/"forward-compat.log"),"-p","StandardError=append:"+str(old/"forward-compat.log"),
        "/usr/bin/python3",str(old/"forward.py")],check=True,capture_output=True)
def established(terminate=False):
    baseline=mg.read(out/"source-processes-before.json")
    earlier=next(r for r in baseline if r["port"]==47322);new=mg.read(out/"zstd-origin-process.json")
    return src.run('''
import psutil,select
previous=psutil.Process(candidate["pid"]);live=psutil.Process(selected["pid"])
args=previous.cmdline();assert candidate["entry"] in args and args[args.index("--listen-port")+1]=="47322"
assert selected["entry"] in live.cmdline() and live.cmdline()[live.cmdline().index("--listen-port")+1]=="47325"
def count(proc,port):
 links=(getattr(proc,"net_connections",None) or proc.connections)(kind="tcp")
 return sum(x.status=="ESTABLISHED" and x.laddr.port==port for x in links)
end=dict(pid=previous.pid,rss=previous.memory_info().rss,cpu=sum(previous.cpu_times()[:2]),observed=time.time(),
         consumers=count(previous,47322),new_consumers=count(live,47325))
assert end["consumers"]==0 and end["new_consumers"]>=1
if finish:
 fd=os.pidfd_open(previous.pid);assert candidate["entry"] in previous.cmdline() and count(previous,47322)==0
 signal.pidfd_send_signal(fd,signal.SIGTERM);p=select.poll();p.register(fd,select.POLLIN);assert p.poll(10000);os.close(fd)
end["terminated"]=finish
print(json.dumps(end))
''',candidate=earlier,selected=new,finish=terminate)
def weight(port):
    sys.path.insert(0,str(mg.root/"python"))
    sys.path.insert(0,str(d/"management/release/tools/remote"))
    from collector_relay import REQUEST, RESPONSE, WeightFile
    token=bytes.fromhex((c/"bridge-token").read_text().strip())
    end=time.monotonic()+30
    while True:
        try:s=socket.create_connection(("127.0.0.1",port),timeout=4);break
        except OSError:
            if time.monotonic()>=end:raise
            time.sleep(.4)
    with s,s.makefile("rb") as f:
        s.settimeout(55);s.sendall(token+b"D"+REQUEST.pack(-1,bytes(32)))
        v,delta,sz,n,h=RESPONSE.unpack(f.read(RESPONSE.size));assert not delta and 0<n<=sz<=512<<20
        wire=WeightFile(d/"management/canary");remaining=n
        while remaining:
            block=f.read(min(remaining,256<<10))
            if not block:raise EOFError("Short legacy compatibility frame")
            wire.write(block);remaining-=len(block)
        wire.file.flush();data=wire.unpack(sz,h,False,None)
        assert len(data)==sz and data.digest()==h
        return dict(version=v,sha256=h.hex(),full_bytes=n,file_bytes=sz)
def main():
    assert (out/"fleet-weight-codec-comparison.json").is_file() and (out/"provider-ssh/one-slot-results.json").is_file()
    if (out/"single-source.json").is_file():return
    start=established()
    assert mg.prop(mg.new,"ActiveState")=="active" and mg.prop(name,"ActiveState")=="active"
    original=mg.read(config);assert original["source"]==47322
    mg.stop(name)
    try:
        mg.save(config,dict(original,source=47325));watch()
        proof=weight(original["forward"]);assert mg.course(mg.ports["relay"])["character"].endswith("FORESTCRAFT_CHARACTER")
        stop=established(True)
    except BaseException:
        mg.stop(name);mg.save(config,original);watch();raise
    (d/"origin-recovery/selected").touch()
    mg.save(out/"single-source.json",dict(before=mg.read(out/"source-processes-before.json"),pre_cutover=start,stopped=stop,legacy_compatibility=proof,
        old_forward=original,new_forward=mg.read(config),selected_source=mg.read(out/"zstd-origin-process.json"),at=time.time()))
    print("One verified origin supplies both forwards",proof["version"],stop["pid"],flush=True)
if __name__=="__main__":main()
