"""Keep the G4 bridge and weight-only origin on private loopback forwards across control-master reconnects."""
import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent;c=d.parents[1];name=json.loads((c/"campaign-ownership.json").read_text()).get("learner_session","sv-elf-g4-one")
sys.path.insert(0,str(c))
from direct_routing import workstation_data_allowed
if not workstation_data_allowed(c):
    sys.exit(0)
lock=(d/"primary-links.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
config=d/"primary-ports.json"
if not config.is_file():
    sockets=[socket.socket(),socket.socket()]
    try:
        for s in sockets:s.bind(("127.0.0.1",0))
        ports=dict(raw=sockets[0].getsockname()[1],weights=sockets[1].getsockname()[1],session=name)
        tmp=config.with_suffix(".new");tmp.write_text(json.dumps(ports));tmp.replace(config)
    finally:
        for s in sockets:s.close()
ports=json.loads(config.read_text());assert ports["session"]==name
cmd=["ssh","-S",str(c/(name+".sock")),"-o","ProxyCommand=false"]
def control(operation, pair=None):
    args=[*cmd,"-O",operation]
    if pair:args+=["-L",f"127.0.0.1:{pair[0]}:127.0.0.1:{pair[1]}"]
    return subprocess.run([*args,"root@colab-runtime"],capture_output=True,text=True,timeout=8)
def owned(pid):
    descriptors=set()
    for f in Path(f"/proc/{pid}/fd").glob("*"):
        try:descriptors.add(os.readlink(f))
        except FileNotFoundError:pass
    result=set()
    for row in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        cols=row.split()
        if cols[3]=="0A" and cols[1].startswith("0100007F:") and f"socket:[{cols[9]}]" in descriptors:
            result.add(int(cols[1].split(":")[1],16))
    return result
stopping=False
def finish(*_):
    global stopping
    stopping=True
signal.signal(signal.SIGTERM,finish);signal.signal(signal.SIGINT,finish)
pairs=[];pid=None
while not stopping and workstation_data_allowed(c):
    pairs=[(ports["raw"],47321),(ports["weights"],47325)]
    if (d/"compatibility-ports").is_file():
        legacy=json.loads((c/"ports.json").read_text())
        pairs += [(legacy["local"],47321),(json.loads((c/"upstream-delta/ports.json").read_text())["forward"],47325),
                  (json.loads((d.parent/"weight-distribution/management/ports.json").read_text())["forward"],47325)]
    try:
        response=control("check");match=re.search(r"Master running \(pid=(\d+)\)",response.stderr)
        if response.returncode==0 and match:
            pid=int(match.group(1));seen=owned(pid)
            for pair in pairs:
                if pair[0] not in seen:control("forward",pair)
            seen=owned(pid)
            state=dict(master=pid,ports=sorted(set(x[0] for x in pairs)&seen),at=time.time())
            path=d/"primary-links-state.json";tmp=path.with_suffix(".new");tmp.write_text(json.dumps(state));tmp.replace(path)
    except (OSError,subprocess.TimeoutExpired):
        pass
    for _ in range(4):
        if stopping:break
        time.sleep(1)
if pid:
    try:
        for pair in pairs:
            if pair[0] in owned(pid):control("cancel",pair)
    except (OSError,subprocess.TimeoutExpired):pass
