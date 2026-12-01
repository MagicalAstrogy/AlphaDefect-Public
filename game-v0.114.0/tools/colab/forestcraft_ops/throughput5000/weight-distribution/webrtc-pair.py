"""Manage one encrypted, weight-only WebRTC data path. Existing SSH links carry SDP only."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/"ritsu-06161"))
from stage import remote,root,save
roles=json.loads((root/"python/runs/forestcraft_colab/performance_5000/weight-distribution/topology-initial.json").read_text())["roles"]
out=root/"python/runs/forestcraft_colab/performance_5000/weight-distribution"
binary=here/"colab-peer/webrtc/weight-channel"
digest=hashlib.sha256(binary.read_bytes()).hexdigest()
base="/content/sv_rl/throughput5000/weight-webrtc"
allowed=("sv-elf-gpu1","sv-elf-cpu","sv-elf-cpu3","aws")
def call(node,body,data=b"",timeout=45,**kw):
    params=dict(base=base,boot=roles[node]["boot"],digest=digest,**kw)
    prefix="\n".join(k+"="+repr(v) for k,v in params.items())+"\n"+"""
import fcntl,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
b=Path(base);b.mkdir(exist_ok=True,parents=True,mode=0o700)
binary=b/("weight-channel-"+digest[:12])
def read(p):return json.loads(p.read_text())
def write(p,data):
 tmp=p.with_name(p.name+".incoming");tmp.write_bytes(data);tmp.chmod(0o600);os.replace(tmp,p)
"""
    return remote(node,prefix+body,data,timeout=timeout)

def stage(node):
    pre=call(node,'print("known" if binary.exists() and hashlib.file_digest(binary.open("rb"),"sha256").hexdigest()==digest else "install")')
    if pre.strip()==b"known":return
    call(node,'''
f=(b/"stage.lock").open("a");fcntl.flock(f,fcntl.LOCK_EX)
data=sys.stdin.buffer.read();assert hashlib.sha256(data).hexdigest()==digest
write(binary,data);binary.chmod(0o700)
''',binary.read_bytes(),timeout=150)

def view(node,pair):
    return json.loads(call(node,'''
w=b/id
def load(n):return read(w/n) if (w/n).is_file() else None
s=load("process.json")
if not s:print("{}");sys.exit()
p=Path("/proc")/str(s["pid"])
try:
 args=(p/"cmdline").read_bytes().split(bytes(1))
 live=os.fsencode(binary) in args and os.fsencode(w) in args
except FileNotFoundError:live=False
print(json.dumps(dict(process=s,ready=load("ready.json"),live=live)))
''',id=pair))

def launch(node,pair,side,origin,seconds):
    return json.loads(call(node,'''
w=b/id;w.mkdir(exist_ok=False,parents=True,mode=0o700)
args=[str(binary),"-side",side,"-work",str(w),"-origin",str(origin),"-port","47326","-lifetime",str(seconds)+"s"]
with (w/"process.log").open("ab") as log:
 child=subprocess.Popen(args,cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
info=dict(pid=child.pid,at=time.time(),side=side,origin=origin,lifetime_s=seconds)
write(w/"process.json",json.dumps(info).encode())
print(json.dumps(info))
''',id=pair,side=side,origin=origin,seconds=seconds))
def signal_peer(source,destination,pair):
    description=call(source,'''
w=b/id;end=time.monotonic()+24
while time.monotonic()<end:
 if (w/"local.json").is_file():sys.stdout.buffer.write((w/"local.json").read_bytes());break
 time.sleep(.15)
else:raise RuntimeError("No public ICE offer appeared")
''',id=pair)
    q=json.loads(description)
    assert q["type"] in ("answer","offer") and "a=fingerprint:" in q["sdp"] and len(description)<32000
    call(destination,'''
w=b/id;p=w/"peer.json";assert not p.exists()
data=sys.stdin.buffer.read();assert len(data)<32000;write(p,data)
''',description,id=pair)
def terminate(node,pair):
    raw=call(node,'''
w=b/id;p=w/"process.json"
if not p.is_file():print("{}");sys.exit()
rec=read(p);proc=Path("/proc")/str(rec["pid"])
try:
 fd=os.pidfd_open(rec["pid"]);cmd=(proc/"cmdline").read_bytes().split(bytes(1))
 if os.fsencode(binary) in cmd and os.fsencode(w) in cmd:signal.pidfd_send_signal(fd,signal.SIGTERM)
 os.close(fd)
except ProcessLookupError:pass
print(json.dumps(dict(pid=rec["pid"],at=time.time())))
''',id=pair)
    return json.loads(raw)
def current_path(node):
    p=here/"colab-peer/pairs";p.mkdir(exist_ok=True,mode=0o700);return p/(node+".json")
def paired(nodes,action):
    with concurrent.futures.ThreadPoolExecutor(2) as pool:return dict(zip(nodes,pool.map(action,nodes)))
def connect(target,origin=47322,lifetime=4000):
    hosts=["sv-elf",target]
    state=current_path(target)
    lock=state.with_suffix(".lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    paired(hosts,stage)
    if state.is_file():
        prior=json.loads(state.read_text());old=paired(hosts,lambda n:view(n,prior["pair"]))
        if all(x.get("live") and x.get("ready") for x in old.values()) and prior["origin"]==origin and prior["expires"]>time.time()+60:return prior
        paired(hosts,lambda n:terminate(n,prior["pair"]))
    pair=target+"-"+str(int(time.time()))+"-"+secrets.token_hex(3)
    try:
        paired(hosts,lambda n:launch(n,pair,"source" if n=="sv-elf" else "collector",origin,lifetime))
        signal_peer("sv-elf",target,pair);signal_peer(target,"sv-elf",pair)
        end=time.monotonic()+53
        while time.monotonic()<end:
            live=paired(hosts,lambda n:view(n,pair))
            if not all(x.get("live") for x in live.values()):raise RuntimeError("A weight channel process stopped during handshake")
            if all(x.get("ready",None) for x in live.values()):break
            time.sleep(1)
        else:raise RuntimeError("Pair did not negotiate a DTLS/SCTP connection")
        assert all(v["ready"]["dtls"]=="connected" and v["ready"]["remote_candidate"]!="relay" for v in live.values())
        record=dict(target=target,pair=pair,origin=origin,expires=time.time()+lifetime,hosts=live,sha256=digest,
            rendezvous="SSH control plane only",data="ordered reliable WebRTC data channel on the selected ICE candidate pair")
        save(state,record);save(out/"webrtc-pairing"/(pair+".json"),record)
        return record
    except Exception:
        for n in hosts:
            try:terminate(n,pair)
            except Exception:pass
        raise
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("node",choices=allowed);p.add_argument("--origin",type=int,choices=(47322,47325),default=47322)
    p.add_argument("--seconds",type=int,default=4000);a=p.parse_args()
    q=connect(a.node,a.origin,a.seconds)
    print(a.node,{n:(v["process"]["pid"],v["ready"]["local_candidate"],v["ready"]["remote_candidate"]) for n,v in q["hosts"].items()},flush=True)
