"""Connect credited collectors to the restored canonical G4 and verify their rows in completed PPO updates."""
import hashlib
import importlib
import io
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from controller import c,d,name,out,read,remote,remote_program,root,save
move=importlib.import_module("handoff-control")
sys.path[:0]=[str(d.parent/"weight-distribution"),str(d.parent/"hardware"),str(root/"python")]
origin=importlib.import_module("follow-origin")
from window import native
from sts2rl.bridge import _recv_exact,recv_frame
from sts2rl.weight_delta import MAX_SIZE,REQUEST,RESPONSE,unpack_weights

def system(*args):
    if args[0]=="stop":
        active=[u for u in args[1:] if subprocess.run(["systemctl","--user","is-active","--quiet",u]).returncode==0]
        if not active:return
        args=("stop",*active)
    subprocess.run(["systemctl","--user",*args],capture_output=True,check=True,timeout=95)

def probe(raw_port,z_port,minimum):
    import torch
    token=bytes.fromhex((c/"bridge-token").read_text().strip())
    with socket.create_connection(("127.0.0.1",raw_port),timeout=12) as s:
        s.settimeout(30);s.sendall(token+b"C?");course,_=recv_frame(s)
    with socket.create_connection(("127.0.0.1",z_port),timeout=12) as s:
        s.settimeout(80);s.sendall(token+b"Z"+REQUEST.pack(-1,bytes(32)))
        version,delta,size,length,h=RESPONSE.unpack(_recv_exact(s,RESPONSE.size))
        assert version>=minimum and not delta and 0<size<=MAX_SIZE and 0<length<=MAX_SIZE
        payload=_recv_exact(s,length)
    raw=unpack_weights(payload,size,h,delta,codec="zstd")
    blob=torch.load(io.BytesIO(raw),weights_only=True,map_location="cpu")
    assert blob["version"]==version and "state" in blob and "ema_state" not in blob
    return dict(version=version,sha256=h.hex(),wire_bytes=length,weight_bytes=size,course=course,at=time.time())

def start_origin():
    old=read(out.parent/"weight-distribution/zstd-origin-process.json")
    for install in (False,True):
        raw=remote(name,"expected="+repr(origin.manifest)+"\nprevious="+repr(old)+"\ninstall="+repr(install)+"\n"+origin.query,
                   origin.packet() if install else b"",timeout=100)
        q=json.loads(raw)
        if q["status"] in ("active","restored"):
            assert q["boot"]==read(d/"hardware.json")["boot"]
            return q
    raise RuntimeError("The restored G4 did not acquire its own weight origin")

def hold_collector(node,owner):
    code="""
from pathlib import Path
import json,os,signal,time
b=Path("/content/sv_rl");folder=b/"throughput5000/g4-handoff-standby";folder.mkdir(exist_ok=True)
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
assert (b/".forestcraft-campaign-id").read_text().strip()==tag
pid=int((b/"collector.pid").read_text());p=Path("/proc")/str(pid);argv=(p/"cmdline").read_bytes().split(bytes(1))
assert os.getpgid(pid)==os.getsid(pid)==pid and any(a.endswith(b"/remote_actors.py") for a in argv)
tick=int((p/"stat").read_text().rsplit(")",1)[1].split()[19]);f=folder/"held.json"
if f.exists():
 q=json.loads(f.read_text());assert (q["pid"],q["tick"],q["transaction"])==(pid,tick,transaction)
else:
 assert (p/"stat").read_text().rsplit(")",1)[1].split()[0] not in ("T","t")
 q=dict(pid=pid,tick=tick,boot=boot,transaction=transaction,at=time.time());tmp=f.with_suffix(".part");tmp.write_text(json.dumps(q));os.replace(tmp,f)
os.killpg(pid,signal.SIGSTOP)
for i in range(55):
 if (p/"stat").read_text().rsplit(")",1)[1].split()[0] in ("T","t"):break
 time.sleep(.02)
assert (p/"stat").read_text().rsplit(")",1)[1].split()[0] in ("T","t");print(json.dumps(q))
"""
    args=dict(boot=owner["colab"][node]["boot"],tag=owner["tag"],transaction=read(d/"handoff-choice.json")["transaction"])
    q=json.loads(remote(node,"\n".join(k+"="+repr(v) for k,v in args.items())+"\n"+code,timeout=38))
    save(out/"colab-standby"/(node+".json"),q)

def close_old_gce_link():
    return move.old_call('''
import psutil
work=b/"throughput5000/direct-weights-gce";cfg=load(work/"link.json");assert cfg["learner_boot"]==expected_boot
sp=load(work/"supervisor.json");proc=Path("/proc")/str(sp["pid"])
if proc.is_dir() and os.fsencode(work/"l4-channel.py") in (proc/"cmdline").read_bytes().split(bytes(1)):
 main=psutil.Process(sp["pid"]);children=main.children(recursive=True)
 for child in children:
  try:assert str(work/"link_ed25519") in child.cmdline()
  except psutil.NoSuchProcess:pass
 main.terminate()
 for child in children:
  try:child.terminate()
  except psutil.NoSuchProcess:pass
 _,living=psutil.wait_procs([main,*children],timeout=8)
 for left in living:
  if left.status()!=psutil.STATUS_ZOMBIE:left.kill()
 for left in living:
  if left.is_running() and left.status()!=psutil.STATUS_ZOMBIE:raise RuntimeError("The previous GCE weight channel is still active")
print(json.dumps(dict(boot=expected_boot,prior_pid=sp["pid"],terminated=True,at=time.time())))
''')

def register(cfg):
    # Keep all four previous instance identities in inventory until post-transfer acceptance and checked release.
    original=read(c/"campaign-ownership.json")
    backup=d/"ownership-before-handoff.json"
    if not backup.is_file():
        assert original.get("learner_session","sv-elf")=="sv-elf";save(backup,original)
    recover=c/"recover-primary";settings=recover/"train-config.json"
    snap=(d/"g4-gpu-sampler.py").read_bytes()
    samplers=recover/"samplers";samplers.mkdir(exist_ok=True)
    (samplers/(hashlib.sha256(snap).hexdigest()+".py")).write_bytes(snap)
    for key,target in (("config",settings),("profile",recover/("profile-"+Path(cfg["runtime_stage"]).name+".json"))):
        query='''f=b/"memory-update/train-config.json" if key=="config" else b/"recovery/profile.json";sys.stdout.buffer.write(f.read_bytes())'''
        data=remote(name,remote_program(query,key=key),timeout=24)
        if key=="config":
            directory=recover/"configurations";directory.mkdir(exist_ok=True)
            old=settings.read_bytes();snap=directory/(hashlib.sha256(old).hexdigest()+".json")
            if not snap.exists():snap.write_bytes(old)
            (directory/(hashlib.sha256(data).hexdigest()+".json")).write_bytes(data)
            assert json.loads(data)["actors"]==cfg["shape"][0] and json.loads(data)["envs_per_actor"]==cfg["shape"][1]
        else:
            assert json.loads(data)["config_sha256"]==hashlib.sha256(settings.read_bytes()).hexdigest()
        tmp=target.with_suffix(".handoff");tmp.write_bytes(data);os.replace(tmp,target)
    lineage=json.loads(remote(name,remote_program('print(json.dumps((b/".forestcraft-release").read_text().strip()))')))
    original["learner_session"]=name
    original["colab"][name]=dict(boot=cfg["target_boot"],release=lineage)
    save(c/"campaign-ownership.json",original)
    for unit in ("forestcraft-colab-monitor.service","forestcraft-windows-4090-watch.service"):
        system("restart",unit)
    timer="forestcraft-weight-source.timer"
    if subprocess.run(["systemctl","--user","is-active","--quiet",timer]).returncode:
        state=subprocess.check_output(["systemctl","--user","show","-p","LoadState","--value",timer],text=True).strip()
        if state=="loaded":system("start",timer)
        else:
            subprocess.run(["systemd-run","--user","--unit=forestcraft-weight-source","--on-active=10s","--on-unit-active=50s",
                            "--timer-property=AccuracySec=5s","/usr/bin/python3",str(d.parent/"weight-distribution/follow-origin.py")],
                           check=True,capture_output=True,timeout=30)

def main():
    cfg=read(d/"handoff-choice.json");prior=read(out/"canonical-restoration.json")
    floor=prior["loaded"]["version"];ports=read(d/"primary-ports.json");main_port=read(c/"ports.json")["relay"]
    assert move.old_call('''q=load(w/"target-permit.json");p=Path("/proc")/str(load(w/"intent.json")["source_pid"])/"stat"
print(json.dumps(q["version"]==floor and p.read_text().rsplit(")",1)[1].split()[0] in ("T","t")))''',floor=floor)
    source=start_origin();save(out/"canonical-weight-origin.json",source)
    direct=None
    for _ in range(12):
        try:direct=probe(ports["raw"],ports["weights"],floor);break
        except (OSError,RuntimeError,ValueError):time.sleep(3)
    assert direct and direct["course"]["epoch"]>=read(out/"source-held.json")["course"]["epoch"]
    save(out/"canonical-upstream-check.json",direct)
    owner=read(c/"campaign-ownership.json")
    for n in ("sv-elf-cpu","sv-elf-cpu3","sv-elf-gpu1"):
        hold_collector(n,owner)
    system("stop","forestcraft-weight-source.timer","forestcraft-weight-source.service")
    save(out/"old-gce-link-retired.json",close_old_gce_link())
    route=dict(**ports,boundary=floor,boot=cfg["target_boot"])
    chosen=c/"selected-learner-ingress.json"
    if not chosen.is_file() or read(chosen)!=route:
        save(chosen,route);system("restart","forestcraft-weight-relay-zstd.service")
    accepted=None
    for _ in range(12):
        try:accepted=probe(main_port,main_port,floor);break
        except (OSError,RuntimeError,ValueError):time.sleep(4)
    if not accepted:raise RuntimeError("The canonical collector ingress has not acknowledged the G4")
    save(out/"canonical-serving-ingress.json",accepted)
    register(cfg)
    expected=[str(i) for i in range(cfg["shape"][0])]+["500","501","502","600","601"]
    confirmed={};first=time.time()
    while True:
        n=native(floor+1,node=name)
        assert n["native"] and n["pid"]==prior["start"]["pid"] and cfg["runtime_stage"] in n["entry"]
        for r in n["records"]:
            valid=r["epochs"]>0 and r["skipped"]==0 and sum(v[0] for v in r["ranks"].values())==r["rows"]
            if not valid:continue
            for rank,rr in r["ranks"].items():
                if rr[0] and rr[1]>floor:
                    confirmed.setdefault(rank,dict(version=r["version"],used=rr[0],min_policy=rr[1],max_policy=rr[2]))
        if all(k in confirmed for k in expected):break
        if time.time()-first>940:raise RuntimeError("Fresh committed rows still missing from "+str(set(expected)-set(confirmed)))
        time.sleep(9)
    receipt=dict(boot=cfg["target_boot"],session=name,boundary=floor,version=n["version"],pid=n["pid"],ranks=confirmed,at=time.time(),
                 upstream=ports,stage=cfg["runtime_stage"],shape=cfg["shape"],reserved_physical_cores=cfg["reserve_cores"])
    save(out/"canonical-accepted.json",receipt)
    save(d/"promoted.json",receipt)
    move.g4_write("canonical-accepted.json",receipt)
    print("The single canonical G4 has committed all its local and credited external ranks",receipt["version"],flush=True)

if __name__=="__main__":main()
