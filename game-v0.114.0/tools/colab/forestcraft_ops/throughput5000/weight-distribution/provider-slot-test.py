"""Temporarily replace one of our own primary-to-collector SSH sessions, respecting the provider's session limit."""
import contextlib
import hashlib
import importlib
import json
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

provider=importlib.import_module("provider-ssh");d=provider.d;c=provider.c
rtc=importlib.import_module("webrtc-pair")
ga=importlib.import_module("gce-field")
out=provider.out
def read(p):return json.loads(p.read_text())
def cli(node,action,*extra):
    return subprocess.run(["ssh","-S",str(c/(node+".sock")),"-o","ProxyCommand=false","-O",action,*extra,"root@colab-runtime"],
                          stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=12)
def master(n):
    rep=cli(n,"check")
    hit=re.search(r"Master running \(pid=(\d+)\)",rep.stderr)
    if rep.returncode or not hit:raise RuntimeError("No current task SSH master for "+n)
    return int(hit.group(1))
def birth(pid):
    return (Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()[19]
def continue_sup(cfg):
    try:
        pid=cfg["supervisor"];fd=os.pidfd_open(pid)
        if birth(pid)==cfg["supervisor_birth"]:signal.pidfd_send_signal(fd,signal.SIGCONT)
        os.close(fd)
    except (FileNotFoundError,ProcessLookupError):pass
def backhaul(op):
    mode="forward" if op=="open" else "cancel"
    spec="127.0.0.1:47329:127.0.0.1:53439"
    record=d/"provider-backhaul.json"
    if op=="close":
        if record.is_file() and read(record)["master"]==master("sv-elf") and read(record)["spec"]==spec:cli("sv-elf",mode,"-R",spec)
        return
    current=master("sv-elf")
    if not record.is_file() or read(record)["master"]!=current or read(record).get("closed"):
        res=cli("sv-elf",mode,"-R",spec)
        if res.returncode:raise RuntimeError("Owned fallback port did not bind")
        provider.save(record,dict(spec=spec,master=current,at=time.time()))
    receipt=json.loads(provider.remote("sv-elf",'''
import json,socket,struct
from pathlib import Path
b=Path("/content/sv_rl")
with socket.create_connection(("127.0.0.1",47329),timeout=9) as sock,sock.makefile("rb") as f:
 sock.settimeout(15);sock.sendall(bytes.fromhex((b/".bridge-token").read_text().strip())+b"C?")
 magic,h,n=struct.unpack("<4sQQ",f.read(20));assert magic==b"SLS2" and max(h,n)<2**20
 data=f.read(h);f.read(n);size=struct.unpack_from("<Q",data)[0];state=dict(json.loads(data[8+size:])["__d"])
 assert state["character"].endswith("FORESTCRAFT_CHARACTER") and state["full_card_pool"] and state["nostalgic_cards"]
 print(json.dumps(dict(epoch=state["epoch"],phase=state["phase"])))
'''))
    provider.save(out/"provider-ssh/legacy-bridge.json",dict(local_forward=47329,original_management_listener=53439,course=receipt,time=time.time()))
def receiver(node,trial):
    stage=read(out/"staged-transport-release"/(node+".json"))
    path="/content/sv_rl/throughput5000/provider-weight-probes/"+trial
    src=(d/"provider-receiver.py").read_bytes()
    code="directory="+repr(path)+"\nboot="+repr(stage["boot"])+"\nproject="+repr(stage["updated_project"])+"\nsha="+repr(hashlib.sha256(src).hexdigest())+"\n"+'''
import hashlib,json,os,socket,subprocess,sys,time
from pathlib import Path
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
b=Path("/content/sv_rl");w=Path(directory);w.mkdir(exist_ok=False,parents=True,mode=0o700)
with socket.socket() as free:free.bind(("127.0.0.1",47327))
data=sys.stdin.buffer.read();assert hashlib.sha256(data).hexdigest()==sha;(w/"read.py").write_bytes(data)
(w/"probe.json").write_text(json.dumps(dict(project=project,boot=boot)))
pid=int((b/"collector.pid").read_text());pr=Path("/proc")/str(pid);args=pr.joinpath("cmdline").read_bytes().split(bytes(1));assert any(a.endswith(b"/remote_actors.py") for a in args)
with (w/"probe.log").open("ab") as log:child=subprocess.Popen(["nice","-n","12",sys.executable,"-I","-u",str(w/"read.py")],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
print(json.dumps(dict(pid=child.pid,collector=pid,boot=boot,at=time.time())))
'''
    return path,json.loads(provider.remote(node,code,src))
def guard(node,trial,hold_seconds=185):
    assert 120<=hold_seconds<=1500
    pid=master(node);pr=Path("/proc")/str(pid)
    sup=int(next(l.split()[1] for l in (pr/"status").read_text().splitlines() if l.startswith("PPid:")))
    cmd=(Path("/proc")/str(sup)/"cmdline").read_bytes().split(bytes(1))
    assert os.fsencode(c/"tunnels.py") in cmd
    if node=="sv-elf-cpu":assert len([a for a in cmd if a])==3
    else:assert os.fsencode(node) in cmd
    pr_pid=master("sv-elf");assert pr_pid!=pid
    control=d/"provider-slot-guards"/trial;control.mkdir(exist_ok=False,parents=True,mode=0o700)
    cfg=dict(node=node,supervisor=sup,supervisor_birth=birth(sup),master=pid,master_birth=birth(pid),primary_master=pr_pid,
             primary_birth=birth(pr_pid),driver=os.getpid(),driver_birth=birth(os.getpid()),deadline=time.time()+hold_seconds)
    provider.save(control/"guard.json",cfg)
    unit="forestcraft-slot-"+trial
    subprocess.run(["systemd-run","--user","--unit="+unit,"--collect","/usr/bin/python3",str(d/"slot-watchdog.py"),str(control)],capture_output=True,check=True)
    if subprocess.run(["systemctl","--user","is-active","--quiet",unit]).returncode:raise RuntimeError("Recovery watchdog did not start")
    return control,cfg
def release(ctrl,cfg):
    sup=cfg["supervisor"];fd=os.pidfd_open(sup)
    try:
        assert birth(sup)==cfg["supervisor_birth"] and master(cfg["node"])==cfg["master"]
        signal.pidfd_send_signal(fd,signal.SIGSTOP)
        rep=cli(cfg["node"],"exit")
        if rep.returncode:raise RuntimeError("Owned manager session did not close")
        until=time.monotonic()+12
        while time.monotonic()<until:
            pp=Path("/proc")/str(cfg["master"])/"cmdline"
            if not pp.exists() or not pp.read_bytes().strip(bytes(1)):break
            time.sleep(.1)
        if master("sv-elf")!=cfg["primary_master"]:raise RuntimeError("Primary management tunnel changed")
        time.sleep(3)
        provider.save(ctrl/"released.json",dict(at=time.time(),released_master=cfg["master"]))
    except BaseException:
        signal.pidfd_send_signal(fd,signal.SIGCONT);raise
    finally:os.close(fd)
def through(node,pair,directory):
    probe="from pathlib import Path;import json;p=Path("+repr(directory)+");print(json.dumps({n:json.loads((p/n).read_text()) for n in ('progress.json','proof.json') if (p/n).is_file()}))"
    return json.loads(provider.call('''
import shlex
ready=json.loads((w/"ready.json").read_text());p=Path("/proc")/str(ready["ssh_pid"])
args=[os.fsdecode(q) for q in (p/"cmdline").read_bytes().split(bytes(1)) if q]
control=next(q.split("=",1)[1] for q in args if q.startswith("ControlPath="))
assert Path(control).is_relative_to("/dev/shm") and Path(control).is_socket()
q=subprocess.run(["ssh","-F","/dev/null","-S",control,"-o","ProxyCommand=false","-o","BatchMode=yes","root@127.0.0.1",shlex.join(["python3","-I","-c",probe])],capture_output=True,timeout=10)
if q.returncode:raise RuntimeError("Trial SSH control connection closed")
sys.stdout.buffer.write(q.stdout)
''',node=node,pair=pair,probe=probe))
def stop_candidate(node,pair):
    if not pair:return
    provider.call('''
import signal,select
if (w/"process.json").is_file():
 pid=json.loads((w/"process.json").read_text())["pid"];pr=Path("/proc")/str(pid)
 try:
  fd=os.pidfd_open(pid);cmd=(pr/"cmdline").read_bytes().split(bytes(1))
  if os.fsencode(w/"colab-ssh-channel.py") in cmd and os.fsencode(w) in cmd:
   signal.pidfd_send_signal(fd,signal.SIGTERM);p=select.poll();p.register(fd,select.POLLIN);p.poll(12000)
  os.close(fd)
 except (FileNotFoundError,ProcessLookupError):pass
''',node=node,pair=pair)
def one(node):
    assert node in provider.allowed
    trial=node+"-"+str(time.time_ns())
    directory,rec=receiver(node,trial)
    ctrl,cfg=guard(node,trial);active=[None];summary={};failure=None
    def acquire(n,id):
        assert n==node;active[0]=id;release(ctrl,cfg)
    try:
        handoff=provider.start(node,47325,125,acquire_slot=acquire);active[0]=handoff["pair"]
        end=time.monotonic()+98
        while time.monotonic()<end:
            summary=through(node,active[0],directory)
            if "proof.json" in summary:break
            time.sleep(2)
        summary["channel"]=provider.info(node,active[0])
    except (OSError,RuntimeError,subprocess.SubprocessError) as exc:failure=type(exc).__name__+" "+str(exc)[-160:]
    finally:
        try:stop_candidate(node,active[0])
        finally:(ctrl/"resume").touch();continue_sup(cfg)
    fresh=None
    for i in range(25):
        try:
            cur=master(node)
            if cur==cfg["master"]:time.sleep(1);continue
            result=json.loads(provider.remote(node,"from pathlib import Path;import json;b=Path('/content/sv_rl');p=Path("+repr(directory)+");s=json.loads((b/'runs/collector/collector.json').read_text());print(json.dumps(dict(boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),pid=int((b/'collector.pid').read_text()),policy=s.get('version'),alive=s.get('alive'),codec=s.get('weight_codec'),proof=json.loads((p/'proof.json').read_text()) if (p/'proof.json').is_file() else None)))",timeout=12))
            assert result["pid"]==rec["collector"] and result["boot"]==rec["boot"]
            fresh=dict(master=cur,restored=time.time(),collector=result);break
        except (OSError,RuntimeError,subprocess.SubprocessError):time.sleep(2)
    info=dict(node=node,start=rec,attempt=active[0],legacy_backhaul=47329,guard=cfg,restore=fresh,witness=summary,observed_error=failure,
        one_provider_ssh_slot_at_a_time=True,credential_dest="learner memory",actual_training_actor_pid_unchanged=bool(fresh))
    provider.save(out/"provider-ssh"/(trial+"-single-slot.json"),info)
    if not fresh:raise RuntimeError("Original management session has not returned on "+node)
    proof=fresh["collector"].get("proof")
    print(node,"original actor",rec["collector"],"restored management",fresh["master"],"complete files",len((proof or {}).get("updates",[])),"error",failure,flush=True)
    return info
def main():
    # Hold experiments out of the steady-state mixed-codec production interval.
    while not (out/"fleet-weight-codec-comparison.json").exists():time.sleep(10)
    backhaul("open")
    try:
        results=[one(n) for n in sys.argv[1:] or provider.allowed]
        provider.save(out/"provider-ssh/one-slot-results.json",dict(trials=results,finished=time.time()))
    finally:
        backhaul("close");f=d/"provider-backhaul.json"
        if f.is_file():
            x=read(f);x["closed"]=True;provider.save(f,x)
if __name__=="__main__":main()
