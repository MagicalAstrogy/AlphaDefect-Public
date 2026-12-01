"""Hand rank 900 to the admitted replacement, then release the exact preceding TPU assignment."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from collector import actor,verify,m,release
from guest import c,unit
from locate import here,t,read,record,save,ident,provider,list_now,active,candidate

def stop_sampler(node,boot,pid,rank):
    params="\n".join(k+"="+repr(v) for k,v in dict(boot=boot,pid=pid,rank=rank).items())
    code=params+r"""
from pathlib import Path
import json,os,psutil,signal,time
b=Path("/content/sv_rl");w=b/"tpu-v6e1";assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
receipt=json.loads((w/"collector-start.json").read_text())
assert receipt["rank"]==rank and receipt["pid"]==pid and receipt["boot"]==boot
if psutil.pid_exists(pid) and psutil.Process(pid).status()!="zombie":
 parent=psutil.Process(pid);args=parent.cmdline()
 assert os.getsid(pid)==pid and os.getpgid(pid)==pid and int((b/"collector.pid").read_text())==pid
 assert any(x.endswith("/remote_actors.py") for x in args) and args[args.index("--rank0")+1]==str(rank)
 parent.terminate()
def members():
 out=[]
 for p in psutil.process_iter(["status"]):
  try:
   if p.status()!="zombie" and os.getsid(p.pid)==pid:out.append(p)
  except (OSError,psutil.Error):pass
 return out
end=time.monotonic()+32
while members() and time.monotonic()<end:time.sleep(.3)
left=members()
if left:
 assert all(p.pid==pid or any(x.endswith("/Sts2Headless.dll") or "spawn_main" in x or "resource_tracker" in x for x in p.cmdline()) for p in left)
 for p in reversed(left):
  try:p.kill()
  except psutil.NoSuchProcess:pass
 psutil.wait_procs(left,timeout=8)
assert not members()
print(json.dumps(dict(boot=boot,pid=pid,rank=rank,drained=True,at=time.time())))
"""
    return json.loads(m.remote(node,code,timeout=70))

def release_incumbent(original,h):
    names=list_now()
    if active in names:
        assert candidate in names and ident(candidate)["endpoint_sha"]==h["endpoint_sha"] and ident(active)==original
        provider.official(["stop","-s",active],timeout=100)
    names=list_now();assert candidate in names and active not in names
    record("old-tpu-released",dict(session=active,endpoint=original["endpoint_sha"],active=names,at=time.time()))

def previous_sampler(original, expected_boot):
    # The direct broker can be gone before OpenSSH reconnects the workstation management socket.
    until = time.monotonic() + 240
    while time.monotonic() < until:
        if active not in list_now():
            return None
        assert ident(active) == original
        try:
            remote = m.remote(active, 'from pathlib import Path;print(Path("/content/sv_rl/tpu-v6e1/collector-start.json").read_text())', timeout=12)
        except (RuntimeError, OSError, subprocess.SubprocessError):
            time.sleep(4)
            continue
        sampler = json.loads(remote)
        assert sampler["boot"] == expected_boot and sampler["rank"] == 900
        return sampler
    raise RuntimeError("The previous TPU's management socket has not reconnected")

def main():
    with (here/"tpu-commit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (here/"tpu-admitted-901.json").is_file():time.sleep(12)
        h=read(here/"tpu-hardware.json");new=read(here/"tpu-start-901.json")
        old_pair=read(here/"original-zone-evidence.json")["roles"][active]
        original=read(here/"migration-authority.json")["current_tpu"]
        assert ident(candidate)["endpoint_sha"]==h["endpoint_sha"]
        if not (here/"old-tpu-drained.json").exists():
            direct_conf=c/"active-direct-state.json"
            direct=Path(read(direct_conf)["directory"]) if direct_conf.is_file() else t/"direct-after-g4-replacement"
            (direct/"maintenance").touch()
            until=time.monotonic()+140
            while (direct/"active.json").exists() and time.monotonic()<until:time.sleep(3)
            if (direct/"active.json").exists():raise RuntimeError("The previous TPU direct broker has not finished")
            current=previous_sampler(original,old_pair["boot"])
            if current:
                record("old-tpu-drained",stop_sampler(active,current["boot"],current["pid"],900))
            else:record("old-tpu-drained",dict(boot=old_pair["boot"],released_by_provider=True,at=time.time()))
        if not (here/"trial-tpu-drained.json").exists():
            record("trial-tpu-drained",stop_sampler(candidate,h["boot"],new["pid"],901))
        if not (here/"tpu-admitted-900.json").exists():
            f=here/"tpu-start-900.json"
            accepted=read(f) if f.exists() else actor(h,900)
            verify(h,accepted)
        receipt=read(here/"tpu-admitted-900.json");start=read(here/"tpu-start-900.json")
        assert receipt["policy_range"][0]>start["cut"] and receipt["rows"]>0
        ownerpath=c/"campaign-ownership.json";owner=read(ownerpath)
        if not (here/"ownership-before-tpu.json").exists():save(here/"ownership-before-tpu.json",owner)
        if active in owner["colab"]:assert owner["colab"][active]["boot"]==old_pair["boot"]
        owner["colab"][candidate]=dict(boot=h["boot"],endpoint_sha=h["endpoint_sha"],role="tpu_collector",rank=900,release=release["bundle"])
        owner["tpu_session"]=candidate;save(ownerpath,owner)
        release_incumbent(original,h)
        owner=read(ownerpath)
        if active in owner["colab"]:
            retired=owner.setdefault("released_colab_assignments",[])
            if not any(r.get("boot")==old_pair["boot"] for r in retired):
                retired.append(dict(name=active,boot=old_pair["boot"],endpoint_sha=original["endpoint_sha"],at=time.time()))
            del owner["colab"][active];save(ownerpath,owner)
        for service in ("forestcraft-colab-tunnels-tpu-v6e1.service","forestcraft-colab-monitor-tpu-v6e1.service"):
            subprocess.run(["systemctl","--user","stop",service],capture_output=True)
        unit("forestcraft-zone-tpu-monitor", ["/usr/bin/python3", "-u", str(c/"collector-monitor.py"), candidate],
             here/"tpu-monitor.log")
        record("tpu-promoted",dict(session=candidate,hardware=h,first_commit=receipt["commit"],rank=900,pid=start["pid"],
            release=release["bundle"],replaced=original,at=time.time()))

if __name__=="__main__":main()
