"""Pause a specific owned trainer group if simulator memory threatens the VM, preserving its in-memory update."""
from pathlib import Path
import json,os,signal,sys,time,fcntl
import psutil
w=Path(__file__).resolve().parent;b=Path("/content/sv_rl");pid=int(sys.argv[1]);boot=sys.argv[2]
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
lease=(w/"memory-guard.lock").open("a");fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=psutil.Process(pid);stamp=p.create_time()
def owner():
 return (p.is_running() and p.create_time()==stamp and int((b/"forestcraft-job.pid").read_text())==pid and os.getpgid(pid)==pid and
        any(a.endswith("/train_defect.py") for a in p.cmdline()))
lo=0
while owner():
 if (w/"memory-guard-done").exists():break
 free=psutil.virtual_memory().available/2**30
 lo=lo+1 if free<2.5 else 0
 if lo>=2:
  assert owner();os.killpg(pid,signal.SIGSTOP)
  path=w/"paused-for-memory.json";tmp=path.with_suffix(".tmp")
  tmp.write_text(json.dumps(dict(boot=boot,pid=pid,available_gib=free,train=json.loads((b/"runs/forestcraft/status.json").read_text())["version"],at=time.time())));os.replace(tmp,path)
  break
 time.sleep(.5)
