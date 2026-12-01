"""Enforce the current expiry even if a G4-to-GCE weight stream stays continuously active."""
import fcntl,json,os,signal,time
from pathlib import Path
root=Path(__file__).resolve().parent
assert root==Path("/dev/shm/forestcraft-g4-gce-own-weights") and root.stat().st_mode & 0o077==0
lock=(root/"guard.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cfg=root/"link.json";boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
def run():
 while True:
  remaining=0
  try:
   q=json.loads(cfg.read_text())
   if q["learner_boot"]==boot and q["node"]=="gce" and q["source_port"]==47325:remaining=q["expires_at"]-time.time()
  except (OSError,ValueError,KeyError):pass
  if remaining<=0:break
  time.sleep(min(20,max(.05,remaining)))
 f=root/"channel-pid.json"
 if f.is_file():
  pid=json.loads(f.read_text())["pid"]
  try:
   fd=os.pidfd_open(pid)
   try:
    args=(Path("/proc")/str(pid)/"cmdline").read_bytes().split(bytes(1))
    if os.fsencode(root/"l4-channel.py") in args and os.getsid(pid)==pid==os.getpgid(pid):
     os.killpg(pid,signal.SIGTERM)
   finally:os.close(fd)
  except (ProcessLookupError,FileNotFoundError):pass
 for name in ("link_ed25519","link_ed25519.pub"):(root/name).unlink(missing_ok=True)
 (root/"expired.json").write_text(json.dumps(dict(time=time.time(),boot=boot)))
if __name__=="__main__":run()
