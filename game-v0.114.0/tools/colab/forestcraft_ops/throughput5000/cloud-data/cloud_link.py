"""Maintain one source-limited SSH reverse forward between two campaign machines."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
config=here/"link.json"
running=True

def stop(*_):
    global running
    running=False

def main():
    signal.signal(signal.SIGTERM,stop)
    boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    with (here/"link.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        child=None
        try:
            while running:
                q=json.loads(config.read_bytes())
                if q["source_boot"]!=boot or time.time()>=q["until"]:break
                state=Path("/content/sv_rl/runs/forestcraft/archetypes_state.json")
                if state.is_file() and json.loads(state.read_bytes()).get("mastered"):break
                if child is None or child.poll() is not None:
                    args=["ssh","-4","-F","/dev/null","-nNT","-o","BatchMode=yes","-o","IdentitiesOnly=yes",
                          "-o","PasswordAuthentication=no","-o","KbdInteractiveAuthentication=no","-o","StrictHostKeyChecking=yes",
                          "-o","HostKeyAlias="+q["alias"],"-o","UserKnownHostsFile="+str(here/"known_hosts"),"-i",str(here/"id_ed25519"),
                          "-o","ExitOnForwardFailure=yes","-o","ConnectTimeout=8","-o","ServerAliveInterval=12","-o","ServerAliveCountMax=3",
                          "-R","127.0.0.1:47321:127.0.0.1:47325",q["user"]+"@"+q["host"]]
                    child=subprocess.Popen(args,stdin=subprocess.DEVNULL)
                    tmp=here/"ssh.tmp";tmp.write_text(json.dumps(dict(pid=child.pid,at=time.time())));tmp.replace(here/"ssh.json")
                time.sleep(min(5,max(.1,q["until"]-time.time())))
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                try:child.wait(8)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            for name in ("id_ed25519","id_ed25519.pub"):
                (here/name).unlink(missing_ok=True)

if __name__=="__main__":main()
