"""Return the campaign's SSH slot to its original management supervisor on timeout or loss of the primary path."""
import json
import os
import signal
import sys
import time
from pathlib import Path

w=Path(sys.argv[1]);cfg=json.loads((w/"guard.json").read_text())
def same(pid,started):
    try:return (Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()[19]==started
    except FileNotFoundError:return False
while time.time()<cfg["deadline"] and not (w/"resume").is_file():
    if not same(cfg["primary_master"],cfg["primary_birth"]):break
    if "driver" in cfg and not same(cfg["driver"],cfg["driver_birth"]):break
    time.sleep(.3)
pid=cfg["supervisor"]
if same(pid,cfg["supervisor_birth"]):
    fd=os.pidfd_open(pid)
    if same(pid,cfg["supervisor_birth"]):signal.pidfd_send_signal(fd,signal.SIGCONT)
    os.close(fd)
if not (w/"resume").is_file() and (w/"trial-pair.json").is_file():
    try:
        import importlib
        slot=importlib.import_module("provider-slot-test")
        slot.stop_candidate(cfg["node"],json.loads((w/"trial-pair.json").read_text())["pair"])
    except Exception:pass
(w/"watchdog-restored.json").write_text(json.dumps(dict(time=time.time(),pid=pid)))
