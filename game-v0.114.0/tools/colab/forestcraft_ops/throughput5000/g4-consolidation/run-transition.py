"""Keep each canonical transition step independently resumable."""
import os
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from controller import d,out,read,save

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

if __name__=="__main__":
    worlds=int(sys.argv[1]);reserve=int(sys.argv[2])
    lock=(d/"transition.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(out/"handoff-rehearsal.json")["actual"]["v30_frames"]==13
    stages=[("restore","canonical-restoration.json",[sys.executable,"-u",str(d/"handoff-control.py"),"--worlds",str(worlds),"--reserve",str(reserve)]),
            ("collectors","canonical-accepted.json",[TRAINING_PYTHON,"-u",str(d/"handoff-routes.py")]),
            ("production","canonical-evaluation.json",[TRAINING_PYTHON,"-u",str(d/"verify-handoff.py")])]
    for label,receipt,args in stages:
        if (out/receipt).is_file():continue
        save(d/"transition-phase.json",dict(phase=label,at=time.time(),worlds=worlds,reserve=reserve))
        print("Canonical transition",label,flush=True)
        subprocess.run(args,cwd=d,check=True)
    save(d/"transition-phase.json",dict(phase="verified",at=time.time(),worlds=worlds,reserve=reserve))
