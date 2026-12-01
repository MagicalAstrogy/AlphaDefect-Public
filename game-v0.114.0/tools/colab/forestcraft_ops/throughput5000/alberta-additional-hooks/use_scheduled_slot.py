"""Use the already booked backup only if the wider tested fix is ready before any donor handoff."""
import sys
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()
TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

here=Path(__file__).resolve().parent
prior=here.parent/"alberta-action"
report=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000"/here.name
oldunit="forestcraft-alberta-action-roll.service"
newunit="forestcraft-alberta-complete-hooks-roll.service"


def read(file):return json.loads(file.read_bytes())

def write(name,value):
    for folder in (here,report):
        target=folder/(name+".json");temp=target.with_suffix(".pending");temp.write_text(json.dumps(value,indent=2)+"\n");os.replace(temp,target)

def system(*args,check=False):
    return subprocess.run(["systemctl","--user",*args],check=check,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=25).returncode

def verified():
    names=("g4-suite","tpu-suite","public-suite","ordinary-trajectories","reference","comparison","policy-continuation",
           "heldout-incidents","clone-continuation","g4-release","tpu-release")
    if not all((here/(n+".json")).is_file() for n in names):return None
    e={n:read(here/(n+".json")) for n in names}
    native=e["g4-release"]["native"]
    assert e["tpu-release"]["native"]==native
    for role in ("g4","tpu","public"):
        old=read(here.parent/"boss-panel-parity"/(role+"-suite.json"))
        cur=e[role+"-suite"]
        assert cur["native"]==native and cur["passed"]==old["passed"]+4
    for role in ("g4","tpu"):
        assert e[role+"-suite"]["bundle"]==e[role+"-release"]["bundle"]
        assert e[role+"-release"]["parent"]==read(here/"parents"/(role+"-release.json"))["bundle"]
    assert e["comparison"]["native"]==e["policy-continuation"]["native"]==e["reference"]["native"]==native
    assert e["ordinary-trajectories"]["native"]==native and e["ordinary-trajectories"]["frames"]>=2808
    assert e["comparison"]["candidates"][-3:]==[12,6,0]
    frozen=e["policy-continuation"]["cases"]
    assert {c["origin_version"] for c in frozen}=={36550,37032,36576,36631,36689,38615,38621}
    assert all(c["finished"] and not c["stuck"] for c in frozen)
    assert e["clone-continuation"]["native"]==native and e["clone-continuation"]["restores"]==12
    cohort=e["heldout-incidents"]
    assert cohort["reported"]==16 and cohort["exact_prefixes"]=={"deployed":16,"candidate":16} and cohort["changed_terminals"]==0
    assert cohort["restored_choices"]==14 and all(r["candidate"]["native"]==native for r in cohort["records"])
    return {role:e[role+"-release"]["bundle"] for role in ("g4","tpu")}|dict(native=native)

def main():
    schedule=read(prior/"schedule.json");cut=schedule["begin_after"]
    while time.time()<cut:
        proof=verified()
        if proof:break
        time.sleep(5)
    else:
        write("slot-deferred",dict(reason="The original donor handoff is due",at=time.time()));return
    with (prior/"roll.lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            write("slot-deferred",dict(reason="The original supervisor already owns the handoff",at=time.time()));return
        if any((prior/n).exists() for n in ("roll-claim.json","g4-preflight.json","gce-process.json","tpu-process.json")):
            write("slot-deferred",dict(reason="Original release already staging",at=time.time()));return
        assert not system("is-active","--quiet",oldunit)
        write("schedule",schedule)
        subprocess.run(["systemd-run","--user","--unit",newunit,"--collect","--property","Restart=on-failure","--property","RestartSec=25s",
            "--property",f"StandardOutput=append:{here}/roll.log","--property","StandardError=inherit","--working-directory",str(here),
            TRAINING_PYTHON,"-u",str(here/"roll_action.py")],check=True,timeout=20)
        try:
            for _ in range(25):
                if (here/"aws-code.json").is_file() and read(here/"aws-code.json")["native"]==proof["native"]:break
                time.sleep(.5)
            else:raise RuntimeError("The successor scheduler did not initialize")
            assert not system("is-active","--quiet",newunit)
            system("stop",oldunit,check=True)
            write("backup-slot-grant",dict(**proof,original_g4=read(prior/"g4-release.json")["bundle"],
                begin_after=cut,gate_after=schedule["gate_after"],only_scheduler_replaced=True,at=time.time()))
        except Exception:
            system("stop",newunit)
            if not (here/"backup-slot-grant.json").exists() and system("is-active","--quiet",oldunit):
                # The original unit is transient. Restore its original invocation if selection failed.
                subprocess.run(["systemd-run","--user","--unit",oldunit,"--collect","--property","Restart=on-failure","--property","RestartSec=25s",
                    "--property",f"StandardOutput=append:{prior}/roll.log","--property","StandardError=inherit",
                    "--working-directory",str(prior),TRAINING_PYTHON,"-u",str(prior/"roll_action.py")],check=True)
            raise


if __name__=="__main__":main()
