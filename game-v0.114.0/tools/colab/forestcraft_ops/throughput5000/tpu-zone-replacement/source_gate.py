"""Fence one validated live learner at its latest complete checkpoint for a cross-host handoff."""
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

import psutil
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import gate_helpers as h

work=Path(__file__).resolve().parent
base=Path("/content/sv_rl")
run=base/"runs/forestcraft"

def main():
    plan=h.read(work/"plan.json")
    if (work/"retired.json").is_file():return
    parent=psutil.Process(plan["pid"])
    def verify():
        assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==plan["boot"]
        assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
        assert int((base/"forestcraft-job.pid").read_text())==parent.pid and parent.create_time()==plan["birth"]
        assert os.getsid(parent.pid)==os.getpgid(parent.pid)==parent.pid and plan["entry"] in parent.cmdline()
        assert h.sha(base/"recovery/profile.json")==plan["profile_sha"]
        assert h.sha(base/"memory-update/train-config.json")==plan["config_sha"]
    verify()
    checkpoint=run/"latest.pt";pin=work/"boundary.pt";held=False
    deadline=time.monotonic()+1800
    try:
        while time.monotonic()<deadline:
            if h.read(run/"archetypes_state.json")["mastered"]:
                h.put(work/"mastered.json",dict(at=time.time()));return
            if not h.done_eval():time.sleep(.5);continue
            row=h.last(run/"log.jsonl");v=row["version"]
            if v%5:time.sleep(.2);continue
            pin.unlink(missing_ok=True);os.link(checkpoint,pin)
            ck=torch.load(pin,map_location="cpu",weights_only=False,mmap=True)
            steps=ck["total_steps"]
            if (ck["version"],steps)!=(v,row["total_steps"]):
                del ck;time.sleep(.15);continue
            counts=[len(ck["state"]),len(ck["opt"]["state"]),len(ck["muon"]["buf"]),len(ck["ema"])]
            assert ck["obs_format"]==30 and counts==[163,124,38,162]
            del ck
            verify();os.killpg(parent.pid,signal.SIGSTOP);held=True
            for _ in range(80):
                if parent.status()==psutil.STATUS_STOPPED:break
                time.sleep(.02)
            last=h.last(run/"log.jsonl");status=h.read(run/"status.json")
            if parent.status()==psutil.STATUS_STOPPED and pin.samefile(checkpoint) and all((q["version"],q["total_steps"])==(v,steps) for q in (last,status)) and h.done_eval():break
            os.killpg(parent.pid,signal.SIGCONT);held=False
        else:raise RuntimeError("The source did not reach a complete checkpoint during this admission window")
        members=h.group(parent);course=h.read(run/"archetypes_state.json");exam=h.last(run/"eval.jsonl")
        proof=dict(pid=parent.pid,pid_start=parent.create_time(),boot=plan["boot"],version=v,total_steps=steps,sha=h.sha(pin),
            course=course,eval_version=exam["version"],eval_runs=exam["runs"],cfg_sha=plan["config_sha"],
            source=plan["release"],group_size=len(members),target_boot=plan["target_boot"],at=time.time())
        h.put(work/"fenced.json",proof)
        until=time.monotonic()+1200
        while time.monotonic()<until and not (work/"abort").exists():
            if (work/"permit.json").is_file():break
            time.sleep(.5)
        else:raise RuntimeError("The target was not ready; the source will continue from the captured update")
        permit=h.read(work/"permit.json")
        assert (permit["version"],permit["sha"],permit["target_boot"])==(v,proof["sha"],plan["target_boot"])
        assert permit["target_prepared"] and permit["state_sha"] and pin.samefile(checkpoint)
        verify();assert parent.status()==psutil.STATUS_STOPPED and h.read(run/"archetypes_state.json")==course
        os.killpg(parent.pid,signal.SIGKILL);held=False
        until=time.monotonic()+70
        while any(h.alive(int(pid),birth) for pid,birth in members.items()) and time.monotonic()<until:time.sleep(.2)
        assert not any(h.alive(int(pid),birth) for pid,birth in members.items())
        h.put(work/"retired.json",dict(boot=plan["boot"],pid=parent.pid,version=v,sha=proof["sha"],at=time.time()))
    except Exception as exc:
        h.put(work/"error.json",dict(kind=type(exc).__name__,message=str(exc)[:350],at=time.time()))
        raise
    finally:
        if held and h.alive(parent.pid,plan["birth"]):
            os.killpg(parent.pid,signal.SIGCONT)
            h.put(work/"resumed.json",dict(pid=parent.pid,boot=plan["boot"],at=time.time()))

if __name__=="__main__":
    with (work/"gate.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
