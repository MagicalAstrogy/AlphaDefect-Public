"""Keep an already journaled evaluation boundary available until the learner finishes its next scheduled checkpoint."""
import json
import os
import signal
import time
from pathlib import Path

import psutil

w=Path(__file__).resolve().parent
b=Path("/content/sv_rl");run=b/"runs/forestcraft"
def read(path):return json.loads(path.read_text())
def idle():
    try:
        state=read(run/"eval_progress.json")
        if state["done"]!=state["total"] or (run/".eval_pending.json").exists():return False
        with (run/"eval.jsonl").open("rb") as f:
            f.seek(max(0,f.seek(0,2)-200000));last=json.loads(f.read().splitlines()[-1])
        return last["version"]==state["version"] and not read(run/"archetypes_state.json")["mastered"]
    except (OSError,ValueError,KeyError):return False
def main():
    intent=read(w/"intent.json")
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==intent["source_boot"]
    leader=psutil.Process(intent["source_pid"]);capture=read(w/"capture-process.json")["pid"]
    if (w/"held.json").exists():return
    evaluators=[p for p in leader.children() if any("spawn_main" in v for v in p.cmdline()) and
                any(any("spawn_main" in v for v in child.cmdline()) for child in p.children())]
    evaluator,=evaluators
    fd=os.pidfd_open(evaluator.pid);held=False
    try:
        deadline=time.monotonic()+1100
        while time.monotonic()<deadline and not (w/"held.json").is_file():
            if not (Path("/proc")/str(capture)/"cmdline").exists():return
            if not idle():time.sleep(.12);continue
            signal.pidfd_send_signal(fd,signal.SIGSTOP);held=True
            for _ in range(20):
                if evaluator.status()==psutil.STATUS_STOPPED:break
                time.sleep(.01)
            if not idle():
                signal.pidfd_send_signal(fd,signal.SIGCONT);held=False;continue
            row=dict(pid=evaluator.pid,version=read(run/"eval_progress.json")["version"],at=time.time())
            (w/"evaluator-at-boundary.json").write_text(json.dumps(row))
            for _ in range(450):
                if (w/"held.json").is_file():return
                if not (Path("/proc")/str(capture)/"cmdline").exists():return
                time.sleep(.25)
            return
    finally:
        if held and not (w/"held.json").exists() and leader.status()!=psutil.STATUS_STOPPED:
            signal.pidfd_send_signal(fd,signal.SIGCONT)
        os.close(fd)
if __name__=="__main__":main()
