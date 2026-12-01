"""Use the evaluator's ordinary PAUSE marker while its current examination reaches a checkpoint handoff."""
import fcntl
import json
import os
from pathlib import Path
import time

import psutil

def main():
    work = Path(__file__).resolve().parent
    base = Path("/content/sv_rl")
    run = base / "runs/forestcraft"
    plan = json.loads((work / "plan.json").read_bytes())
    assert Path("/proc/self/cgroup").read_text().strip() == "0::/"
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == plan["boot"]
    proc = psutil.Process(plan["source_pid"])
    assert proc.create_time() == plan["source_birth"] and plan["entry"] in proc.cmdline()
    assert proc.pid == int((base / "forestcraft-job.pid").read_text())
    evaluator = Path(plan["entry"]).parent / "sts2rl/evaluator.py"
    assert '(run_dir / "PAUSE").exists()' in evaluator.read_text()
    marker = run / "PAUSE"
    body = ("forestcraft-checkpoint-" + plan["bundle"] + "\n").encode()
    with (work / "hold-exam.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((work / name).exists() for name in ("fenced.json","started.json","gate-error.json")):
            return
        try:
            with marker.open("xb") as out:
                out.write(body)
        except FileExistsError:
            if marker.read_bytes() != body:
                return
        inode = marker.stat().st_ino
        report = dict(source_pid=proc.pid, before=json.loads((run / "eval_progress.json").read_bytes()),
                      source_version=json.loads((run / "status.json").read_bytes())["version"], at=time.time())
        journal = work / "held-next-exam.json"
        journal.write_text(json.dumps(report))
        try:
            limit = time.monotonic() + 1500
            while time.monotonic() < limit and proc.is_running():
                if any((work / n).exists() for n in ("fenced.json","started.json","gate-error.json","mastered-before-switch.json")):
                    break
                time.sleep(.5)
        finally:
            if marker.exists() and marker.stat().st_ino == inode and marker.read_bytes() == body:
                marker.unlink()
            report.update(released_at=time.time(), after=json.loads((run / "eval_progress.json").read_bytes()),
                          final_source_version=json.loads((run / "status.json").read_bytes())["version"])
            journal.write_text(json.dumps(report))

if __name__ == "__main__":
    main()
