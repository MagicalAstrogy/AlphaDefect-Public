"""Capture the live course before the first new assessment and the running evaluator's four engines."""
import json
import subprocess
import time

from audit import check
from stage import remote,reports,save

status = r"""
import hashlib,json,os,time
from pathlib import Path
b=Path('/content/sv_rl');w=b/'ritsu-06161';run=b/'runs/forestcraft';pf=b/'forestcraft-job.pid'
pid=int(pf.read_text())
a=Path('/proc')/str(pid)/'cmdline'
args=a.read_bytes().split(bytes(1)) if a.exists() else []
new=any(x.endswith(b'/ritsu-06161/release/game-v0.114.0/python/train_defect.py') for x in args)
live=any(x.endswith((b'/train_defect.py',b'/forestcraft-job.sh')) for x in args)
sw=w/'learner-switch.json';checkpoint=w/'loaded-checkpoint.json'
out=dict(pid=pid,live=live,new=new,loaded=checkpoint.is_file(),version=json.loads((run/'status.json').read_text())['version'])
if new and sw.exists() and checkpoint.exists():
    s=json.loads(sw.read_text());old=json.loads((w/'course-at-handoff.json').read_text())
    raw=(run/'archetypes_state.json').read_bytes();now=json.loads(raw)
    out.update(boundary=s['version'],course_equal=now==old,course_sha256=hashlib.sha256(raw).hexdigest(),expected_course_sha256=s['curriculum_sha256'],
               course=now,eval=json.loads((run/'eval_progress.json').read_text()),resume=json.loads(checkpoint.read_text()))
print(json.dumps(out))
"""
deadline=time.monotonic()+2200
while time.monotonic()<deadline:
    try:
        state=json.loads(remote("sv-elf",status,timeout=30))
        if not state["live"]:
            raise RuntimeError("Learner supervisor exited")
        if state.get("loaded") and state.get("new") and "resume" in state:
            if not (reports/"resumed-course.json").exists():
                assert state["course_equal"] and state["course_sha256"]==state["expected_course_sha256"]
                save(reports/"resumed-course.json",state)
            e=state["eval"]
            if e["version"]>=state["boundary"] and e["done"]<e["total"]:
                try:
                    node,record=check("sv-elf",True,True)
                except RuntimeError as exc:
                    print("Evaluator engines are starting:",str(exc).splitlines()[-1][:130],flush=True)
                else:
                    save(reports/"runtime-eval.json",{node:record})
                    print("Verified active evaluator",record["eval_progress"]["version"],
                          [e["pid"] for e in record["engines"] if e["role"]=="evaluator"],flush=True)
                    break
        print("Live primary",state["pid"],state["version"],state["new"],state["loaded"],flush=True)
    except (OSError,subprocess.SubprocessError,ValueError) as exc:
        print("Control observation retry",type(exc).__name__,flush=True)
    time.sleep(10)
else:
    raise RuntimeError("Evaluator still needs a live module audit")
