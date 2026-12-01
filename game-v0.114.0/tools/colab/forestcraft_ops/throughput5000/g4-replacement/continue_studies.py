"""Finish the interrupted probability confirmation and the matched native PPO experiment one at a time."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
t=here.parent
m=t/"forest-training-mix"
out=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/learning-diagnostics"
# Allow the student its local slot. Its entire full-game exam and fit are reproducible from durable files.
while not (here/"local-student-exam-result.json").exists():
    if subprocess.run(["systemctl","--user","is-active","--quiet","forestcraft-replacement-local-student"]).returncode:
        break
    time.sleep(45)
if not (out/"probability-confirmation/result.json").exists():
    with (m/"local-study-memory.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run([sys.executable,"-u",str(m/"probability_confirm.py")],check=True)
# The current-checkpoint matched branch and this historical branch share one local learner slot.
# Resume this older candidate once the newer train comparisons have weights for their seed exams.
current=out/"current-ppo-temperature"
while (current/"design.json").exists() and not any((current/n).exists() for n in ("both-training.json","behavior-outcome.json","result.json")):
    if (not (m/"current-ppo-temperature/matched-restart.json").exists()
            and subprocess.run(["systemctl","--user","is-active","--quiet","forestcraft-current-ppo-temperature"]).returncode):
        break
    time.sleep(35)
if not (out/"macro-policy-trial/result.json").exists():
    area=m/"onpolicy-rate/macrotemp"
    history=area/"train/log.jsonl"
    if history.exists() and not (area/"short-training.json").exists() and not (m/"onpolicy-rate/macrotemp-interrupted-12193").exists():
        rows=[json.loads(l) for l in history.open()]
        # The original comparator has a single planned reseed at 12198. Preserve the interrupted branch
        # and restart from 12184, so its unplanned interruption cannot be mistaken for that comparator.
        if rows and rows[-1]["version"]==12193:
            os.rename(area,m/"onpolicy-rate/macrotemp-interrupted-12193")
    subprocess.run([sys.executable,"-u",str(m/"macro_policy_trial.py"),"schedule"],check=True)
