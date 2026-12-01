"""Resume existing seed ledgers after the native build and full learner cold restore release local RAM."""
import os
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
t=here.parent
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
reports=run/"performance_5000/learning-diagnostics"
jobs={
    "confirmation":("single-student-confirmation","g4-replacement/confirm_student.py"),
    "expanded":("single-student-expanded","g4-replacement/expanded_student.py"),
    "temperature":("current-temperature","forest-training-mix/current_temperature.py"),
}


def main(name):
    target,source=jobs[name]
    if (reports/target/"result.json").is_file():
        return
    while not (here/"g4-cold-restore.json").is_file():
        if json.loads((run/"archetypes_state.json").read_bytes())["mastered"]:
            return
        time.sleep(20)
    recovery=t/"forest-training-mix/current-ppo-temperature/matched-restart.json"
    priority=reports/"current-ppo-temperature"
    while name!="temperature" and recovery.is_file() and not any((priority/f).is_file() for f in ("both-training.json","behavior-outcome.json","result.json")):
        if json.loads((run/"archetypes_state.json").read_bytes())["mastered"]:
            return
        time.sleep(25)
    # All three native assessments can continue directly from their completed seed rows.
    # The other two entry points take this lock internally, after any local training fit.
    if name=="temperature":
        with (t/"boss-confirmation/native-study-slot.lock").open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            subprocess.run([sys.executable,"-u",str(t/source)],check=True)
    else:
        subprocess.run([sys.executable,"-u",str(t/source)],check=True)


if __name__=="__main__":
    main(sys.argv[1])
