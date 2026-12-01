"""Follow G4 availability with one outstanding named assignment and no impact on the active fleet."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from provision import assign,d,name,out,read,root,save
lock=(d/"opportunity.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
history=out/"requests.jsonl"
while not (d/"released.json").is_file():
    if (d/"allocation.json").is_file():break
    course=read(root/"python/runs/forestcraft_colab/archetypes_state.json")
    if course["mastered"]:break
    standard=[json.loads(s) for s in history.open() if s.endswith("\n") and not json.loads(s).get("high_mem")] if history.is_file() else []
    if standard:
        last=standard[-1];why=last.get("response");status=why.get("http") if isinstance(why,dict) else None
        if status in (400,401,403) or isinstance(why,dict) and "upgrade" in why.get("classes",[]):
            save(out/"availability-requires-review.json",dict(time=time.time(),last=last));break
        retry=why.get("retry_after_s") if isinstance(why,dict) else None
        interval=max(retry or 0,900 if len(standard)<4 else 1500)
        remaining=last["at"]+interval-time.time()
        if remaining>0:
            time.sleep(min(45,remaining));continue
    try:
        value=assign(False)
        if value["allocated"]:break
    except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print("Rechecking the same account assignment state",type(exc).__name__,flush=True);time.sleep(45)
