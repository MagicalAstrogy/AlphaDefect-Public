"""Collect and validate the isolated trainer experiment, then release this temporary assignment."""
import json
import subprocess
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent
from probe import out,status,release
alloc=json.loads((d/"allocation.json").read_text());deadline=alloc["at"]+3600
while time.time()<deadline and not (out/"enqueued.json").is_file():time.sleep(8)
while time.time()<deadline:
    if not (out/"enqueued.json").is_file():break
    if (out/"matched-training-hardware.json").is_file():
        try:
            receipt=release("Matched fixed-data PPO measurement received and validated")
            print("RELEASED",receipt["session"],flush=True);break
        except (OSError,subprocess.SubprocessError,RuntimeError) as exc:
            print("Reconciling release",type(exc).__name__,flush=True);time.sleep(15);continue
    try:v=status()
    except (OSError,subprocess.SubprocessError,RuntimeError) as exc:
        print("Trainer transport",type(exc).__name__,flush=True);time.sleep(20);continue
    print("live",v["live"],"runtime",v["runtime"]["device"] if v["runtime"] else None,"bytes",v["log_bytes"],"done",bool(v["result"]),flush=True)
    if v["result"]:
        continue
    if not v["live"]:
        print("Hardware benchmark stopped before its receipt",flush=True)
        break
    time.sleep(25)
else:
    print("Benchmark time allowance reached",flush=True)
    release("One-hour isolated hardware-test window elapsed")
