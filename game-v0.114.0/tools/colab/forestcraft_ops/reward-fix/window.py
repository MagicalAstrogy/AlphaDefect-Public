"""Measure a fixed post-warm-up window of committed updates after the native handoff."""
import json
import subprocess
import time
from pathlib import Path

from stage import c, reports, root, remote, save

first = 1005
log = root / "python/runs/forestcraft_colab/log.jsonl"
while True:
    state = json.loads(remote("sv-elf", (c / "reward-fix/read-primary.py").read_text(), timeout=30))
    if not state["live"] or state["error"]:
        raise RuntimeError(f"Learner state requires inspection: {state}")
    start = None
    end = None
    with log.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                continue
            row = json.loads(line)
            if row["version"] == first - 1:
                start = row["time"]
            elif start is not None and row["time"] >= start + 600:
                end = row["version"]
                break
    if end is not None:
        data = json.loads(subprocess.check_output(["python3", str(c / "capacity.py"), str(first), str(end)], text=True))
        data["fresh_received_by_rank"] = data.pop("used_by_rank")
        assert len(data["fresh_received_by_rank"]) == 13 and all(data["fresh_received_by_rank"].values())
        data["native_release"] = json.loads((reports / "manifest.json").read_text())["bundle"]
        data["learner_pid"] = state["pid"]
        save(reports / "throughput.json", data)
        print(data["start_version"], data["end_version"], data["elapsed_s"], data["steps_per_second"],
              data["mean_gpu"], data["gpu_peak_gib"], flush=True)
        break
    print("Live", state["pid"], state["version"], state["steps"], "waiting for 600 seconds of completed updates", flush=True)
    time.sleep(40)
