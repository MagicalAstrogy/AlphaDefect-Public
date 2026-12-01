"""Publish the chosen real rollout configuration once the full isolated pilot is verified."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

h=Path(__file__).resolve().parent
out=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/hardware"
while not (out/"calibration.json").is_file():time.sleep(8)
from operate import invoke
data=json.loads((out/"calibration.json").read_text())
cpu,cuda,best=data["cpu_2x10"],data["cuda_2x10"],data["chosen"]
assert cpu["device"]=="cpu" and cuda["device"]=="cuda" and cpu["envs_per_actor"]==cuda["envs_per_actor"]==10
assert cpu["actors"]==cuda["actors"]==2 and cpu["weights_sha256"]==cuda["weights_sha256"]==best["weights_sha256"]
assert len(cuda["gpu_actor_pids"])>=2 and not cpu["gpu_actor_pids"] and best["gpu_peak_bytes"]<19_000_000_000
assert all(s["invalid_frames"]==0 and min(s["rows_by_rank"].values())>0 and s["elapsed"]>=240 for s in [cpu,cuda,*data["pilots"]])
while True:
    try:
        state=invoke("status")
        if state["pilot_live"]:
            time.sleep(3)
            continue
        info=invoke("collect");print("Production candidate",info,flush=True)
        break
    except (subprocess.SubprocessError,OSError) as exc:
        print(type(exc).__name__,flush=True);time.sleep(20)
os.execv(sys.executable,[sys.executable,"-u",str(h/"admission.py")])
