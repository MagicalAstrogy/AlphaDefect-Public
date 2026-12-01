"""Run the measured T4 collector with the canonical native release and current weights."""
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

b = Path("/content/sv_rl")
candidate = b / "candidate"
stage = Path(__file__).resolve().parent
plan = json.loads((stage / "production-intent.json").read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == plan["boot"]
assert (b / ".forestcraft-campaign-id").read_text().strip() == plan["campaign"]
assert Path("/proc/self/cgroup").read_text().strip() == "0::/"
with (stage / "serve.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    p = json.loads((candidate / "pilot-start.json").read_text())
    if psutil.pid_exists(p["pid"]):
        proc = psutil.Process(p["pid"])
        assert proc.status() == psutil.STATUS_ZOMBIE or not any(s.endswith("calibrate-collector.py") for s in proc.cmdline())
    probe_source = candidate / "candidate-job.py"
    assert sha(probe_source) == plan["probe_source_hash"]
    spec = importlib.util.spec_from_file_location("forest_hardware", probe_source)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    receipt = helper.read(stage / "staged.json")
    assert receipt["bundle"] == plan["bundle"] and receipt["verified_files"] == 757
    release = Path(receipt["root"])
    game = helper.runtime(release)
    binary = game / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    assert sha(binary) == plan["native"]
    proof = helper.probe(release, candidate / "rundown/Rundown.dll")
    assert proof["frames"] == 13 and proof["obs_format"] == 30
    import torch
    assert torch.cuda.get_device_name() == "Tesla T4"
    assert torch.tensor(2, device="cuda").mul(3).item() == 6
    config_path = candidate / "train-config.json"
    cfg = helper.read(config_path)
    assert sha(config_path) == plan["config_sha"]
    assert cfg["full_card_pool"] and cfg["nostalgic_cards"] and cfg["rolling_archetypes"]
    choice = helper.read(candidate / "pilot/calibration.json")["chosen"]
    assert choice["device"] == "cuda" and choice["actors"] == 2 and choice["invalid_frames"] == 0
    assert choice["gpu_peak_bytes"] < 19_000_000_000 and choice["envs_per_actor"] == plan["envs"]
    proof.update(native=plan["native"], bundle=plan["bundle"],rank0=plan["rank0"],envs=plan["envs"],
                 config=plan["config_sha"], time=time.time(), pid=os.getpid())
    helper.save(stage / "production-preflight.json", proof)
    entry = game / "tools/remote/remote_actors.py"
    args = [sys.executable, "-I", "-u", str(entry), "--config", str(config_path), "--run-dir", str(b / "runs/collector"),
            "--host", "127.0.0.1", "--port", "47321", "--token-file", str(b / ".bridge-token"),
            "--weight-deltas", "--rank0", str(plan["rank0"]), "--actors", "2", "--envs", str(plan["envs"]),
            "--actor-threads", "2", "--device", "cuda"]
    os.execv(sys.executable, args)
