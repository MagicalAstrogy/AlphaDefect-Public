"""Resume the restored model from the Colab SSH root cgroup after provisioning the private bridge token."""
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

base = Path(__file__).resolve().parents[1]
run = base / "runs/forestcraft"
profile = json.loads((base / "recovery/profile.json").read_text())
if base != Path("/content/sv_rl") or Path("/proc/self/cgroup").read_text().strip() != "0::/":
    raise RuntimeError("The saved Colab configuration expects the SSH root cgroup and /content/sv_rl")
lock = (base / "forestcraft-job.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
pid_file = base / "forestcraft-job.pid"
if pid_file.exists():
    current = Path("/proc") / pid_file.read_text().strip() / "cmdline"
    if current.is_file() and any(a.endswith(b"/train_defect.py") for a in current.read_bytes().split(bytes(1))):
        raise RuntimeError("The existing learner is already running")
if not (run / "latest.pt").is_file() or json.loads((run / "archetypes_state.json").read_text())["mastered"]:
    raise RuntimeError("No unfinished checkpoint to resume")
if len(bytes.fromhex((base / ".bridge-token").read_text().strip())) != 32:
    raise ValueError("Bridge token differs from the required size")
env = os.environ.copy()
env.update(profile["env"])
probe = "import torch,xxhash;assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name()"
subprocess.run([sys.executable, "-I", "-c", probe], check=True, env=env)
tmp = pid_file.with_suffix(".next")
tmp.write_text(str(os.getpid()) + "\n")
tmp.replace(pid_file)
with (base / "learner-gpu-sampler.log").open("ab") as sampler_log:
    subprocess.Popen([sys.executable, "-u", str(base / "learner-gpu-sampler.py")], cwd=base, env=env,
                     stdin=subprocess.DEVNULL, stdout=sampler_log, stderr=sampler_log, start_new_session=True)
os.chdir(base)
os.set_inheritable(lock.fileno(), True)
with (run / "train.log").open("ab") as f:
    os.dup2(f.fileno(), 1)
    os.dup2(f.fileno(), 2)
os.execve(sys.executable, [sys.executable, *profile["argv"][1:]], env)
