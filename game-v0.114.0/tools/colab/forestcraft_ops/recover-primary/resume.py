"""Resume the restored model from the Colab SSH root cgroup after provisioning the private bridge token."""
import fcntl
import json
import os
import shutil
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
if profile.get("reserved_physical_cores") and not shutil.which("numactl"):
    subprocess.run(["apt-get","-o","Acquire::Retries=2","-y","--no-install-recommends","install","numactl"],
                   env=dict(env,DEBIAN_FRONTEND="noninteractive"),check=True,timeout=120)
probe = "import sys,torch,xxhash;assert torch.cuda.is_available() and sys.argv[1] in torch.cuda.get_device_name()"
subprocess.run([sys.executable, "-I", "-c", probe, profile.get("gpu_model","L4")], check=True, env=env)
if profile.get("audit_directory"):
    restored=json.loads((base/"recovery/restored.json").read_text())["generation"]
    audit=base/profile["audit_directory"]
    assert audit.is_dir() and (audit/"ppo-audit.py").is_file()
    existing=json.loads((audit/"learner-switch.json").read_text())
    existing.update(version=restored["version"],sha256=restored["checkpoint_sha256"],cold_restore=True)
    tmp=audit/"learner-switch.next"
    tmp.write_text(json.dumps(existing))
    os.replace(tmp,audit/"learner-switch.json")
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
args=[sys.executable,*profile["argv"][1:]]
if profile.get("reserved_physical_cores"):
    entry=next(Path(p) for p in args if p.endswith("/train_defect.py"))
    args=[sys.executable,"-I",str(entry.parent/"sts2rl/affinity.py"),"--reserve-cores",
          str(profile["reserved_physical_cores"]),"--",*args]
os.execve(sys.executable,args,env)
