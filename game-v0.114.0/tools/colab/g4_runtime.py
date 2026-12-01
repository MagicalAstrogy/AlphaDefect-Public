"""Prepare the campaign's .NET launcher and test a real Forestcraft game on the assigned G4."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

# Both aliases and their file-hashes.json travel with the existing direct migration protocol.
# The original release stays addressable so in-flight processes can finish normally.
WRAPPER = '''#!/usr/bin/python3 -I
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent / "runtime"
if Path("/proc/self/cgroup").read_text().strip() == "0::/../../jupyter-children":
    limits = [int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                       if line.startswith("MemTotal:"))) * 1024]
    for directory in (Path("/sys/fs/cgroup"), Path("/var/colab/cgroup/jupyter-children")):
        for name in ("memory.max", "memory.high"):
            value = (directory / name).read_text().strip()
            if value != "max":
                limits.append(int(value))
    physical = min(limits)
    if physical <= 0:
        sys.exit("Cannot determine the G4 memory budget for CoreCLR")
    os.environ["DOTNET_GCTotalPhysicalMemory"] = format(physical, "x")
os.environ["DOTNET_ROOT"] = str(root)
os.execv(str(root / "dotnet"), [str(root / "dotnet"), *sys.argv[1:]])
'''

SMOKE = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from sts2env import Sts2Env
from sts2rl.config import TrainConfig
from sts2rl.downfall import native_run_route, whole_run_request

cfg = TrainConfig.from_args(["--config", sys.argv[2]])
with Sts2Env(engine="csharp", log=sys.stderr) as sim:
    for i in range(3):
        req = whole_run_request("FORESTCRAFT-G4-INIT-" + str(i))
        req.pop("mode")
        obs = sim.reset_run(**req, route_summary=cfg.route_summary, **cfg.cut_flags(evaluating=True))
        if obs.act != 0 or not native_run_route((obs.extra or {}).get("shadowverse_boss_route")):
            raise RuntimeError("Unexpected native boss route")
        for n in range(5):
            if obs.header[0] != 30 or obs.stuck or obs.num_actions <= 0:
                raise RuntimeError("Invalid native observation")
            if n < 4:
                obs = sim.step(0)
print("G4_NATIVE_OK")
'''


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_members(directory, members):
    for name, (sha, mode) in members.items():
        path = directory / name
        if (not path.is_file() or path.is_symlink() or
                path.stat().st_mode & 0o111 != mode & 0o111 or digest(path) != sha):
            raise ValueError(f"Runtime member differs from its manifest: {name}")


def native_smoke(base, profile, executable):
    stage = base / profile["audit_directory"]
    env = dict(os.environ)
    env.update(profile["env"], STS2_DOTNET=str(executable))
    with tempfile.TemporaryDirectory(prefix="g4-native-") as tmp:
        env["STS2_USER_DIR"] = tmp
        cmd = [profile["argv"][0], "-I", "-c", SMOKE, str(stage / "release/game-v0.114.0/python"),
               str(base / "memory-update/train-config.json")]
        check = subprocess.run(cmd, cwd=base, env=env, capture_output=True, text=True, timeout=150)
    if check.returncode or "G4_NATIVE_OK" not in check.stdout.splitlines():
        raise RuntimeError("Native engine failed its reset/step check: " + check.stderr[-900:])


def prepare_alias(base, stage):
    members = {p: item for p, item in read(stage / "file-hashes.json").items() if p.startswith("dotnet/")}
    if "dotnet/dotnet" not in members or any(".." in Path(p).parts for p in members):
        raise ValueError("Incomplete .NET runtime manifest")
    files = dict(members)
    files.update({"dotnet/runtime/" + p.removeprefix("dotnet/"): item for p, item in members.items()})
    files["dotnet/dotnet"] = [hashlib.sha256(WRAPPER.encode()).hexdigest(), 0o755]
    manifest = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    parent = base / "throughput5000"
    target = parent / ("native-" + hashlib.sha256(manifest).hexdigest()[:12])
    if not target.exists():
        verify_members(stage / "release", members)
        with tempfile.TemporaryDirectory(dir=parent, prefix=".g4-dotnet-") as tmp:
            build = Path(tmp) / "image"
            release = build / "release"
            for name in files:
                dest = release / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if name == "dotnet/dotnet":
                    dest.write_text(WRAPPER)
                    dest.chmod(0o755)
                else:
                    original = name.replace("dotnet/runtime/", "dotnet/", 1)
                    os.link(stage / "release" / original, dest)
            (build / "file-hashes.json").write_bytes(manifest)
            os.rename(build, target)
    if (target / "file-hashes.json").read_bytes() != manifest:
        raise ValueError("Conflicting .NET launcher generation")
    verify_members(target / "release", files)
    return target / "release/dotnet"


def configure(base, expected_boot, expected_tag, expected_release):
    def identity():
        if (Path("/proc/sys/kernel/random/boot_id").read_text().strip() != expected_boot or
                (base / ".forestcraft-campaign-id").read_text().strip() != expected_tag or
                (base / ".forestcraft-obs-revision").read_text().strip() != expected_release):
            raise RuntimeError("The assigned learner changed during initialization")
    identity()
    with (base / "recovery/g4-runtime.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        profile = read(base / "recovery/profile.json")
        directory = profile["audit_directory"]
        if not re.fullmatch(r"throughput5000/native-[0-9a-f]{12}", directory):
            raise ValueError("Unexpected active runtime")
        stage = base / directory
        cfgfile = base / "memory-update/train-config.json"
        if (read(stage / "manifest.json")["bundle"] != expected_release or profile["tag"] != expected_tag
                or digest(cfgfile) != profile["config_sha256"]):
            raise ValueError("The active profile, release and training configuration disagree")
        alias = base / "dotnet"
        if profile["env"]["STS2_DOTNET"] != str(alias / "dotnet") or not alias.is_symlink():
            raise ValueError("The learner does not use the managed .NET alias")
        previous = os.readlink(alias)
        if not re.fullmatch(r"throughput5000/native-[0-9a-f]{12}/release/dotnet", previous):
            raise ValueError("Unexpected existing .NET alias")
        target = prepare_alias(base, stage)
        native_smoke(base, profile, target / "dotnet")
        identity()
        if os.readlink(alias) != previous or read(base / "recovery/profile.json") != profile:
            raise RuntimeError("The active profile or alias changed during the native check")
        relative = str(target.relative_to(base))
        if previous != relative:
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                link = Path(tmp) / "dotnet"
                link.symlink_to(relative)
                os.replace(link, alias)
        return dict(boot=expected_boot, release=expected_release, dotnet_alias=relative,
                    previous_alias=previous, resets=3, steps=12, learner_compile=read(cfgfile)["learner_compile"])


def healthy(base, identity, pid, first):
    boot, tag, release = identity
    profile = read(base / "recovery/profile.json")
    stage = base / profile["audit_directory"]
    proc = Path("/proc", str(pid))
    if (Path("/proc/sys/kernel/random/boot_id").read_text().strip() != boot or
            (base / ".forestcraft-campaign-id").read_text().strip() != tag or
            read(stage / "manifest.json")["bundle"] != release or not proc.is_dir() or
            int((base / "forestcraft-job.pid").read_text()) != pid):
        raise RuntimeError("Learner changed before PPO verification")
    status = read(base / "runs/forestcraft/status.json")
    ranks = set()
    total = commits = 0
    with (stage / "ppo-ranks.jsonl").open("rb") as f:
        end = f.seek(0, 2)
        if end > 2**20:
            f.seek(end - 2**20)
            f.readline()
        else:
            f.seek(0)
        for line in f:
            if not line.endswith(b"\n"):
                continue
            row = json.loads(line)
            if not first < row["version"] <= status["version"] or row["nan_skipped"] or not row["epochs"]:
                continue
            for rank, source in row["ranks"].items():
                if int(rank) in range(8) and source["used"] > 0 and source["min_policy"] >= first:
                    ranks.add(int(rank))
                    total += source["used"]
            commits += 1
    return dict(healthy=status["pid"] == pid and len(ranks) == 8 and commits >= 2,
                version=status["version"], sps=status["sps"], local_ranks=sorted(ranks),
                local_rows=total, commits=commits)
