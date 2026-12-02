"""Prepare the campaign's .NET launcher and test a real Forestcraft game on the assigned G4."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

# Both aliases and their file-hashes.json travel with the existing direct migration protocol.
# The original release stays addressable so in-flight processes can finish normally.
GC_SETUP = '''if Path("/proc/self/cgroup").read_text().strip() == "0::/../../jupyter-children":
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
'''

WRAPPER = '''#!/usr/bin/python3 -I
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent / "runtime"
''' + GC_SETUP + '''os.environ["DOTNET_ROOT"] = str(root)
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
    # The recovery worker also embeds this function in a standalone guest script.
    import signal

    stage = base / profile["audit_directory"]
    env = dict(os.environ)
    env.update(profile["env"], STS2_DOTNET=str(executable))
    with tempfile.TemporaryDirectory(prefix="g4-native-") as tmp:
        env["STS2_USER_DIR"] = tmp
        cmd = [profile["argv"][0], "-I", "-c", SMOKE, str(stage / "release/game-v0.114.0/python"),
               str(base / "memory-update/train-config.json")]
        with subprocess.Popen(cmd, cwd=base, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, start_new_session=True) as process:
            try:
                stdout, stderr = process.communicate(timeout=150)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate()
                raise
    if process.returncode or "G4_NATIVE_OK" not in stdout.splitlines():
        raise RuntimeError("Native engine failed its reset/step check: " + stderr[-900:])


GAME_PREFIX = "game-v0.114.0/game/v0.114.0/"
MOD_PREFIX = GAME_PREFIX + "mods/STS2-RitsuLib/"
RITSU_ARCHIVE_SHA = "de977c33094410baf4f8d89322425fa0fe4f382e350a213bc8a39878b90ad065"
PRIOR_RITSU_RUNTIME = "4ea213c4eb6c77966ec784a6b6c02d2e34d720f7f6ebc5cb6264b9013a529ac2"


def ritsu_archive(stage):
    cache = stage.parent / "ritsu-dev-fb707e2a"
    cache.mkdir(exist_ok=True)
    path = cache / "official.variant-pack.zip"
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            download = Path(tmp) / "variant.zip"
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "90",
                            "-H", "Accept: application/octet-stream",
                            "https://api.github.com/repos/BAKAOLC/STS2-RitsuLib/releases/assets/801927655",
                            "-o", str(download)], check=True)
            if digest(download) != RITSU_ARCHIVE_SHA:
                raise ValueError("Official RitsuLib archive failed SHA-256 verification")
            os.replace(download, path)
    if digest(path) != RITSU_ARCHIVE_SHA:
        raise ValueError("Cached RitsuLib archive differs from the official dev build")
    return path


def launcher_index(stage):
    index = read(stage / "file-hashes.json")
    members = {p: item for p, item in index.items() if p.startswith("dotnet/")}
    if "dotnet/dotnet" not in members or any(".." in Path(p).parts for p in members):
        raise ValueError("Incomplete .NET runtime manifest")
    files = dict(members)
    files.update({"dotnet/runtime/" + p.removeprefix("dotnet/"): item for p, item in members.items()})
    wrapper = WRAPPER
    ritsu = index.get(MOD_PREFIX + "compat/0.114.0/STS2-RitsuLib.Runtime.dll")
    if ritsu is not None and ritsu[0] == PRIOR_RITSU_RUNTIME:
        # Carry the game directory with the launcher so migration can reproduce every file.
        for name, item in index.items():
            if name.startswith(GAME_PREFIX) and not name.startswith(MOD_PREFIX):
                files["dotnet/game-data/" + name.removeprefix(GAME_PREFIX)] = item
        with zipfile.ZipFile(ritsu_archive(stage)) as archive:
            for name in archive.namelist():
                if not name.endswith("/"):
                    files["dotnet/game-data/mods/STS2-RitsuLib/" + name] = [hashlib.sha256(archive.read(name)).hexdigest(), 0o644]
        source_game = "/" + stage.name + "/release/" + GAME_PREFIX.rstrip("/")
        code = f"""if os.environ.get("STS2_GAME_DIR", "").endswith({source_game!r}):
    os.environ["STS2_GAME_DIR"] = str(root.parent / "game-data")
    # RitsuLib enumerates the temp directory on startup to discover legacy files.
    if os.environ.get("TMPDIR", "/tmp") == "/tmp":
        temp = root.parents[2] / "engine-tmp"
        temp.mkdir(mode=0o700, exist_ok=True)
        os.environ["TMPDIR"] = str(temp)
"""
        wrapper = WRAPPER.replace('os.environ["DOTNET_ROOT"]', code + 'os.environ["DOTNET_ROOT"]')
    files["dotnet/dotnet"] = [hashlib.sha256(wrapper.encode()).hexdigest(), 0o755]
    manifest = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return members, files, manifest, wrapper


def register_alias(throughput, stage):
    """Store the launcher index where the existing cloud migration planner looks it up."""
    _, _, manifest, _ = launcher_index(stage)
    bundle = hashlib.sha256(manifest).hexdigest()
    target = throughput / ("native-" + bundle[:12])
    descriptor = dict(bundle=bundle, kind="dotnet-launcher", digest_type="sha256-file-manifest")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=throughput, prefix=".g4-index-") as tmp:
            build = Path(tmp) / "index"
            build.mkdir()
            (build / "file-hashes.json").write_bytes(manifest)
            (build / "manifest.json").write_text(json.dumps(descriptor) + "\n")
            os.rename(build, target)
    if (target / "file-hashes.json").read_bytes() != manifest or read(target / "manifest.json") != descriptor:
        raise ValueError("Conflicting local .NET launcher index")
    return target.name


def prepare_alias(base, stage):
    members, files, manifest, wrapper = launcher_index(stage)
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
                    dest.write_text(wrapper)
                    dest.chmod(0o755)
                elif name.startswith("dotnet/game-data/mods/STS2-RitsuLib/"):
                    # These members are extracted together below.
                    continue
                elif name.startswith("dotnet/game-data/"):
                    os.link(stage / "release" / (GAME_PREFIX + name.removeprefix("dotnet/game-data/")), dest)
                else:
                    original = name.replace("dotnet/runtime/", "dotnet/", 1)
                    os.link(stage / "release" / original, dest)
            mod = release / "dotnet/game-data/mods/STS2-RitsuLib"
            if mod.is_dir():
                with zipfile.ZipFile(ritsu_archive(stage)) as archive:
                    archive.extractall(mod)
            verify_members(release, files)
            (build / "file-hashes.json").write_bytes(manifest)
            os.rename(build, target)
    if (target / "file-hashes.json").read_bytes() != manifest:
        raise ValueError("Conflicting .NET launcher generation")
    verify_members(target / "release", files)
    return target / "release/dotnet"


def recycle_stalled(base, stage, learner, identity):
    """Wake the actor's existing EOF/respawn path for engines hung before game startup."""
    procfs = Path("/proc")
    dll = stage / "release/game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    trainer = stage / "release/game-v0.114.0/python/train_defect.py"
    if os.fsencode(trainer) not in (procfs / str(learner) / "cmdline").read_bytes().split(b"\0"):
        raise ValueError("Unexpected learner command")
    uptime = float((procfs / "uptime").read_text().split()[0])
    hz = os.sysconf("SC_CLK_TCK")
    waiting = []
    try:
        for proc in procfs.glob("[0-9]*"):
            try:
                if (proc / "comm").read_text().strip() != "dotnet":
                    continue
                fd = os.pidfd_open(int(proc.name))
                try:
                    fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
                    parent = (procfs / fields[1] / "stat").read_text().rsplit(")", 1)[1].split()
                    if (fields[0] != "S" or int(parent[1]) != learner or uptime - int(fields[19])/hz < 120
                            or (proc / "cgroup").read_text().strip() != "0::/../../jupyter-children"
                            or (proc / "cmdline").read_bytes().split(b"\0")[1:3] != [os.fsencode(dll), b"serve"]
                            or b"DOTNET_GCTotalPhysicalMemory=" in (proc / "environ").read_bytes()):
                        continue
                    maps = (proc / "maps").read_bytes().lower()
                    if b"libcoreclr.so" not in maps or b"sts2.dll" in maps or b"shadowversebydmod.dll" in maps:
                        continue
                    waiting.append((fd, proc, fields[11:13]))
                    fd = None
                finally:
                    if fd is not None:
                        os.close(fd)
            except (FileNotFoundError, ProcessLookupError):
                continue
        if not waiting:
            return 0
        time.sleep(2)
        identity()
        signals = []
        for fd, proc, ticks in waiting:
            try:
                fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
                if fields[0] == "S" and fields[11:13] == ticks:
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                    signals.append(fd)
            except (FileNotFoundError, ProcessLookupError):
                continue
        if signals:
            time.sleep(8)
            for fd in signals:
                try:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        return len(signals)
    finally:
        for fd, _, _ in waiting:
            os.close(fd)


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
        pid = int((base / "forestcraft-job.pid").read_text())
        recycled = recycle_stalled(base, stage, pid, identity)
        return dict(recycled_before_game=recycled, boot=expected_boot, release=expected_release, dotnet_alias=relative,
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
            previous_total = total
            for rank, source in row["ranks"].items():
                if (int(rank) in range(8) and source["used"] > 0 and
                        first <= source["min_policy"] <= source["max_policy"] < row["version"]):
                    ranks.add(int(rank))
                    total += source["used"]
            commits += total > previous_total
    cfg = read(base / "memory-update/train-config.json")
    backend = status.get("ppo_forward_backend", "unverified" if cfg["learner_compile"] else "eager")
    if backend == "inductor" and not status.get("inductor_graph_calls", 0):
        backend = "unverified"
    return dict(healthy=status["pid"] == pid and len(ranks) == 8 and commits >= 2,
                ppo_forward_backend=backend, learner_compile_requested=cfg["learner_compile"],
                version=status["version"], sps=status["sps"], local_ranks=sorted(ranks),
                local_rows=total, commits=commits)
