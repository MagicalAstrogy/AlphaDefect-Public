"""Pull Forestcraft calibration results, evaluation evidence and checkpoints over Colab SSH."""
import argparse
import hashlib
import fcntl
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

REMOTE = "/content/sv_rl"
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "python/runs/forestcraft_colab"


def snapshot(stamps, latest_due, prefix_hashes=None):
    """Executed on the Colab VM. Keep open file descriptors across trainer renames."""
    root = Path(REMOTE)
    run = root / "runs/forestcraft"
    release = (root / ".forestcraft-release").read_text().strip()
    names = ["config.json", "status.json", "archetypes_state.json", "archetype_rotations.jsonl",
             "eval.jsonl", "eval_progress.json", "resource.jsonl", "gpu_window.jsonl", "learner_gpu.jsonl", "log.jsonl", "eval_error.txt",
             "stuck.jsonl", "mastered.pt", "best/index.json"]
    if latest_due or (run / "mastered.pt").is_file():
        names.append("latest.pt")
    names.extend(str(f.relative_to(run)) for f in (run / "best").glob("*.pt"))
    files = {name: run / name for name in names}
    files["scaling.json"] = root / "scaling/scaling.json"
    files["priority/switch.json"] = root / "priority/switch.json"
    files["engine_update/manifest.json"] = root / "obs-update/manifest.json"
    files["engine_update/switch.json"] = root / "obs-update/switch.json"
    files["memory_update/switch.json"] = root / "memory-update/switch.json"
    files["memory_update/reason.json"] = root / "memory-update/reason.json"
    files["replay_mix/manifest.json"] = root / "replay-mix/manifest.json"
    files["replay_mix/switch.json"] = root / "replay-mix/learner-switch.json"
    for point in (root / "scaling").glob("engines-*"):
        for artifact in ("input.json", "resource.jsonl", "log.jsonl", "status.json", "eval.jsonl"):
            files[f"scaling/{point.name}/{artifact}"] = point / artifact
    updates, offsets = {}, {}
    # Use a fixed archive name and a unique temporary file so retries bound VM storage.
    archive = root / ".forestcraft-sync.tar.gz"
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
        try:
            with tarfile.open(fileobj=tmp, mode="w:gz", compresslevel=1) as tar:
                for name, path in files.items():
                    try:
                        f = path.open("rb")
                    except FileNotFoundError:
                        continue
                    with f:
                        stat = os.fstat(f.fileno())
                        stamp = [stat.st_mtime_ns, stat.st_size]
                        if stamps.get(name) == stamp:
                            continue
                        offset = 0
                        if name in (prefix_hashes or {}) and name in stamps and 0 < stamps[name][1] < stat.st_size:
                            previous_size = stamps[name][1]
                            remaining = previous_size
                            prefix = hashlib.sha256()
                            while remaining:
                                block = f.read(min(1 << 20, remaining))
                                if not block:
                                    break
                                prefix.update(block)
                                remaining -= len(block)
                            if remaining == 0 and prefix.hexdigest() == prefix_hashes[name]:
                                offset = previous_size
                                offsets[name] = offset
                            else:
                                f.seek(0)
                        info = tarfile.TarInfo(name)
                        info.size = stat.st_size - offset
                        tar.addfile(info, f)
                        updates[name] = stamp
            tmp.flush()
            os.replace(tmp.name, archive)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(release=release, archive=str(archive), sha256=digest, files=updates, offsets=offsets)


def join_log(existing, suffix, offset, prefix_hash):
    """Build a new inode so existing readers and hard-linked recovery checkpoints remain consistent."""
    joined = suffix.with_suffix(".joined")
    prefix = hashlib.sha256()
    with existing.open("rb") as old, joined.open("wb") as new:
        if os.fstat(old.fileno()).st_size != offset:
            raise ValueError(f"Local log length changed during sync: {existing.name}")
        while block := old.read(1 << 20):
            prefix.update(block)
            new.write(block)
        if prefix.hexdigest() != prefix_hash:
            raise ValueError(f"Local log prefix changed during sync: {existing.name}")
        with suffix.open("rb") as tail:
            shutil.copyfileobj(tail, new, length=1 << 20)
    return joined


def sync_once(session, dest, force=False, control_socket=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / ("." + dest.name + ".sync.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _sync_once(session, dest, force, control_socket)


def _sync_once(session, dest, force, control_socket):
    import inspect
    # Pass only the snapshot function to the VM; the host CLI and local paths are local.
    manifest_path = dest / ".sync.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    # Do not trust a local stamp if the user moved or truncated the corresponding file.
    stamps = {name: stamp for name, stamp in old.get("files", {}).items()
              if (dest / name).is_file() and (dest / name).stat().st_size == stamp[1]}
    prefix_hashes = {}
    for name, stamp in stamps.items():
        if name.endswith(".jsonl") and "/" not in name and stamp[1] >= 1 << 20:
            with (dest / name).open("rb") as f:
                prefix_hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    now = time.time()
    latest_due = force or now - old.get("last_checkpoint", 0) > 900
    code = ("import os, json, tempfile, tarfile, hashlib\nfrom pathlib import Path\nos.nice(15)\n"
            + f"REMOTE={REMOTE!r}\n" + inspect.getsource(snapshot)
            + f"\nstamps={stamps!r} if (Path(REMOTE)/'.forestcraft-release').read_text().strip()=={old.get('release')!r} else {{}}\n"
            + f"print(json.dumps(snapshot(stamps, {latest_due!r}, {prefix_hashes!r})))\n")
    # Multiplex command and file channels when the sampler already owns the
    # runtime's one Colab SSH session for its loopback port forward.
    ssh = (["ssh", "-S", str(control_socket), "-o", "ProxyCommand=false", "root@colab-runtime"]
           if control_socket else ["colab", "--auth=adc", "ssh", "-s", session, "--"])
    env = dict(os.environ, COLAB_CLI_REQUEST_TIMEOUT="30")
    r = subprocess.run(ssh + ["python3", "-"], input=code, text=True,
                       capture_output=True, check=True, timeout=180, env=env)
    result = json.loads(r.stdout.strip().splitlines()[-1])
    if not result["files"]:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        staging = Path(staging)
        temp = staging / "sync.tar.gz"
        # A full checkpoint can exceed the Jupyter Contents API payload limit.
        # Stream the already frozen archive over the same SSH connection as the trainer.
        with temp.open("wb") as f:
            subprocess.run(ssh + ["cat", result["archive"]], stdout=f,
                           stderr=subprocess.PIPE, check=True, timeout=900, env=env)
        with temp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != result["sha256"]:
                raise ValueError("Colab download checksum mismatch")
        with tarfile.open(temp) as tar:
            tar.extractall(staging, filter="data")
        ready = {}
        for name, stamp in result["files"].items():
            incoming = staging / name
            offset = result["offsets"].get(name, 0)
            if incoming.stat().st_size != stamp[1] - offset:
                raise ValueError(f"Incomplete file {name}")
            if offset:
                incoming = join_log(dest / name, incoming, offset, prefix_hashes[name])
            if incoming.stat().st_size != stamp[1]:
                raise ValueError(f"Incomplete reconstructed file {name}")
            ready[name] = incoming
        # A previous training run can have identically named v0 and latest weights.
        if dest.exists() and result["release"] != old.get("release"):
            dest.rename(dest.with_name(dest.name + "-before-" + str(time.time_ns())))
            old = {}
        dest.mkdir(exist_ok=True)
        for name, incoming in ready.items():
            (dest / name).parent.mkdir(exist_ok=True, parents=True)
            os.replace(incoming, dest / name)
        new = dict(release=result["release"], synced=now,
                   last_checkpoint=now if "latest.pt" in result["files"] else old.get("last_checkpoint", 0),
                   files=old.get("files", {}) | result["files"],
                   transfer_bytes=temp.stat().st_size, verified_prefix_bytes=sum(result["offsets"].values()))
        tmp = dest / ".sync.tmp"
        tmp.write_text(json.dumps(new))
        os.replace(tmp, manifest_path)
    print(time.strftime("%F %T"), "updated", ", ".join(result["files"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="sv-elf")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force-checkpoint", action="store_true")
    parser.add_argument("--control-socket", type=Path)
    args = parser.parse_args()
    sync_once(args.session, args.out, args.force_checkpoint, args.control_socket)
