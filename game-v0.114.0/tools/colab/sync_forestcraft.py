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


def snapshot(stamps, latest_due, prefix_hashes=None, status_only=False, defer_best=False, *,
             archive_path=None, checkpoint_path=None):
    """Executed on the Colab VM. Keep open file descriptors across trainer renames."""
    import io

    root = Path(REMOTE)
    run = root / "runs/forestcraft"
    release = (root / ".forestcraft-release").read_text().strip()
    names = ["config.json", "status.json", "archetypes_state.json", "archetype_rotations.jsonl",
             "eval.jsonl", "eval_progress.json", "resource.jsonl", "gpu_window.jsonl", "learner_gpu.jsonl", "log.jsonl", "eval_error.txt",
             "stuck.jsonl", "standard_mastered.pt", "boss_stage_start.json", "mastered.pt"]
    focused = ["downfall_start.json", "downfall_eval_progress.json", "downfall_mastered.json"]
    focused.extend(str(f.relative_to(run)) for f in sorted((run / "downfall_assessment").glob("v*.json")))
    if (run / "downfall_mastered.json").is_file():
        focused.append("downfall_mastered.pt")
    whole_run = ["downfall_run_start.json", "downfall_run_eval_progress.json", "downfall_run_mastered.json"]
    whole_run.extend(str(f.relative_to(run)) for f in sorted((run / "downfall_run_assessment").glob("v*.json")))
    if (run / "downfall_run_mastered.json").is_file():
        whole_run.append("downfall_run_mastered.pt")
    names.extend([*focused, *whole_run, "downfall_run_training.jsonl"])
    final = (run / "mastered.pt").is_file()
    if latest_due or final:
        names.append("latest.pt")
    if not defer_best or latest_due or final:
        names.append("best/index.json")
        names.extend(str(f.relative_to(run)) for f in (run / "best").glob("*.pt"))
    files = {name: run / name for name in names}
    if checkpoint_path is not None and "latest.pt" in files:
        files["latest.pt"] = Path(checkpoint_path)
    files["scaling.json"] = root / "scaling/scaling.json"
    files["priority/switch.json"] = root / "priority/switch.json"
    files["engine_update/manifest.json"] = root / "obs-update/manifest.json"
    files["engine_update/switch.json"] = root / "obs-update/switch.json"
    files["memory_update/switch.json"] = root / "memory-update/switch.json"
    files["memory_update/reason.json"] = root / "memory-update/reason.json"
    files["replay_mix/manifest.json"] = root / "replay-mix/manifest.json"
    files["replay_mix/switch.json"] = root / "replay-mix/learner-switch.json"
    files["rewards_update/manifest.json"] = root / "reward-fix/manifest.json"
    files["rewards_update/switch.json"] = root / "reward-fix/learner-switch.json"
    ritsu = root / "ritsu-06161"
    for local, source in (("manifest.json", "manifest.json"), ("switch.json", "learner-switch.json"),
                          ("course-at-handoff.json", "course-at-handoff.json"), ("loaded-checkpoint.json", "loaded-checkpoint.json"),
                          ("ppo-ranks.jsonl", "ppo-ranks.jsonl")):
        files[f"ritsulib_0.6.16.1/{local}"] = ritsu / source
    for attempt, target in ((2, "ppo_compile"), (3, "ppo_compile_tail")):
        compile_trial = root / f"throughput5000/candidate{attempt}"
        if (compile_trial / "validation-passed").is_file() and (compile_trial / "versions.jsonl").is_file():
            files[target + "/manifest.json"] = root / f"throughput5000/optimized-v{attempt}/manifest.json"
            files[target + "/switch.json"] = compile_trial / "learner-switch.json"
            files[target + "/course-at-handoff.json"] = compile_trial / "course-at-handoff.json"
    selection = root / "throughput5000/fixed-ppo"
    if (selection / "loaded-checkpoint.json").is_file():
        receipt = json.loads((selection / "enqueued.json").read_text())
        chosen = Path(receipt["source"]).parents[3]
        if chosen in (root / "throughput5000/optimized-v2", root / "throughput5000/optimized-v3"):
            files["ppo_compile_selection/manifest.json"] = chosen / "manifest.json"
            for name in ("enqueued.json", "loaded-checkpoint.json", "course-at-handoff.json"):
                files["ppo_compile_selection/" + name] = selection / name
            files["ppo_compile_selection/switch.json"] = selection / "learner-switch.json"
    for native in (root / "throughput5000").glob("native-*"):
        if (native / "learner-switch.json").is_file():
            target = "native_updates/" + native.name
            for name in ("manifest.json", "course-at-handoff.json", "loaded-checkpoint.json", "checkpoint-file.json",
                         "ppo-ranks.jsonl", "ppo-audit.py"):
                files[f"{target}/{name}"] = native / name
            files[target + "/switch.json"] = native / "learner-switch.json"
    for point in (root / "scaling").glob("engines-*"):
        for artifact in ("input.json", "resource.jsonl", "log.jsonl", "status.json", "eval.jsonl"):
            files[f"scaling/{point.name}/{artifact}"] = point / artifact
    if status_only and not latest_due and not final:
        recent = ["status.json", "archetypes_state.json", "eval_progress.json", "eval_error.txt", *focused, *whole_run]
        files = {name: files[name] for name in recent}
    updates, offsets = {}, {}
    # Use a fixed archive name and a unique temporary file so retries bound VM storage.
    archive = Path(archive_path) if archive_path is not None else root / ".forestcraft-sync.tar.gz"
    pending_state = None
    with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as tmp:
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
                        if name.endswith(".json"):
                            # Older learners truncate live metadata in place. Capture one coherent
                            # document and keep the mirror's prior stamp until a later successful read.
                            data = f.read()
                            if len(data) != stat.st_size or os.fstat(f.fileno()).st_mtime_ns != stat.st_mtime_ns:
                                continue
                            try:
                                json.loads(data)
                            except ValueError:
                                continue
                            info = tarfile.TarInfo(name)
                            info.size = len(data)
                            tar.addfile(info, io.BytesIO(data))
                            updates[name] = stamp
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
                journal_name = ".downfall_run_eval_pending.json"
                snapshot_name = ".downfall_run_eval_snapshot.pt"
                journal_path, snapshot_path = run / journal_name, run / snapshot_name
                try:
                    with journal_path.open("rb") as journal:
                        rec = json.load(journal)
                        rounds = rec["rounds"]
                        passing = len(rounds) == 3 and all(r["eligible"] for r in rounds)
                        awaiting_master = passing and not (run / "downfall_run_mastered.json").is_file()
                        if rec.get("kind") == "downfall_run" and (latest_due or awaiting_master):
                            with snapshot_path.open("rb") as policy:
                                digest = hashlib.file_digest(policy, "sha256").hexdigest()
                                if rec["snapshot_sha256"] == digest:
                                    pending_state = True
                                    for name, f in ((snapshot_name, policy), (journal_name, journal)):
                                        stat = os.fstat(f.fileno())
                                        stamp = [stat.st_mtime_ns, stat.st_size]
                                        if stamp != stamps.get(name):
                                            info = tarfile.TarInfo(name)
                                            info.size = stat.st_size
                                            f.seek(0)
                                            tar.addfile(info, f)
                                            updates[name] = stamp
                except FileNotFoundError:
                    if latest_due and not journal_path.is_file():
                        pending_state = False
            tmp.flush()
            os.replace(tmp.name, archive)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(release=release, archive=str(archive), sha256=digest, files=updates, offsets=offsets,
                whole_run_pending=pending_state)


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


def sync_once(session, dest, force=False, control_socket=None, *, checkpoint_interval=900, log_interval=0, defer_best=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / ("." + dest.name + ".sync.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _sync_once(session, dest, force, control_socket, checkpoint_interval, log_interval, defer_best)


def preserve_replaced_log(previous, incoming, history_dir):
    """Retain the prior journal when a new runtime starts its log from a different prefix."""
    if not previous.is_file() or not previous.stat().st_size:
        return
    with previous.open("rb") as old:
        if incoming.stat().st_size >= previous.stat().st_size:
            with incoming.open("rb") as new:
                if all(chunk == new.read(len(chunk)) for chunk in iter(lambda: old.read(1 << 20), b"")):
                    return
            old.seek(0)
        digest = hashlib.file_digest(old, "sha256").hexdigest()
    history_dir.mkdir(parents=True, exist_ok=True)
    retained = history_dir / (digest + ".jsonl")
    try:
        os.link(previous, retained)
    except FileExistsError:
        if not retained.samefile(previous):
            with retained.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Historical log checksum mismatch for {previous}")


def preserve_replaced_assessment(previous, incoming, history_dir):
    """Retain the exact old score if a recovered learner reuses its version number."""
    if not previous.is_file():
        return
    saved = previous.read_bytes()
    if saved == incoming.read_bytes():
        return
    history_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(saved).hexdigest()
    retained = history_dir / f"{previous.stem}-{digest}.json"
    try:
        os.link(previous, retained)
    except FileExistsError:
        if retained.read_bytes() != saved:
            raise ValueError(f"Historical assessment checksum mismatch for {previous}")


def _sync_once(session, dest, force, control_socket, checkpoint_interval, log_interval, defer_best, transport=None):
    import inspect
    # Pass only the snapshot function to the VM; the host CLI and local paths are local.
    manifest_path = dest / ".sync.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    # Do not trust a local stamp if the user moved or truncated the corresponding file.
    stamps = {name: stamp for name, stamp in old.get("files", {}).items()
              if (dest / name).is_file() and (dest / name).stat().st_size == stamp[1]}
    now = time.time()
    latest_due = force or now - old.get("last_checkpoint", 0) >= checkpoint_interval
    if "latest.pt" in old.get("files", {}) and "latest.pt" not in stamps:
        latest_due = True
    status_only = not latest_due and now - old.get("last_logs", 0) < log_interval
    prefix_hashes = {}
    for name, stamp in stamps.items():
        if not status_only and name.endswith(".jsonl") and stamp[1] >= 1 << 20:
            with (dest / name).open("rb") as f:
                prefix_hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    code = ("import os, json, tempfile, tarfile, hashlib\nfrom pathlib import Path\n"
            + f"REMOTE={REMOTE!r}\n" + inspect.getsource(snapshot)
            + f"\nsame_release=(Path(REMOTE)/'.forestcraft-release').read_text().strip()=={old.get('release')!r}\n"
            + f"stamps={stamps!r} if same_release else {{}}\n"
            + f"result = snapshot(stamps, {latest_due!r} or not same_release, {prefix_hashes!r}, "
              f"{status_only!r} and same_release, {defer_best!r}, "
              "archive_path=archive_path, checkpoint_path=checkpoint_path)\n")
    if transport is None:
        # Multiplex command and file channels when the sampler already owns the
        # runtime's one Colab SSH session for its loopback port forward.
        ssh = (["ssh", "-S", str(control_socket), "-o", "ProxyCommand=false", "root@colab-runtime"]
               if control_socket else ["colab", "--auth=adc", "ssh", "-s", session, "--"])
        env = dict(os.environ, COLAB_CLI_REQUEST_TIMEOUT="30")
        r = subprocess.run(ssh + ["python3", "-"],
                           input="import os\nos.nice(15)\narchive_path = checkpoint_path = None\n"
                                 + code + "print(json.dumps(result))\n",
                           text=True, capture_output=True, check=True, timeout=180, env=env)
        result = json.loads(r.stdout.strip().splitlines()[-1])
    else:
        result = transport.stage(code)
    full_poll = latest_due or result["release"] != old.get("release") or "mastered.pt" in result["files"]
    log_poll = full_poll or not status_only
    if not result["files"]:
        if old and result["release"] == old.get("release") and log_poll:
            old["last_logs"] = now
            if full_poll and "latest.pt" in stamps:
                old["last_checkpoint"] = now
            tmp = dest / ".sync.tmp"
            tmp.write_text(json.dumps(old))
            os.replace(tmp, manifest_path)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        staging = Path(staging)
        temp = staging / "sync.tar.gz"
        if transport is None:
            # Stream the frozen archive over the same SSH connection as the trainer.
            with temp.open("wb") as f:
                subprocess.run(ssh + ["cat", result["archive"]], stdout=f,
                               stderr=subprocess.PIPE, check=True, timeout=900, env=env)
        else:
            transport.download(result, temp)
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
        pairs = (("downfall_mastered.json", "downfall_mastered.pt"),
                 ("downfall_run_mastered.json", "downfall_run_mastered.pt"),
                 (".downfall_run_eval_pending.json", ".downfall_run_eval_snapshot.pt"))
        for journal, model in pairs:
            if journal in ready or model in ready:
                marker = json.loads(ready.get(journal, dest / journal).read_bytes())
                with ready.get(model, dest / model).open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != marker["snapshot_sha256"]:
                        raise ValueError(f"Downfall model checksum mismatch for {journal}")
        if transport is not None:
            transport.confirm(ready)
        # A previous training run can have identically named v0 and latest weights.
        if dest.exists() and result["release"] != old.get("release"):
            dest.rename(dest.with_name(dest.name + "-before-" + str(time.time_ns())))
            old = {}
        dest.mkdir(exist_ok=True)
        for name, incoming in ready.items():
            target = dest / name
            target.parent.mkdir(exist_ok=True, parents=True)
            if name.endswith(".jsonl") and not result["offsets"].get(name):
                preserve_replaced_log(target, incoming, dest / "log_history" / Path(name).with_suffix(""))
            elif target.parent in (dest / "downfall_assessment", dest / "downfall_run_assessment"):
                preserve_replaced_assessment(target, incoming, dest / "assessment_history" / target.parent.name)
            os.replace(incoming, target)
        backed_up = "latest.pt" in result["files"] or (full_poll and "latest.pt" in stamps and "latest.pt" in old.get("files", {}))
        new = dict(release=result["release"], synced=now,
                   last_checkpoint=now if backed_up else old.get("last_checkpoint", 0),
                   last_logs=now if log_poll else old.get("last_logs", 0),
                   files=old.get("files", {}) | result["files"],
                   transfer_bytes=temp.stat().st_size, verified_prefix_bytes=sum(result["offsets"].values()))
        if result.get("whole_run_pending") is False:
            for name in pairs[-1]:
                (dest / name).unlink(missing_ok=True)
                new["files"].pop(name, None)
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
