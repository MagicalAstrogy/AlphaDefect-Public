#!/usr/bin/env python3
"""Repair the current Forestcraft G4 and verify real local PPO input after a Colab refresh.

FORESTCRAFT_PROJECT_ROOT selects the game project containing python/train_defect.py.
FORESTCRAFT_CACHE_DIR selects the campaign state directory under a nonstandard installation.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

CACHE_HOME = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser()
CACHE = Path(
    os.environ.get("FORESTCRAFT_CACHE_DIR") or CACHE_HOME / "forestcraft-colab-v30"
).expanduser().resolve()
OPS = CACHE / "throughput5000/tpu-recovery-20261130"
LOCK = OPS.parent / "tpu-zone-replacement/runtime-handoff.lock"
GUEST = Path(__file__).with_name("g4_runtime.py")
MARK = "FORESTCRAFT_G4_RESULT "


def read(path):
    return json.loads(path.read_bytes())


def notebook_once(session, source, timeout):
    cli = shutil.which("colab") or str(Path.home() / ".local/bin/colab")
    env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="0")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py") as cell:
        cell.write(f"exec(compile({source!r}, '<forestcraft-g4-init>', 'exec'), {{'__name__': '__main__'}})")
        cell.flush()
        command = [cli, "--auth=adc", "exec", "-s", session, "--timeout", str(timeout), "--file", cell.name]
        output = subprocess.run(command, env=env, text=True, capture_output=True, timeout=timeout + 55)
    records = [line[len(MARK):] for line in output.stdout.splitlines() if line.startswith(MARK)]
    if output.returncode or len(records) != 1:
        lines = (output.stdout + "\n" + output.stderr).splitlines()
        raise RuntimeError("Colab returned no completed check. " + "\n".join(lines[-4:])[-900:])
    return json.loads(records[0])


def notebook(session, source, timeout):
    for attempt in range(3):
        try:
            return notebook_once(session, source, timeout)
        except (subprocess.TimeoutExpired, RuntimeError) as error:
            transient = isinstance(error, subprocess.TimeoutExpired) or any(message in str(error).lower()
                for message in ("websocket", "socket is already closed", "timed out", "connection reset", "502", "503"))
            if not transient or attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def restore_if_needed():
    """Called under the campaign handoff lock, for existing provider assignments only."""
    import continue_allocation as placement
    import interim_assignment_loss as loss
    import resume_interim_g4 as interim
    import resume_pair as pair
    from preflight_source import incumbent, save

    sessions = placement.provider.inventory(placement.LABELS)
    owner = read(placement.OWNER)
    old_name = owner["learner_session"]
    old_role = owner["colab"][old_name]
    if any(path.is_file() for path in loss.MIGRATIONS) and old_name not in sessions:
        raise RuntimeError("A G4 migration is already in progress")
    manual = OPS / "g4-init-cold-restore.json"
    if loss.PENDING.exists():
        if not sessions:
            raise RuntimeError("The replacement G4 has not been assigned yet")
        loss.tick(sessions, {})
        return
    if not manual.exists() and old_name in sessions:
        active = placement.record(old_name, sessions)
        if placement.owned(active, "learner", old_role):
            return
    if not manual.exists() and sessions == placement.provider.INVENTORY_LABELS:
        start, release = incumbent()
        newest = loss.newest_source(start, release)
        pair.begin(interim.g4.ordinary_inputs(Path(newest["directory"])))
        return
    if sessions != {placement.G4: "G4"}:
        raise RuntimeError("Waiting for the campaign controller to register the replacement learner")
    row = placement.record(placement.G4, sessions)
    if manual.exists():
        recovery = read(manual)
        if row != recovery["replacement"]:
            raise RuntimeError("The replacement changed during the cold restore")
    else:
        # A refresh can replace the endpoint between two inventory polls. Recheck the
        # singleton before adopting it, even if we never observed an empty inventory.
        placement.pin([row], sessions)
        if any(role["endpoint_sha"] == row["endpoint_sha"] for role in owner["colab"].values()):
            raise RuntimeError("The assigned G4 is still registered to another role")
        start, release = incumbent()
        if (start["boot"], start["release"]) != (old_role["boot"], old_role["release"]):
            raise RuntimeError("The source generation changed")
        previous = dict(name=old_name, pid=start["pid"], **{k:old_role[k] for k in
                        ("boot", "release", "zone", "endpoint_sha")})
        recovery = dict(ownership=owner, previous=previous, replacement=row, confirmed_at=time.time(),
                        source=loss.newest_source(start, release))
        save(manual, recovery)

    def pinned():
        placement.pin([row], sessions)
        return row

    saved = recovery["source"]
    source = interim.g4.ordinary_inputs(Path(saved["directory"]))
    if (source[0]["checkpoint_sha256"] != saved["checkpoint"] or
            interim.g4.sha(Path(saved["directory"]) / "restore-kit/index.json") != saved["index_sha"]):
        raise RuntimeError("The ordinary recovery checkpoint changed")
    print(f"Restoring checkpoint v{saved['version']} at {saved['steps']} steps", flush=True)
    receipt = interim.begin(source, pin=pinned, loss=recovery)
    if receipt["assignment"] != row or receipt["start"]["sha"] != saved["checkpoint"]:
        raise RuntimeError("The replacement learner loaded another checkpoint")
    save(placement.RESUMED, receipt)
    manual.replace(Path(receipt["scope"]) / "init-cold-restore.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-compile", action="store_true",
                        help="Require measured Inductor execution in the deployed learner")
    parser.add_argument("--timeout", type=int, default=600, help="Maximum seconds to wait for new local PPO rows")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    # Controllers imported from the cache and their child processes need the checkout location.
    project = Path(os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[2])
    os.environ["FORESTCRAFT_PROJECT_ROOT"] = str(project.expanduser().resolve())
    sys.path.insert(0, str(OPS))
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        restore_if_needed()
        owner = read(CACHE / "campaign-ownership.json")
        name = owner["learner_session"]
        role = owner["colab"][name]
        sys.path.insert(0, str(OPS.parent / "finite-continuation"))
        from package_limit import incumbent
        pin, _ = incumbent()
        if role["role"] != "learner" or (role["release"], role["boot"]) != (pin["release"], pin["boot"]):
            raise RuntimeError("The local learner registration is changing")
        from g4_runtime import register_alias
        alias_stage = register_alias(OPS.parent, CACHE / pin["stage"])
        parameters = (pin["boot"], owner["tag"], pin["release"])
        source = GUEST.read_text() + f"""
base = Path('/content/sv_rl')
result = configure(base, *{parameters!r})
status = read(base / 'runs/forestcraft/status.json')
result['start_version'] = status['version']
result['pid'] = status['pid']
print({MARK!r} + json.dumps(result))
"""
        result = notebook(name, source, 185)
        if result["dotnet_alias"] != f"throughput5000/{alias_stage}/release/dotnet":
            raise RuntimeError("The guest launcher differs from the migration index")
        if result["pid"] != pin["pid"]:
            raise RuntimeError("The learner PID changed before verification")
        print(json.dumps(result), flush=True)
    code = GUEST.read_text() + f"""
result = healthy(Path('/content/sv_rl'), {parameters!r}, {result['pid']}, {result['start_version']})
print({MARK!r} + json.dumps(result))
"""
    end = time.monotonic() + args.timeout
    proof = {}
    while time.monotonic() < end:
        proof = notebook(name, code, 45)
        if proof["healthy"]:
            if (args.require_compile or proof["learner_compile_requested"]) and proof["ppo_forward_backend"] != "inductor":
                raise SystemExit("Local simulation is healthy. The live PPO forward backend is "
                                 + proof["ppo_forward_backend"])
            print(json.dumps(proof), flush=True)
            return
        time.sleep(min(12, max(0, end-time.monotonic())))
    raise SystemExit(f"No new verified PPO contributions from all eight local actors within {args.timeout}s: {proof}")


if __name__ == "__main__":
    main()
