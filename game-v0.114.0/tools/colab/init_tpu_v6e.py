#!/usr/bin/env python3
"""Manage same-zone Forestcraft v6e-1 placement and deploy or verify its native collector."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from init_g4 import OPS, read


# Reuse the names of the live controllers. A startup after login and a manual
# invocation must never create two independent allocation loops.
SERVICES = {
    "forestcraft-colab-attach-interim-pair": ("attach_interim_pair.py", "attach-interim-pair.log", 75),
    "forestcraft-colab-migrate-interim-pair": ("migrate_interim_pair.py", "migrate-interim-pair.log", 30),
    "forestcraft-colab-continue-allocation": ("continue_allocation.py", "continuing-allocation.log", 90),
}
DIRECT = "forestcraft-campaign-direct.service"


def stamp(value):
    return datetime.fromtimestamp(value).astimezone().isoformat(timespec="seconds")


def install_tpu_sources():
    """Use the repository's provisioner in the same import path as the background workers."""
    source_dir = Path(__file__).resolve().with_name("tpu_v6e")
    destination = OPS / "cloud-migration"
    for name in ("paired_tpu.py", "tpu_native_probe.py"):
        source, installed = source_dir / name, destination / name
        if installed.is_symlink() and installed.resolve() == source:
            continue
        if installed.exists() and installed.read_bytes() != source.read_bytes():
            raise RuntimeError(f"Deployment source differs between {source} and {installed}")
        with tempfile.TemporaryDirectory(dir=destination) as tmp:
            link = Path(tmp) / name
            link.symlink_to(source)
            os.replace(link, installed)


def control_available(session):
    if not session:
        return False
    socket = OPS.parents[1] / (session + ".sock")
    return socket.is_socket() and subprocess.run(
        ["ssh", "-S", str(socket), "-O", "check", "-o", "ProxyCommand=false", "root@colab-runtime"],
        capture_output=True, timeout=5).returncode == 0


def install_services():
    directory = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd/user"
    wants = directory / "default.target.wants"
    wants.mkdir(parents=True, exist_ok=True)
    with (OPS / "v6e-service-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        changed = False
        for name, (script, log, delay) in SERVICES.items():
            if not (OPS / script).is_file():
                raise RuntimeError(f"Missing campaign controller {OPS / script}")
            # %h expands in the user manager even when a login shell has not run.
            root = "%h/" + OPS.relative_to(Path.home()).as_posix()
            unit = directory / (name + ".service")
            content = f"""[Unit]
Description=Forestcraft {name.removeprefix("forestcraft-colab-")}

[Service]
WorkingDirectory={root}
ExecStart=/usr/bin/python3 -B -u {root}/{script}
Restart=on-failure
RestartSec={delay}
StandardOutput=append:{root}/{log}
StandardError=inherit

[Install]
WantedBy=default.target
"""
            if not unit.exists():
                with tempfile.NamedTemporaryFile(mode="w", dir=directory) as temporary:
                    temporary.write(content)
                    temporary.flush()
                    os.link(temporary.name, unit)
                    changed = True
            if unit.read_text() != content:
                raise RuntimeError(f"Existing user service has a different configuration: {unit}")
            link = wants / unit.name
            if link.is_symlink() and link.resolve() == unit:
                continue
            link.symlink_to(unit)
            changed = True
        if changed:
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "start", DIRECT, *(n + ".service" for n in SERVICES)], check=True)


def last_request(path, name):
    request = response = None
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                row = json.loads(line)
                if row.get("name") != name:
                    continue
                if row["event"] == "request":
                    request, response = row, None
                elif row["event"] == "response" and request is not None:
                    response = row
    if request is None:
        return None
    return dict(started=stamp(request["at"]), ended=stamp(response["at"]) if response else None,
                timed_out=response.get("timed_out") if response else None,
                exit=response.get("exit") if response else None)


def status(placement):
    sessions = placement.provider.inventory(placement.LABELS)
    assignments = [placement.record(name, sessions) for name in sorted(sessions)]
    owner = read(placement.OWNER)
    learner = next((a for a in assignments if a["name"] == owner["learner_session"]
                    and placement.owned(a, "learner", owner["colab"][a["name"]])), None)
    tpu = next((a for a in assignments if a["kind"] == "V6E1"), None)
    state = read(placement.PLACEMENT) if placement.PLACEMENT.is_file() else {}
    request = last_request(OPS / "official-pair-search.jsonl", placement.TPU)
    return dict(assignments=assignments, learner=learner and learner["name"],
                g4_admin_ssh=control_available(learner["name"]) if learner else False,
                same_zone=bool(learner and tpu and placement.same_zone(learner, tpu)),
                tpu_registered=bool(tpu and owner.get("tpu_session") == tpu["name"]
                                    and placement.owned(tpu, "tpu_collector", owner["colab"][tpu["name"]])),
                last_tpu_request=request,
                next_eligible=stamp(state["next_request"]) if state.get("next_request") and not tpu
                and (not request or request["ended"]) else None,
                services={name: subprocess.run(["systemctl", "--user", "is-active", name],
                                               capture_output=True, text=True).stdout.strip()
                          for name in (*SERVICES, DIRECT)})


def local_check(attach):
    from preflight_source import incumbent

    start, release = incumbent()
    runtime = attach.paired_tpu
    revision = release.get("trajectory_revision", start["native"])
    runtime.recover.select_release(start["native"], revision)
    package = runtime.recover.tpu / runtime.recover.current["package"] / "tpu-collector.tar.gz"
    if runtime.sha(package) != runtime.recover.release["bundle"]:
        raise ValueError("The selected collector archive differs from its release")
    config = runtime.whole_run_config(dict(stage=start["stage"], bundle=start["release"], config=start["config_sha"]))
    # Compile the exact guest setup that would be sent, without making an allocation.
    runtime.setup_validation(start["native"], "preflight", revision, runtime.sha(config))
    probe = runtime.here / "tpu_native_probe.py"
    compile(probe.read_bytes(), str(probe), "exec")
    return dict(native=start["native"], trajectory_revision=revision, collector=runtime.recover.release["bundle"],
                course=start["config_sha"], guest_probe_sha256=hashlib.sha256(probe.read_bytes()).hexdigest())


def deploy_or_verify(placement, attach, *, deploy):
    snapshot = status(placement)
    if not snapshot["same_zone"]:
        return dict(state="waiting_for_same_zone", **snapshot), False
    rows = {a["name"]: a for a in snapshot["assignments"]}
    g4, tpu = rows[snapshot["learner"]], rows[placement.TPU]
    if len(rows) != 2 or (OPS / "interim-migration-active.json").exists():
        return dict(state="managed_handoff_in_progress", **snapshot), False
    if not snapshot["g4_admin_ssh"]:
        return dict(state="awaiting_g4_admin_ssh", **snapshot), False
    match = dict(mode="in-place", source=g4, g4=g4, tpu=tpu, zone=g4["zone"])
    if deploy:
        with placement.try_lock(placement.HANDOFF) as acquired:
            if not acquired:
                return dict(state="campaign_controller_busy", **snapshot), False
            scope = attach.pair_scope(match)
            scope.mkdir(mode=0o700, exist_ok=True)
            # Revalidates inventory and boot, installs XLA and the native release,
            # and adopts an existing sampler or starts exactly one rank 900.
            if not attach.stage_in_place(match, scope):
                return dict(state="course_finished"), False

    attach.physical_match(match)
    spec, start = attach.live_spec(match)
    revision = spec.get("trajectory_revision", spec["native"])
    directory = attach.paired_tpu.here / ("tpu-" + tpu["endpoint_sha"][:12] + "-" + revision[:12])
    ready, launched = directory / "paired-tpu-ready.json", directory / "sampler-started.json"
    owner = read(placement.OWNER)
    role = owner["colab"].get(tpu["name"], {})
    if not (ready.is_file() and launched.is_file() and owner["tpu_session"] == tpu["name"]):
        return dict(state="awaiting_deployment", zone=tpu["zone"]), False
    hardware, sampler = read(ready), read(launched)
    inference = hardware["native_inference"]
    if (not placement.owned(tpu, "tpu_collector", role) or
            (hardware["endpoint"], hardware["boot"], hardware["zone"], hardware["native"]) !=
            (tpu["endpoint_sha"], role["boot"], g4["zone"], start["native"]) or
            (sampler["boot"], sampler["release"], sampler["rank"], sampler["envs"]) !=
            (role["boot"], role["release"], 900, 240) or
            (hardware["accelerator"], hardware["worlds"], hardware["bundle"], hardware["config"]) !=
            ("V6E1", 240, role["release"], sampler["config_sha256"]) or
            (inference["frames"], inference["real_device"], inference["trajectory_revision"]) != (8, True, revision)):
        raise RuntimeError("Collector registration does not match the live pair")
    try:
        proof = attach.field(dict(spec=spec, start=start, hardware=hardware, sampler=sampler))
    except (AssertionError, FileNotFoundError, subprocess.TimeoutExpired) as error:
        # A newly registered collector can precede the direct connection's first
        # health record. Require a positive field check before reporting success.
        return dict(state="direct_or_ppo_unverified", zone=g4["zone"], diagnostic=type(error).__name__), False
    if not proof:
        return dict(state="awaiting_rank_900_ppo", zone=g4["zone"], sampler_pid=sampler["pid"]), False
    if owner != read(placement.OWNER):
        raise RuntimeError("The campaign owner changed during verification")
    return dict(state="verified", zone=proof["zone"], learner_version=proof["version"],
                weight_version=proof["direct"]["weight_version"], sampler_pid=sampler["pid"],
                rank=900, worlds=hardware["worlds"], recent_commits=proof["latest"],
                native_terminals=len(proof["terminal_rows"])), True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("ensure", "status", "check", "deploy", "verify"),
                        default="ensure", nargs="?")
    args = parser.parse_args()
    if not __debug__:
        parser.error("The campaign deployment checks require standard Python assertion handling")
    if args.action == "ensure":
        install_tpu_sources()
    sys.path.insert(0, str(OPS))
    import continue_allocation as placement
    import attach_interim_pair as attach

    ok = True
    if args.action == "check":
        result = local_check(attach)
    elif args.action in ("status", "ensure"):
        if args.action == "ensure":
            local_check(attach)
            install_services()
        result = status(placement)
    else:
        result, ok = deploy_or_verify(placement, attach, deploy=args.action == "deploy")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
