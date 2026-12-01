"""Keep the registered Forestcraft G4 learner and TPU collector directly connected across assignments."""
import fcntl
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import time

from guest import c, unit
from locate import ident, list_now, read, run, save, t

policy_file = c / "campaign-direct-policy.json"
owner_file = c / "campaign-ownership.json"
binding_file = c / "active-direct-state.json"
services = ("forestcraft-zone-direct-watch", "forestcraft-zone-direct")


def registered(owner, policy):
    if policy["mode"] != "direct" or owner["tag"] != policy["campaign"]:
        raise ValueError("This route requires the enabled Forestcraft campaign")
    source, peer = (owner[k] for k in ("learner_session", "tpu_session"))
    if source == peer or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", n) for n in (source, peer)):
        raise ValueError("The two campaign roles need distinct Colab session names")
    rows = [owner["colab"][n] for n in (source, peer)]
    if rows[1].get("role") != "tpu_collector" or rows[1].get("rank") != 900:
        raise ValueError("The campaign has not admitted its TPU sampling rank")
    if not all(re.fullmatch(r"[a-f0-9]{64}", row["endpoint_sha"]) and row["boot"] for row in rows):
        raise ValueError("Both assignments need a physical identity")
    return dict(source=source, collector=peer, g4_boot=rows[0]["boot"], tpu_boot=rows[1]["boot"],
                source_digest=rows[0]["endpoint_sha"], collector_digest=rows[1]["endpoint_sha"])


def ensure_units(path):
    script = t / "tpu-direct-serving/serving.py"
    for service, args, log in zip(services, (["watch"], []), ("watch.log", "driver.log")):
        unit(service, [sys.executable, "-u", str(script), *args], path / log,
             extra=("--setenv=FORESTCRAFT_DIRECT_ASSIGNMENT_STATE=" + str(path),))


def drain(active):
    path = Path(active["directory"]).resolve()
    if path.parent != t.resolve():
        raise ValueError("Direct session is outside the campaign directory")
    marker = path / "maintenance"
    if not marker.exists():
        try:
            with marker.open("x") as stream:
                stream.write("campaign-role-change\n")
        except FileExistsError:
            pass
    if (path / "active.json").is_file():
        return False
    # Only these two services belong to this routing controller. The original managed
    # control connection survives while the successor negotiates its own SSH session.
    for service in reversed(services):
        subprocess.run(["systemctl", "--user", "stop", service], capture_output=True, timeout=30)
    return True


def reconcile():
    policy = read(policy_file)
    pair = registered(read(owner_file), policy)
    path = t / ("direct-pair-" + pair["source_digest"][:16] + "-" + pair["collector_digest"][:16])
    existing_grant = path / "authorization.json"
    if existing_grant.is_file():
        bound = read(existing_grant)
        identity = (pair["source"], pair["collector"], pair["g4_boot"], pair["tpu_boot"])
        if identity != (bound["source"], bound["collector"], bound["source_boot"], bound["collector_boot"]):
            # A provider can restart a VM behind the same endpoint.
            generation = hashlib.sha256("/".join(identity).encode()).hexdigest()[:16]
            path = path.with_name(path.name + "-" + generation)
    active = read(binding_file) if binding_file.is_file() else {}
    same = active.get("directory") == str(path) and all(active.get(k) == v for k, v in pair.items())
    ended = path / "assignment-ended.json"
    if same:
        # A rollout places the pair in maintenance briefly and releases it after the slot returns.
        if not ended.is_file():
            ensure_units(path)
            return
        if (path / "maintenance").exists() or (path / "active.json").exists():
            return
    names = list_now()
    if pair["source"] not in names or pair["collector"] not in names:
        return
    src, dst = ident(pair["source"],require_region=False), ident(pair["collector"],require_region=False)
    if (src["kind"], dst["kind"], src["endpoint_sha"], dst["endpoint_sha"]) != (
            "G4", "V6E1", pair["source_digest"], pair["collector_digest"]):
        return
    if active and not same and not drain(active):
        return
    if registered(read(owner_file), read(policy_file)) != pair:
        return
    path.mkdir(mode=0o700, exist_ok=True)
    grant = dict(source=pair["source"], source_boot=pair["g4_boot"], source_endpoint_sha256=pair["source_digest"],
                 collector=pair["collector"], collector_boot=pair["tpu_boot"], collector_endpoint_sha256=pair["collector_digest"],
                 authorized_at=policy["authorized_at"], authorization_reference=policy["authorization_reference"],
                 ends="individual connection ends on physical role replacement or completion of this training",
                 credential_destination="registered G4 connector process memory", controlled_fallback_drill=False,
                 purpose="Direct Forestcraft actor weights, sampling trajectories and course state", regions=[src["region"], dst["region"]])
    grant_file = path / "authorization.json"
    if grant_file.is_file() and read(grant_file) != grant:
        raise ValueError("An existing direct session has a different physical assignment")
    save(grant_file, grant)
    if ended.exists():
        ended.rename(path / ("ended-" + str(time.time_ns()) + ".json"))
    marker = path / "maintenance"
    if marker.exists() and marker.read_text().strip() == "campaign-role-change":
        marker.unlink()
    save(binding_file, dict(pair, directory=str(path), at=time.time()))
    ensure_units(path)


def main():
    with (c / "campaign-direct.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not read(run / "archetypes_state.json")["mastered"]:
            try:
                reconcile()
            except (KeyError, ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                print(time.time(), "Direct route reconciliation:", type(exc).__name__, flush=True)
            time.sleep(12)


def install():
    from shutil import which
    interpreter = which("python3")
    source = Path(__file__).resolve()
    path = Path.home() / ".config/systemd/user/forestcraft-campaign-direct.service"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = f"""[Unit]
Description=Maintain the Forestcraft G4 and TPU direct connection
After=network-online.target
ConditionPathExists={policy_file}
ConditionPathExists=!{run / 'mastered.pt'}

[Service]
ExecStart={interpreter} -u {source}
Restart=on-failure
RestartSec=8s
StandardOutput=append:{c / 'campaign-direct.log'}
StandardError=inherit

[Install]
WantedBy=default.target
"""
    if path.is_file() and path.read_text() != body:
        raise ValueError("A different persistent unit already owns this service name")
    if not path.is_file():
        path.write_text(body)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", path.name], check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["install"]:
        install()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Expected no arguments or install")
