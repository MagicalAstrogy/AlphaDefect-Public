"""Select the Forestcraft TPU's data path from its registered campaign role."""
import json
from pathlib import Path


def workstation_data_allowed(cache):
    path=Path(cache)/"traffic-policy.json"
    return not path.is_file() or json.loads(path.read_bytes()).get("workstation_training_data",True)


def direct_data_only(cache, name):
    cache = Path(cache)
    policy_file = cache / "campaign-direct-policy.json"
    if not policy_file.exists():
        return False
    policy = json.loads(policy_file.read_bytes())
    owner = json.loads((cache / "campaign-ownership.json").read_bytes())
    return (policy["campaign"] == owner["tag"] and policy["mode"] == "direct"
            and owner.get("tpu_session") == name)


def direct_has_slot(cache, name):
    cache = Path(cache)
    state_file = cache / "active-direct-state.json"
    if not state_file.exists():
        return False
    state = json.loads(state_file.read_bytes())
    return state["collector"] == name and (Path(state["directory"]) / "active.json").is_file()


def collector_is_warm(registered_at, status, now):
    """Return whether the registered actor has already produced trajectories in this process."""
    version = status.get("version")
    return bool((status.get("started") or 0) >= registered_at and isinstance(version, int) and version >= 0
                and status.get("alive") and (status.get("sent") or 0) > 0
                and now - (status.get("time") or 0) < 100)


def direct_collector_sample(cache, name, now):
    """Read the active pair's collector observation without taking the provider's SSH slot."""
    cache = Path(cache)
    binding = json.loads((cache / "active-direct-state.json").read_bytes())
    owner = json.loads((cache / "campaign-ownership.json").read_bytes())
    if binding["collector"] != name or owner.get("tpu_session") != name:
        return None
    registered = owner["colab"][name]
    directory = Path(binding["directory"])
    active = json.loads((directory / "active.json").read_bytes())
    health = json.loads((directory / "health.json").read_bytes())
    device = health["device"]
    if (binding["tpu_boot"] != registered["boot"] or binding["collector_digest"] != registered["endpoint_sha"]
            or device["boot"] != registered["boot"] or device["role"] != name
            or health["pair"] != active["pair"] or (directory / "assignment-ended.json").exists()
            or not 0 <= now - health["at"] <= 120 or "registered_at" not in device):
        return None
    started = device["registered_at"]
    status = device["status"]
    if (status.get("started") or 0) < started or not 0 <= device["at"] - (status.get("time") or 0) <= 120:
        status = {}
    shape = dict(device["actual_shape"])
    measured = device.get("measured") or {}
    resources = dict(device.get("resources") or {})
    if (measured.get("pid") == device["pid"] and measured.get("boot") == device["boot"]
            and started <= measured["time"] <= device["at"] <= measured["time"] + 120):
        shape["live_engines"] = measured["envs"]
        resources.update(cpu_util=measured["cpu"], available_gib=measured["available_gib"],
                         telemetry_time=measured["time"])
        for field in ("tpu_duty_percent", "tpu_used_bytes", "tpu_total_bytes"):
            if field in measured:
                resources[field] = measured[field]
    return dict(pid=device["pid"], entrypoint=device["entrypoint"], actual_shape=shape, live=True,
                status=status, resources=resources, preflight=None, revision=device["bundle"],
                observed_at=device["at"], boot=device["boot"], data_path="direct",
                read_method=device["read_method"], pair=health["pair"])
