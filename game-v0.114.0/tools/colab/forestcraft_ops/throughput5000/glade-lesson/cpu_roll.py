"""Keep each CPU collector's service, region, and actor arguments when switching its native runtime."""
import argparse
import fcntl
import subprocess
import time
from pathlib import Path

from role_stage import w, t, read, record, checks, cpu_role, m
from roll_common import credit
from donors import credit_live, credit_switch, hits


def provider(role, body, *args, **kwargs):
    pre = read(w / (role + "-preflight.json"))
    old = cpu_role(role)
    assert old["boot"] == pre["boot"]
    old["env"] = {"STS2_DLL": str(Path(pre["previous_directory"]) / "Sts2Headless.dll")}
    old["sha"] = pre["previous"]
    return credit(role, body, *args, context=dict(inc=old, newsha=pre["native"], work_prefix="native-glade-"), **kwargs)


def main(role, receipts=w, resolve=checks, transport=provider, write=record, dropin="zz-forestcraft-glade.conf", gce_routes=("direct",)):
    lock = (receipts / (role + "-switch.lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (receipts / (role + "-admission.json")).is_file():
        return
    release = resolve()
    pre = read(receipts / (role + "-preflight.json"))
    assert pre["native"] == release["native"] and pre["probe"]["second_boss"] == "AEONGLASS"
    if read(m.root / "python/runs/forestcraft_colab/archetypes_state.json")["mastered"]:
        return
    current = read(receipts / (role+"-process.json")) if (receipts / (role+"-process.json")).is_file() else None
    if current is None:
        current = credit_switch(role, transport, dropin)
        write(role + "-process", current)
    assert current["boot"] == pre["boot"] and current["native"] == pre["native"]
    cfg = cpu_role(role)
    ranks = [str(int(cfg["rank"])+i) for i in range(cfg["worlds"]//10)]
    end = time.monotonic() + 690
    while time.monotonic() < end:
        try:
            state = credit_live(role, transport)
            if (state["pid"] == current["pid"] and state["maps"] == state["count"] == cfg["worlds"]
                    and state["alive"] == len(ranks) and state["ritsu"] == pre["probe"]["ritsu"]
                    and (role != "gce" or state["route"] in gce_routes)):
                cutfile = receipts / (role + "-cut.json")
                if not cutfile.is_file():
                    n = m.native(2**31, node=m.leader)
                    write(role+"-cut", dict(version=n["version"], learner=n["pid"], time=time.time()))
                cut = read(cutfile)
                fresh = hits(ranks, cut["version"])
                if len(fresh) == len(ranks):
                    write(role+"-admission", dict(**state, boot=pre["boot"], cut=cut["version"],
                           learner=cut["learner"], ranks=fresh, config=cfg["config_sha"]))
                    print(role, state["maps"], fresh, flush=True)
                    return
        except (OSError, ValueError, TypeError, RuntimeError, subprocess.SubprocessError):
            pass
        time.sleep(6)
    raise RuntimeError("Missing native mapping or fresh optimizer rows from " + role)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["gce", "aws"])
    main(parser.parse_args().role)
