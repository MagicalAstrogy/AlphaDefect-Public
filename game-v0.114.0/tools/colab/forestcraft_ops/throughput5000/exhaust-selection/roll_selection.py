"""Activate the tested simulator on the matched cluster after measuring its unchanged direct route."""
import os
import fcntl
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here = Path(__file__).resolve().parent
t = here.parent
zone = t / "tpu-zone-replacement"


def rollout(directory=here, *, stage=None, resolve=None, write=None, pair=None,
            work_prefix="native-exhaust-selection-", dropin="zzzzzzzz-forestcraft-exhaust-selection.conf",
            measure=True, prior_gce_routes=None):
    from stage_selection import stage as default_stage, releases, arrow
    from package_selection import read, record, run, parent
    stage = stage or default_stage
    resolve = resolve or releases
    write = write or record
    import roll_cut as handoff

    m = arrow.prev.m
    course = run / "archetypes_state.json"
    if read(course)["mastered"]:
        return
    spec = resolve()
    match = pair or read(zone / "matching-zones.json")
    owner = read(m.c / "campaign-ownership.json")
    assert owner["colab"][m.name]["boot"] == match["tpu_boot"]
    assert owner["colab"][m.leader]["boot"] == match["g4_boot"]
    anchor = directory / "g4-origin.json"
    old = read(anchor) if anchor.is_file() else m.current_learner()
    assert old["release"] == spec["parent"] and old["cap"] == spec["next_cap"]
    if not anchor.is_file():
        write("g4-origin", old)
    if not (directory / "g4-started.json").exists():
        stage("g4")
    for role in ("gce", "aws"):
        stage(role)
        if read(course)["mastered"]:
            return
        def transport(node, body, *args, **kwargs):
            cfg = arrow.cpu_role(node)
            check = read(directory / (node + "-preflight.json"))
            assert cfg["boot"] == check["boot"] and check["native"] == spec["native"]
            cfg.update(env={"STS2_DLL": str(Path(check["previous_directory"]) / "Sts2Headless.dll")},
                       sha=check["previous"])
            return arrow.prev.credit(node, body, *args, context=dict(inc=cfg, newsha=spec["native"],
                                     work_prefix=work_prefix), **kwargs)
        permitted = prior_gce_routes() if role == "gce" and prior_gce_routes else ("direct",)
        arrow.prev.cpu_roll.main(role, receipts=directory, resolve=resolve, transport=transport, write=write,
                                 dropin=dropin, gce_routes=permitted)
    direct = read(m.c / "active-direct-state.json")
    assert (direct["g4_boot"], direct["tpu_boot"]) == (match["g4_boot"], match["tpu_boot"])
    if read(course)["mastered"]:
        return
    roll = arrow.prev.tpu_roll
    roll.direct = Path(direct["directory"])
    roll.manage(directory, read(directory/"tpu-release.json"), lambda: stage("tpu"), write)
    if read(course)["mastered"]:
        return
    handoff.here = directory
    handoff.record = write
    handoff.origin = handoff.previous.old = old
    handoff.spec = handoff.previous.spec = spec
    handoff.pred = read(parent / "g4-release.json")
    if (directory / "g4-started.json").is_file():
        new = read(directory / "g4-started.json")
    else:
        assert m.current_learner()["pid"] == old["pid"]
        if not (directory / "g4-plan.json").is_file():
            handoff.prepare({})
        new = handoff.activate()
    handoff.verify(new)
    if not measure:
        return
    sys.path.insert(0, str(t / "checkpoint-io"))
    import field
    field.main(directory, write, board_limit_bytes=19_000_000_000)


if __name__ == "__main__":
    with (here/"roll.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = PROJECT_ROOT / "python/runs/forestcraft_colab/archetypes_state.json"
        while not (zone / "same-zone-direct-measured.json").is_file():
            if json.loads(status.read_bytes())["mastered"]:
                sys.exit(0)
            time.sleep(20)
        rollout()
