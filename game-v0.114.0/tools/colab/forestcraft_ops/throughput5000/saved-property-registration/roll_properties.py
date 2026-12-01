"""Roll both tested native fixes through the current four hosts and preserve the single training lineage."""
import fcntl
import json
import sys
import time
from pathlib import Path
from package_properties import here, t, run, root, read, record, x, suite, install_public, y

zone = t/"tpu-zone-replacement"


def prior_gce_routes():
    # The predecessor used the configured fallback after Colab retired its former G4.
    # Identify the actual route using installs from the previous native process.
    before=read(here/"gce-preflight.json")
    evidence=here/"gce-source-route.json"
    if not evidence.is_file():
        samples=[]
        history=run/"collectors/gce-europe-west4/history.jsonl"
        with history.open("rb") as handle:
            for line in handle:
                if not line.endswith(b"\n"):
                    continue
                info=json.loads(line)
                status=info.get("status") or {}
                if (info.get("pid")==before["source_pid"] and info.get("live") and info["observed_at"]<=before["at"]
                        and status.get("alive")==3 and status.get("connected") and status.get("weight_route") in ("direct","relay")
                        and all(isinstance(status.get(k),int) for k in ("version","weight_port","sent"))):
                    samples.append(dict(at=info["observed_at"],version=status["version"],sent=status["sent"],
                                        route=status["weight_route"],port=status["weight_port"]))
        latest=samples[-1]
        earlier=next(row for row in reversed(samples[:-1]) if row["route"]==latest["route"] and row["port"]==latest["port"]
                     and row["version"]<latest["version"] and row["sent"]<latest["sent"])
        record("gce-source-route",dict(boot=before["boot"],source_pid=before["source_pid"],before_version=latest["version"],
                                      observations=[earlier,latest],route=latest["route"],port=latest["port"]))
    known=read(evidence)
    assert known["boot"]==before["boot"] and known["source_pid"]==before["source_pid"] and known["route"] in ("direct","relay")
    return tuple(dict.fromkeys(("direct",known["route"])))


def main():
    with (here/"roll.lock").open("a") as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def finished():
            return read(run/"archetypes_state.json")["mastered"]
        while not (all((here/(r+"-suite.json")).is_file() for r in ("g4","tpu")) and
                   (y/"cohort-verified.json").is_file()):
            if finished():
                return
            time.sleep(10)
        if not (here/"public-suite.json").is_file():
            install_public()
        # If the provider has already supplied a matching GPU, let its existing
        # handoff and measurement finish before selecting the learner to update.
        with (zone/"runtime-handoff.lock").open("a") as fence:
            while True:
                fcntl.flock(fence, fcntl.LOCK_EX)
                if (here/"roll-claim.json").exists() or not (zone/"matched-g4.json").exists() or (zone/"same-zone-direct-measured.json").exists():
                    break
                fcntl.flock(fence, fcntl.LOCK_UN)
                if finished():
                    return
                time.sleep(15)
            if finished():
                return
            from stage_properties import stage, selection
            from roll_selection import rollout
            m = selection.arrow.prev.m
            binding = read(m.c/"active-direct-state.json")
            registered = read(m.c/"campaign-ownership.json")
            assert (binding["source"], binding["collector"]) == (m.leader, m.name)
            for role, name in (("g4",m.leader),("tpu",m.name)):
                assert registered["colab"][name]["boot"] == binding[role+"_boot"]
            grant = read(Path(binding["directory"])/"authorization.json")
            assert grant["source_endpoint_sha256"] == registered["colab"][m.leader]["endpoint_sha"]
            assert grant["collector_endpoint_sha256"] == registered["colab"][m.name]["endpoint_sha"]
            if not (here/"roll-claim.json").exists():
                parent = read(here/"g4-release.json")["parent"]
                learned = m.current_learner()
                assert learned["release"] == parent and learned["boot"] == binding["g4_boot"]
                record("roll-claim", dict(learner=learned, tpu_boot=binding["tpu_boot"], route=binding["directory"], at=time.time()))
            else:
                origin=read(here/"roll-claim.json")
                assert origin["learner"]["boot"]==binding["g4_boot"] and origin["tpu_boot"]==binding["tpu_boot"]
            resolve = lambda: selection.releases(here)
            rollout(here, stage=stage, resolve=resolve, write=record, pair=binding, measure=False,
                    work_prefix="native-saved-property-", dropin="zzzzzzzzz-forestcraft-saved-property.conf",
                    prior_gce_routes=prior_gce_routes)
        if finished():
            return
        sys.path.insert(0,str(t/"checkpoint-io"))
        import field
        field.main(here,record,board_limit_bytes=19_000_000_000)


if __name__ == "__main__":
    main()
