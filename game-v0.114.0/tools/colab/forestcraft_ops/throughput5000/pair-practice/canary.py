"""Run the paired-boss practice on the already allocated TPU for one bounded interval."""
import os
import fcntl
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

from stage_trial import here, t, run, candidate, base, stage, check_prior, cleanup, read, record, save, arrow
from quality_trial import designs, pin

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

roll = arrow.prev.tpu_roll
m = arrow.prev.m
source = t / "arrow-release"
ret = here / "return"
ret.mkdir(exist_ok=True)


def return_receipt(name, data):
    save(ret/(name+".json"), data)
    record("return-"+name, data)


def sources():
    subprocess.run([sys.executable, str(t/"tpu-v6e1/update-accepted-modules.py")], check=True, timeout=180)


def capture(arm,minimum):
    for _ in range(3):
        q=pin(arm,minimum)
        if q:return q
        if m.current_learner()["release"]!=read(source/"g4-release.json")["bundle"]:
            raise RuntimeError("The canonical learner generation changed during the comparison")
        subprocess.run([sys.executable,str(m.root/"tools/colab/sync_forestcraft.py"),"--session",m.leader,
                        "--out",str(run),"--force-checkpoint","--control-socket",str(m.c/(m.leader+".sock"))],check=True,timeout=260)
        subprocess.run([TRAINING_PYTHON,str(m.c/"freeze-recovery.py")],check=True,timeout=190)
        time.sleep(4)
    q=pin(arm,minimum)
    if q is None:raise RuntimeError("The mirrored checkpoint has not yet reached the requested update")
    return q


def revert_unadmitted():
    actual=roll.current()
    assert actual["boot"]==read(t/"tpu-v6e1/host.json")["boot"]
    if actual["release"]==candidate["bundle"] and actual["entry"]:
        original=read(here/"tpu-incumbent.json")
        assert original["actual"]["release"]==original["profile"]["release_field"]==base["bundle"]
        assert actual["config_sha"]==candidate["config_sha"] and candidate["runtime_stage"] in Path(actual["entry"]).parts
        cut=m.native(2**31,node=m.leader)["version"]
        assert roll.adaptive.wait_empty(actual["pid"],actual["entry"])["old_session_empty"]
        process=roll.pipeline.activate(original["actual"]["shape"],base["package"])
        proof=roll.pipeline.live_proof(process["pid"],cut,650)
        assert proof["native_sha"]==base["native"] and proof["first_ppo"]["ranks"]["900"][0]>0
        record("tpu-recovered-source",process)
        record("unadmitted-return",proof)
        m.record("active-collector",original["profile"])
        owner=m.read(m.c/"campaign-ownership.json")
        registration=owner["colab"][m.name]
        assert registration["rank"]==900 and registration["release"] in (candidate["bundle"],base["bundle"])
        registration["release"]=base["bundle"]
        m.save(m.c/"campaign-ownership.json",owner)
        actual=roll.current()
    assert actual["release"]==base["bundle"] and actual["entry"] and actual["config_sha"]==base["config_sha"]
    cleanup()


def gate():
    required = ["tpu-admission", "g4-admission", "g4-first-eval", "g4-cold-restore", "field-window-3"]
    while not all((source/(name+".json")).exists() for name in required):
        if read(run/"archetypes_state.json")["mastered"]:
            return False
        time.sleep(20)
    course = read(run/"archetypes_state.json")
    if course["epoch"] != 0 or course["mastered"]:
        record("cancelled", dict(reason="The training curriculum advanced before the trial", at=time.time()))
        return False
    owner = read(source/"g4-started.json")
    assert m.current_learner()["pid"] == owner["pid"] == read(source/"g4-admission.json")["pid"]
    assert read(t/"tpu-v6e1/active-collector.json")["release_field"] == base["bundle"]
    assert read(source/"tpu-admission.json")["boot"] == read(t/"tpu-v6e1/host.json")["boot"]
    assert read(source/"g4-cold-restore.json")["archive"] == owner["release"]
    windows = [read(source/f"field-window-{k}.json") for k in range(1,4)]
    assert all(q["used"] > 0 and q["seconds"] >= 600 and not q["skipped"] for q in windows)
    assert windows[-1]["range"][1] > owner["version"]
    designs()
    v = read(run/"status.json")["version"]
    checkpoint = capture("before", max(owner["version"]+5, v-32))
    if read(run/"archetypes_state.json")["epoch"] != 0:
        record("cancelled", dict(reason="The curriculum advanced before the comparison checkpoint", at=time.time()))
        return False
    from provision import live_rates
    funding = live_rates()
    assert funding["count"]==2 and 0 < 2*funding["rate"] < funding["balance"]
    live = m.native(2**31, node=m.leader)
    assert live["pid"] == owner["pid"] and live["version"] >= checkpoint["version"]
    assert owner["cap"] - read(run/"status.json")["total_steps"] > 1200 * 17000
    record("start-plan", dict(learner=owner["pid"], release=owner["release"], boot=owner["boot"], baseline_version=live["version"],
                              baseline_windows=[q["valid_sps"] for q in windows], checkpoint=checkpoint, funding=funding,
                              max_updates=1200, max_seconds=7200, at=time.time()))
    return True


def endpoint():
    admit = read(here/"tpu-admission.json")
    plan = read(here/"start-plan.json")
    first = admit["first_ppo"]["version"]
    launched = read(here/"tpu-process.json")
    deadline = launched.get("at", launched.get("time")) + plan["max_seconds"]
    while True:
        state = read(run/"status.json")
        course = read(run/"archetypes_state.json")
        reason = None
        if state["pid"] != plan["learner"] or course["epoch"] != 0 or course["mastered"]:
            reason = "training generation or focus changed"
        elif state["version"] >= first + plan["max_updates"]:
            reason = "planned PPO updates completed"
        elif time.time() >= deadline:
            reason = "fixed wall-clock limit"
        if reason:
            record("endpoint", dict(reason=reason, first_ppo=first, version=state["version"], steps=state["total_steps"],
                                    learner=state["pid"], requested_updates=plan["max_updates"], at=time.time()))
            return
        time.sleep(12)


def main():
    with (here/"canary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (here/"tpu-admission.json").is_file():
            if not (here/"start-plan.json").is_file() and not gate():
                return
            roll.manage(here, candidate, stage, record, on_failure=revert_unadmitted)
        if not (here/"endpoint.json").is_file():
            endpoint()
        if read(run/"archetypes_state.json")["mastered"]:
            return
        with ThreadPoolExecutor(max_workers=1) as executor:
            checkpoint=executor.submit(capture,"after",read(here/"endpoint.json")["version"])
            if not (ret/"tpu-admission.json").exists() or not (here/"label-restoration.json").exists():
                roll.manage(ret, base, check_prior, return_receipt, returning_from=candidate, after_admission=cleanup)
            checkpoint.result()
        admitted=read(ret/"tpu-admission.json")
        assert admitted["shape"]["release_field"] == base["bundle"] and admitted["config_sha"] == base["config_sha"]
        sources()
        record("restored",dict(package=base["bundle"],native=admitted["native_sha"],pid=admitted["ppid"],
                               first_ppo=admitted["first_ppo"],labels=read(here/"label-restoration.json"),at=time.time()))


if __name__ == "__main__":
    main()
