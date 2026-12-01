"""Measure a 24-world increase on the assigned TPU using the same Forestcraft learner and direct connection."""
import contextlib
import fcntl
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
t = here.parent
source = t / "saved-property-registration"
zone = t / "tpu-zone-replacement"
sys.path[:0] = [str(t/"glade-lesson"), str(t/"checkpoint-io")]
import tpu_roll as roll
import field

m = roll.m
run = field.run
public = run / "performance_5000/tpu-capacity"
original = 240
candidate = 264
marker_owner = "forestcraft-tpu-capacity"


def record(name, data):
    for directory in (here, public):
        m.save(directory / (name + ".json"), data)
    return data


def plan():
    path = here/"design.json"
    if path.is_file():
        return m.read(path)
    head = m.read(here/"headroom-240.json")
    learner = m.current_learner()
    registration = m.read(source/"tpu-admission.json")
    binding = m.read(m.c/"active-direct-state.json")
    profile = m.read(m.w/"active-collector.json")
    release = m.read(source/"tpu-release.json")
    assert head["native_count"] == head["envs"] == profile["envs"] == original
    assert head["boot"] == registration["boot"] == binding["tpu_boot"]
    assert head["collector"] == registration["ppid"] and head["restarts"] == 0
    assert head["points"] > 500 and time.time()-head["at"] < 1800
    projected = head["available_gib"]["min"] - (candidate-original)*head["peak_process_rss_mib"]["max"]/1024
    assert projected > 16 and head["cpu"]["median"] < 85
    assert binding["g4_boot"] == learner["boot"] and release["bundle"] == profile["release_field"]
    samples = sorted(source.glob("field-window-*.json"), key=lambda p:int(p.stem.split("-")[-1]))
    baseline = [m.read(p) for p in samples[-3:]]
    assert len(baseline)==3 and all(v["seconds"]>=600 and not v["skipped"] and
        v["learners"][0]["pid"]==learner["pid"] and v["contributions"]["TPU"]["used"]>0 for v in baseline)
    assert all(v["range"][0]==u["range"][1]+1 for u,v in zip(baseline,baseline[1:]))
    assert time.time()-baseline[-1]["end"] < 1000
    record("headroom-240",head)
    record("baseline",baseline)
    return record("design",dict(boot=head["boot"],source_pid=head["collector"],source_actor=head["actor"],
        learner=learner["pid"],learner_boot=learner["boot"],learner_release=learner["release"],
        bundle=release["bundle"],native=release["native"],ritsu=registration["native_mappings"]["ritsu"],
        config=profile["config_sha256"],package=profile["package"],rank=900,
        worlds=[original,candidate],reserve_projection_gib=projected,direct=binding["directory"],
        windows=3,seconds_per_window=600,warm_after_admission_s=180,board_limit_bytes=19_000_000_000,
        stop_available_gib=10,ascension=10,
        decision="Keep 264 if both cluster and TPU committed rows per second improve over the three baseline windows, two of three trial windows beat the baseline cluster median, no skipped updates or actor restarts occur, and board memory stays below 19 GB.",
        time=time.time()))


@contextlib.contextmanager
def management(p):
    roll.direct = Path(p["direct"])
    marker = roll.direct/"maintenance"
    if not marker.is_file():
        with marker.open("x") as file:
            file.write(marker_owner+"\n")
    assert marker.read_text().strip()==marker_owner
    try:
        roll.management()
        yield
    finally:
        if marker.is_file() and marker.read_text().strip()==marker_owner:
            marker.unlink()


def live_learner(p):
    owner = m.current_learner()
    assert (owner["boot"],owner["pid"],owner["release"]) == (p["learner_boot"],p["learner"],p["learner_release"])
    head = m.native(2**31,node=m.leader)
    assert head["pid"] == owner["pid"]
    return head["version"]


def activate(p,label,wanted,*,shape_key="envs",incumbent_value=None,prepare=None):
    baseline_value=original if incumbent_value is None else incumbent_value
    active_path = here/(label+"-process.json")
    if active_path.is_file():
        return m.read(active_path)
    with management(p):
        state = roll.current()
        assert state["boot"]==p["boot"] and state["release"]==p["bundle"]
        if state["entry"]:
            assert state["config_sha"] == p["config"]
        source_path = here/"incumbent.json"
        if not source_path.is_file():
            assert label=="trial" and state["entry"] and state["pid"]==p["source_pid"] and state["shape"].get(shape_key,baseline_value)==baseline_value
            record("incumbent",state)
        initial = m.read(source_path)
        target_path = here/(label+"-plan.json")
        if prepare:
            prepare(p,label)
        current_value=state["shape"].get(shape_key,baseline_value)
        if state["entry"] and current_value==wanted and target_path.is_file():
            target = m.read(target_path)
            assert state["shape"]==target
            process = dict(pid=state["pid"])
        else:
            if state["entry"]:
                allowed = {p["source_pid"]}
                trial_path = here/"trial-process.json"
                if label=="return" and trial_path.is_file():
                    allowed.add(m.read(trial_path)["pid"])
                if label=="return" and (here/"trial-plan.json").is_file() and state["shape"]==m.read(here/"trial-plan.json"):
                    allowed.add(state["pid"])
                assert state["pid"] in allowed and state["entry"]==initial["entry"]
                if label=="return" and current_value==baseline_value:
                    return record(label+"-process",dict(pid=state["pid"],worlds=state["shape"]["envs"],cut=live_learner(p),time=time.time()))
                drained = roll.adaptive.wait_empty(state["pid"],state["entry"])
                assert drained["old_session_empty"]
                record(label+"-drained",drained)
            target = dict(initial["shape"],baseline_version=live_learner(p),time=time.time())
            if wanted!=baseline_value or shape_key in target:
                target[shape_key]=wanted
            record(label+"-plan",target)
            process = roll.pipeline.activate(target,p["package"])
        return record(label+"-process",dict(pid=process["pid"],worlds=target["envs"],cut=target["baseline_version"],time=time.time()))


def connection_evidence(p,proof):
    receipt=m.read(Path(p["direct"])/("connection-"+proof["pair"]+".json"))
    device=receipt["device"]
    assert (device["pid"],device["worlds"],device["boot"],device["bundle"]) == (
        proof["pid"],proof["worlds"],p["boot"],p["bundle"])
    commit=receipt["first_ppo"]
    used,oldest,newest=commit["ranks"]["900"]
    assert commit["epochs"] and not commit["skipped"] and used>0 and oldest>receipt["cut"]
    return dict(pair=receipt["pair"],cut=receipt["cut"],version=commit["version"],
                used=used,oldest_policy=oldest,newest_policy=newest)


def admission(p,label,process):
    path=here/(label+"-admission.json")
    if path.is_file():
        return m.read(path)
    probe=m.inspect_direct
    proof=roll.pipeline.live_proof(process["pid"],process["cut"],750,probe=probe,worlds=process["worlds"])
    assert proof["boot"]==p["boot"] and proof["native_sha"]==p["native"] and proof["learner"]==p["learner"]
    assert proof["first_ppo"]["ranks"]["900"][1]>process["cut"] and proof["first_ppo"]["epochs"]>0
    deadline=time.monotonic()+240
    while True:
        try:
            maps=roll.mappings(probe=probe)
            if maps["pid"]==process["pid"] and maps["both_mapped"]==maps["seen"]==process["worlds"]:
                break
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            pass
        if time.monotonic()>=deadline:
            raise RuntimeError("Native game and RitsuLib mappings have not reached the configured number of worlds.")
        time.sleep(5)
    assert maps["native"]==p["native"] and maps["ritsu"]==p["ritsu"]
    deadline=time.monotonic()+240
    while True:
        pairdir=Path(p["direct"])
        try:
            entry=m.read(pairdir/"active.json")
            serving=m.read(pairdir/"serving.json")
            if (entry["pair"]==serving["pair"] and serving["device"]["pid"]==process["pid"]
                    and serving["device"]["worlds"]==process["worlds"] and serving["device"]["boot"]==p["boot"]):
                break
        except FileNotFoundError:
            pass
        if time.monotonic()>=deadline:
            raise RuntimeError("The direct pair has not confirmed the new collector.")
        time.sleep(5)
    result=dict(**process,boot=p["boot"],release=p["bundle"],config=p["config"],mappings=maps,
                actual=proof,first=proof["first_ppo"]["version"],pair=entry["pair"],accepted=time.time())
    result["direct_intake"]=connection_evidence(p,result)
    return record(label+"-admission",result)


def register(p,proof):
    assert proof["boot"]==p["boot"] and proof["mappings"]["both_mapped"]==proof["worlds"]
    record("active",proof)
    current=m.read(m.w/"active-collector.json")
    assert current["release_field"]==p["bundle"] and current["config_sha256"]==p["config"]
    current.update(envs=proof["worlds"],first_ppo=proof["first"],selection_time=proof["accepted"])
    m.record("active-collector",current)


def changed(p,proof):
    if (zone/"matched-g4.json").is_file() and not (zone/"same-zone-direct-measured.json").is_file():
        return "A same-zone G4 is ready for migration."
    path=Path(p["direct"])/"health.json"
    h=m.read(path)["device"] if path.is_file() else {}
    if h.get("pid")==proof["pid"] and time.time()-h["at"]<120:
        v=h.get("measured") or {}
        if v.get("available_gib",100)<p["stop_available_gib"] or (h.get("status",{}).get("restarts") or 0)>0:
            return "Runtime memory or actor restart threshold reached."
    return None


def host_observations(p, windows, pid):
    """Summarize observed TPU host counters over the exact committed-step intervals."""
    first, last = windows[0]["start"], windows[-1]["end"]
    samples = {}
    with (Path(p["direct"])/"health.jsonl").open() as file:
        for line in file:
            if not line.endswith("\n"):
                continue
            device = json.loads(line)["device"]
            row = device.get("measured") or {}
            if (device["pid"] != pid or row.get("pid") != pid or row.get("boot") != p["boot"]
                    or not first <= row["time"] <= last):
                continue
            samples[row["time"]] = {key: row.get(key) for key in (
                "time","envs","cpu","available_gib","tpu_duty_percent","restarts","version",
                "weights_t","weight_wire_bytes","weight_transfer_s","sent")}
    rows = sorted(samples.values(), key=lambda row:row["time"])
    summary = dict(pid=pid, start=first, end=last, samples=len(rows), readings=rows)
    if rows:
        summary.update(observed_seconds=rows[-1]["time"]-rows[0]["time"],
            cpu_median=statistics.median(row["cpu"] for row in rows),
            minimum_available_gib=min(row["available_gib"] for row in rows),
            native_counts=sorted({row["envs"] for row in rows}),
            restarts=sorted({row["restarts"] for row in rows if row["restarts"] is not None}))
        duty = [row["tpu_duty_percent"] for row in rows if row["tpu_duty_percent"] is not None]
        transfers = {row["version"]:row["weight_transfer_s"] for row in rows
                     if row["weights_t"] and first<=row["weights_t"]<=last and row["weight_transfer_s"] is not None}
        if duty:
            summary["tpu_duty_median"] = statistics.median(duty)
        if transfers:
            summary["observed_installs"] = len(transfers)
            summary["median_transfer_s"] = statistics.median(transfers.values())
    return summary


def report_host():
    p = plan()
    baseline=m.read(here/"baseline.json")
    record("host-240",host_observations(p,baseline,p["source_pid"]))
    if (here/"trial-admission.json").is_file():
        pid=m.read(here/"trial-admission.json")["pid"]
        for i in range(1,p["windows"]+1):
            path=here/f"trial-window-{i}.json"
            if path.is_file():
                record(f"host-264-window-{i}",host_observations(p,[m.read(path)],pid))


def assess(p,proof):
    windows=[]
    previous=None
    for i in range(1,p["windows"]+1):
        name=f"trial-window-{i}"
        if (here/(name+".json")).is_file():
            v=m.read(here/(name+".json"))
        else:
            warm=proof["accepted"]+p["warm_after_admission_s"]
            ready=(previous["end"] if previous else warm)+p["seconds_per_window"]
            while True:
                if m.read(run/"archetypes_state.json")["mastered"]:
                    return "mastered"
                reason=changed(p,proof)
                if reason:
                    return reason
                if time.time()>=ready and m.read(run/"status.json")["time"]>=ready:
                    stamps={}
                    for row in field.training_rows(proof["first"]):
                        if row["time"]>=warm and row["version"]>=proof["first"]:
                            stamps[row["version"]]=row["time"]
                    start=previous["range"][1] if previous else min(stamps,default=None)
                    if start in stamps:
                        end=next((n for n,ts in stamps.items() if ts>=stamps[start]+p["seconds_per_window"]),None)
                        if end is not None:
                            try:
                                v=field.measure(name,start+1,end,here,record)
                            except (AssertionError, ValueError, FileNotFoundError, KeyError):
                                time.sleep(12)
                                continue
                            break
                time.sleep(15)
        assert len(v["learners"])==1 and v["learners"][0]["pid"]==p["learner"]
        previous=v;windows.append(v)
    baseline=m.read(here/"baseline.json")
    def rates(rows):
        seconds=sum(r["seconds"] for r in rows)
        return dict(cluster=sum(r["used"] for r in rows)/seconds,tpu=sum(r["contributions"]["TPU"]["used"] for r in rows)/seconds)
    before,after=rates(baseline),rates(windows)
    median=statistics.median(r["valid_sps"] for r in baseline)
    keep=(after["cluster"]>before["cluster"] and after["tpu"]>before["tpu"] and
          sum(r["valid_sps"]>median for r in windows)>=2 and
          all(not r["skipped"] and r["hardware"]["board_peak_gib"]*2**30<p["board_limit_bytes"] for r in windows))
    return record("comparison",dict(before=before,after=after,selected=keep,
        windows=[r["valid_sps"] for r in windows],at=time.time()))


def main():
    p=plan()
    with (here/"trial.lock").open("a") as only,(zone/"runtime-handoff.lock").open("a") as lock:
        fcntl.flock(only,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (here/"completed.json").exists() or m.read(run/"archetypes_state.json")["mastered"]:
            return
        if (zone/"matched-g4.json").exists() and not (here/"incumbent.json").is_file():
            record("completed",dict(reason="The same-zone migration can proceed.",time=time.time()))
            return
        live_learner(p)
        reason=None
        if (here/"return-plan.json").is_file() or (here/"failure.json").is_file():
            reason="Returning to the incumbent world count."
        else:
            try:
                proof=admission(p,"trial",activate(p,"trial",candidate))
                register(p,proof)
                result=assess(p,proof)
                if result=="mastered":
                    return
                if isinstance(result,dict) and result["selected"]:
                    record("completed",dict(worlds=candidate,proof=proof["first"],time=time.time()))
                    return
                reason=result if isinstance(result,str) else "The larger collector did not improve the measured cluster and TPU rates."
            except (RuntimeError, AssertionError, OSError, ValueError, subprocess.SubprocessError) as exc:
                if not (here/"incumbent.json").is_file():
                    raise
                reason=f"{type(exc).__name__}: {str(exc)[:180]}"
                record("failure",dict(reason=reason,time=time.time()))
        if m.read(run/"archetypes_state.json")["mastered"]:
            return
        proof=admission(p,"return",activate(p,"return",original))
        register(p,proof)
        record("completed",dict(worlds=original,proof=proof["first"],reason=reason,time=time.time()))


if __name__=="__main__":
    if sys.argv[1:]==["plan"]:
        print(json.dumps(plan()))
    elif sys.argv[1:]==["telemetry"]:
        report_host()
    else:
        main()
