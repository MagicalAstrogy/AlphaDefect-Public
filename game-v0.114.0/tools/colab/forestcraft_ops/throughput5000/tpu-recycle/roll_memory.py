"""Compare simulator recycling on the paid TPU after the boss-panel runtime is admitted."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from observe import here, m, report, sample, t

loader=importlib.util.spec_from_file_location("forestcraft_capacity", t/"tpu-capacity/measure.py")
cap=importlib.util.module_from_spec(loader)
loader.loader.exec_module(cap)
cap.here=here/"field"
cap.public=report/"field"
cap.marker_owner="forestcraft-tpu-recycle"
cap.here.mkdir(exist_ok=True)
panel=t/"boss-panel-parity"
baseline_limit=520
trial_limit=600
key="engine_recycle_mib"


def finished():
    return m.read(cap.run/"archetypes_state.json")["mastered"]


def local_result():
    result=m.read(here/"local-comparison.json")
    a,b,c,d=result["arms"]
    assert result["limits"]==[baseline_limit,trial_limit,trial_limit,baseline_limit]
    return (b["steps_per_second"]>a["steps_per_second"] and c["steps_per_second"]>d["steps_per_second"]
            and result["cpu_seconds_saved"]>0
            and b["replacements"]+c["replacements"]<a["replacements"]+d["replacements"])


def pending_migration():
    return (cap.zone/"matched-g4.json").is_file() and not (cap.zone/"same-zone-direct-measured.json").is_file()


def baseline_ranges(learner,tpu_started):
    """Use the three most recent adjacent, fully synchronized windows on the same two processes."""
    status=m.read(cap.run/"status.json")
    if status["pid"]!=learner["pid"]:
        return []
    last=status["version"]
    rows={r["version"]:r["time"] for r in cap.field.training_rows(max(learner["version"],last-1700))}
    ledger=cap.run/"native_updates"/Path(learner["stage"]).name/"ppo-ranks.jsonl"
    if not ledger.is_file() or not rows:
        return []
    with ledger.open("rb") as f:
        f.seek(0,2);f.seek(max(0,f.tell()-65536))
        if f.tell():f.readline()
        versions=[json.loads(line)["version"] for line in f if line.endswith(b"\n")]
    if not versions:
        return []
    end=min(max(versions),max(rows))
    if end not in rows or time.time()-rows[end]>720:
        return []
    warm=max(learner["at"],tpu_started)+180
    windows=[]
    for _ in range(3):
        starts=[v for v,stamp in rows.items() if warm<=stamp<=rows[end]-600]
        if not starts:
            return []
        lo=max(starts)
        windows.append((lo+1,end))
        end=lo
    return list(reversed(windows))


def plan():
    learner=m.current_learner()
    binding=m.read(m.c/"active-direct-state.json")
    profile=m.read(m.w/"active-collector.json")
    release=m.read(panel/"tpu-release.json")
    initial=m.read(panel/"tpu-admission.json")
    assert learner["native"]==release["native"] and binding["g4_boot"]==learner["boot"]
    assert profile["release_field"]==release["bundle"] and profile["config_sha256"]==release["config_sha"]
    current=sample()
    assert current["boot"]==binding["tpu_boot"] and current["release"]==release["bundle"] and current["threshold"]==baseline_limit
    mapped=cap.roll.mappings(probe=m.inspect_direct)
    assert (mapped["pid"],mapped["native"],mapped["ritsu"])==(current["pid"],release["native"],initial["native_mappings"]["ritsu"])
    if mapped["seen"]!=240 or mapped["both_mapped"]!=240:
        return None
    ranges=baseline_ranges(learner,current["start"])
    if not ranges:
        return None
    rows=[cap.field.describe(lo,hi) for lo,hi in ranges]
    assert all(len(r["learners"])==1 and r["learners"][0]["pid"]==learner["pid"] and
               len(r["ranks"])>=14 and r["contributions"]["TPU"]["used"]>0 for r in rows)
    if all(not r["skipped"] and r["valid_sps"]>=5000 and r["hardware"]["board_peak_gib"]*2**30<19e9 for r in rows):
        cap.record("completed",dict(reason="Incumbent already sustains the target",windows=[r["valid_sps"] for r in rows]))
        return None
    headroom=current["recent_host"]["min_available_gib"]-(trial_limit-baseline_limit)*240/1024
    if headroom<=16:
        cap.record("completed",dict(reason="Current host headroom",projected_available_gib=headroom))
        return None
    cap.record("baseline",rows)
    cap.record("baseline-memory",current)
    return cap.record("design",dict(boot=current["boot"],source_pid=current["pid"],learner=learner["pid"],
        learner_boot=learner["boot"],learner_release=learner["release"],bundle=release["bundle"],native=release["native"],
        ritsu=initial["native_mappings"]["ritsu"],config=release["config_sha"],package=profile["package"],rank=900,
        direct=binding["directory"],envs=240,limits=[baseline_limit,trial_limit],projected_available_gib=headroom,
        windows=3,seconds_per_window=600,warm_after_admission_s=180,board_limit_bytes=19_000_000_000,
        stop_available_gib=10,decision="Both cluster and TPU committed rates improve, two windows beat the baseline median, "
        "native replacements per second decline, and memory, restarts and optimizer checks pass.",at=time.time()))


def install_launcher(p,label):
    info=m.read(here/"launcher.json")
    old,new=here/"prior_tpu_host.py",here/"candidate_tpu_host.py"
    assert (m.sha(old),m.sha(new))==(info["source"],info["candidate"])
    wanted=new if label=="trial" else old
    previous=m.call("print(json.dumps(sha(w/'tpu_host.py')))")
    assert previous in (info["source"],info["candidate"])
    if label=="trial" and not (cap.here/"launcher-preflight.json").is_file():
        m.transfer("tpu_recycle_parent.py",old)
        m.transfer("tpu_recycle_candidate.py",new)
        check=m.call("""
import importlib.util
def load(name,digest):
 p=w/(name+'.py');assert sha(p)==digest
 spec=importlib.util.spec_from_file_location(name,p)
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 return mod
old=load('tpu_recycle_parent',source);new=load('tpu_recycle_candidate',candidate)
base=old.env_base();assert base==new.env_base()
alt=new.env_base(limit);key='STS2_ACTOR_ENGINE_RECYCLE_MIB'
assert base.keys()==alt.keys() and {k for k in base if base[k]!=alt[k]}=={key}
assert (base[key],alt[key])==('520',str(limit)) and int((b/'collector.pid').read_text())==pid
print(json.dumps(dict(boot=expected_boot,pid=pid,source=source,candidate=candidate,limits=[int(base[key]),int(alt[key])])))
""",source=info["source"],candidate=info["candidate"],pid=p["source_pid"],limit=trial_limit)
        assert check["boot"]==p["boot"]
        cap.record("launcher-preflight",check)
    if previous!=m.sha(wanted):
        m.transfer("tpu_host.py",wanted)
    assert m.call("print(json.dumps(sha(w/'tpu_host.py')))")==m.sha(wanted)


def accepted(p,label,limit):
    process=cap.activate(p,label,limit,shape_key=key,incumbent_value=baseline_limit,prepare=install_launcher)
    proof=cap.admission(p,label,process)
    deadline=time.monotonic()+420
    while True:
        health=m.read(Path(p["direct"])/"health.json")
        device=health["device"]
        if device["pid"]==proof["pid"] and time.time()-health["at"]<100 and device["runtime"]["recycle_mib"]==limit:
            break
        if time.monotonic()>=deadline:
            raise RuntimeError("The live collector has not confirmed its memory limit")
        time.sleep(4)
    cap.register(p,proof)
    active=m.read(m.w/"active-collector.json")
    active[key]=limit
    m.record("active-collector",active)
    return proof


def final_memory(p, proof):
    deadline=time.monotonic()+300
    while True:
        health=m.read(Path(p["direct"])/"health.json")
        age=time.time()-health["at"]
        if age<100:
            device=health["device"]
            if (device["boot"],device["pid"],device["runtime"]["recycle_mib"])!=(p["boot"],proof["pid"],trial_limit):
                raise RuntimeError("The measured collector identity or memory limit changed")
            try:
                return sample()
            except (RuntimeError,subprocess.SubprocessError):
                pass
        if time.monotonic()>=deadline:
            raise RuntimeError("Fresh final telemetry from the measured collector is unavailable")
        time.sleep(8)


def measure(p):
    if (cap.here/"return-plan.json").is_file() or (cap.here/"failure.json").is_file():
        reason="Restoring the incumbent after the trial"
    else:
        try:
            proof=accepted(p,"trial",trial_limit)
            result=cap.assess(p,proof)
            if result=="mastered" or finished():
                return
            if isinstance(result,dict):
                host=final_memory(p,proof)
                assert host["pid"]==proof["pid"] and host["threshold"]==trial_limit
                cap.record("trial-memory",host)
                rows=[m.read(cap.here/f"trial-window-{i}.json") for i in range(1,4)]
                telemetry=cap.host_observations(p,rows,proof["pid"])
                cap.record("trial-host",telemetry)
                base=m.read(cap.here/"baseline-memory.json")
                keep=(result["selected"] and telemetry["samples"]>8 and telemetry["restarts"]==[0]
                      and telemetry["minimum_available_gib"]>=p["stop_available_gib"]
                      and host["events_per_second"]<base["events_per_second"])
                if keep:
                    # Future native updates on this TPU carry forward the selected shape.
                    path=m.w/"tpu_host.py";new=here/"candidate_tpu_host.py";info=m.read(here/"launcher.json")
                    assert m.sha(path) in (info["source"],info["candidate"])
                    tmp=path.with_suffix(".pending");tmp.write_bytes(new.read_bytes());os.replace(tmp,path)
                    cap.record("completed",dict(limit=trial_limit,pid=proof["pid"],first_ppo=proof["first"],at=time.time()))
                    return
            reason=result if isinstance(result,str) else "Field comparison favored the incumbent"
        except (RuntimeError,AssertionError,OSError,ValueError,subprocess.SubprocessError,KeyError) as exc:
            if not (cap.here/"incumbent.json").is_file():
                raise
            reason=type(exc).__name__
            cap.record("failure",dict(error=reason,at=time.time()))
    if not finished():
        proof=accepted(p,"return",baseline_limit)
        cap.record("completed",dict(limit=baseline_limit,pid=proof["pid"],first_ppo=proof["first"],reason=reason,at=time.time()))


def main():
    while not (here/"local-comparison.json").is_file():
        if finished():return
        time.sleep(15)
    if not local_result():
        cap.record("completed",dict(reason="Matched native trial did not reduce both wall time and CPU cost"))
        return
    with (here/"experiment.lock").open("a") as own,(cap.zone/"runtime-handoff.lock").open("a") as fence:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not finished() and not (cap.here/"completed.json").is_file():
            recovering=(cap.here/"design.json").is_file()
            if not recovering and (pending_migration() or not (panel/"online.json").is_file()):
                time.sleep(30);continue
            if not recovering:
                source=m.current_learner()
                process=m.read(panel/"tpu-process.json")
                tpu_started=process.get("at",process.get("time",0))
                status=m.read(cap.run/"status.json")
                if (time.time() < max(source["at"],tpu_started)+1980
                        or source["cap"]-status["total_steps"] < 2500*max(5000,status["sps"])
                        or not baseline_ranges(source,tpu_started)):
                    time.sleep(35);continue
            fcntl.flock(fence,fcntl.LOCK_EX)
            try:
                if finished():return
                if recovering:
                    p=m.read(cap.here/"design.json")
                else:
                    p=None if pending_migration() else plan()
                if p:
                    cap.live_learner(p);measure(p);return
            finally:
                fcntl.flock(fence,fcntl.LOCK_UN)
            if not (cap.here/"completed.json").is_file():time.sleep(30)


if __name__=="__main__":
    main()
    decision=cap.here/"completed.json"
    if decision.is_file() and "limit" in m.read(decision) and not (cap.here/"source-verified.json").is_file():
        outcome=m.read(decision)
        activation=m.read(cap.here/"active.json")
        if (m.current_learner()["native"]==activation["mappings"]["native"]
                and m.read(m.w/"active-collector.json")["first_ppo"]==outcome["first_ppo"]):
            subprocess.run([sys.executable,str(panel/"sync_panel.py")],check=True,timeout=140)
            manifest=m.read(m.root/"tools/colab/forestcraft_ops/source_manifest.json")["tpu_collector"]
            assert (manifest["pid"],manifest[key],manifest["physical_first_commit"])==(outcome["pid"],outcome["limit"],outcome["first_ppo"])
            cap.record("source-verified",dict(pid=manifest["pid"],limit=manifest[key],at=time.time()))
