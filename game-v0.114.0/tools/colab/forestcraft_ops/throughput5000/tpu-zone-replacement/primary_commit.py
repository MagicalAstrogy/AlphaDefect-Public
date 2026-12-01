"""Register the physical G4 that loaded the fenced checkpoint, then verify samplers and release the old G4."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from guest import c,call as guest_call,unit,sha
from locate import here,t,leader,gpu_candidate,ident,read,save,record,list_now,provider
from prepare import run,root
from primary_move import job,staged_source

def stop(service):
    subprocess.run(["systemctl","--user","stop",service],capture_output=True,timeout=35)

def loaded(h,start):
    end=time.monotonic()+500
    while time.monotonic()<end:
        data=guest_call(h,"""
p=Path("/proc")/str(pid)/"cmdline";exists=p.is_file()
args=p.read_bytes().split(bytes([0])) if exists else []
stage=b/loc;f=stage/"loaded-checkpoint.json";data=read(f) if f.exists() else {}
print(json.dumps(dict(alive=exists and os.fsencode(stage/"release/game-v0.114.0/python/train_defect.py") in args,data=data)))
""",pid=start["pid"],loc=start["stage"])
        v=data["data"]
        if data["alive"] and v and v["version"]==start["version"] and v["total_steps"]==start["steps"]:
            assert all(v[k] for k in ("model_equal","optimizer_equal","optimizer_state_equal","muon_equal","ema_equal"))
            record("g4-loaded",dict(v,boot=h["boot"],pid=start["pid"],at=time.time()))
            break
        time.sleep(4)
    else:raise RuntimeError("The candidate has not loaded the complete matched checkpoint")
    mark=(t/"g4-consolidation/owner-tag").read_bytes()
    proof=guest_call(h,"""
data=sys.stdin.buffer.read().strip()
target=Path("/content/forestcraft_combined_g4");target.mkdir(exist_ok=True,mode=0o700)
p=target/"owner-id"
if p.is_file():assert p.read_bytes().strip()==data
else:
 with p.open("xb") as f:f.write(data+bytes([10]))
area=b/"throughput5000/tpu-zone-replacement-handoff";area.mkdir(parents=True,mode=0o700,exist_ok=True)
shutil.copy2(w/"resource_guard.py",area/"resource_guard.py")
profile=b/"recovery/profile.json";assert sha(profile)==profile_sha
print(json.dumps(dict(profile=read(profile),guard=sha(area/"resource_guard.py"))))
""",mark,profile_sha=start["profile_sha"])
    assert proof["profile"]["boot"]==h["boot"] and proof["guard"]==sha(t/"lycoris-rewards/resource_guard.py")
    from stage import remote
    from guest import program
    buf=remote(h["session"],program(h,'sys.stdout.buffer.write((b/"recovery/profile.json").read_bytes())'))
    assert hashlib.sha256(buf).hexdigest()==start["profile_sha"]
    prior=c/"recover-primary"/("profile-"+Path(start["stage"]).name+".json")
    if prior.is_file() and sha(prior)!=start["profile_sha"] and not (here/"source-profile.json").exists():shutil.copy2(prior,here/"source-profile.json")
    dest=prior.with_suffix(".next");dest.write_bytes(buf);os.replace(dest,prior)
    (here/"profile.json").write_bytes(buf)
    _,release=staged_source()
    record("g4-release",release)

def switch(h,start):
    ownerfile=c/"campaign-ownership.json";owner=read(ownerfile)
    assert owner["learner_session"] in (leader,gpu_candidate)
    assert read(here/"source-retired.json")["sha"]==start["sha"]
    if not (here/"routing-before-g4.json").exists():
        record("routing-before-g4",dict(ownership=owner,ingress=read(c/"selected-learner-ingress.json"),
             ports=read(t/"g4-consolidation/primary-ports.json")))
    if owner["learner_session"]==leader:
        for service in ("forestcraft-combined-g4-links","forestcraft-colab-monitor","forestcraft-funded-limit-600m","forestcraft-funded-limits",
                        "forestcraft-replacement-attach","forestcraft-replacement-returns"):
            stop(service)
    owner["colab"][gpu_candidate]=dict(boot=h["boot"],endpoint_sha=h["endpoint_sha"],release=start["release"],role="learner")
    owner["learner_session"]=gpu_candidate;save(ownerfile,owner)
    ingress=c/"selected-learner-ingress.json";q=read(ingress);q.update(session=gpu_candidate,boot=h["boot"],boundary=start["version"]);save(ingress,q)
    portfile=t/"g4-consolidation/primary-ports.json";q=read(portfile);q["session"]=gpu_candidate;save(portfile,q)
    sys.path[:0] = [str(c), str(t/"cloud-data")]
    from direct_routing import workstation_data_allowed
    if workstation_data_allowed(c):
        unit("forestcraft-combined-g4-links",["/usr/bin/python3","-u",str(t/"g4-consolidation/primary-links.py")],here/"g4-links.log")
    subprocess.run([sys.executable,"-u",str(t/"weight-distribution/follow-origin.py")],check=True,timeout=130)
    ctl=c/"monitor-service.log"
    unit("forestcraft-colab-monitor",["/usr/bin/python3","-u",str(c/"monitor.py")],ctl,
        extra=("-p","Restart=on-failure","-p","RestartSec=12s"))
    import attach
    attach.timers()
    if workstation_data_allowed(c):
        end=time.monotonic()+260
        while time.monotonic()<end:
            q=read(t/"weight-distribution/management/head.json")
            if q["version"]>start["version"] and q["at"]>start["at"]:
                record("g4-routed",dict(boot=h["boot"],pid=start["pid"],weight_version=q["version"],at=time.time()));break
            time.sleep(4)
        else:raise RuntimeError("The sampler relay has not received a new policy from the candidate G4")
    else:
        from origin import wait_for_publication
        q=wait_for_publication(start)
        record("g4-routed",dict(boot=h["boot"],pid=start["pid"],weight_version=q["version"],origin=q,at=time.time()))
    unit("forestcraft-funded-limits",[sys.executable,"-u",str(t/"finite-continuation/next_interval.py"),str(start["cap"]),"--follow"],
         t/"finite-continuation/follow.log", ["-p","Restart=on-failure","-p","RestartSec=20"])
    unit("forestcraft-zone-primary-field",[sys.executable,"-u",__file__,"field"],here/"primary-field.log")
    unit("forestcraft-zone-old-g4-release",[sys.executable,"-u",__file__,"release"],here/"old-g4-release.log")

def field():
    origin,release=staged_source()
    start=read(here/"g4-started.json")
    sys.path.insert(0,str(t/"macro-cuts"));import roll_cut
    assert roll_cut.m.leader==gpu_candidate and roll_cut.m.current_learner()["pid"]==start["pid"]
    roll_cut.here=here;roll_cut.record=record
    roll_cut.origin=roll_cut.previous.old=origin;roll_cut.spec=roll_cut.previous.spec=release
    roll_cut.verify(start)
    sys.path.insert(0,str(t/"checkpoint-io"));import field as measure
    measure.main(here,record,board_limit_bytes=19_000_000_000)

def retire_old():
    while not all((here/n).is_file() for n in ("g4-admission.json","g4-cold-restore.json")):time.sleep(10)
    h=read(here/"g4-hardware.json");start=read(here/"g4-started.json")
    cold=read(here/"g4-cold-restore.json");assert cold["version"]>start["version"] and cold["boot"]==h["boot"]
    assert read(here/"g4-admission.json")["pid"]==start["pid"]
    old=read(t/"g4-replacement/hardware.json")
    names=list_now();assert gpu_candidate in names and ident(gpu_candidate)["endpoint_sha"]==h["endpoint_sha"]
    if leader in names:
        assert ident(leader)["endpoint_sha"]==old["endpoint_sha"]
        assert read(here/"source-retired.json")["boot"]==old["boot"]
        provider.official(["stop","-s",leader],timeout=100)
    names=list_now();assert leader not in names and gpu_candidate in names
    ownerf=c/"campaign-ownership.json";owner=read(ownerf)
    if leader in owner["colab"]:
        assert owner["colab"][leader]["boot"]==old["boot"] and owner["learner_session"]==gpu_candidate
        del owner["colab"][leader]
        hist=owner.setdefault("released_colab_assignments",[])
        if not any(r.get("boot")==old["boot"] for r in hist):hist.append(dict(name=leader,boot=old["boot"],endpoint_sha=old["endpoint_sha"],at=time.time()))
        save(ownerf,owner)
    stop("forestcraft-g4-one-control")
    record("g4-promoted",dict(session=gpu_candidate,boot=h["boot"],zone_from_backend=h["zone_from_backend"],
           old_released=True,verified=start["sha"],version=start["version"],cold=cold["checkpoint"],remaining=names,at=time.time()))

def main():
    if sys.argv[1:]==["field"]:field();return
    if sys.argv[1:]==["release"]:retire_old();return
    with (here/"g4-commit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (here/"g4-started.json").exists():time.sleep(7)
        h=read(here/"g4-hardware.json");start=read(here/"g4-started.json")
        loaded(h,start);switch(h,start)

if __name__=="__main__":main()
