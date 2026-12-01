"""Reconnect the verified successor to its samplers and resume independent audits."""
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from bootstrap import here,t,c,run,old,origin,spec,index,record,read,save,sha,call,program,unit,name
import roles

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

sys.path.insert(0,str(t/"macro-cuts"));import roll_cut
sys.path.insert(0,str(old));import outcome_receipts

def registered(start):
    for evidence in ("released", "allocation"):
        record(evidence,read(here/(evidence+".json")))
    since=start["version"]
    until=time.monotonic()+400
    while True:
        detail=call('''
import psutil
p=Path("/proc")/str(pid)/"cmdline"
alive=p.exists() and str(b/stage/"release/game-v0.114.0/python/train_defect.py") in [os.fsdecode(x) for x in p.read_bytes().split(bytes([0])) if x]
q=b/stage/"loaded-checkpoint.json";loaded=read(q) if q.exists() else {}
print(json.dumps(dict(alive=alive,exists=p.exists(),loaded=loaded,boot=boot,pid=pid)))
''',pid=start["pid"],stage=start["stage"])
        loaded=detail["loaded"]
        if detail["alive"] and loaded and loaded["version"]==since and loaded["total_steps"]==start["steps"]:
            assert all(loaded[k] for k in ("model_equal","optimizer_equal","optimizer_state_equal","muon_equal","ema_equal"));break
        if time.monotonic()>until or not detail["exists"]:raise RuntimeError("The restored learner did not load the committed checkpoint")
        time.sleep(5)
    record("g4-loaded",dict(loaded,boot=detail["boot"],pid=start["pid"],at=time.time()))
    owner_file=c/"campaign-ownership.json";owner=read(owner_file)
    alias=c/"selected-learner-ingress.json";before=read(alias)
    if not (here/"previous-ownership.json").exists():save(here/"previous-ownership.json",owner)
    assert owner["learner_session"]==name and owner["colab"][name]["boot"] in (origin["boot"],start["boot"])
    # Keep the old boot and all historical release receipts while enrolling the verified new one.
    end=read(here/"released.json")
    hist=owner.setdefault("released_colab_assignments",[])
    if not any(x["boot"]==origin["boot"] for x in hist):
        hist.append(dict(name=name,boot=origin["boot"],endpoint_sha=end["prior_endpoint"],at=end["direct_authorization_ended"]["at"]))
    owner["colab"][name].update(boot=start["boot"],endpoint_sha=read(here/"hardware.json")["endpoint_sha"])
    save(owner_file,owner)
    before["boot"]=start["boot"];before["boundary"]=since;save(alias,before)
    mark=(t/"g4-consolidation/owner-tag").read_bytes()
    res=call('''
target=Path("/content/forestcraft_combined_g4");target.mkdir(mode=0o700,exist_ok=True)
path=target/"owner-id";data=sys.stdin.buffer.read()
if path.is_file():assert path.read_bytes().strip()==data.strip()
else:
 with path.open("xb") as f:f.write(data.strip()+bytes([10]))
area=b/"throughput5000/g4-replacement-handoff";area.mkdir(mode=0o700,exist_ok=True)
shutil.copyfile(w/"resource_guard.py",area/"resource_guard.py")
print(json.dumps(dict(boot=boot,guard_sha=sha(area/"resource_guard.py"))))
''',mark)
    assert res["guard_sha"]==sha(t/"lycoris-rewards/resource_guard.py")
    assert roles.m.current_learner()["pid"]==start["pid"]
    profile=call('print(json.dumps(read(b/"recovery/profile.json")))')
    copy=here/"profile.json"
    # Copy exact remote bytes separately because the running profile is identified by its file digest.
    buf=roles.m.remote(name,program('sys.stdout.buffer.write((b/"recovery/profile.json").read_bytes())'))
    assert hashlib.sha256(buf).hexdigest()==start["profile_sha"] and profile["boot"]==start["boot"]
    copy.write_bytes(buf)
    dest=c/"recover-primary"/("profile-"+Path(start["stage"]).name+".json")
    if dest.is_file() and sha(dest)!=start["profile_sha"] and not (here/"prior-profile.json").is_file():
        shutil.copy2(dest,here/"prior-profile.json")
    tmp=dest.with_suffix(".next");tmp.write_bytes(buf);tmp.replace(dest)
    if not (here/"g4-release.json").is_file():record("g4-release",spec)


def ensure_timer(name, interval, accuracy, command):
    ctl=["systemctl","--user"]
    def state(unit, prop):
        return subprocess.check_output([*ctl,"show",unit,"-p",prop,"--value"],text=True).strip()
    timer=name+".timer";service=name+".service"
    if state(timer,"ActiveState")=="active":return
    if state(timer,"LoadState")=="loaded":
        subprocess.run([*ctl,"start",timer],check=True)
        return
    if state(service,"ActiveState")=="failed":
        subprocess.run([*ctl,"reset-failed",service],check=True)
    create=["systemd-run","--user","--unit="+name,"--on-active=45s",
            "--on-unit-active="+interval,"--timer-property=AccuracySec="+accuracy]
    if state(service,"LoadState")!="loaded":
        create.extend(command)
    subprocess.run(create,check=True)


def timers():
    ensure_timer("forestcraft-colab-recovery","180s","3s",[
        "-p","Nice=10","-p","StandardOutput=append:"+str(c/"recovery.log"),"-p","StandardError=inherit",
        "--setenv=OMP_NUM_THREADS=1","--setenv=OPENBLAS_NUM_THREADS=1",
        TRAINING_PYTHON,str(c/"freeze-recovery.py")])
    ensure_timer("forestcraft-weight-source","90s","5s",[
        "/usr/bin/python3",str(t/"weight-distribution/follow-origin.py")])


def regular_routes(start):
    dist=t/"weight-distribution";relay=dist/"management"
    sys.path[:0] = [str(c), str(t/"cloud-data")]
    from direct_routing import workstation_data_allowed
    if workstation_data_allowed(c):
        unit("forestcraft-combined-g4-links",["/usr/bin/python3","-u",str(t/"g4-consolidation/primary-links.py")],here/"links.log")
    # The source and relay use versioned bytes from the current learner only.
    subprocess.run([sys.executable,"-u",str(dist/"follow-origin.py")],check=True,timeout=115)
    if workstation_data_allowed(c):
        # Store disk-backed cache and head records from the expired branch before enabling a fresh relay.
        if not (here/"relay-reset.json").exists():
            hist=relay/("expired-"+origin["boot"][:8]);hist.mkdir(exist_ok=True)
            for f in ("weights","head.json","serving.json","probe.json"):
                src=relay/f;dst=hist/f
                if src.exists() and not dst.exists():src.rename(dst)
            record("relay-reset",dict(archive=str(hist),at=time.time()))
        unit("forestcraft-weight-relay-zstd",["/usr/bin/python3","-u",str(relay/"serve.py")],relay/"serve.log",
             extra=("-p","Restart=on-failure","-p","RestartSec=5s"))
        deadline=time.monotonic()+240
        while time.monotonic()<deadline:
            try:
                holder=read(relay/"head.json")
                if holder["at"]>=start["at"] and holder["version"]>=start["version"]:
                    record("managed-relay",dict(holder,restored=start["sha"],boot=start["boot"]));break
            except (OSError,ValueError,KeyError):pass
            time.sleep(4)
        else:raise RuntimeError("The workstation relay has not received the replacement learner's weights")
    else:
        from origin import wait_for_publication
        record("cloud-origin", wait_for_publication(start))
    # Every donor starts afresh and requests this branch's actual bytes and course.
    import standby_exam
    if not (here/"standby-eval-released.json").is_file():standby_exam.stop_for_training()
    roles.one("tpu","resume")
    import credit_exam
    for role in ("gce","aws"):
        if not (here/(role+"-exam-released.json")).is_file():credit_exam.stop_for_training(role)
        roles.one(role,"resume")
    unit("forestcraft-colab-monitor",["/usr/bin/python3","-u",str(c/"monitor.py")],c/"monitor-service.log",
         extra=("-p","Restart=on-failure","-p","RestartSec=12s"))
    timers()


def returns():
    outcome_receipts.here=here
    outcome_receipts.record=record
    for n in (10,200,600,1200):
        while True:
            if read(run/"archetypes_state.json")["mastered"]:return
            start=read(here/"g4-started.json");st=read(run/"status.json")
            if st["pid"]==start["pid"] and st["version"]>=start["version"]+n and outcome_receipts.analyze(n):break
            time.sleep(25)


def main():
    if sys.argv[1:]==["returns"]:
        returns();return
    with (here/"attach.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (here/"g4-started.json").exists():time.sleep(8)
        start=read(here/"g4-started.json")
        registered(start)
        regular_routes(start)
        save(here/"outcome-observer.json",read(old/"outcome-observer.json"))
        shutil.copy2(old/"outcome-ppo-audit.py",here/"outcome-ppo-audit.py")
        unit("forestcraft-replacement-returns",[sys.executable,"-u",__file__,"returns"],here/"returns.log")
        cap=t/"finite-continuation/next_interval.py"
        unit("forestcraft-funded-limits",[sys.executable,"-u",str(cap),str(start["cap"]),"--follow"],
             t/"finite-continuation/follow.log",["-p","Restart=on-failure","-p","RestartSec=20"])
        roll_cut.here=here;roll_cut.record=record;roll_cut.origin=roll_cut.previous.old=origin
        roll_cut.spec=roll_cut.previous.spec=spec
        roll_cut.verify(start)
        sys.path.insert(0,str(t/"checkpoint-io"));import field
        field.main(here,record,board_limit_bytes=19_000_000_000)

if __name__=="__main__":main()
