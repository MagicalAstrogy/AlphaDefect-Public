"""Roll the tested panel at a scheduled backup while the existing learner keeps its ordinary course."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from package_panel import here,t,course,read,record,run,m,sha,save
from stage_panel import preflight
from cpu_course import deploy

zone=t/"tpu-zone-replacement"

def schedule():
    path=here/"schedule.json"
    if path.is_file():return read(path)
    sync=read(run/".sync.json");interval=read(m.c/"traffic-policy.json")["routine_checkpoint_seconds"]
    full=sync["last_checkpoint"];assert full>0 and interval>0
    # Begin the donor roll early enough for both sides to contribute before the G4 cut.
    # The one-shot evaluation hold finishes the ongoing exam before saving the committed update.
    gate=full+interval-600
    plan=dict(last_full_backup=full,interval_seconds=interval,begin_after=gate-960,gate_after=gate,at=time.time())
    record("schedule",plan)
    return plan

def hold_exam(handoff):
    code=(course/"hold_next_exam.py").read_bytes()
    return handoff.call("""from pathlib import Path
path=work/'hold_next_exam.py';buf=sys.stdin.buffer.read()
assert hashlib.sha256(buf).hexdigest()==digest
if path.exists():assert sha(path)==digest
else:path.write_bytes(buf)
record=work/'held-next-exam.json'
if not record.is_file() and not any((work/n).exists() for n in ('started.json','fenced.json','gate-error.json')):
 with (work/'hold-next-exam.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,str(path)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 for attempt in range(40):
  if record.is_file() or p.poll() is not None:break
  time.sleep(.1)
print(json.dumps(json.loads(record.read_bytes()) if record.is_file() else dict(already_fenced=(work/'fenced.json').is_file(),external_hold=(b/'runs/forestcraft/PAUSE').is_file())))
""",code,digest=sha(course/"hold_next_exam.py"))

def main(*,cpu_dropin="zzzzzzzzzzz-forestcraft-boss-panel.conf",verify_boundary=None):
    plan=schedule()
    specs={k:read(here/(k+"-release.json")) for k in ("tpu","g4")}
    def finished():return read(run/"archetypes_state.json")["mastered"]
    def sleep_until(deadline):
        while time.time()<deadline and not finished():time.sleep(max(.1,min(30,deadline-time.time())))
    if not (here/"roll-claim.json").is_file():
        sleep_until(plan["begin_after"])
    with (here/"roll.lock").open("a") as own,(zone/"runtime-handoff.lock").open("a") as fence:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not all((here/(k+"-suite.json")).is_file() for k in ("g4","tpu","public")) or not (here/"ordinary-trajectories.json").is_file():
            if finished():return
            time.sleep(12)
        for role,spec in specs.items():
            suite=read(here/(role+"-suite.json"))
            assert (suite["bundle"],suite["native"])==(spec["bundle"],spec["native"])
        while not finished():
            fcntl.flock(fence,fcntl.LOCK_EX)
            if ((here/"roll-claim.json").is_file() or not (zone/"matched-g4.json").is_file()
                    or (zone/"same-zone-direct-measured.json").is_file()):break
            fcntl.flock(fence,fcntl.LOCK_UN);time.sleep(15)
        if finished():return
        bind=read(m.c/"active-direct-state.json");owner=read(m.c/"campaign-ownership.json")
        assert (bind["source"],bind["collector"])==(owner["learner_session"],owner["tpu_session"])
        assert (bind["g4_boot"],bind["tpu_boot"])==(owner["colab"][m.leader]["boot"],owner["colab"][m.name]["boot"])
        if not (here/"roll-claim.json").is_file():
            source=m.current_learner()
            assert source["release"]==specs["g4"]["parent"] and source["boot"]==bind["g4_boot"]
            record("roll-claim",dict(learner=source,tpu_boot=bind["tpu_boot"],at=time.time()))
        origin=read(here/"roll-claim.json")["learner"]
        if not (here/"g4-started.json").is_file():
            pre=here/"g4-preflight.json"
            if pre.is_file() and (read(pre)["boot"],read(pre)["source_pid"])!=(origin["boot"],origin["pid"]):
                saved=here/"previous-preflights"/(read(pre)["boot"]+"-"+str(read(pre)["source_pid"])+".json")
                save(saved,read(pre));pre.unlink()
            preflight("g4")
        for role in ("gce","aws"):
            preflight(role);deploy(role,directory=here,write=record,dropin=cpu_dropin)
        sys.path.insert(0,str(t/"glade-lesson"))
        import tpu_roll
        tpu_roll.direct=Path(bind["directory"])
        tpu_roll.manage(here,specs["tpu"],lambda:preflight("tpu"),record)
        if finished():return
        sleep_until(plan["gate_after"])
        if finished():return
        sys.path.insert(0,str(t/"macro-cuts"))
        import roll_cut as gate
        gate.here=here;gate.record=record
        gate.origin=gate.previous.old=origin;gate.spec=gate.previous.spec=specs["g4"]
        gate.pred=read(here/"parents/g4-release.json")
        if not (here/"g4-plan.json").is_file():gate.prepare({})
        if not (here/"g4-started.json").is_file():
            record("exam-handoff",hold_exam(gate))
            start=gate.activate()
        else:start=read(here/"g4-started.json")
        gate.verify(start,verify_boundary=verify_boundary)
        import confirm_cluster
        confirm_cluster.main(here,record)
        owner=read(m.c/"campaign-ownership.json")
        assert owner["colab"][m.leader]["boot"]==start["boot"]
        owner["colab"][m.leader]["release"]=start["release"];m.save(m.c/"campaign-ownership.json",owner)
        record("online",dict(learner=start["pid"],release=start["release"],native=start["native"],
               restored_checkpoint=start["sha"],first_post_cut_exam=read(here/"g4-first-eval.json")["version"],
               rank_count=len(read(here/"g4-admission.json")["ranks"]),at=time.time()))
    sys.path.insert(0,str(t/"checkpoint-io"))
    import field
    field.main(here,record,board_limit_bytes=19_000_000_000)

if __name__=="__main__":main()
