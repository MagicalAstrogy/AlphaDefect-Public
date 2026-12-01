"""Roll the prepared course through existing roles while the standard frontier keeps training."""
import fcntl,importlib,json,os,subprocess,sys,time
from pathlib import Path
from package_course import here,t,read,record,prior,run,root
from stage_course import stage,m
from cpu_course import deploy

zone=t/"tpu-zone-replacement"

def verify_following_interval(start, spec, fence):
    """Keep collecting on the intact learner until its next funded launch installs the verified observer."""
    fcntl.flock(fence,fcntl.LOCK_UN)
    issue=read(here/"initial-observer-issue.json")
    revision=read(here/"observer-revision.json")
    assert issue["pid"]==start["pid"] and issue["observer"]==revision["parent"]
    public=run/"performance_5000"
    while True:
        for f in public.glob("continuation-*/g4-started.json"):
            new=read(f)
            if (new["source_pid"],new["boot"])!=(start["pid"],start["boot"]):continue
            folder=f.parent
            next_spec=read(folder/"g4-release.json")
            assert next_spec["parent"]==spec["bundle"] and new["release"]==next_spec["bundle"]
            assert new["native"]==spec["native"] and new["cap"]>start["cap"]
            assert read(folder/"staged.json")["observer_sha"]==revision["candidate"]
            proofs=("g4-admission","g4-first-eval","g4-cold-restore")
            for name in proofs:
                path=folder/(name+".json")
                if path.is_file() and not (here/path.name).is_file():
                    proof=read(path)
                    if name=="g4-admission":assert proof["pid"]==new["pid"] and len(proof["ranks"])==14
                    record(name,dict(proof,admitted_release=new["release"],initial_pid=start["pid"],interval=folder.name))
            if all((here/(label+".json")).is_file() for label in proofs):
                subprocess.run([sys.executable,str(here/"sync_course.py")],check=True,timeout=180)
                return new,next_spec
        time.sleep(10)

def main():
    with (here/"roll.lock").open("a") as lock,(zone/"runtime-handoff.lock").open("a") as fence:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not all((here/(n+"-suite.json")).is_file() for n in ("public","g4","tpu")):
            time.sleep(10)
        while True:
            fcntl.flock(fence,fcntl.LOCK_EX)
            if ((here/"roll-claim.json").is_file() or not (zone/"matched-g4.json").is_file()
                    or (zone/"same-zone-direct-measured.json").is_file()):break
            fcntl.flock(fence,fcntl.LOCK_UN);time.sleep(18)
        ownership=read(m.c/"campaign-ownership.json")
        binding=read(m.c/"active-direct-state.json")
        for role,node in (("g4",m.leader),("tpu",m.name)):
            assert binding[role+"_boot"]==ownership["colab"][node]["boot"]
            release=read(here/(role+"-release.json"))
            suite=read(here/(role+"-suite.json"))
            assert (suite["bundle"],suite["native"])==(release["bundle"],release["native"])
        spec=read(here/"g4-release.json")
        cut=here/"roll-claim.json"
        if not cut.is_file():
            old=m.current_learner()
            assert (old["boot"],old["release"],old["config_sha"])==(binding["g4_boot"],spec["parent"],spec["previous_config"])
            record("roll-claim",dict(learner=old,tpu_boot=binding["tpu_boot"],at=time.time()))
        old=read(cut)["learner"]
        if not (here/"g4-started.json").is_file():stage("g4")
        for role in ("gce","aws"):
            stage(role)
            deploy(role)
        sys.path.insert(0,str(t/"glade-lesson"))
        import tpu_roll
        tpu_roll.direct=Path(binding["directory"])
        tpu_roll.manage(here,read(here/"tpu-release.json"),lambda:stage("tpu"),record)
        sys.path.insert(0,str(t/"macro-cuts"))
        import roll_cut as gate
        gate.here=here;gate.record=record
        gate.origin=gate.previous.old=old;gate.spec=gate.previous.spec=spec;gate.pred=read(prior/"g4-release.json")
        if not (here/"g4-plan.json").is_file():
            assert m.current_learner()["pid"]==old["pid"]
            gate.prepare({"shadowverse_boss_curriculum":True})
        start=read(here/"g4-started.json") if (here/"g4-started.json").is_file() else gate.activate()
        if (here/"initial-observer-issue.json").is_file():
            start,spec=verify_following_interval(start,spec,fence)
        else:
            gate.verify(start)
        cfg=json.loads(m.remote(m.leader,"""from pathlib import Path
import json
p=Path('/content/sv_rl/runs/forestcraft')
c=json.loads((p/'config.json').read_bytes());s=json.loads((p/'archetypes_state.json').read_bytes());status=json.loads((p/'status.json').read_bytes())
print(json.dumps(dict(enabled=c['shadowverse_boss_curriculum'],phase=s['phase'],epoch=s['epoch'],focus=s['focus'],
                      version=status['version'],total_steps=status['total_steps'],pid=status['pid'])))"""))
        assert cfg["enabled"] and cfg["pid"]==start["pid"]
        owner=read(m.c/"campaign-ownership.json")
        assert owner["colab"][m.leader]["boot"]==start["boot"] and owner["learner_session"]==m.leader
        owner["colab"][m.leader]["release"]=spec["bundle"];m.save(m.c/"campaign-ownership.json",owner)
        proof=read(here/"g4-admission.json")
        record("online",dict(config=cfg,checkpoint=read(here/"g4-fenced.json")["sha"],resumed_checkpoint=start["sha"],
            release=spec["bundle"],learner=start["pid"],
            native=spec["native"],ranks=proof["ranks"],tpu=read(here/"tpu-admission.json")["ppid"],at=time.time()))
if __name__=="__main__":main()
