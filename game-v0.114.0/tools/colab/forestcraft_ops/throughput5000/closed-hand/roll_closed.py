"""Roll the verified native engine on the four existing hosts at their current settings."""
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

from package_closed import here,t,root,run,read,record,sha,case,parent,tree
import roll_roles as arrow
import roll_cut as handoff

pred=t/"arrow-release"
memory=t/"learner-memory"
fixture="game-v0.114.0/python/tests/fixtures/forestcraft_tree_of_wonders.json"


def ready():
    return all((here/(k+".json")).is_file() for k in ("public-suite","g4-suite","tpu-suite","expected"))


def checks():
    proof=read(here/"verified.json")
    for role in ("public","g4","tpu"):
        release=read(here/(("g4" if role=="public" else role)+"-release.json"))
        suite=read(here/(role+"-suite.json"))
        assert suite["bundle"]==release["bundle"] and suite["native"]==release["native"]==proof["candidate"]
        assert release["parent"]==parent(release["role"])["bundle"]
    return read(here/"g4-release.json")


def stage(role):
    spec=checks();ref=read(pred/(role+"-preflight.json"))
    desired=read(here/"expected.json")
    if (here/(role+"-preflight.json")).exists():
        r=read(here/(role+"-preflight.json"))
        assert r["probe"]["closed_hand"]==desired and r["native"]==spec["native"]
        return r
    assert ref["native"]==spec["source_native"] and desired["native"]==spec["native"]
    payload={"native_probe.py":(t/"glade-lesson/native_probe.py").read_bytes(),
             "probe_arrow.py":(pred/"probe_arrow.py").read_bytes(),"probe_closed.py":(here/"probe_closed.py").read_bytes()}
    for key in (arrow.prev.GLADE,arrow.arrow_key,fixture):
        payload[key]=(root/key.removeprefix("game-v0.114.0/")).read_bytes()
    plan=dict(role=role,boot=ref["boot"],native=spec["native"],old_native=ref["native"],ritsu=ref["probe"]["ritsu"],
              arrow_fixture=arrow.arrow_key,arrow_expected=dict(ref["probe"]["arrow"],native=spec["native"]),
              closed_fixture=fixture,closed_expected=desired,work_prefix="native-closed-hand-")
    if role in ("g4","tpu"):
        release=read(here/(role+"-release.json"));folder=Path(release["directory"]);image=tree(role,release)
        payload.update({k:(image/k).read_bytes() for k in release["changed"]})
        payload["manifest.json"]=(folder/("manifest.json" if role=="g4" else "release.json")).read_bytes()
        payload["file-hashes.json"]=(folder/"file-hashes.json").read_bytes()
        plan.update(stage=release["runtime_stage"],source_stage=parent(role)["runtime_stage"],parent=release["parent"],
                    bundle=release["bundle"],changes=release["changed"],file_count=release["files"])
        if role=="g4":
            owner=read(memory/"g4-started.json")
            assert owner["release"]==release["parent"] and owner["boot"]==ref["boot"]
            plan["pid"]=owner["pid"]
        else:
            assert (t/"tpu-direct-serving/maintenance").is_file()
    else:
        plan.update(arrow.cpu_role(role))
        native_files={n:(case/"candidate"/n).read_bytes() for n in ("Sts2Headless.dll","Sts2Headless.pdb")}
        plan["changes"]={n:hashlib.sha256(b).hexdigest() for n,b in native_files.items()}
        payload.update(native_files)
    plan["payload"]={n:hashlib.sha256(b).hexdigest() for n,b in payload.items()}
    body=(pred/"stage_guest.py").read_text()
    if role=="g4":node,body=arrow.prev.m.leader,arrow.prev.g4.remote_program(body,plan=plan)
    elif role=="tpu":node,body=arrow.prev.m.name,arrow.prev.m.code(body,plan=plan)
    else:node,body=role,"plan="+repr(plan)+"\n"+body
    result=json.loads(arrow.prev.m.remote(node,body,arrow.prev.overlay(payload),timeout=340))
    assert result["boot"]==ref["boot"] and result["probe"]["closed_hand"]==desired and result["probe"]["arrow"]==plan["arrow_expected"]
    record(role+"-preflight",result)
    return result


def transport(role,body,*args,**kwargs):
    pre=read(here/(role+"-preflight.json"));inc=arrow.cpu_role(role)
    assert pre["boot"]==inc["boot"]
    inc.update(env={"STS2_DLL":str(Path(pre["previous_directory"])/"Sts2Headless.dll")},sha=pre["previous"])
    return arrow.prev.credit(role,body,*args,context=dict(inc=inc,newsha=pre["native"],work_prefix="native-closed-hand-"),**kwargs)


def main():
    with (here/"closed-roll.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not ready() or not (memory/"g4-admission.json").is_file():
            if read(run/"archetypes_state.json")["mastered"]:return
            time.sleep(15)
        # Stage on the three unchanged hosts while the allocator comparison is running.
        for role in ("g4","gce","aws"):
            if read(run/"archetypes_state.json")["mastered"]:return
            stage(role)
        while not all((memory/(k+".json")).is_file() for k in ("g4-cold-restore","g4-first-eval","field-window-3")):
            if read(run/"archetypes_state.json")["mastered"]:return
            time.sleep(20)
        for role in ("gce","aws","tpu"):
            if read(run/"archetypes_state.json")["mastered"]:return
            if role=="tpu":
                arrow.prev.tpu_roll.manage(here,read(here/"tpu-release.json"),lambda:stage(role),record)
            else:
                arrow.prev.cpu_roll.main(role,receipts=here,resolve=checks,transport=transport,write=record,
                                         dropin="zzzzzzz-forestcraft-closed-hand-native.conf")
        if read(run/"archetypes_state.json")["mastered"]:return
        old=read(memory/"g4-started.json");spec=checks()
        handoff.here=here;handoff.record=record
        handoff.origin=handoff.previous.old=old
        handoff.pred=parent("g4");handoff.spec=handoff.previous.spec=spec
        if not (here/"g4-started.json").is_file():
            assert handoff.m.current_learner()["pid"]==old["pid"] and spec["parent"]==old["release"]
            if not (here/"g4-plan.json").is_file():handoff.prepare({},use_configured_cuda=True,observer_revision=read(here/"outcome-observer.json"))
            start=handoff.activate()
        else:start=read(here/"g4-started.json")
        handoff.verify(start)
        sys.path.insert(0,str(t/"checkpoint-io"))
        import field
        field.main(here,record,board_limit_bytes=19_000_000_000)


if __name__=="__main__":main()
