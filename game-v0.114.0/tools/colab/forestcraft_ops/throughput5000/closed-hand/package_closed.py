"""Package the native completed-combat fix against the respective G4 and TPU parents."""
import json
import os
from pathlib import Path
import sys
import tempfile

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"arrow-release"))
import package_arrow as images
from package_arrow import read, save, sha, root, run, tree
sys.path.insert(0,str(t/"macro-cuts"))
import release_cut

case=t/"boss-confirmation/tree-transition"
out=run/"performance_5000/closed-hand"
out.mkdir(exist_ok=True)
source_name="Engine/RunSession.cs"
native_dir="engine/Sts2Headless/bin/Release/net9.0"
tests={"python/tests/test_forestcraft_closed_hand.py":case/"test_forestcraft_closed_hand.py",
       "python/tests/fixtures/forestcraft_tree_of_wonders.json":case/"forestcraft_tree_of_wonders.json"}
learner_test="python/tests/test_learner_allocator.py"


def record(name,doc):
    for d in (here,out):save(d/(name+".json"),doc)


def parent(role):
    return read((t/("learner-memory" if role=="g4" else "arrow-release"))/(role+"-release.json"))


def verify():
    trace=read(case/"observed.json")
    state=trace["diagnostic"]["states"]
    measured=read(case/"candidate-state.json")
    controls=read(case/"control-comparison.json")
    assert trace["stock"]["prefix"]==trace["diagnostic"]["prefix"]==measured["prefix"]
    assert controls["source"]==parent("g4")["native"]==parent("tpu")["native"]==trace["stock"]["native"]
    assert len(state)==1 and state[0]["sameWonRoom"] and state[0]["sameRewardRoom"] and state[0]["errors"]==1
    assert not any(state[0][flag] for flag in ("inCombat","starting","pendingCardChoice","inflightFaults","before","atWin"))
    assert measured["native"]==controls["candidate"]==sha(case/"candidate/Sts2Headless.dll")
    assert (measured["hp"],measured["stage"],measured["done"],measured["stuck"])==(73,1,False,False)
    assert [(a["version"],a["stuck"],b["stuck"],a["prefix"]==b["prefix"]) for a,b in controls["differences"]]==[
        (24186,True,False,True),(24813,True,False,True)]
    assert read(case/"successor.json")["terminal"]==dict(hp=0,stage=1,done=True,stuck=False,win=False,steps_after_first=5,wins=1)
    assert all(read(case/f"follow-{v}.json")[-1]["d"]=="MAP" for v in (24186,24813))
    failed=(case/"focused-source.log").read_text().strip().splitlines()[-1]
    passed=(case/"focused-candidate.log").read_text().strip().splitlines()[-1]
    assert failed.startswith("2 failed") and passed.startswith("2 passed")
    pins=read(Path(parent("g4")["directory"])/"source-hashes.json")
    cs=case/"candidate-source/engine/Sts2Headless"
    assert {rel for rel,digest in pins.items() if sha(cs/rel)!=digest}=={source_name}
    return dict(source=controls["source"],candidate=measured["native"],before=pins[source_name],after=sha(cs/source_name),
                managed_game=sha(tree("g4",parent("g4"))/"game-v0.114.0/game/v0.114.0/sts2.dll"),
                tests={k:sha(v) for k,v in tests.items()},matched_frames=77,frame_sha=measured["prefix"],transition=state[0],
                successor=read(case/"successor.json"),full_games={str(v):read(case/f"follow-{v}.json") for v in (24186,24813)},
                controls=controls["controls"],reproduced=controls["reproduced"],control_actions=controls["actions"],
                active_faults_preserved=controls["reproduced"]-len(controls["differences"]),reference=failed,focused=passed)


def integrate():
    proof=verify()
    source=case/"candidate-source/engine/Sts2Headless"/source_name
    changed={**tests,"engine/Sts2Headless/"+source_name:source}
    for name,src in changed.items():
        dest=root/name
        if dest.is_file():
            if sha(dest)==sha(src):continue
            assert src==source and sha(dest)==proof["before"],str(dest)
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as stream:
            tmp=Path(stream.name);stream.write(src.read_bytes());os.fchmod(stream.fileno(),0o644)
        os.replace(tmp,dest)
    record("verified",proof)
    return proof


def build(role,proof):
    before=parent(role)
    assert before["native"]==proof["source"]
    patch={"game-v0.114.0/"+path:src.read_bytes() for path,src in tests.items()}
    added=set(patch)
    if role=="g4":
        train="python/sts2rl/train.py"
        baseline=tree(role,before)/"game-v0.114.0"/train
        assert sha(baseline)==read(t/"learner-memory/lineage.json")["after"][train]
        patch["game-v0.114.0/"+train]=(root/train).read_bytes()
        patch["game-v0.114.0/"+learner_test]=(root/learner_test).read_bytes()
        added.add("game-v0.114.0/"+learner_test)
        recovery=read(t/"learner-memory/g4-index-recovery.json")
        assert abs(recovery["explicit_cuda_probe"]["fraction"]*recovery["explicit_cuda_probe"]["total"]-8192*2**20)<1
        record("allocator-index",dict(before=sha(baseline),after=sha(root/train),test=learner_test,test_sha=sha(root/learner_test),
                                      failed_pid=recovery["failed_launch_pid"],tested_gpu=recovery["explicit_cuda_probe"]))
    for n in ("Sts2Headless.dll","Sts2Headless.pdb"):
        patch["game-v0.114.0/"+native_dir+"/"+n]=(case/"candidate"/n).read_bytes()
    return images.native_image(role,before,patch,work=here,write=record,native=proof["candidate"],
                               source_changes={source_name:(proof["before"],proof["after"])},
                               added=added,tpu_package="closed-hand-compiled-release")


if __name__=="__main__":
    proof=integrate()
    for role in ("g4","tpu"):build(role,proof)
    for role in ("public","g4","tpu"):
        if (here/(role+"-suite.json")).exists():continue
        if role=="public":
            release_cut.suite("public",work=here,write=record,expected=read(t/"learner-memory/public-suite.json")["passed"]+3)
        else:
            folder=t/("learner-memory" if role=="g4" else "arrow-release")
            images.suite(role,work=here,write=record,expected=read(folder/(role+"-suite.json"))["passed"]+2+int(role=="g4"))
