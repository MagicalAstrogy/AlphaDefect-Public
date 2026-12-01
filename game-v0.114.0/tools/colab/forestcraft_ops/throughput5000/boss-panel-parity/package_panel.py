"""Build the shared-boss panel revision on the verified learner and each collector's own runtime."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"shadowverse-bosses"))
from package_course import package,read,save,sha,run,root,entry,prefix,here as course
from stage_course import m

out=run/"performance_5000/boss-panel-parity"
tests={"python/tests/test_forestcraft_boss_panel_states.py":here/"test_forestcraft_boss_panel_states.py",
       "python/tests/fixtures/forestcraft_boss_panel_states.py":here/"runtime_probe.py"}
def record(name,data):
    for d in (here,out):save(d/(name+".json"),data)

def parents():
    path=here/"parents"
    if not (path/"g4-release.json").is_file():
        sys.path.insert(0,str(t/"finite-continuation"))
        from package_limit import incumbent
        start,g4=incumbent()
        admission=read(course/"g4-admission.json")
        assert admission["pid"]==start["pid"] and admission["native_sha"]==g4["native"]
        assert read(course/"cluster-direct.json")["release"]==g4["bundle"]
        tp=read(course/"tpu-release.json")
        assert read(t/"tpu-v6e1/active-collector.json")["release_field"]==tp["bundle"]
        save(path/"tpu-release.json",tp);save(path/"g4-release.json",g4)
    return {r:read(path/(r+"-release.json")) for r in ("g4","tpu")}

def reference(g4):
    image=package.tree("g4",g4);project=image/prefix
    native=here/"published/Sts2Headless.dll"
    env=dict(os.environ,STS2_GAME_DIR=str(project/"game/v0.114.0"),STS2_DOTNET=str(image/"dotnet/dotnet"),
        STS2_DLL=str(native),STS2_VOCAB=str(project/"engine/catalog/vocab.txt"),DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1")
    check=subprocess.run([sys.executable,"-I",str(here/"runtime_probe.py"),str(project)],env=env,
                         capture_output=True,text=True,timeout=180)
    if check.returncode:raise RuntimeError(check.stderr[-1100:])
    q=json.loads(check.stdout)
    assert q["native"]==sha(native) and q["stun_damage"]==[0,12] and all(n>0 for n in q["survivor_decisions"])
    record("reference",q)
    before,after=[read(here/(name+".json")) for name in ("before","final")]
    assert before["native"]==g4["native"] and after["native"]==q["native"]
    summary=[]
    for old,new in zip(before["battles"],after["battles"],strict=True):
        assert old["actions"]==new["actions"]
        pairs=list(zip(old["positions"],new["positions"],strict=True))
        for left,right in pairs:assert all(left[k]==right[k] for k in ("enemies","done","stuck"))
        missing=sum(left["hand"]==0 and right["hand"]>0 for left,right in pairs)
        summary.append(dict(first=old["first"],decisions=len(old["actions"]),restored_hand_decisions=missing))
    assert summary[0]["restored_hand_decisions"]>0 and summary[1]["restored_hand_decisions"]==0
    record("rules",dict(native=q["native"],parent=g4["native"],two_body_runs=summary,
                        reference=q,stun=read(here/"stun.json")["cases"]))

def build():
    prev=parents()
    reference(prev["g4"])
    native=sha(here/"published/Sts2Headless.dll");engine=here/"candidate/engine/Sts2Headless"
    pins=read(Path(prev["g4"]["directory"])/"source-hashes.json")
    changes={name:[h,sha(engine/name)] for name,h in pins.items() if sha(engine/name)!=h}
    assert set(changes)=={"Engine/Obs/Creatures.cs","Engine/Obs/ShadowverseBossPanel.cs"}
    record("source-changes",changes)
    for role,old in prev.items():
        parts={prefix+n:path.read_bytes() for n,path in tests.items()}
        for name in ("Sts2Headless.dll","Sts2Headless.pdb"):
            parts[prefix+entry+name]=(here/"published"/name).read_bytes()
        idx=read(Path(old["directory"])/"file-hashes.json")
        package.native_image(role,old,parts,work=here,write=record,native=native,source_changes=changes,
                             added=set(parts)-idx.keys(),tpu_package="boss-panel-parity-release")
    for role in ("gce","aws"):
        old=read(course/(role+"-source.json"));admission=read(course/(role+"-admission.json"))
        started=read(course/(role+"-process.json"));pre=read(course/(role+"-preflight.json"))
        assert admission["pid"]==started["pid"] and admission["native"]==prev["g4"]["native"]
        old.update(project=started["sampler_directory"],pid=started["pid"],native_dir=pre["directory"],native=admission["native"])
        record(role+"-source",old)
        record(role+"-code",dict(role=role,boot=old["boot"],native=native,changes={}))

if __name__=="__main__":
    if sys.argv[1:]==["build"]:build()
    elif sys.argv[1:]==["ordinary"]:
        while not (here/"public-suite.json").is_file():
            if subprocess.run(["systemctl","--user","is-failed","--quiet","forestcraft-panel-parity-public"]).returncode==0:
                raise RuntimeError("The project regression suite failed")
            time.sleep(8)
        import ordinary_trajectories
        ordinary_trajectories.main(parents()["g4"],read(here/"g4-release.json"),record)
    else:
        role=sys.argv[1];assert role in ("g4","tpu")
        package.suite(role,work=here,write=record,expected=read(course/(role+"-suite.json"))["passed"]+2)
