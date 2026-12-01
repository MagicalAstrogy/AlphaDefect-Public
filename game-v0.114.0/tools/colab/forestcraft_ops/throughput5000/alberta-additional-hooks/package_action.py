"""Build and qualify the card action fix on each role's exact boss-panel runtime."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

here=Path(__file__).resolve().parent
t=here.parent
panel=t/"boss-panel-parity"
sys.path.insert(0,str(panel))
from package_panel import package,read,save,sha,run,root,prefix,entry,tests as panel_tests
from integrate_course import atom

out=run/"performance_5000"/here.name
tests={"python/tests/fixtures/forestcraft_alberta_action.py":here/"runtime_probe.py",
       "python/tests/test_forestcraft_alberta_action.py":here/"test_forestcraft_alberta_action.py"}


def record(name,value):
    for folder in (here,out):save(folder/(name+".json"),value)


def build():
    parents={role:read(panel/(role+"-release.json")) for role in ("g4","tpu")}
    g4=parents["g4"]
    proof=read(here/"comparison.json")
    assert proof["parent"]==g4["native"] and proof["native"]==sha(here/"published/Sts2Headless.dll")
    image=package.tree("g4",g4);project=image/prefix
    env=dict(os.environ,STS2_GAME_DIR=str(project/"game/v0.114.0"),STS2_DOTNET=str(image/"dotnet/dotnet"),
             STS2_DLL=str(here/"published/Sts2Headless.dll"),STS2_VOCAB=str(project/"engine/catalog/vocab.txt"),
             DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1")
    cmd=subprocess.run([sys.executable,"-I",str(here/"runtime_probe.py"),str(project)],env=env,
                       capture_output=True,text=True,check=True,timeout=180)
    ref=json.loads(cmd.stdout)
    assert ref["native"]==proof["native"] and [q["continued"] for q in ref["cases"]]==[True,False,True,True]
    record("reference",ref)
    engine=here/"candidate/engine/Sts2Headless"
    pins=read(Path(g4["directory"])/"source-hashes.json")
    new="AlbertaCalamityAction.cs"
    assert new not in pins
    changes={n:[h,sha(engine/n)] for n,h in pins.items() if sha(engine/n)!=h}
    assert set(changes)=={"Engine/RunSession.cs","ModShim.cs"}
    changes[new]=[None,sha(engine/new)]
    record("source-changes",changes)
    for role,old in parents.items():
        save(here/"parents"/(role+"-release.json"),old)
        parts={prefix+n:path.read_bytes() for n,path in tests.items()}
        for name in ("Sts2Headless.dll","Sts2Headless.pdb"):
            parts[prefix+entry+name]=(here/"published"/name).read_bytes()
        idx=read(Path(old["directory"])/"file-hashes.json")
        package.native_image(role,old,parts,work=here,write=record,native=proof["native"],source_changes=changes,
                             added=set(parts)-idx.keys(),tpu_package="alberta-duplicate-hooks-release")


def public_suite():
    stage=here/"public-tree";project=stage/"python";project.mkdir(parents=True,exist_ok=True)
    for n in ("engine","tools"):
        if not (stage/n).exists():(stage/n).symlink_to(root/n,target_is_directory=True)
    for child in (root/"python").iterdir():
        if child.name in ("tests","runs") or child.name.startswith("."):continue
        link=project/child.name
        if not link.exists():link.symlink_to(child,target_is_directory=child.is_dir())
    if not (project/"tests").is_dir():
        shutil.copytree(root/"python/tests",project/"tests",ignore=shutil.ignore_patterns("__pycache__","*.pyc","bin","obj"))
    for n,src in {**panel_tests,**tests}.items():atom(src,stage/n)
    sys.path.insert(0,str(t/"macro-cuts"));import release_cut
    release_cut.root=stage
    release_cut.suite("public",work=here,write=record,expected=read(panel/"public-suite.json")["passed"]+4)


if __name__=="__main__":
    build()
    for role in ("g4","tpu","public"):
        if (here/(role+"-suite.json")).is_file():continue
        if role=="public":public_suite()
        else:package.suite(role,work=here,write=record,expected=read(panel/(role+"-suite.json"))["passed"]+4)
    import ordinary_trajectories
    ordinary_trajectories.main(read(panel/"g4-release.json"),read(here/"g4-release.json"),record)
