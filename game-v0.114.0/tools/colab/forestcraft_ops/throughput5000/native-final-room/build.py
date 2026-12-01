"""Build and verify the cumulative native fix and its exact, resumable training image."""
import copy
import gzip
import hashlib
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

d=Path(__file__).resolve().parent;t=d.parent;c=t.parent
sys.path.insert(0,str(c/"ritsu-06161"))
from stage import root,save
base=t/"cpu-profile/release-identity";reference=base/"extracted";game=reference/"game-v0.114.0"
native=t/"native-profile";private=native/"final-room";private.mkdir(exist_ok=True)
release=d/"release";release.mkdir(exist_ok=True)
proof=root/"python/runs/forestcraft_colab/performance_5000/native-final-room"
py=TRAINING_PYTHON
def load(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def invoke(args,log,env=None,cwd=root,expected=0):
    with (d/log).open("wb") as stream:
        cp=subprocess.run(args,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if cp.returncode!=expected:raise RuntimeError(log+" exit "+str(cp.returncode))
native_relative="game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/"
previous=load(base/"manifest.json")
oldfile=reference/(native_relative+"Sts2Headless.dll")
assert sha(oldfile)==previous["files"][native_relative+"Sts2Headless.dll"]
for n in ("game_version.txt","Directory.Build.props","Directory.Build.targets"):
    (private/"engine").mkdir(parents=True,exist_ok=True);shutil.copy2(root/"engine"/n,private/"engine"/n)
project=private/"engine/Sts2Headless"
shutil.copytree(root/"engine/Sts2Headless",project,dirs_exist_ok=True,ignore=shutil.ignore_patterns("bin","obj"))
def hashes_of_tree(directory):
    return {str(f.relative_to(directory)):sha(f) for f in directory.rglob("*") if f.suffix in (".cs",".csproj") and not {"bin","obj"}.intersection(f.relative_to(directory).parts)}
sources=hashes_of_tree(project);prior_sources=load(base/"source-hashes.json")
assert sources.keys()==prior_sources.keys() and {k for k in sources if sources[k]!=prior_sources[k]}=={"Engine/RunSession.cs"}
assert sources==hashes_of_tree(root/"engine/Sts2Headless")
publish=private/"publish"
invoke(["dotnet","publish","engine/Sts2Headless","-c","Release","-r","linux-x64","--self-contained","false","-p:PublishReadyToRun=true","-p:RuntimeFrameworkVersion=9.0.23","-p:Sts2GameDir="+str(game/"game/v0.114.0"),"-o",str(publish)],"publish.log",cwd=private)
env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",
         STS2_DOTNET=str(reference/"dotnet/dotnet"),DOTNET_ROOT=str(reference/"dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),
         STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),PYTHONPATH=str(root/"python"))
test=[py,"-m","pytest","-q","python/tests/test_forestcraft.py"]
invoke(test+["-k","final_boss_rewards_and_ending_after_moelle"],"baseline-regression.log",dict(env,STS2_DLL=str(oldfile)),expected=1)
assert "1 failed" in (d/"baseline-regression.log").read_text()
new=publish/"Sts2Headless.dll";env["STS2_DLL"]=str(new)
invoke(test,"source-suite.log",env)
assert "27 passed" in (d/"source-suite.log").read_text()
invoke([py,"-I","-u",str(native/"replay-actor.py"),"final-room","final-room"],"real-v30.log",env)
invoke([py,"-I","-u",str(native/"clone-actor.py"),"final-room"],"real-clones.log",env)
invoke([py,"-I","-c","import sys,importlib;sys.path.insert(0,sys.argv[1]);importlib.import_module('verify-all').verify('final-room')",str(native)],"all-combinations.log",env)
invoke([py,"-I",str(t/"native-incidents-late/replay.py"),"--package",str(reference),"--dll",str(new),"--versions","2095","--label","final-room-active-fault"],"active-error.log",env)
active=load(t/"native-incidents-late/final-room-active-fault/result.json")[0]
assert active["stuck"] and not active["done"] and active["floor"]==33 and active["hp"]==29 and active["action_index"]==440
invoke([py,"-I",str(t/"native-incidents-late/follow-queen.py"),"--dll",str(new),"--out",str(d/"queen-transitions.json")],"queen-transitions.log",env)
transitions=load(d/"queen-transitions.json")
assert [x["decision"] for x in transitions]==[2,5,6,6,6,12] and transitions[-1]["win"] and transitions[-1]["done"]
expected=load(base/"file-hashes.json");changed={native_relative+n:publish/n for n in ("Sts2Headless.dll","Sts2Headless.pdb")}
for n in ("python/tests/test_forestcraft.py","python/tests/fixtures/forestcraft_final_room.json","python/sts2rl/bridge.py","tools/remote/remote_actors.py","tools/remote/collector_relay.py"):
    changed["game-v0.114.0/"+n]=root/n
added={q for q in changed if q not in expected}
assert added=={"game-v0.114.0/python/tests/fixtures/forestcraft_final_room.json"}
for q,f in changed.items():
    digest=sha(f);assert q in added or digest!=expected[q][0]
    expected[q]=[digest,expected[q][1] if q not in added else 0o644]
arc=base/"forestcraft-identity.tar.gz";assert sha(arc)==previous["bundle"]
dest=release/"forestcraft-final-room.tar.gz";tmp=dest.with_suffix(".incoming")
with tmp.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=3) as gz,tarfile.open(fileobj=gz,mode="w|") as tw,tarfile.open(arc,"r|gz") as tr:
    for item in tr:
        rel=item.name.removeprefix("./");member=copy.copy(item)
        if rel in changed:
            member.size=changed[rel].stat().st_size
            with changed[rel].open("rb") as body:tw.addfile(member,body)
        else:tw.addfile(member,tr.extractfile(item) if item.isfile() else None)
    for rel in sorted(added):
        member=tarfile.TarInfo(rel);member.mode=expected[rel][1];member.size=changed[rel].stat().st_size
        with changed[rel].open("rb") as body:tw.addfile(member,body)
os.replace(tmp,dest)
image=release/"extracted";image.mkdir(exist_ok=True)
with tarfile.open(dest,"r:gz") as tf:tf.extractall(image,filter="data")
found={str(f.relative_to(image)) for f in image.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
assert found==set(expected) and all(sha(image/q)==digest and image.joinpath(q).stat().st_mode&0o111==mode&0o111 for q,(digest,mode) in expected.items())
g=image/"game-v0.114.0"
packenv=dict(env,PYTHONPATH=str(g/"python"),STS2_DOTNET=str(image/"dotnet/dotnet"),DOTNET_ROOT=str(image/"dotnet"),STS2_DLL=str(image/(native_relative+"Sts2Headless.dll")),
             STS2_VOCAB=str(g/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(g/"engine/catalog/no_downside_relics.txt"),STS2_GAME_DIR=str(g/"game/v0.114.0"))
invoke(test,"archive-suite.log",packenv,cwd=g)
assert "27 passed" in (d/"archive-suite.log").read_text()
bundle=sha(dest)
manifest=dict(bundle=bundle,base=previous["bundle"],previous_primary=previous["bundle"],files={k:sha(v) for k,v in changed.items()},
              total_files=len(expected),unchanged=len(expected)-len(changed),runtime_version="0.6.16.1")
save(release/"manifest.json",manifest);save(release/"source-hashes.json",sources);save(release/"file-hashes.json",expected)
save(proof/"manifest.json",manifest)
save(proof/"verification.json",dict(baseline_regression_was_detected=True,case="EVAL002",version=3273,old_native=sha(oldfile),
    native=sha(new),bundle=bundle,corrected_native_transitions=transitions,other_live_fight=active,tests_in_archive=27,tests_in_source=27,
    v30=load(native/"actor-replay-final-room/result.json")["frames"],clone_cases=len(load(native/"clone-actor-final-room/result.json")["cases"]),
    coverage=load(native/"verify-final-room/result.json"),native_source_changes=["Engine/RunSession.cs"]))
save(proof/"listener-decision.json",dict(decision="roll-to-cpu-collectors",reason="A native Queen victory followed by the genuine reward screen and all ending dialogues was being counted as a stuck full run. The active-combat fault case still stops."))
print(manifest,flush=True)
