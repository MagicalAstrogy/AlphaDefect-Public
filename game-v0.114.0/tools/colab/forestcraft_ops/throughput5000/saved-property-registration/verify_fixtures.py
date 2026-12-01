"""Compare the final combined runtime with its parent on the two physical-stage fixtures."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from package_properties import here, y, x, t, read, sha, record

sys.path.insert(0, str(x))
import field_case


def prepare_probe(fixture):
    source = {n:sha(fixture/n) for n in ("Program.cs","Probe.csproj")}
    folder = here/"probe-artifacts"
    names = ("Probe.dll","Probe.deps.json","Probe.runtimeconfig.json")
    receipt = here/"harness.json"
    if receipt.is_file():
        pins = read(receipt)
        assert pins["source"] == source and all(sha(folder/n) == pins["binary"][n] for n in names)
        return
    sdk = shutil.which("dotnet")
    assert sdk, "Building the portable probe requires the installed .NET SDK"
    subprocess.run([sdk,"build",str(fixture/"Probe.csproj"),"-c","Release","-o",str(folder),
                    "-p:BaseIntermediateOutputPath="+str(here/"probe-obj")+os.sep,"-p:NuGetAudit=false","--nologo"],
                   check=True,capture_output=True,timeout=180)
    record("harness",dict(source=source,binary={name:sha(folder/name) for name in names}))


def verify():
    spec=read(here/"g4-release.json")
    before=read(t/"closed-hand/g4-release.json")
    original=Path(before["directory"])/"extracted"
    candidate=Path(spec["directory"])/"extracted"
    project=candidate/"game-v0.114.0"
    native="game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    assert sha(candidate/native)==spec["native"] and sha(original/native)==spec["source_native"]
    os.environ.update(STS2_GAME_DIR=str(project/"game/v0.114.0"),STS2_DOTNET=str(candidate/"dotnet/dotnet"),
                      DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1")
    field_case.configure(project)
    original_case=read(x/"field-case.json")
    historic=read(x/"field-verified.json")
    old=field_case.play(original/native,original_case,True)
    new=field_case.play(candidate/native,original_case,False)
    assert sha(x/"field-case.json")==historic["case_sha"] and old==historic["original"] and new==historic["corrected"]
    fixture=project/"python/tests/fixtures/forestcraft_saved_property/games.json"
    prepare_probe(fixture.parent)
    if not (here/"fixture-healthy.json").is_file():
        sys.path.insert(0,str(y))
        from field_replay import replay
        baseline = replay(original/native,"fixture-healthy",False,cases=read(fixture),write=False)
        baseline["fixture_sha"]=sha(fixture)
        assert not baseline["errors"] and all(row["choices"] and not row["stuck"] for row in baseline["frames"])
        record("fixture-healthy",baseline)
    baseline=read(here/"fixture-healthy.json")
    assert baseline["fixture_sha"]==sha(fixture) and baseline["native"]==spec["source_native"]
    cmd=[sys.executable,"-I",str(here/"probe_properties.py"),str(project),str(candidate/native),str(here/"probe-artifacts/Probe.dll")]
    result=subprocess.run(cmd,input=fixture.read_bytes(),capture_output=True,timeout=200)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-2000:])
    prop=json.loads(result.stdout)
    assert prop["frames"]==[f["frame"] for f in baseline["frames"]] and prop["table"]=={k:baseline["table"][k] for k in prop["table"]}
    record("combined-fixtures",dict(source=spec["source_native"],candidate=spec["native"],selection=historic["case_sha"],
            original=old,corrected=new,repeat_count=len(original_case["invalid_suffix"]),property=prop,property_fixture=sha(fixture)))


if __name__=="__main__":
    verify()
