"""Build the combined Jewel Dress-Up and saved-property fixes from each currently deployed native parent."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"arrow-release"))
import package_arrow as images
from package_arrow import root,run,sha,read,save
sys.path.insert(0,str(t/"macro-cuts"))
import release_cut

x=t/"exhaust-selection"
y=t/"native-incidents-late/model-saved-data"
parent=t/"closed-hand"
out=run/"performance_5000/saved-property-registration"
files=["python/tests/test_forestcraft_saved_property.py", *["python/tests/fixtures/forestcraft_saved_property/"+f for f in ("Probe.csproj","Program.cs","games.json")]]
native_source="engine/Sts2Headless/ModShim.cs"


def record(key,obj):
    for folder in (here,out):
        save(folder/(key+".json"),obj)


def build():
    original=read(y/"field-ordinary.json");missing=read(y/"field-missing.json")
    assert original["input"]==missing["input"] and len(missing["errors"])==2
    for tag in ("candidate-ordinary","candidate-missing"):
        repaired=read(y/(tag+".json"))
        assert repaired["input"]==original["input"] and repaired["frames"]==original["frames"]
        assert repaired["table"]["hash"]==original["table"]["hash"] and repaired["table"]["names"]==original["table"]["names"]
    oldlog=(y/"original-regression.log").read_text()
    assert "1 failed, 1 passed" in oldlog and "test_pending_saved_properties_match_normal_table_and_gameplay" in oldlog
    assert "2 passed" in (y/"candidate-regression.log").read_text()
    check=read(x/"field-verified.json")
    assert check["repeated"]==794 and check["source_native"]==original["native"]
    native=sha(y/"published/Sts2Headless.dll")
    src=y/"source/Sts2Headless"
    previous=read(parent/"g4-release.json");pins=read(Path(previous["directory"])/"source-hashes.json")
    delta={n:(h,sha(src/n)) for n,h in pins.items() if sha(src/n)!=h}
    assert set(delta)==set(read(x/"source-changes.json"))|{"ModShim.cs"}
    for n,pair in read(x/"source-changes.json").items():
        assert delta[n]==tuple(pair) and sha(root/"engine/Sts2Headless"/n)==pair[1]
    parts={"game-v0.114.0/"+f:(y/f.removeprefix("python/")).read_bytes() for f in files}
    key="python/tests/test_forestcraft_exhaust_selection.py"
    parts["game-v0.114.0/"+key]=(root/key).read_bytes()
    added=set(parts)
    for n in ("Sts2Headless.dll","Sts2Headless.pdb"):
        parts["game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/"+n]=(y/"published"/n).read_bytes()
    for role in ("g4","tpu"):
        base=read(parent/(role+"-release.json"))
        assert base["native"]==check["source_native"]
        images.native_image(role,base,parts,work=here,write=record,native=native,source_changes=delta,added=added,tpu_package="saved-property-release")
    record("source-changes",delta)
    record("tests",{k.removeprefix("game-v0.114.0/"):sha(y/k.removeprefix("game-v0.114.0/python/")) for k in added if k!="game-v0.114.0/"+key})
    record("regression",dict(source=original["native"],native=native,old_expected_failure=sha(y/"original-regression.log"),
                              candidate_pass=sha(y/"candidate-regression.log"),initial_controls=sha(y/"candidate-missing.json"),
                              cases=read(y/"cohort.json"),combined_selection=sha(x/"field-verified.json")))


def suite(role):
    if (here/(role+"-suite.json")).is_file():return
    expected=read(x/(role+"-suite.json"))["passed"]+2
    (release_cut.suite if role=="public" else images.suite)(role,work=here,write=record,expected=expected)


def install_public():
    check=read(y/"cohort-verified.json")
    native=read(here/"g4-release.json")["native"]
    assert check["candidate"]==native and check["input"]["matched"]==check["stock_stuck"]==416
    assert not check["different_vs_healthy"] and not check["corrected_stuck"]
    assert all(read(here/(role+"-suite.json"))["native"]==native for role in ("g4","tpu"))
    pin=read(here/"source-changes.json")["ModShim.cs"]
    sources={native_source:y/"source/Sts2Headless/ModShim.cs",**{n:y/n.removeprefix("python/") for n in files}}
    for n,src in sources.items():
        dest=root/n
        if dest.is_file() and sha(dest)!=sha(src):
            assert n==native_source and sha(dest)==pin[0]
    for n,src in sources.items():
        dest=root/n
        if dest.exists() and sha(dest)==sha(src):continue
        dest.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
            tmp=Path(f.name);f.write(src.read_bytes());os.fchmod(f.fileno(),0o644)
        os.replace(tmp,dest)
    from verify_fixtures import verify
    if not (here/"combined-fixtures.json").exists():
        verify()
    tested=read(here/"combined-fixtures.json")
    field=read(x/"field-verified.json")
    assert (tested["candidate"],tested["source"],tested["selection"])==(native,field["source_native"],field["case_sha"])
    assert tested["original"]==field["original"] and tested["corrected"]==field["corrected"] and tested["repeat_count"]==field["repeated"]
    record("field-verified",dict(field,native=native,prior_selection_native=field["native"],
                                 property_cohort=check,combined_fixture_sha=sha(here/"combined-fixtures.json")))
    suite("public")

if __name__=="__main__":
    job=sys.argv[1]
    if job=="build":build()
    elif job=="packages":
        for role in ("g4","tpu"):suite(role)
    elif job=="integrate":install_public()
    elif job in ("g4","tpu","public"):suite(job)
    else:raise SystemExit("Expected build, g4, tpu, public or integrate")
