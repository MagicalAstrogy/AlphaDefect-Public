"""Apply the second course to each role's accepted sources, preserving its inference and sampler changes."""
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
t = here.parent
sys.path.insert(0, str(t/"arrow-release"))
import package_arrow as package

read, save, sha = package.read, package.save, package.sha
root, run = package.root, package.run
out = run/"performance_5000/shadowverse-bosses"
candidate = here/"candidate"
student = ("actor", "archetypes", "config", "solver_pool")
trainer = ("train", "evaluator", "checkpoint_io")
prefix = "game-v0.114.0/"
entry = "engine/Sts2Headless/bin/Release/net9.0/"
prior = t/"saved-property-registration"

def record(name, value):
    for folder in (here, out):
        save(folder/(name+".json"), value)

def integrate_file(role, name, deployed):
    """Keep a local merge base for reproducible rebuilds after publishing the project source."""
    new = candidate/name
    base = here/"before"/name
    if not base.is_file():
        base.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(root/name,base)
    dst = here/"roles"/role/name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if sha(base) == sha(deployed):
        data = new.read_bytes()
    else:
        result = subprocess.run(["git","merge-file","-p",str(deployed),str(base),str(new)],capture_output=True)
        if result.returncode:
            raise RuntimeError(f"Conflicting {role} changes in {name}")
        data = result.stdout
    if name.endswith(".py"):
        compile(data,name,"exec")
    dst.write_bytes(data)
    return data

def build():
    refs = read(here/"cpu-reference-files.json")
    standard = read(prior/"g4-release.json")
    native = sha(here/"published/Sts2Headless.dll")
    assert sha(package.tree("g4",standard)/prefix/entry/"Sts2Headless.dll") == standard["native"]
    parent_sources=read(Path(standard["directory"])/"source-hashes.json")
    native_sources={}
    for path in (candidate/"engine/Sts2Headless").rglob("*.cs"):
        rel=str(path.relative_to(candidate/"engine/Sts2Headless"))
        if rel.split("/")[0] in ("obj","bin"):continue
        original=parent_sources.get(rel);new=sha(path)
        if original!=new:native_sources[rel]=[original,new]
    assert {"ShadowverseBosses.cs","Engine/Obs/ShadowverseBossPanel.cs"} <= native_sources.keys()
    for role in ("gce","aws","g4","tpu"):
        if role in ("gce","aws"):
            inc=read(here/(role+"-source.json"))
            changed={}
            for module in student:
                rel=f"python/sts2rl/{module}.py";old=Path(refs[inc["mods"][module]])
                data=integrate_file(role,rel,old)
                changed[rel]=dict(before=sha(old),after=hashlib.sha256(data).hexdigest())
            record(role+"-code",dict(native=native,previous=standard["native"],changes=changed,boot=inc["boot"],role=role))
            continue
        old = read(prior/(role+"-release.json"))
        tree=package.tree(role,old);project=tree/prefix
        parts={}
        mods=student+trainer if role=="g4" else student
        for module in mods:
            rel=f"python/sts2rl/{module}.py"
            parts[prefix+rel]=integrate_file(role,rel,project/rel)
        for rel in ("python/tests/test_forestcraft_boss_panel.py",):
            parts[prefix+rel]=(candidate/rel).read_bytes()
        if role=="g4":
            for rel in ("python/tests/test_forestcraft_boss_stage.py","tools/colab/verify_forestcraft_mastery.py"):
                parts[prefix+rel]=(candidate/rel).read_bytes()
            cfg=read(tree/old["config_member"])
            assert not cfg.get("shadowverse_boss_curriculum") and cfg["rolling_archetypes"] and cfg["stop_on_archetype_mastery"]
            ordered={}
            for key,val in cfg.items():
                ordered[key]=val
                if key=="stop_on_archetype_mastery":ordered["shadowverse_boss_curriculum"]=True
            assert ordered==dict(cfg,shadowverse_boss_curriculum=True)
            parts[old["config_member"]]=json.dumps(ordered,ensure_ascii=False,indent=2).encode()
        for name in ("Sts2Headless.dll","Sts2Headless.pdb"):
            parts[prefix+entry+name]=(here/"published"/name).read_bytes()
        index=read(Path(old["directory"])/"file-hashes.json")
        package.native_image(role,old,parts,work=here,write=record,native=native,source_changes=native_sources,
                             added=set(parts)-index.keys(),tpu_package="shadowverse-boss-release")
    record("source-changes",native_sources)

if __name__=="__main__":
    build()
