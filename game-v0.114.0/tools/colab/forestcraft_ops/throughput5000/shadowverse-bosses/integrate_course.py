"""Install the tested common source and keep the native and role-specific copies auditable."""
import json,os,shutil,sys,tempfile,time
from pathlib import Path
from package_course import candidate,here,t,read,sha,package,root,prior,student,trainer,record,entry

def atom(src,dst):
    if dst.is_file() and sha(dst)==sha(src):
        return
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as f:
        with src.open("rb") as data:shutil.copyfileobj(data,f)
        os.fchmod(f.fileno(),src.stat().st_mode&0o777);tmp=Path(f.name)
    tmp.replace(dst)

def install():
    std=read(prior/"g4-release.json")
    changes=read(here/"source-changes.json")
    before=here/"before";allowed={}
    for module in student+trainer:
        rel="python/sts2rl/"+module+".py";allowed[rel]=sha(before/rel)
    for rel,(old,_) in changes.items():allowed["engine/Sts2Headless/"+rel]=old
    for rel in ("python/tests/test_forestcraft_boss_stage.py","python/tests/test_forestcraft_boss_panel.py"):
        allowed[rel]=None
    verifier="tools/colab/verify_forestcraft_mastery.py"
    if not (before/verifier).exists():
        (before/verifier).parent.mkdir(exist_ok=True,parents=True);shutil.copy2(root/verifier,before/verifier)
    allowed[verifier]=sha(before/verifier)
    for role in ("g4","tpu"):
        spec=read(here/(role+"-release.json"));suite=read(here/(role+"-suite.json"))
        assert suite["native"]==spec["native"] and suite["bundle"]==spec["bundle"]
    for rel,old in allowed.items():
        path=root/rel;new=sha(candidate/rel)
        assert (path.is_file() and sha(path) in (new,old)) or (old is None and not path.exists()),rel
    for rel in allowed:atom(candidate/rel,root/rel)
    cfg=root/"tools/colab/forestcraft_config.json";st=read(cfg)
    if not st.get("shadowverse_boss_curriculum"):
        shutil.copy2(cfg,before/"tools/colab"/cfg.name);st["shadowverse_boss_curriculum"]=True
        tmp=cfg.with_suffix(".tmp");tmp.write_text(json.dumps(st,indent=2,ensure_ascii=False)+"\n");tmp.replace(cfg)
    for name in ("Sts2Headless.dll","Sts2Headless.pdb"):
        dest=root/entry/name
        if dest.is_file() and not (before/name).is_file():shutil.copy2(dest,before/name)
        atom(here/"published"/name,dest)
    record("public-integrated",dict(native=sha(root/entry/"Sts2Headless.dll"),project={rel:sha(root/rel) for rel in allowed},at=time.time()))
    sys.path.insert(0,str(t/"macro-cuts"))
    import release_cut
    # One extra workstation backup-cadence test and four course/observation regressions.
    release_cut.suite("public",work=here,write=record,expected=read(prior/"public-suite.json")["passed"]+5)

if __name__=="__main__":install()
