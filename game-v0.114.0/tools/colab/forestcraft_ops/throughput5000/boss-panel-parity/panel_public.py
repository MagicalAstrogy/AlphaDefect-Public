"""Run the full project suite against the new binary while the live learner continues on its approved version."""
from pathlib import Path
import shutil
import subprocess
import sys
import time
from package_panel import course,here,package,read,record,root,t,tests
from integrate_course import atom

def main():
    while not (here/"tpu-suite.json").is_file():
        if subprocess.run(["systemctl","--user","is-failed","--quiet","forestcraft-panel-parity-tests"]).returncode==0:
            raise RuntimeError("The packaged regression suite failed")
        time.sleep(8)
    stage=here/"public-tree"
    project=stage/"python"
    project.mkdir(parents=True,exist_ok=True)
    for name in ("engine","tools"):
        if not (stage/name).exists():(stage/name).symlink_to(root/name,target_is_directory=True)
    for source in (root/"python").iterdir():
        if source.name in ("tests","runs") or source.name.startswith("."):continue
        link=project/source.name
        if not link.exists():link.symlink_to(source,target_is_directory=source.is_dir())
    if not (project/"tests").is_dir():
        shutil.copytree(root/"python/tests",project/"tests",ignore=shutil.ignore_patterns("__pycache__","*.pyc","bin","obj"))
    for rel,src in tests.items():atom(src,stage/rel)
    sys.path.insert(0,str(t/"macro-cuts"))
    import release_cut
    release_cut.root=stage
    previous_count=read(t/"boss-optimizer-resume/public-suite.json")["passed"]
    release_cut.suite("public",work=here,write=record,expected=previous_count+len(tests))

if __name__=="__main__":main()
