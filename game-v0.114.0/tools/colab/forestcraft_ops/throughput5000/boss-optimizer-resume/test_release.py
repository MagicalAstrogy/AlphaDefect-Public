"""Run the accepted learner's full regression suite on its actual upcoming funded package."""
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"shadowverse-bosses"))
from package_course import here as course, package, read, run, save, sha, root

proof = read(here/"validated.json")
old = read(course/"g4-started.json")
sys.path.insert(0,str(here.parent/"finite-continuation"))
from package_limit import work_dir

work = work_dir(old, int(sys.argv[1]))
release = read(work/"g4-release.json")
assert release["parent"] == proof["ordinary_parent"] and release["native"] == proof["native"]
assert release["changed"]["game-v0.114.0/python/sts2rl/train.py"] == proof["revised_train"]
def write(name, result):
    save(here/(name+".json"),result)
    save(run/"performance_5000/boss-optimizer-resume"/(name+".json"),result)
if sys.argv[2:]==["public"]:
    from integrate_course import atom
    name="python/sts2rl/train.py"
    assert read(here/"g4-suite.json")["bundle"]==release["bundle"]
    assert sha(root/name) in (proof["parent_train"],proof["revised_train"])
    atom(here/"candidate"/name,root/name)
    sys.path.insert(0,str(here.parent/"macro-cuts"))
    import release_cut
    release_cut.suite("public",work=work,write=write,expected=read(course/"public-suite.json")["passed"]+1)
else:
    package.suite("g4",work=work,write=write,expected=read(course/"g4-suite.json")["passed"])
