"""Install the exact sources that passed the interactive action comparison and entered real PPO."""
from package_action import here,root,panel,tests,sha,read,record,entry,atom
import sync_course


def sync():
    if not (here/"g4-admission.json").is_file():
        return
    release=read(here/"g4-release.json")
    admission=read(here/"g4-admission.json")
    assert admission["native_sha"]==release["native"] and len(admission["ranks"])==14
    assert read(here/"tpu-admission.json")["native_mappings"]["native"]==release["native"]
    for role in ("g4","tpu","public"):
        assert read(here/(role+"-suite.json"))["native"]==release["native"]
    assert read(here/"comparison.json")["native"]==read(here/"policy-continuation.json")["native"]==release["native"]
    saved={}
    for name,(before,after) in read(here/"source-changes.json").items():
        path="engine/Sts2Headless/"+name
        dest=root/path
        assert (not dest.exists() and before is None) or (dest.is_file() and sha(dest) in (before,after)),path
        assert sha(here/"candidate"/path)==after
        atom(here/"candidate"/path,dest);saved[path]=after
    for path,src in tests.items():
        assert not (root/path).exists() or sha(root/path)==sha(src)
        atom(src,root/path);saved[path]=sha(src)
    for n in ("Sts2Headless.dll","Sts2Headless.pdb"):
        if n.endswith(".dll"):assert sha(root/entry/n) in (release["native"],release["source_native"])
        atom(here/"published"/n,root/entry/n)
    record("public-integrated",dict(project=saved,native=release["native"]))
    sync_course.sync(panel=panel,action=here)


if __name__=="__main__":sync()
