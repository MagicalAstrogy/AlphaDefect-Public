import io,gzip,hashlib,importlib,json,sys,tarfile
from pathlib import Path
from package_course import here,t,record,read,sha,package,prior

sys.path.insert(0,str(t/"tpu-v6e1"))
m=importlib.import_module("tpu-control")


def stage(role, *, directory=here, parents=prior, write=record):
    owner=read(m.c/"campaign-ownership.json");expected=read(directory/"reference.json")
    native=expected["native"]
    settings=dict(role=role,native=native,expected=expected,previous=read(parents/"g4-release.json")["native"],campaign=owner["tag"])
    files={"runtime_probe.py":(directory/"runtime_probe.py").read_bytes()}
    if role in ("g4","tpu"):
        node=owner["learner_session"] if role=="g4" else owner["tpu_session"]
        old=read(parents/(role+"-release.json"));new=read(directory/(role+"-release.json"))
        image=package.tree(role,new);folder=Path(new["directory"])
        files.update({k:(image/k).read_bytes() for k in new["changed"]})
        files["file-hashes.json"]=(folder/"file-hashes.json").read_bytes()
        files["manifest.json"]=(folder/("manifest.json" if role=="g4" else "release.json")).read_bytes()
        settings.update(boot=owner["colab"][node]["boot"],parent=new["parent"],bundle=new["bundle"],config_member=new["config_member"],
                        config_hash=new["config_sha"],source_stage=old["runtime_stage"],runtime_stage=new["runtime_stage"],count=new["files"],changes=new["changed"])
        if role=="g4":
            live=m.current_learner()
            assert (live["boot"],live["release"])==(settings["boot"],old["bundle"])
            settings["pid"]=live["pid"]
    else:
        node=role;inc=read(directory/(role+"-source.json"));changes=read(directory/(role+"-code.json"))["changes"]
        settings.update(boot=inc["boot"],incumbent=inc,changes=changes)
        files.update({rel:(directory/"roles"/role/rel).read_bytes() for rel in changes})
        for n in ("Sts2Headless.dll","Sts2Headless.pdb"):files[n]=(directory/"published"/n).read_bytes()
    proof=directory/(role+"-preflight.json")
    if proof.is_file():
        q=read(proof);assert q["boot"]==settings["boot"] and q["native"]==native
        return q
    settings["payload"]={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    pack=io.BytesIO()
    with tarfile.open(fileobj=pack,mode="w:gz") as archive:
        for name,data in files.items():
            item=tarfile.TarInfo(name);item.size=len(data);archive.addfile(item,io.BytesIO(data))
    common=(t/"glade-lesson/stage_guest.py").read_text().split("def main(plan):")[0]
    body="plan="+repr(settings)+"\n"+common+"\n"+(here/"stage_guest.py").read_text()
    q=json.loads(m.remote(node,body,pack.getvalue(),timeout=320))
    assert q["native"]==native and q["probe"]["visible_sha"]==expected["visible_sha"]
    q["upload_bytes"]=pack.tell();write(role+"-preflight",q)
    return q

if __name__=="__main__":stage(sys.argv[1])
