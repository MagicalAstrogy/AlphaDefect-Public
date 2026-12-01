"""Build a reproducible learner-only release from the accepted RitsuLib package."""
import copy
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import d as previous, meta, root, save, remote
prefix=root.name
changed=("python/sts2rl/model.py","python/sts2rl/train.py","python/tests/test_forestcraft.py")
stage_name=sys.argv[sys.argv.index("--variant")+1] if "--variant" in sys.argv else "optimized"
assert stage_name in ("optimized","optimized-v2","optimized-v3")
dest=w/stage_name
dest.mkdir(exist_ok=True)


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def build():
    files={prefix+"/"+rel:(root/rel).read_bytes() for rel in changed}
    if stage_name=="optimized-v3":
        name="python/sts2rl/train.py"
        files[prefix+"/"+name]=(w/"source-v3"/name).read_bytes()
    base=previous/"forestcraft-ritsu-06161.tar.gz"
    assert digest(base)==meta["bundle"]
    source=json.loads((previous/"file-hashes.json").read_text())
    hashes=source.copy()
    for name,raw in files.items():
        hashes[name]=[hashlib.sha256(raw).hexdigest(),source[name][1]]
        assert hashes[name]!=source[name]
    out=dest/"forestcraft-ppo.tar.gz"
    tmp=out.with_suffix(".new")
    with tmp.open("wb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",compresslevel=3,mtime=0) as gz,tarfile.open(fileobj=gz,mode="w|") as tf,tarfile.open(base,"r|gz") as old:
        for member in old:
            if member.name in files:
                entry=copy.copy(member);raw=files[member.name];entry.size=len(raw)
                tf.addfile(entry,io.BytesIO(raw))
            else:
                tf.addfile(member,old.extractfile(member) if member.isfile() else None)
    tmp.replace(out)
    build_id=digest(out)
    stage=dest/"extracted"
    stage.mkdir(exist_ok=True)
    with tarfile.open(out) as tf:
        tf.extractall(stage,filter="data")
        assert {m.name:[digest(stage/m.name),m.mode & 0o777] for m in tf if m.isfile()}==hashes
    record=dict(base=meta["bundle"],bundle=build_id,files={name:hashes[name][0] for name in files},unchanged=len(hashes)-len(files),
                runtime_version="0.6.16.1")
    save(dest/"manifest.json",record)
    (dest/"file-hashes.json").write_text(json.dumps(hashes,separators=(",",":")))
    print("built",build_id,len(hashes),flush=True)
    return record


def stage_learner(record):
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w:gz") as tf:
        tf.add(dest/"manifest.json",arcname="manifest.json")
        tf.add(dest/"file-hashes.json",arcname="file-hashes.json")
        for filename in record["files"]:tf.add(dest/"extracted"/filename,arcname=filename,recursive=False)
    script=r"""
import hashlib,io,json,os,stat,sys,tarfile
from pathlib import Path
b=Path('/content/sv_rl');base=b/'ritsu-06161';w=b/'throughput5000'/stage_name;stage=w/'release'
stage.mkdir(exist_ok=True,parents=True)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tar:
 m=json.load(tar.extractfile('manifest.json'));hs=json.load(tar.extractfile('file-hashes.json'))
 assert m['base']==json.loads((base/'staged.json').read_text())['bundle']
 for rel,(digest,mode) in hs.items():
  p=stage/rel;p.parent.mkdir(parents=True,exist_ok=True)
  if rel in m['files']:
   raw=tar.extractfile(rel).read()
   assert hashlib.sha256(raw).hexdigest()==m['files'][rel]==digest
   temp=p.with_name(p.name+'.next');temp.write_bytes(raw);temp.chmod(mode);os.replace(temp,p)
  elif not p.exists():os.link(base/'release'/rel,p)
  with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,rel
 (w/'manifest.json').write_text(json.dumps(m,indent=2))
print(json.dumps(dict(bundle=m['bundle'],files=len(hs),changed=list(m['files']))))
"""
    print(remote("sv-elf","stage_name="+repr(stage_name)+"\n"+script,buf.getvalue(),timeout=150,nice=True).decode(),flush=True)


if __name__=="__main__":
    record=build()
    if "--stage" in sys.argv:stage_learner(record)
