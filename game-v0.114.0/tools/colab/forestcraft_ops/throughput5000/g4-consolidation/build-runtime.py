"""Package the selected CPU/GPU worker implementation and current wire protocol on the immutable v30 native runtime."""
import copy
import gzip
import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

from controller import d, name, out, read, remote, remote_program, root, save

def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def main():
    original=d.parent/"native-526567384b79"
    src=original/"forestcraft-final-room.tar.gz";prior=read(original/"manifest.json")
    assert sha(src)==prior["bundle"]
    old=read(original/"file-hashes.json");expected=old.copy()
    files=["python/sts2rl/"+n+".py" for n in ("affinity","train","config","actor","features","bridge","weight_delta")]
    files+=["tools/remote/"+n+".py" for n in ("remote_actors","collector_relay","test_collector_relay")]
    files+=["python/tests/test_forestcraft.py"]
    changed={}
    for n in files:
        key="game-v0.114.0/"+n;content=(root/n).read_bytes();digest=hashlib.sha256(content).hexdigest()
        if key not in old or old[key][0]!=digest:
            changed[key]=content;expected[key]=[digest,old.get(key,[None,0o644])[1]]
    temp=Path(tempfile.mkdtemp(dir=d,prefix="runtime-build-"));path=temp/"forestcraft-g4.tar.gz"
    with path.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=3) as gz:
        with tarfile.open(fileobj=gz,mode="w|") as target,tarfile.open(src,"r|gz") as source:
            for item in source:
                if item.name in changed:
                    val=changed[item.name];member=copy.copy(item);member.size=len(val);target.addfile(member,io.BytesIO(val))
                else:target.addfile(item,source.extractfile(item) if item.isfile() else None)
            for n in sorted(set(changed)-set(old)):
                member=tarfile.TarInfo(n);member.mode=expected[n][1];member.size=len(changed[n]);target.addfile(member,io.BytesIO(changed[n]))
    digest=sha(path);folder=d.parent/("native-"+digest[:12])
    extract=temp/"extracted";extract.mkdir()
    with tarfile.open(path) as verify:
        verify.extractall(extract,filter="data")
        assert {m.name:[sha(extract/m.name),m.mode&0o777] for m in verify if m.isfile()}==expected
    manifest=dict(bundle=digest,base=prior["bundle"],previous_primary=prior["bundle"],files={k:expected[k][0] for k in changed},
                  total_files=len(expected),unchanged=len(expected)-len(changed),runtime_version=prior["runtime_version"])
    save(temp/"manifest.json",manifest);save(temp/"file-hashes.json",expected);shutil.copyfile(original/"source-hashes.json",temp/"source-hashes.json")
    if folder.exists():assert sha(folder/path.name)==digest;shutil.rmtree(temp)
    else:temp.rename(folder)
    record=dict(directory=str(folder),manifest=manifest,runtime_stage="throughput5000/"+folder.name)
    save(d/"production-runtime.json",record)
    bundle=io.BytesIO()
    with tarfile.open(fileobj=bundle,mode="w:gz",compresslevel=2) as tf:
        for n,data in changed.items():
            item=tarfile.TarInfo(n);item.size=len(data);tf.addfile(item,io.BytesIO(data))
    code=remote_program('''
import io,tarfile,tempfile
target=b/stage;target.mkdir(exist_ok=True)
src=b/"throughput5000/native-526567384b79/release";dest=target/"release"
if not dest.exists():
 tmp=Path(tempfile.mkdtemp(dir=target));shutil.copytree(src,tmp,copy_function=os.link,symlinks=True,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
 with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
  assert set(tf.getnames())==set(manifest["files"])
  for n,h in manifest["files"].items():
   data=tf.extractfile(n).read();assert hashlib.sha256(data).hexdigest()==h
   file=tmp/n;file.parent.mkdir(exist_ok=True,parents=True);update=file.with_suffix(".stage");update.write_bytes(data);update.chmod(expected[n][1]);os.replace(update,file)
 for n,(h,mode) in expected.items():assert sha(tmp/n)==h and (tmp/n).stat().st_mode&0o111==mode&0o111,n
 tmp.rename(dest)
for n,h in manifest["files"].items():assert sha(dest/n)==h
(target/"manifest.json").write_text(json.dumps(manifest,indent=2));(target/"file-hashes.json").write_text(json.dumps(expected,indent=2))
print(json.dumps(dict(boot=boot,stage=stage,files=len(expected),release=manifest["bundle"],
 native_sha=sha(dest/"game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),at=time.time())))
''',stage=record["runtime_stage"],manifest=manifest,expected=expected)
    # Pass the file index via stdin together with the source delta, so SSH argument limits do not depend on the game catalog.
    marker="expected="+repr(expected)+"\n"
    assert code.count(marker)==1
    code=code.replace(marker,"")
    token="import io,tarfile,tempfile\ntarget="
    assert token in code
    code=code.replace(token,'import io,tarfile,tempfile,struct\nindex_size=struct.unpack("<I",sys.stdin.buffer.read(4))[0]\nexpected=json.loads(sys.stdin.buffer.read(index_size))\ntarget=')
    import struct
    index=json.dumps(expected).encode()
    result=json.loads(remote(name,code,struct.pack("<I",len(index))+index+bundle.getvalue(),timeout=160,nice=True))
    save(out/"production-runtime.json",result)
    print("Verified full local archive and staged G4 release",result)

if __name__=="__main__":main()
