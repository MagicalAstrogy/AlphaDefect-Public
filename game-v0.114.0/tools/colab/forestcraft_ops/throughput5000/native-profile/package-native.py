"""Build a complete, immutable runtime from the live Python release and the native canary bytes."""
import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

w=Path(__file__).resolve().parent
base=w.parent/'optimized-v2';dest=w/'release-listeners';dest.mkdir(exist_ok=True)
src=w/'candidate'
root=PROJECT_ROOT
proof=root/'python/runs/forestcraft_colab/performance_5000/native-profile/local-parity.json'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,v):
    tmp=p.with_suffix('.next');tmp.write_text(json.dumps(v,indent=2)+'\n');os.replace(tmp,p)
baseinfo=read(base/'manifest.json');archive=base/'forestcraft-ppo.tar.gz'
assert sha(archive)==baseinfo['bundle']
entry='game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/'
changed={entry+f:(src/'publish'/f).read_bytes() for f in ('Sts2Headless.dll','Sts2Headless.pdb')}
assert hashlib.sha256(changed[entry+'Sts2Headless.dll']).hexdigest()==read(proof)['binary']
original=read(base/'file-hashes.json');expected=original.copy()
for rel,data in changed.items():
    expected[rel]=[hashlib.sha256(data).hexdigest(),original[rel][1]]
assert all(expected[rel]!=original[rel] for rel in changed)
out=dest/'forestcraft-listeners.tar.gz';temp=out.with_suffix('.part')
with temp.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=3) as gz,tarfile.open(fileobj=gz,mode='w|') as tar,tarfile.open(archive,'r|gz') as source:
    for member in source:
        if member.name in changed:
            m=copy.copy(member);data=changed[m.name];m.size=len(data);tar.addfile(m,io.BytesIO(data))
        else:tar.addfile(member,source.extractfile(member) if member.isfile() else None)
os.replace(temp,out)
unpacked=dest/'extracted';unpacked.mkdir(exist_ok=True)
with tarfile.open(out) as t:
    t.extractall(unpacked,filter='data')
    assert {m.name:[sha(unpacked/m.name),m.mode&0o777] for m in t if m.isfile()}==expected
code=src/'engine/Sts2Headless'
sources={str(q.relative_to(code)):sha(q) for q in sorted(code.rglob('*')) if q.suffix in ('.cs','.csproj') and not {'bin','obj'}.intersection(q.relative_to(code).parts)}
manifest=dict(bundle=sha(out),base=baseinfo['bundle'],files={name:expected[name][0] for name in changed},
              total_files=len(expected),unchanged=len(expected)-len(changed),runtime_version='0.6.16.1')
save(dest/'file-hashes.json',expected);save(dest/'manifest.json',manifest);save(dest/'source-hashes.json',sources)
print(manifest,flush=True)
