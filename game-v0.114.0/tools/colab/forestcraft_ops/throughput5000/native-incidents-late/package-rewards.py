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
base=w.parent/'native-profile/release-listeners';dest=w/'release-room-rewards';dest.mkdir(exist_ok=True)
src=w/'reward-fixed'
root=PROJECT_ROOT
proof=w/'fixed-v2/result.json'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,v):
    tmp=p.with_suffix('.next');tmp.write_text(json.dumps(v,indent=2)+'\n');os.replace(tmp,p)
baseinfo=read(base/'manifest.json');archive=base/'forestcraft-listeners.tar.gz'
assert sha(archive)==baseinfo['bundle']
entry='game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/'
changed={entry+f:(src/'publish'/f).read_bytes() for f in ('Sts2Headless.dll','Sts2Headless.pdb')}
assert [(v['version'],v['stuck'],v['decision']) for v in read(proof)]==[(2095,True,0),(2415,False,5)]
assert '23 passed' in (w/'source-tests.log').read_text()
for f in ('python/tests/test_forestcraft.py','python/tests/fixtures/forestcraft_rewards.json'):
    changed['game-v0.114.0/'+f]=(root/f).read_bytes()
original=read(base/'file-hashes.json');expected=original.copy()
for rel,data in changed.items():
    expected[rel]=[hashlib.sha256(data).hexdigest(),original[rel][1]]
assert all(expected[rel]!=original[rel] for rel in changed)
out=dest/'forestcraft-room-rewards.tar.gz';temp=out.with_suffix('.part')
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
assert all(sha(root/'engine/Sts2Headless'/rel)==digest for rel,digest in sources.items())
save(dest/'file-hashes.json',expected);save(dest/'manifest.json',manifest);save(dest/'source-hashes.json',sources)
print(manifest,flush=True)
