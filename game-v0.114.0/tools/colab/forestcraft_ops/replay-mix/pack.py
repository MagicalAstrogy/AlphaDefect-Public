import os
import hashlib,json,tarfile
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d=Path(__file__).resolve().parent;cache=d.parent
repo=PROJECT_ROOT
base=cache/'forestcraft-obs-final.tar.gz'
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(base)=='be48f3a713890bf5b83ea6b60c3203b35ce0aa78d2a1c0e62aac6557f539c7ad'
names=['python/sts2rl/'+n+'.py' for n in ['actor','archetypes','curriculum','solver_pool']]+['python/tests/test_forestcraft.py']
files={repo.name+'/'+n:repo/n for n in names}
for target,carry in [('overlay.tar.gz',False),('forestcraft-replay.tar.gz',True)]:
 dest=d/target;tmp=dest.with_suffix('.partial')
 with tarfile.open(tmp,'w:gz',compresslevel=3) as out:
  if carry:
   with tarfile.open(base,'r|gz') as source:
    for m in source:
     if m.name not in files:out.addfile(m,source.extractfile(m) if m.isfile() else None)
  for n,path in files.items():out.add(path,arcname=n)
 tmp.replace(dest)
release=d/'forestcraft-replay.tar.gz'
m={'base':sha(base),'bundle':sha(release),'overlay':sha(d/'overlay.tar.gz'),'files':{n:sha(path) for n,path in files.items()}}
with tarfile.open(release) as t:
 for n,h in m['files'].items():assert hashlib.file_digest(t.extractfile(n),'sha256').hexdigest()==h
 t.extractall(d/'extracted',filter='data')
(d/'manifest.json').write_text(json.dumps(m,indent=2));print(m['bundle'])
