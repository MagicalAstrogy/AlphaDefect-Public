import copy,gzip,hashlib,io,json,os,sys,tarfile,subprocess,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()
TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

d=Path(__file__).resolve().parent;w=d.parent/'native-profile';c=d.parents[1]
base=d.parent/'native-incidents-late/release-room-rewards';src=w/'identity-reset';dest=d/'release-identity';dest.mkdir(exist_ok=True)
root=PROJECT_ROOT
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,v):
 t=p.with_suffix('.pending');t.parent.mkdir(parents=True,exist_ok=True);t.write_text(json.dumps(v,indent=2)+'\n');os.replace(t,p)
def run(binary,target,log,expect=True):
 game=target/'game-v0.114.0';release=base/'extracted' if target==root else target
 if target==root:game=release/'game-v0.114.0'
 test=root/'python/tests/test_forestcraft.py' if target==root else game/'python/tests/test_forestcraft.py'
 env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(test.parents[1]),
          STS2_DOTNET=str(release/'dotnet/dotnet'),STS2_DLL=str(binary),STS2_GAME_DIR=str(game/'game/v0.114.0'),STS2_VOCAB=str(game/'engine/catalog/vocab.txt'),STS2_NO_DOWNSIDE_RELICS=str(game/'engine/catalog/no_downside_relics.txt'))
 cmd=[TRAINING_PYTHON,'-m','pytest','-q',str(test)]+([] if expect else ['-k','run_identity_lifetime'])
 with log.open('wb') as f:proc=subprocess.run(cmd,env=env,cwd=test.parents[2],stdout=f,stderr=subprocess.STDOUT)
 result=log.read_text();assert (proc.returncode==0 and '24 passed' in result) if expect else (proc.returncode==1 and 'objects' in result and '1 failed' in result),log
suite=d/'identity-verification.log'
while '210 combinations complete' not in suite.read_text():
 if 'Traceback' in suite.read_text():raise RuntimeError(suite.read_text()[-700:])
 time.sleep(4)
old=base/'extracted/game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
run(old,root,d/'identity-regression-before.log',False)
run(src/'publish/Sts2Headless.dll',root,d/'identity-full-source-tests.log')
entry='game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/'
changes={entry+name:(src/'publish'/name).read_bytes() for name in ('Sts2Headless.dll','Sts2Headless.pdb')}
test='python/tests/test_forestcraft.py';changes['game-v0.114.0/'+test]=(root/test).read_bytes()
expected=read(base/'file-hashes.json');m=read(base/'manifest.json');arc=base/'forestcraft-room-rewards.tar.gz'
assert digest(arc)==m['bundle']
for rel,data in changes.items():
 assert hashlib.sha256(data).hexdigest()!=expected[rel][0]
 expected[rel]=[hashlib.sha256(data).hexdigest(),expected[rel][1]]
sources={str(q.relative_to(src/'engine/Sts2Headless')):digest(q) for q in sorted((src/'engine/Sts2Headless').rglob('*')) if q.suffix in ('.cs','.csproj') and not {'bin','obj'}.intersection(q.relative_to(src/'engine/Sts2Headless').parts)}
assert all(digest(root/'engine/Sts2Headless'/rel)==h for rel,h in sources.items())
assert set(sources)==set(read(base/'source-hashes.json')) and {n for n,h in sources.items() if read(base/'source-hashes.json')[n]!=h}=={'ModShim.cs'}
archive=dest/'forestcraft-identity.tar.gz';tmp=archive.with_suffix('.pending')
with tmp.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=3) as gz,tarfile.open(fileobj=gz,mode='w|') as output,tarfile.open(arc,'r|gz') as inp:
 for member in inp:
  if member.name in changes:
   item=copy.copy(member);data=changes[member.name];item.size=len(data);output.addfile(item,io.BytesIO(data))
  else:output.addfile(member,inp.extractfile(member) if member.isfile() else None)
os.replace(tmp,archive)
rt=dest/'extracted';rt.mkdir(exist_ok=True)
with tarfile.open(archive) as tf:
 tf.extractall(rt,filter='data');assert {m.name:[digest(rt/m.name),m.mode&0o777] for m in tf if m.isfile()}==expected
run(rt/(entry+'Sts2Headless.dll'),rt,d/'identity-packaged-tests.log')
manifest=dict(bundle=digest(archive),base=m['bundle'],files={n:expected[n][0] for n in changes},total_files=len(expected),unchanged=len(expected)-len(changes),runtime_version='0.6.16.1',previous_primary=read(d.parent/'optimized-v2/manifest.json')['bundle'])
save(dest/'manifest.json',manifest);save(dest/'source-hashes.json',sources);save(dest/'file-hashes.json',expected)
out=root/'python/runs/forestcraft_colab/performance_5000/native-identity';save(out/'manifest.json',manifest)
def experiment(name):return [json.loads(l) for l in (d/('identity-'+name+'.log')).read_text().splitlines() if l.startswith('{')]
save(out/'lifetime-regression.json',dict(original=experiment('original'),corrected=experiment('fixed'),old_signature_parameters=6,game_parameters=7,candidate_raw_frames=read(w/'actor-replay-identity-reset/result.json')['frames'],coverage=read(w/'verify-identity-reset/result.json') if (w/'verify-identity-reset/result.json').exists() else {},clone_cases=len(read(w/'clone-actor-identity-reset/result.json')['cases']),tests=24,old_graph_failed=True,source_hashes=len(sources)))
save(out/'listener-decision.json',dict(decision='roll-to-cpu-collectors',reason='Native Ritsu 0.6.16.1 identity prefix missing on new-run overload; 160 generations held every prior run. Original prefix restores one live run and its 14 identities. All v30 and cross-reset clone regressions passed.'))
print(manifest,flush=True)
