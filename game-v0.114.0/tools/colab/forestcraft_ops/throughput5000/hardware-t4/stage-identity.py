"""Stage the actual current native runtime separately from the frozen hardware comparison."""
import hashlib,io,json,os,subprocess,sys,tarfile,time
from pathlib import Path
d=Path(__file__).resolve().parent;t=d.parent;c=t.parent
sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
node='sv-elf-gpu2';r=root/'python/runs/forestcraft_colab/performance_5000';out=r/'collector-t4'
def read(p):return json.loads(p.read_text())
while not (out/'candidate-native-preflight.json').is_file():
 if (out/'candidate-release.json').exists():sys.exit()
 if 'Traceback' in (d/'driver.log').read_text():raise RuntimeError('Inspect the T4 pilot installer')
 time.sleep(8)
rt=t/'cpu-profile/release-identity';manifest=read(rt/'manifest.json');expected=read(rt/'file-hashes.json');orig=read(t/'optimized-v2/file-hashes.json')
assert set(orig)==set(expected) and (r/'native-identity/cold-recovery.json').is_file()
changed=[n for n,v in expected.items() if v!=orig[n]]
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=2) as tf:
 for n in ('manifest.json','file-hashes.json'):tf.add(rt/n,arcname=n,recursive=False)
 for n in changed:tf.add(rt/'extracted'/n,arcname=n,recursive=False)
owner=read(c/'campaign-ownership.json');boot=owner['colab'][node]['boot']
code=r"""
import fcntl,hashlib,io,json,os,sys,tarfile,tempfile,time
from pathlib import Path
b=Path('/content/sv_rl');candidate=b/'candidate';w=b/'throughput5000'/('native-'+bundle[:12]);w.mkdir(parents=True,exist_ok=True)
assert Path('/proc/self/cgroup').read_text().strip()=='0::/' and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
assert (b/'.forestcraft-campaign-id').read_text().strip()==tag
assert json.loads((candidate/'manifest.json').read_text())['bundle']==base
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with (w/'stage.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
  m=json.load(tf.extractfile('manifest.json'));expected=json.load(tf.extractfile('file-hashes.json'));assert m['bundle']==bundle and len(expected)==m['total_files']
  diff=set(tf.getnames())-{'manifest.json','file-hashes.json'}
  final=w/'release';exists=final.exists();dest=final if exists else Path(tempfile.mkdtemp(dir=w,prefix='stage-'))
  for n,(hash_,mode) in expected.items():
   assert not Path(n).is_absolute() and '..' not in Path(n).parts;p=dest/n
   if not exists:
    p.parent.mkdir(exist_ok=True,parents=True)
    if n in diff:p.write_bytes(tf.extractfile(n).read());os.chmod(p,mode)
    else:os.link(candidate/'release'/n,p)
   assert sha(p)==hash_ and (p.stat().st_mode&0o111)==(mode&0o111)
  if not exists:os.rename(dest,final)
  for n in ('manifest.json','file-hashes.json'):(w/n).write_bytes(tf.extractfile(n).read())
  rec=dict(boot=boot,bundle=bundle,verified_files=len(expected),original=base,changed=sorted(diff),root=str(final),at=time.time())
  (w/'staged.json').write_text(json.dumps(rec));print(json.dumps(rec))
"""
params=dict(tag=owner['tag'],boot=boot,bundle=manifest['bundle'],base=read(t/'optimized-v2/manifest.json')['bundle'])
rec=json.loads(remote(node,'\n'.join(k+'='+repr(v) for k,v in params.items())+'\n'+code,buf.getvalue(),timeout=150))
save(out/'training-runtime-staged.json',rec);print(rec['bundle'],rec['verified_files'],flush=True)
