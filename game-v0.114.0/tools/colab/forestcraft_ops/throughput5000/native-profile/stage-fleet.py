"""Stage one validated complete release beside each running Linux role using its current files."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path

w=Path(__file__).resolve().parent;c=w.parents[1]
sys.path.insert(0,str(c/'ritsu-06161'))
from stage import remote,root,save
r=root/'python/runs/forestcraft_colab'
edition=os.environ.get('FORESTCRAFT_ENGINE_RELEASE','listeners')
if edition=='listeners':
    release=w/'release-listeners';out=r/'performance_5000/native-profile';archive=release/'forestcraft-listeners.tar.gz'
    tests=w/'packaged-regressions.log';required_suite='22 passed';before_path=w/'fleet-before.json'
elif edition=='room-rewards':
    work=w.parent/'native-incidents-late';release=work/'release-room-rewards';out=r/'performance_5000/native-rewards'
    archive=release/'forestcraft-room-rewards.tar.gz';tests=work/'packaged-tests.log';required_suite='23 passed';before_path=work/'fleet-before.json'
elif edition=='identity-reset':
    work=w.parent/'cpu-profile';release=work/'release-identity';out=r/'performance_5000/native-identity'
    archive=release/'forestcraft-identity.tar.gz';tests=work/'identity-packaged-tests.log';required_suite='24 passed';before_path=work/'fleet-before-identity.json'
elif edition=='final-room':
    work=w.parent/'native-final-room';release=work/'release';out=r/'performance_5000/native-final-room'
    archive=release/'forestcraft-final-room.tar.gz';tests=work/'archive-suite.log';required_suite='27 passed';before_path=work/'fleet-before.json'
else:raise ValueError('Unknown native release')
def read(p):return json.loads(p.read_text())
manifest=read(release/'manifest.json');expected=read(release/'file-hashes.json')
base=w.parent/'optimized-v2';older=c/'ritsu-06161'
runtime_name='native-'+manifest['bundle'][:12]
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def overlay():
 assert digest(archive)==manifest['bundle'] and required_suite in tests.read_text()
 old=[read(base/'file-hashes.json'),read(older/'file-hashes.json')]
 changed={rel for rel,hash_mode in expected.items() if any(ctrl.get(rel)!=hash_mode for ctrl in old)}
 buf=io.BytesIO()
 with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=2) as tar:
  for n in ('manifest.json','file-hashes.json'):tar.add(release/n,arcname=n,recursive=False)
  for rel in sorted(changed):
   f=release/'extracted'/rel;assert digest(f)==expected[rel][0];tar.add(f,arcname=rel,recursive=False)
 return buf.getvalue()
def stage(node,payload):
 before=next(v for v in read(before_path) if v['node']==node)
 entry=Path(before['entry']);source=next(p.parent for p in entry.parents if p.name=='game-v0.114.0')
 parameters=dict(node=node,required_boot=before['boot'],original=str(source),stage_name=runtime_name,bundle=manifest['bundle'],entry=str(entry))
 code=r"""
from pathlib import Path
import fcntl,hashlib,io,json,os,stat,subprocess,sys,tarfile,tempfile,time
b=Path('/content/sv_rl');w=b/'throughput5000'/stage_name;w.mkdir(parents=True,exist_ok=True)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==required_boot
if node in ('gce','aws'):
 pid=int(subprocess.check_output(['systemctl','show','forestcraft-'+node+'-collector','-p','MainPID','--value']))
else:
 pid=int((b/('forestcraft-job.pid' if node=='sv-elf' else 'collector.pid')).read_text())
proc=Path('/proc')/str(pid);cwd=Path(os.readlink(proc/'cwd'))
a=[os.fsdecode(v) for v in (proc/'cmdline').read_bytes().split(bytes(1)) if v]
assert any(str((cwd/v).resolve())==entry for v in a if v.endswith(('/train_defect.py','/remote_actors.py')))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
with (w/'stage.lock').open('a') as guard:
 fcntl.flock(guard,fcntl.LOCK_EX)
 with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tar:
  m=json.load(tar.extractfile('manifest.json'));expected=json.load(tar.extractfile('file-hashes.json'))
  assert m['bundle']==bundle and len(expected)==m['total_files']
  final=w/'release';active=final.is_dir()
  build=final if active else Path(tempfile.mkdtemp(dir=w,prefix='build-'))
  copied=0
  blobs=set(tar.getnames())-{'manifest.json','file-hashes.json'}
  assert blobs<=set(expected)
  for rel,(digest,mode) in expected.items():
   assert not Path(rel).is_absolute() and '..' not in Path(rel).parts
   f=build/rel
   if not active:
    f.parent.mkdir(parents=True,exist_ok=True)
    if rel in blobs:
     data=tar.extractfile(rel).read();assert hashlib.sha256(data).hexdigest()==digest
     f.write_bytes(data);os.chmod(f,mode);copied+=1
    else:os.link(Path(original)/rel,f)
   assert sha(f)==digest and stat.S_IMODE(f.stat().st_mode)&0o111==mode&0o111,rel
  if not active:os.rename(build,final)
  record=dict(bundle=bundle,source=original,root=str(final),files=len(expected),overlay_files=sorted(blobs),copied=copied,
              boot=required_boot,pid_during_stage=pid,at=time.time())
  if not (w/'staged.json').exists():
   t=w/'staged.pending';t.write_text(json.dumps(record));os.replace(t,w/'staged.json')
  (w/'manifest.json').write_text(json.dumps(m))
  print(json.dumps(record))
"""
 value=json.loads(remote(node,'\n'.join(k+'='+repr(v) for k,v in parameters.items())+'\n'+code,payload,timeout=200,nice=True))
 assert value['files']==len(expected) and value['bundle']==manifest['bundle']
 save(out/'staged'/(node+'.json'),value)
 return node,value
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('nodes',nargs='+');args=ap.parse_args()
 available={v['node'] for v in read(before_path)};assert set(args.nodes)<=available
 payload=overlay()
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  for node,v in pool.map(lambda n:stage(n,payload),args.nodes):print(node,v['files'],v['root'],flush=True)
