"""Use one already-serving CPU machine for a bounded per-process comparison after the field measurement."""
import argparse,gzip,hashlib,io,json,os,subprocess,sys,tarfile,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1]
sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
report=root/'python/runs/forestcraft_colab/performance_5000';node='aws'
def main():
 while not (report/'native-profile/cpu-canary-comparison.json').is_file():time.sleep(20)
 data=d.parent/'corpus/parity-corpus.pkl'
 files={'observations.pkl':data.read_bytes(),'real-forward.py':(d/'real-forward.py').read_bytes()};hashes={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
 buf=io.BytesIO()
 with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=2) as tf:
  for k,v in files.items():
   ti=tarfile.TarInfo(k);ti.size=len(v);tf.addfile(ti,io.BytesIO(v))
 script=r"""
import fcntl,hashlib,io,json,os,shlex,shutil,subprocess,sys,tarfile,time
from pathlib import Path
b=Path('/content/sv_rl');w=b/'throughput5000/cpu-grouping-bench';w.mkdir(exist_ok=True,parents=True)
with (w/'start.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if (w/'enqueued.json').is_file():print((w/'enqueued.json').read_text());sys.exit()
 p=int(subprocess.check_output(['systemctl','show','forestcraft-aws-collector','-p','MainPID','--value']))
 pp=Path('/proc')/str(p);args=[os.fsdecode(v) for v in (pp/'cmdline').read_bytes().split(bytes(1)) if v];cwd=Path(os.readlink(pp/'cwd'))
 assert args[args.index('--rank0')+1]=='600' and args[args.index('--device')+1]=='cpu'
 entry=next(cwd/v for v in args if v.endswith('/remote_actors.py'));src=entry.parents[2]
 cfg=cwd/args[args.index('--config')+1];weight=cwd/args[args.index('--weights')+1] if '--weights' in args else Path('/dev/shm/sts2rl_remote.pt')
 env=dict(os.fsdecode(v).split('=',1) for v in (pp/'environ').read_bytes().split(bytes(1)) if b'=' in v)
 exe=shutil.which(args[0],path=env.get('PATH')) or args[0];assert os.path.samefile(exe,pp/'exe')
 assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
 frozen=w/'actor.pt';tmp=w/'actor.incoming'
 with weight.open('rb') as a,tmp.open('wb') as f:shutil.copyfileobj(a,f,length=1<<20)
 os.replace(tmp,frozen)
 with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
  assert set(tf.getnames())==set(hashes)
  for n,h in hashes.items():
   blob=tf.extractfile(n).read();assert hashlib.sha256(blob).hexdigest()==h
   (w/n).write_bytes(blob)
 env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
 run=['nice','-n','19','timeout','--kill-after=20s','10m',exe,'-I','-u',str(w/'real-forward.py'),'--root',str(src),'--weights',str(frozen),'--config',str(cfg),'--data',str(w/'observations.pkl'),'--output',str(w/'result.json')]
 with (w/'benchmark.log').open('wb') as log:
  proc=subprocess.Popen(run,env=env,cwd=cwd,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 rec=dict(pid=proc.pid,parent_collecting=p,root=str(src),boot=boot,started=time.time())
 (w/'enqueued.json').write_text(json.dumps(rec));print(json.dumps(rec))
"""
 fleet=json.loads((d.parent/'native-profile/fleet-before.json').read_text());boot=next(v['boot'] for v in fleet if v['node']==node)
 receipt=json.loads(remote(node,'hashes='+repr(hashes)+'\nboot='+repr(boot)+'\n'+script,buf.getvalue(),timeout=120))
 save(report/'cpu-collectors/actual-fp32-benchmark-start.json',receipt)
 print('Started bounded comparison on the active CPU host',receipt['pid'],flush=True)
 end=time.monotonic()+680
 while time.monotonic()<end:
  state=json.loads(remote(node,"""from pathlib import Path
import json
w=Path('/content/sv_rl/throughput5000/cpu-grouping-bench');f=w/'result.json';rec=json.loads((w/'enqueued.json').read_text());p=Path('/proc')/str(rec['pid'])/'cmdline'
print(json.dumps(dict(result=json.loads(f.read_text()) if f.is_file() else None,live=p.is_file() and str(w/'real-forward.py').encode() in p.read_bytes().split(bytes(1)))))""",timeout=30))
  if state['result']:
   save(report/'cpu-collectors/aws-fp32-groups.json',state['result']);print('Finished, rows',state['result']['accuracy']['rows'],flush=True);return
  if not state['live']:raise RuntimeError('Bounded CPU comparison stopped')
  time.sleep(18)
 raise TimeoutError('CPU comparison is still awaiting output')
if __name__=='__main__':main()
