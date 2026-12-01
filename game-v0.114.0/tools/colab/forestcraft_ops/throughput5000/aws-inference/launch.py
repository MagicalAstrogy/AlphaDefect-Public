"""Evaluate CPU prediction precision and wall time on the same existing AWS collector after its memory window."""
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time
here=Path(__file__).resolve().parent;t=here.parent;mem=t/'aws-memory'
sys.path.insert(0,str(t.parent/'ritsu-06161'));from stage import root,remote,save
out=root/'python/runs/forestcraft_colab/performance_5000/aws-inference';out.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def record(name,x):
 for d in (here,out):save(d/(name+'.json'),x)
def call(script,inputs=b'',timeout=45):
 args=dict(plan=design,work=work)
 return json.loads(remote('aws','import os,sys,time,json,hashlib,subprocess,shutil\nfrom pathlib import Path\n'+
    '\n'.join(k+'='+repr(v) for k,v in args.items())+'\nq=Path(work)\n'+script,inputs,timeout=timeout))
policy=t/'corpus/parity-corpus.pkl';program=here/'measure_cpu.py';owner=read(mem/'admission.json')
design=dict(boot=owner['boot'],parent=owner['pid'],project=owner['role_dir'],config=owner['config'],
            archive=sha(policy),script=sha(program),min_free_gib=4,widths=[1,2,4,6,8,10],policy='One atomic snapshot of the currently serving donor weights.',
            selection='Candidate median CPU and wall time both below stock in the matched blocks, mean KL below .001, fewer than 1% changed greedy choices and less than 1% of probability mass beyond the PPO clip ratio.',
            precision='One installed two-thread CPU actor, legal action probabilities, scalar value and shaping head, aggregated on original v30 frames. No production predictions or weights change.')
work='/content/sv_rl/throughput5000/aws-cpu-forward-'+design['script'][:10]
if (out/'design.json').exists():assert read(out/'design.json')==design
else:record('design',design)
GUEST="""
import fcntl,io,tarfile
q.mkdir(exist_ok=True,parents=True)
lock=(q/'launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot']
pid=int(subprocess.check_output(['systemctl','show','forestcraft-aws-collector.service','-p','MainPID','--value']))
assert pid==plan['parent']
p=Path('/proc')/str(pid)
args=[os.fsdecode(x) for x in (p/'cmdline').read_bytes().split(bytes(1)) if x]
assert str(Path(plan['project'])/'tools/remote/remote_actors.py') in args and args[args.index('--actor-threads')+1]=='2'
cfg=Path(args[args.index('--config')+1]);assert hashlib.sha256(cfg.read_bytes()).hexdigest()==plan['config']
free=int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')).split()[1])
assert free>plan['min_free_gib']*(1<<20)
assert 'amx_bf16' in Path('/proc/cpuinfo').read_text()
if (q/'started.json').exists():
 print((q/'started.json').read_text());sys.exit()
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 hashes={'observations.pkl':plan['archive'],'measure_cpu.py':plan['script']};assert set(tf.getnames())==set(hashes)
 for name,h in hashes.items():
  buf=tf.extractfile(name).read();assert hashlib.sha256(buf).hexdigest()==h;(q/name).write_bytes(buf)
weights=Path(args[args.index('--weights')+1]) if '--weights' in args else Path('/dev/shm/sts2rl_remote.pt')
with weights.open('rb') as f,(q/'actor.incoming').open('wb') as g:shutil.copyfileobj(f,g,4<<20)
(q/'actor.incoming').replace(q/'actor.pt')
allowed={}
for val in (p/'environ').read_bytes().split(bytes(1)):
 k,_,v=val.partition(b'=')
 if k in (b'OMP_WAIT_POLICY',b'GOMP_SPINCOUNT',b'STS2_GAME_DIR',b'STS2_VOCAB',b'STS2_NO_DOWNSIDE_RELICS'):allowed[os.fsdecode(k)]=os.fsdecode(v)
env=dict(os.environ,**allowed,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
with (q/'study.log').open('wb') as log:
 x=subprocess.Popen(['nice','-n','18','timeout','--kill-after=8s','7m',args[0],'-I','-u',str(q/'measure_cpu.py'),'--project',plan['project'],'--config',str(cfg),'--work',str(q)],
   stdin=subprocess.DEVNULL,stdout=log,stderr=log,env=env,cwd=os.readlink(p/'cwd'),start_new_session=True)
doc=dict(pid=x.pid,at=time.time(),serving=pid,free_mib=free//1024);(q/'started.json').write_text(json.dumps(doc));print(json.dumps(doc))
"""
def main():
 while not (mem/'after-3.json').exists():
  if read(root/'python/runs/forestcraft_colab/archetypes_state.json')['mastered']:return
  time.sleep(30)
 if not (here/'started.json').exists():
  buf=io.BytesIO()
  with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=1) as tf:
   tf.add(program,arcname='measure_cpu.py',recursive=False);tf.add(policy,arcname='observations.pkl',recursive=False)
  record('started',call(GUEST,buf.getvalue(),timeout=75))
 for _ in range(50):
  d=call("""r=q/'result.json';print(r.read_text() if r.is_file() else json.dumps({'pending':True,'age':time.time()-json.loads((q/'started.json').read_text())['at']}))""",timeout=18)
  if 'pending' not in d:
   assert d['n_threads']==2 and d['widths']==design['widths'] and d['metrics']['stock']['max_abs_prob_value_phi']==[0.,0.,0.]
   base=d['median']['stock'];qualified=[]
   for arm,q in d['metrics'].items():
    if arm=='stock':continue
    md=d['median'][arm]
    if md['cpu_s']<base['cpu_s'] and md['wall_s']<base['wall_s'] and q['mean_kl']<.001 and q['changed']/q['rows']<.01 and q['clip_mass']<.01:qualified.append(arm)
   d['qualified_for_native_trial']=qualified;d['design']=sha(out/'design.json')
   record('result',d);return
  if d['age']>440:raise RuntimeError('AWS CPU diagnostic did not finish within its bounded runtime')
  time.sleep(10)
if __name__=='__main__':main()
