"""Run an isolated matched inference benchmark in the existing native collector rollout window."""
import hashlib,io,json,os,subprocess,sys,tarfile,time
from pathlib import Path
d=Path(__file__).resolve().parent;t=d.parent;c=t.parent;sys.path.insert(0,str(c/'ritsu-06161'));from stage import root,remote,save
p=root/'python/runs/forestcraft_colab/performance_5000'
while not (p/'hardware/all-linux-room-reward-collectors.json').is_file():time.sleep(15)
for f in ['sv-elf-cpu3']:
 while not (p/'native-identity/rolling'/f/'apply-process.json').is_file():time.sleep(8)
files={'benchmark.py':(d/'numerics.py').read_bytes(),'observations.pkl':(t/'corpus/parity-corpus.pkl').read_bytes()}
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz',compresslevel=2) as tf:
 for name,data in files.items():
  meta=tarfile.TarInfo(name);meta.size=len(data);tf.addfile(meta,io.BytesIO(data))
script=r"""
from pathlib import Path
import fcntl,hashlib,io,json,os,shutil,subprocess,sys,tarfile,time
b=Path('/content/sv_rl');w=b/'throughput5000/mps-numerics';w.mkdir(exist_ok=True,parents=True)
lock=(w/'launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
if (w/'launched.json').exists():print((w/'launched.json').read_text());sys.exit()
assert Path('/proc/self/cgroup').read_text().strip()=='0::/' and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
parent=int((b/'collector.pid').read_text());proc=Path('/proc')/str(parent)
args=[os.fsdecode(x) for x in (proc/'cmdline').read_bytes().split(bytes(1)) if x]
entry=next(v for v in args if v.endswith('/remote_actors.py'))
assert args[args.index('--rank0')+1]=='700' and args[args.index('--device')+1]=='cuda'
env=dict(os.fsdecode(x).split('=',1) for x in (proc/'environ').read_bytes().split(bytes(1)) if b'=' in x)
assert not env.get('CUDA_MPS_PIPE_DIRECTORY') and shutil.which('nvidia-cuda-mps-control')
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')));assert available>5*1024*1024
raw=sys.stdin.buffer.read()
with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
 assert set(tf.getnames())==set(expected)
 for n,h in expected.items():
  data=tf.extractfile(n).read();assert hashlib.sha256(data).hexdigest()==h;(w/n).write_bytes(data)
cwd=Path(os.readlink(proc/'cwd'))
src=cwd/args[args.index('--weights')+1] if '--weights' in args else Path('/dev/shm/sts2rl_remote.pt')
reference=b/'throughput5000/mps-inference/weights.pt';assert reference.is_file()
os.link(reference,w/'weights.pt')
config=str(cwd/args[args.index('--config')+1])
info=dict(entry=entry,config=config,available_gib=available/1048576,serving_pid=parent,boot=boot,acquired=time.time())
(w/'bench-input.json').write_text(json.dumps(info))
env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
with (w/'main.log').open('ab') as log:
 p=subprocess.Popen(['nice','-n','6',os.readlink(proc/'exe'),'-I','-u',str(w/'benchmark.py')],env=env,cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
rec=dict(pid=p.pid,serving_pid=parent,boot=boot,start=time.time());(w/'launched.json').write_text(json.dumps(rec));print(json.dumps(rec))
"""
boot=json.loads((t/'cpu-profile/fleet-before-identity.json').read_text())[-1]['boot'];assert boot==json.loads((c/'campaign-ownership.json').read_text())['colab']['sv-elf-gpu1']['boot']
h={n:hashlib.sha256(v).hexdigest() for n,v in files.items()};rec=json.loads(remote('sv-elf-gpu1','boot='+repr(boot)+'\nexpected='+repr(h)+'\n'+script,buf.getvalue(),timeout=65));save(d/'numerics-enqueued.json',rec);print('Matched CUDA inference clients launched',flush=True)
for _ in range(55):
 try:
  data=json.loads(remote('sv-elf-gpu1',r"""
from pathlib import Path
import json
w=Path('/content/sv_rl/throughput5000/mps-numerics');r=w/'result.json';pid=json.loads((w/'launched.json').read_text())['pid']
p=Path('/proc')/str(pid);print(json.dumps(dict(result=json.loads(r.read_text()) if r.exists() else None,live=(p/'cmdline').is_file() and bool((p/'cmdline').read_bytes()),last=(w/'main.log').read_text()[-600:])))
""",timeout=20))
  if data['result']:
   save(p/'cpu-collectors/mps-numerics.json',data['result']);print('Fixed inference workload ratio',data['result']['ratio'],flush=True);break
  if not data['live']:raise AssertionError(data['last'])
 except (RuntimeError,subprocess.SubprocessError,OSError,ValueError):pass
 time.sleep(8)
else:raise RuntimeError('Awaiting MPS benchmark completion')
