"""Inspect actual user-CPU time in a serving CPU actor after the fleet observation window."""
import json,sys,time
from pathlib import Path
d=Path(__file__).resolve().parent;c=d.parents[1];sys.path.insert(0,str(c/'ritsu-06161'));from stage import remote,root,save
r=root/'python/runs/forestcraft_colab/performance_5000';required=r/'native-identity/throughput-comparison.json'
while not required.is_file():time.sleep(12)
program=r"""
import collections,json,os,re,subprocess,tempfile,time
from pathlib import Path
b=Path('/content/sv_rl');w=b/'throughput5000/actor-compute-profile';w.mkdir(parents=True,exist_ok=True)
unit='forestcraft-'+node+'-collector';parent=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value']))
def kids(pid):
 f=Path('/proc')/str(pid)/'task'/str(pid)/'children'
 return [int(a) for a in f.read_text().split()] if f.exists() else []
def has_engines(pid):
 return sum(b'serve' in Path('/proc',str(k),'cmdline').read_bytes().split(bytes(1)) for k in kids(pid))
workers=[p for p in kids(parent) if has_engines(p)==10];assert len(workers)==(3 if node=='gce' else 2)
pid=workers[0];p=Path('/proc')/str(pid)
env=dict(os.fsdecode(s).split('=',1) for s in (p/'environ').read_bytes().split(bytes(1)) if b'=' in s)
maps=(p/'maps').read_text().splitlines();libs=sorted({Path(l.split()[-1]).name for l in maps if any(t in l.lower() for t in ('libgomp','libiomp','libmkl','libtorch_cpu','libopenblas'))})
def threads():
 r={};clk=os.sysconf('SC_CLK_TCK')
 for th in (p/'task').iterdir():
  try:
   v=(th/'stat').read_text().rsplit(') ',1)[1].split();r[th.name]=(th.joinpath('comm').read_text().strip(),(int(v[11])+int(v[12]))/clk)
  except FileNotFoundError:pass
 return r
start=threads();records=w/str(pid);records.mkdir(exist_ok=True)
with (records/'collect.log').open('wb') as log:
 cp=subprocess.run(['sudo','-n','/usr/bin/perf','record','-q','-F','199','-e','cpu-clock:u','--call-graph','fp','-p',str(pid),'-o',str(records/'perf.data'),'--','sleep','32'],stdout=log,stderr=log,timeout=50)
if cp.returncode:raise RuntimeError('Per-actor performance sampling unavailable')
end=threads()
dump=subprocess.run(['sudo','-n','/usr/bin/perf','script','-i',str(records/'perf.data'),'-F','ip,sym,dso'],capture_output=True,text=True,check=True,timeout=50)
stacks=[];stack=[];format=re.compile(r'^\s*([0-9a-fA-F]+)\s+(.+?)\s+\((.*?)\)\s*$')
for l in dump.stdout.splitlines():
 if not l.strip():
  if stack:stacks.append(stack);stack=[]
  continue
 m=format.match(l)
 if m:stack.append(Path(m[3]).name+'!'+m[2])
if stack:stacks.append(stack)
leaf=collections.Counter(s[0] for s in stacks);groups=collections.Counter();traces=collections.Counter(' <- '.join(s[:5]) for s in stacks)
for stack in stacks:
 l=stack[0].lower()
 if any(x in l for x in ('barrier','spin_wait','kmp_wait','gomp_team','gomp_barrier','wait_yield','cpu_relax')):key='wait_spin'
 elif any(x in l for x in ('gemm','brgemm','matmul','mm_kernel','cblas','linear_kernel','sgemm','dgemm')):key='matrix_kernel'
 elif 'libgomp' in l:key='openmp_other'
 elif '_multiarray' in l or 'numpy' in l:key='numpy'
 elif 'libtorch_cpu' in l:key='torch_cpu_other'
 else:key='other'
 groups[key]+=1
stats={n:dict(name=name,cpu_s=round(v-start.get(n,(name,v))[1],3)) for n,(name,v) in end.items() if n in start}
print(json.dumps(dict(node=node,parent=parent,actor=pid,game_engines=has_engines(pid),samples=len(stacks),leaf_groups=dict(groups),libraries=libs,
 env={k:env[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','KMP_BLOCKTIME','OMP_WAIT_POLICY','GOMP_SPINCOUNT') if k in env},
 threads=stats,hot_leaves=dict(leaf.most_common(120)),hot_stacks=dict(traces.most_common(60)),at=time.time())))
"""
for node in ('gce','aws'):
 try:
  v=json.loads(remote(node,'node='+repr(node)+'\n'+program,timeout=105));save(r/('cpu-collectors/actor-on-cpu-'+node+'.json'),v);print(node,v['samples'],v['leaf_groups'],v['libraries'],flush=True)
 except Exception as e:print(node,'per-process CPU trace',type(e).__name__,str(e)[-200:],flush=True)
