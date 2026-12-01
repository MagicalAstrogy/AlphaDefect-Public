import collections,json,os,pickle,statistics,sys,time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;t=d.parent;r=PROJECT_ROOT
sys.path.insert(0,str(r/'python'));os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np,torch
from sts2rl.features import collate_ragged
from sts2rl.model import PolicyValueNet,ModelConfig
torch.set_num_threads(1);torch.set_num_interop_threads(1)
cfg=json.loads((r/'python/runs/forestcraft_colab/config.json').read_text());net=PolicyValueNet(ModelConfig(**cfg['model'])).eval();records=json.loads((t/'slow-weights/checkpoints/manifest.json').read_text())
ck=torch.load(records[0]['file'],map_location='cpu',mmap=True,weights_only=False);net.load_state_dict(ck['state'],strict=True)
with (t/'corpus/parity-corpus.pkl').open('rb') as s:data=pickle.load(s)['data']
rng=np.random.default_rng(9941);batches=[collate_ragged(data.select(rng.choice(len(data),n,replace=False))).to('cpu') for _ in range(6) for n in (1,2,4,6,8,10,12,16)]
timing=collections.Counter();calls=collections.Counter();handles=[];starts={}
def watch(name,layer):
 def pre(*a):starts[name]=time.perf_counter_ns()
 def end(*a):timing[name]+=time.perf_counter_ns()-starts.pop(name);calls[name]+=1
 handles.extend([layer.register_forward_pre_hook(pre),layer.register_forward_hook(end)])
with torch.no_grad():
 for b in batches:net.forward_phi(b)
 l=[]
 for _ in range(3):
  a=time.perf_counter_ns()
  for b in batches:net.forward_phi(b)
  l.append((time.perf_counter_ns()-a)/1e6)
 for name,module in net.named_children():watch(name,module)
 a=time.perf_counter_ns()
 for _ in range(3):
  for b in batches:net.forward_phi(b)
 elapsed=(time.perf_counter_ns()-a)/1e6
for h in handles:h.remove()
vals=[('all',int(timing.total()/3/1e6))]+[(n,round(ns/3/1e6,2)) for n,ns in timing.most_common()]
out=r/'python/runs/forestcraft_colab/performance_5000/cpu-collectors/actor-forward-sections.json'
out.write_text(json.dumps(dict(policy=ck['version'],rows=sum(b['core_idx'].shape[0] for b in batches),batches=len(batches),reference_wall_ms=l,instrumented_wall_ms=elapsed/3,modules_ms=dict(vals),per_module_calls={n:v//3 for n,v in calls.items()},hardware='local CPU single-thread, PyTorch eval no_grad forward_phi'),indent=2)+'\n')
print(round(statistics.median(l),2),round(elapsed/3,2),vals[:16],flush=True)
