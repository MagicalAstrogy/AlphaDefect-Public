import hashlib,importlib.util,json,os,struct,sys,time
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
here=Path(__file__).resolve().parent;t=here.parent;root=PROJECT_ROOT;sys.path.insert(0,str(root/'python'))
import numpy as np
from sts2rl import train,bridge
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
release=read(t/'sparse-primary/g4-release.json');old_file=Path(release['directory'])/'extracted/game-v0.114.0/python/sts2rl/train.py';spec=importlib.util.spec_from_file_location('sts2rl._deployed_train',old_file);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def cohort(name):
 p=t/'forest-training-mix/step-size'/name;doc=read(p/'cohort.json');po={};pn={};cfg=SimpleNamespace(macro_lam=.95,macro_seg_adv=False,macro_defer_lag=12);tot=raw=done=0;observed={};trajs=[]
 for f in doc['files']:
  if f['mode']!=1:continue
  b=(p/f['file']).read_bytes();assert hashlib.sha256(b).hexdigest()==f['sha'];h,_=struct.unpack_from('<QQ',b,4)
  _,_,x=bridge.decode(b[20:20+h],b[20+h:]);l=x['len'];raw+=l
  a=dict(x,fresh=np.ones(l,bool));c=dict(x,fresh=np.ones(l,bool))
  left=old.macro_defer(a,po,doc['version'],cfg);right=train.macro_defer(c,pn,doc['version'],cfg);assert po.keys()==pn.keys()
  np.testing.assert_array_equal(a['fresh'],c['fresh']);assert (left is None)==(right is None)
  if left is None:continue
  done+=1;tot+=left['len'];assert left.keys()==right.keys()-{'macro_outcome'}
  for k,v in left.items():
   if k=='ragged':
    for field in v.__dataclass_fields__:np.testing.assert_array_equal(getattr(v,field),getattr(right[k],field))
   else:np.testing.assert_array_equal(v,right[k])
  where=right['macro_outcome'];observed[where]=observed.get(where,0)+1
  assert where==('stuck' if x['stuck'] else 'win' if x['win'] else 'loss')
  trajs.append(right)
 count=train.deferred_macro_intake(trajs,np.arange(tot));assert sum(row[1] for acts in count.values() for row in acts)==tot
 # Separate timing from PPO or inference on the same host.
 times=[]
 for i in range(42):
  start=time.perf_counter();train.deferred_macro_intake(trajs,np.arange(tot));times.append(time.perf_counter()-start)
 return dict(source=sha(p/'cohort.json'),runs=done,raw=raw,macro=tot,groups=observed,shared_targets_exact=True,median_count_s=float(np.median(times)))
if __name__=='__main__':
 result=dict(released=release['bundle'],old=sha(old_file),new=sha(root/'python/sts2rl/train.py'),cohorts=[cohort(n) for n in ('train','holdout')],at=time.time())
 (here/'macro-parity.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
