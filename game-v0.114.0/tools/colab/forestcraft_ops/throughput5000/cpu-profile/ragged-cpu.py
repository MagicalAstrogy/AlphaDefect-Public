"""Compare full FP32 actor forwards with variable-length CPU attention on the real v30 batch mix."""
import collections,inspect,json,os,pickle,statistics,sys,textwrap,time,types,warnings
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

d=Path(__file__).resolve().parent;t=d.parent;r=PROJECT_ROOT;sys.path[:0]=[str(r/'python'),str(t/'cpu-groups-live')]
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np,torch
import torch.nn.functional as F
from sts2rl.features import N_POOLS,collate_ragged
from sts2rl.model import PolicyValueNet,ModelConfig
from paired_actor import split_groups
torch.set_num_threads(1);torch.set_num_interop_threads(1)
ckp=json.loads((t/'slow-weights/checkpoints/manifest.json').read_text())[0];cfg=json.loads((r/'python/runs/forestcraft_colab/config.json').read_text())
ck=torch.load(ckp['file'],map_location='cpu',mmap=True,weights_only=False)
net=PolicyValueNet(ModelConfig(**cfg['model'])).eval();net.load_state_dict(ck['state'],strict=True)
with (t/'corpus/parity-corpus.pkl').open('rb') as f:data=pickle.load(f)['data']
rng=np.random.default_rng(9941);samples=[]
for _ in range(7):
 for n in (1,2,4,6,8,10,12,16,24):
  ids=rng.choice(len(data),n,replace=False);b=collate_ragged(data.select(ids)).to('cpu');counts=b['core_mask'].sum(1).numpy();K=b['core_mask'].shape[1]
  groups=split_groups(counts,K,N_POOLS);split=dict(b,groups=[(torch.from_numpy(i),k) for i,k in groups]) if groups else b
  samples.append((b,split,groups is not None))
def variable(net,b,e,pools,flavour):
 n,d=pools.shape[0],e.shape[1];pars=net.cfg
 numbers=b['core_mask'].sum(1).tolist()
 pos=b['core_idx'][b['core_mask']]
 sequence=[torch.cat((e[b['core_idx'][i,:count]],pools[i])) for i,count in enumerate(numbers)]
 if flavour=='nested':
  nest=torch.nested.as_nested_tensor(sequence,layout=torch.strided)
  # The native Transformer inference path accepts a nested tensor without a key padding mask.
  outputs=[net.norm(q) for q in net.encoder(nest).unbind()]
 else:
  lengths=[count+N_POOLS for count in numbers];x=torch.cat(sequence);heads=net.cfg.heads;hd=d//heads
  for layer in net.encoder.layers:
   h=layer.norm1(x);qkv=F.linear(h,layer.self_attn.in_proj_weight,layer.self_attn.in_proj_bias).view(-1,3,heads,hd)
   att=[]
   for block in torch.split(qkv,lengths,dim=0):
    q,k,v=block.permute(1,2,0,3).unsqueeze(1).unbind()
    a=F.scaled_dot_product_attention(q,k,v)
    att.append(a.squeeze(0).transpose(0,1).reshape(-1,d))
   x=x+layer.self_attn.out_proj(torch.cat(att));x=x+layer.linear2(F.relu(layer.linear1(layer.norm2(x))))
  outputs=torch.split(net.norm(x),lengths,dim=0)
 values=torch.cat([y[:cnt] for y,cnt in zip(outputs,numbers)])
 ctx=e.new_zeros(len(e),d).index_copy(0,pos,values)
 g=torch.stack([y.mean(0) for y in outputs])+net.dec_emb(b['decision'].clamp(0,pars.n_decisions-1))+net.mode_emb(b['mode'].clamp(0,pars.n_modes-1))
 return e,ctx,g
src=textwrap.dedent(inspect.getsource(PolicyValueNet._encode));needle='    if self.fast and e.is_cuda:'
assert src.count(needle)==1
src=src.replace(needle,"    if b.get('cpu_attend') is not None:\n        return variable(self,b,e,pools,b['cpu_attend'])\n"+needle)
scope=dict(PolicyValueNet._encode.__globals__,variable=variable);exec(src,scope);net._encode=types.MethodType(scope['_encode'],net)
modes=('stock','split35','nested','packed','nested-selective','packed-selective')
def batch(item,mode):
 b,split,changed=item
 if mode=='stock':return b
 if mode=='split35':return split
 if mode.endswith('-selective') and not changed:return b
 return dict(b,cpu_attend=mode.split('-')[0])
out={};valid=[];errors={};warnings.filterwarnings('ignore',category=UserWarning)
with torch.no_grad():
 control=[tuple(v.clone() for v in net.forward_phi(item[0])) for item in samples]
 for mode in modes:
  score=dict(logit_max=0.,prob_max=0.,value_max=0.,phi_max=0.,changed_argmax=0,rows=0,batches=0)
  try:
   for item,orig in zip(samples,control):
    a,v,z=net.forward_phi(batch(item,mode));oa,ov,oz=orig;assert torch.equal(torch.isfinite(a),torch.isfinite(oa));finite=a.isfinite()
    for k,expr in [('logit_max',a[finite]-oa[finite]),('prob_max',a.softmax(-1)-oa.softmax(-1)),('value_max',v-ov),('phi_max',z-oz)]:score[k]=max(score[k],float(expr.abs().max()))
    score['changed_argmax']+=int((a.argmax(1)!=oa.argmax(1)).sum());score['rows']+=len(v);score['batches']+=1
  except Exception as err:
   errors[mode]=str(err)[:360];continue
  out[mode]=dict(accuracy=score,times_ms=[],cpu_ms=[],by_width={});valid.append(mode)
 for epoch in range(4):
  order=valid if epoch%2==0 else list(reversed(valid))
  for mode in order:
   wall=time.monotonic_ns();cpu=time.process_time_ns();parts=collections.defaultdict(list)
   for item in samples:
    start=time.monotonic_ns();net.forward_phi(batch(item,mode));parts[len(item[0]['mode'])].append((time.monotonic_ns()-start)/1e6)
   out[mode]['times_ms'].append((time.monotonic_ns()-wall)/1e6);out[mode]['cpu_ms'].append((time.process_time_ns()-cpu)/1e6)
   for n,x in parts.items():out[mode]['by_width'].setdefault(n,[]).append(statistics.median(x))
res=dict(version=ck['version'],sha256=ckp['sha'],samples=len(samples),changed_batches=sum(i[2] for i in samples),num_threads=1,modes=out,unavailable=errors)
p=r/'python/runs/forestcraft_colab/performance_5000/cpu-collectors/cpu-ragged-forward.json';p.write_text(json.dumps(res,indent=2)+'\n')
print([(n,round(statistics.median(a['times_ms']),1),a['accuracy']['prob_max'],a['accuracy']['changed_argmax']) for n,a in out.items()],errors,flush=True)
