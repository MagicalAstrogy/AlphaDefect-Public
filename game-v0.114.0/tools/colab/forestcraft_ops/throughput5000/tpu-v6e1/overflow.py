import os
from pathlib import Path
from dataclasses import replace
import copy,json,pickle,sys
import numpy as np,torch,torch_xla

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

root=PROJECT_ROOT
sys.path.insert(0,str(root/"python"))
from sts2rl.config import TrainConfig
from sts2rl.features import collate_ragged,token_role
from sts2rl.model import PolicyValueNet,load_state
from sts2rl.tpu_actor import TpuActorInference
base=Path(__file__).resolve().parent;out=root/"python/runs/forestcraft_colab/performance_5000/tpu-v6e1"
cfg=TrainConfig.from_args(["--config",str(out.parents[1]/"config.json")])
data=pickle.loads((base.parent/"corpus/parity-corpus.pkl").read_bytes())["data"]
for i in range(len(data)):
 item=data.select(np.array([i]));ids=np.flatnonzero(token_role(item.tok_ints[:,0],item.tok_ints[:,2])>=0)
 if len(item.cand_ints)>1 and len(ids):break
else:raise ValueError("No pooled token on a real interactive frame")
j=int(ids[0])
def extend(a):return np.concatenate([a,np.repeat(a[j:j+1],1600,axis=0)])
ci=np.resize(item.cand_ints,(257,item.cand_ints.shape[1]));cf=np.resize(item.cand_feats,(257,item.cand_feats.shape[1]))
big=replace(item,cand_ints=ci,cand_feats=cf,cand_off=np.array([0,257]),tok_ints=extend(item.tok_ints),tok_feats=extend(item.tok_feats),
            tok_priv=extend(item.tok_priv),tok_off=np.array([0,len(item.tok_ints)+1600]))
empty=replace(item,cand_ints=item.cand_ints[:0],cand_feats=item.cand_feats[:0],cand_off=np.array([0,0]))
torch.backends.mha.set_fastpath_enabled(False);torch.set_num_threads(2)
weights=torch.load(base.parent/"corpus/actor-1306.pt",weights_only=False,mmap=True,map_location="cpu")
net=PolicyValueNet(cfg.model).eval();load_state(net,weights["state"]);device=torch_xla.device();xnet=copy.deepcopy(net).to(device);report=[]
with torch.no_grad():
 actor=TpuActorInference(xnet,device);actor.weights_loaded()
 for label,state in (("zero_candidates",empty),("expanded_tokens_and_candidate_width",big)):
  host=collate_ragged(state);raw=net.forward_phi(host.to("cpu"));actual=actor.forward(state);err=[]
  for n,(x,y) in enumerate(zip(raw,actual)):
   assert x.shape==y.shape
   if n==0:
    assert torch.equal(x.isfinite(),y.isfinite());x,y=x.softmax(-1),y.softmax(-1)
   err.append(float((x-y).abs().max()))
  assert max(err)<3e-4,err
  report.append(dict(case=label,tokens=len(state.tok_ints),actions=len(state.cand_ints),legal_mask_equal=True,error=err))
(out/"overflow-pjrt-cpu.json").write_text(json.dumps(report,indent=2));print(report)
