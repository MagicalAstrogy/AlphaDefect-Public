"""Test the actual model's packed feed-forward path with two FP32 CPU attention layouts."""
import argparse
import hashlib
import inspect
import json
import os
import pickle
import random
import statistics
import sys
import textwrap
import time
import types
from pathlib import Path

parser=argparse.ArgumentParser()
for key in ("project","config","weights","data","out"):
    parser.add_argument("--"+key,type=Path,required=True)
parser.add_argument("--threads",type=int,default=2)
a=parser.parse_args()
sys.path.insert(0,str(a.project/"python"))
import numpy as np
import torch
from torch.nn import functional as F
from sts2rl.features import N_POOLS,collate_ragged
from sts2rl.model import ModelConfig,PolicyValueNet
from sts2rl.greedy import equivalence_classes,merged_argmax

def attention(qkv, lengths, layout, idx, mask):
    total,_,heads,width=qkv.shape
    if layout=="padded":
        # Only attention sees padding. Both projections and the feed-forward block use valid tokens.
        q,k,v=qkv[idx].permute(2,0,3,1,4).unbind()
        result=F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None,None,:])
        return result.transpose(1,2).reshape(len(lengths),idx.shape[1],heads*width)[mask]
    pieces=[]
    for block in qkv.split(lengths):
        q,k,v=block.permute(1,2,0,3).unsqueeze(1).unbind()
        result=F.scaled_dot_product_attention(q,k,v)
        pieces.append(result.squeeze(0).transpose(0,1).reshape(-1,width*heads))
    return torch.cat(pieces)

def single_replace(source,pattern,replacement):
    assert source.count(pattern)==1
    return source.replace(pattern,replacement)

torch.set_num_threads(a.threads)
torch.set_num_interop_threads(1)
doc=torch.load(a.weights,map_location="cpu",weights_only=False,mmap=True)
cfg=ModelConfig(**json.loads(a.config.read_text())["model"])
net=PolicyValueNet(cfg).eval();net.load_state_dict(doc["state"],strict=True)
source=textwrap.dedent(inspect.getsource(PolicyValueNet._attend_packed))
start=source.index("        q, k, v = (torch.nested.")
end=source.index("        x = x + layer.self_attn.out_proj(o)",start)
source=source[:start]+"        o = attention(qkv, lengths, layout, idx, mask)\n"+source[end:]
source=single_replace(source,"    for layer in self.encoder.layers:",'''    lengths = L.tolist()
    layout = b["trial_layout"]
    idx = mask = None
    if layout == "padded":
        columns = torch.arange(max(lengths))
        mask = columns[None, :] < L[:, None]
        idx = (offsets[:-1, None] + columns[None, :]).clamp(max=T-1)
    for layer in self.encoder.layers:''')
scope=dict(PolicyValueNet._attend_packed.__globals__,attention=attention)
exec(source,scope)
net._trial_packed=types.MethodType(scope["_attend_packed"],net)
encoder=single_replace(textwrap.dedent(inspect.getsource(PolicyValueNet._encode)),"    if self.fast and e.is_cuda:",
                       '    if "trial_layout" in b:\n        return self._trial_packed(b,e,pools)\n    if self.fast and e.is_cuda:')
scope=dict(PolicyValueNet._encode.__globals__);exec(encoder,scope);net._encode=types.MethodType(scope["_encode"],net)
with a.data.open("rb") as f:obs=pickle.load(f)["data"]
assert np.all(obs.header[:,0]==30)
rng=np.random.default_rng(72519)
widths=[1,2,4,6,8,10,12,16]
selections=[rng.choice(len(obs),n,replace=False) for _ in range(5) for n in widths]
batches=[collate_ragged(obs.select(ix)).to("cpu") for ix in selections]
layouts=["stock","split","padded","split-selective","padded-selective"]
prepared={mode:[] for mode in layouts};coverage={mode:0 for mode in layouts}
for mode in layouts:
    for b in batches:
        B,K=b["core_mask"].shape
        saved=K*B-int(b["core_mask"].sum())
        decision=mode!="stock" and (not mode.endswith("-selective") or saved>=24 and saved>=(K+N_POOLS)*B*.35)
        prepared[mode].append(dict(b,trial_layout=mode.split("-")[0]) if decision else b)
        coverage[mode]+=decision
accuracy={};timing={k:[] for k in layouts};modes=layouts.copy();order_rng=random.Random(1721)
with torch.no_grad():
    original=[tuple(v.clone() for v in net.forward_phi(b)) for b in batches]
    for mode in layouts:
        errors=[0.0]*4;different=0;merged_changes=0;mismatches=[]
        for selection,b,(ol,ov,op) in zip(selections,prepared[mode],original):
            l,v,p=net.forward_phi(b);valid=torch.isfinite(ol)
            assert torch.equal(valid,torch.isfinite(l))
            for i,x in enumerate([l[valid]-ol[valid],l.softmax(-1)-ol.softmax(-1),v-ov,p-op]):
                assert torch.isfinite(x).all()
                errors[i]=max(errors[i],float(x.abs().max()))
            for row,i in enumerate(selection):
                ti=slice(*obs.tok_off[i:i+2]);ci=slice(*obs.cand_off[i:i+2])
                obj=types.SimpleNamespace(tok_ints=obs.tok_ints[ti],tok_feats=obs.tok_feats[ti],cand_ints=obs.cand_ints[ci],
                                          cand_feats=obs.cand_feats[ci],num_actions=ci.stop-ci.start)
                pa=ol[row,:obj.num_actions].softmax(-1).numpy();pb=l[row,:obj.num_actions].softmax(-1).numpy()
                a0,a1=int(pa.argmax()),int(pb.argmax());merged_changes+=int(merged_argmax(obj,pa)!=merged_argmax(obj,pb))
                if a0!=a1:
                    cls=equivalence_classes(obj);different+=1
                    mismatches.append(dict(observation=int(i),old=a0,new=a1,old_margin=float(pa[a0]-pa[a1]),
                                           same_action_class=cls[a0]==cls[a1]))
        accuracy[mode]=dict(max_abs_logit_probability_value_phi=errors,argmax_different=different,
                            merged_argmax_different=merged_changes,mismatches=mismatches)
    for block in range(6):
        order=[*modes[block%len(modes):],*modes[:block%len(modes)]]
        if block%2:order.reverse()
        perm=list(range(len(batches)));order_rng.shuffle(perm)
        for mode in order:
            spans=[];start=time.perf_counter_ns();cpu=time.process_time_ns()
            for i in perm:
                tick=time.perf_counter_ns();net.forward_phi(prepared[mode][i]);spans.append((time.perf_counter_ns()-tick)/1e6)
            timing[mode].append(dict(wall_ms=(time.perf_counter_ns()-start)/1e6,cpu_ms=(time.process_time_ns()-cpu)/1e6,
                                     width_medians_ms={n:statistics.median(v for i,v in zip(perm,spans) if len(selections[i])==n) for n in widths}))
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
result=dict(policy=doc["version"],weights_sha256=sha(a.weights),observations_sha256=sha(a.data),
            index_sha256=hashlib.sha256(b"".join(x.tobytes() for x in selections)).hexdigest(),
            model_source_sha256=sha(Path(inspect.getfile(PolicyValueNet))),batches=len(selections),rows=sum(map(len,selections)),
            threads=torch.get_num_threads(),host_cpu=next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),
            torch=torch.__version__,changed_batches=coverage,accuracy=accuracy,timings=timing,
            summary={k:{m:statistics.median(v[m] for v in values) for m in ("cpu_ms","wall_ms")} for k,values in timing.items()})
tmp=a.out.with_suffix(".next");tmp.write_text(json.dumps(result,indent=2)+"\n");os.replace(tmp,a.out)
print(result["summary"],accuracy,flush=True)
