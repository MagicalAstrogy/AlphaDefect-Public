"""Time compiled and lazy policies on identical physical TPU inputs with two genuine successive weight states."""
import copy,json,pickle,statistics,sys,time
from pathlib import Path
w=Path("/content/sv_rl/tpu-v6e1")
source=Path(sys.argv[1]);sys.path.insert(0,str(source/"game-v0.114.0/python"))
import numpy as np
import torch,torch_xla,torch_xla.debug.metrics as met
from sts2rl.model import PolicyValueNet,load_state
from sts2rl.config import TrainConfig
from sts2rl.features import collate_ragged
from sts2rl.tpu_actor import TpuActorInference,open_tpu
def main():
 torch.set_num_threads(2);dev=open_tpu(w.parent/"runs/collector");cfg=TrainConfig.from_args(["--config",str(w/"train-config.json")])
 cpu=PolicyValueNet(cfg.model).eval();net=copy.deepcopy(cpu).to(dev).eval()
 corpus=pickle.loads((w/"parity-corpus.pkl").read_bytes())["data"]
 pieces=[corpus.select(np.arange(i,i+64)) for i in (0,95,277,466,577,800)]
 out={};read_content=net._content;ordinary=net.forward_phi
 def current_content():
  if torch.compiler.is_compiling():return net._content_cache
  return read_content()
 net._content=current_content
 compiled=torch.compile(ordinary,backend="openxla",dynamic=False,fullgraph=True)
 metric=lambda:int((met.metric_data("CompileTime") or (0,))[0])
 for file in ["parity-weight-1305.pt","parity-weight.pt"]:
  ck=torch.load(w/file,map_location="cpu",weights_only=False,mmap=True);load_state(cpu,dict(ck["state"]));load_state(net,dict(ck["state"]));infer=TpuActorInference(net,dev,rows=64);infer.weights_loaded()
  refs=[cpu.forward_phi(collate_ragged(r).to("cpu")) for r in pieces]
  results={}
  for name in (("lazy","compiled") if not out else ("compiled","lazy")):
   net.forward_phi=ordinary if name=="lazy" else compiled
   err=[0.]*3
   for r,ref in zip(pieces,refs):
    a,v,h=infer.forward(r);assert torch.equal(torch.isfinite(a),torch.isfinite(ref[0]))
    err=[max(x,float(y.abs().max())) for x,y in zip(err,[a.softmax(-1)-ref[0].softmax(-1),v-ref[1],h-ref[2]])]
   assert max(err)<2e-4
   before=metric();times=[]
   for r in pieces*4:
    start=time.perf_counter();infer.forward(r);times.append(time.perf_counter()-start)
   results[name]=dict(inputs=64*len(times),seconds=sum(times),policy_rows_per_second=64*len(times)/sum(times),median_ms=1000*statistics.median(times),new_compiles=metric()-before,errors=err)
  out[ck["version"]]=results
 fallbacks={k:met.counter_value(k) for k in met.counter_names() if k.startswith("aten::")}
 assert not fallbacks
 (w/"compiled-shapes-physical.json").write_text(json.dumps(dict(rows=out,aten_fallbacks=fallbacks,device=str(dev),time=time.time()),indent=2))
with torch.no_grad():main()
