"""Compare true CUDA actor outputs and exercise v30 Forestcraft on the measured worker."""
from pathlib import Path
import copy,hashlib,json,os,pickle,sys,time
import numpy as np,torch
w=Path(__file__).resolve().parent;game=w/"release/game-v0.114.0";sys.path.insert(0,str(game/"python"))
from sts2rl.archetypes import FORESTCRAFT_ID,FORESTCRAFT_INITIAL_4
from sts2rl.config import TrainConfig
from sts2rl.model import PolicyValueNet,load_state,use_tf32
from sts2rl.features import collate_ragged
from sts2env import Sts2Env
import pynvml as nv
boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip();assert torch.cuda.is_available()
device=torch.device("cuda",0);use_tf32();torch.set_num_threads(1)
cfg=TrainConfig.from_args(["--config",str(w/"train-config.json")]);assert cfg.rolling_archetypes and cfg.nostalgic_cards and cfg.full_card_pool
data=pickle.loads((w/"parity-corpus.pkl").read_bytes())["data"];actor=torch.load(w/"actor-weights.pt",mmap=True,map_location="cpu",weights_only=True)
net=PolicyValueNet(cfg.model).eval();load_state(net,actor["state"]);gpu=copy.deepcopy(net).to(device)
assert gpu.id_emb.weight.device==device
errors=[];meters=[]
with torch.no_grad():
 for base,n in ((0,8),(120,24),(440,24),(700,1)):
  batch=collate_ragged(data.select(np.arange(base,base+n)));cpu=batch.to("cpu");acc=batch.to(device)
  a=net.forward_phi(cpu);result=gpu.forward_phi(acc);assert all(x.device==device for x in result) and acc["tok_ints"].device==device
  assert torch.equal(a[0].isfinite(),result[0].cpu().isfinite())
  m=[float((x-y.cpu()).abs().max()) for x,y in ((a[0].softmax(-1),result[0].softmax(-1)),(a[1],result[1]),(a[2],result[2]))]
  assert m[0]<.015 and m[1]<.04 and m[2]<.05,m;errors.append(m)
  torch.cuda.synchronize();t0=time.monotonic()
  for _ in range(5):gpu.forward_phi(acc)
  torch.cuda.synchronize();meters.append(dict(rows=n,mean_gpu_ms=1000*(time.monotonic()-t0)/5))
with Sts2Env() as engine:
 obs=engine.reset_run(FORESTCRAFT_ID,10,"WIDE-COLAB-PREFLIGHT",archetypes=FORESTCRAFT_INITIAL_4,nostalgic_cards=True,full_card_pool=True)
 frames=0
 for _ in range(13):
  assert int(obs.header[0])==30 and obs.num_actions>0 and not obs.stuck;frames+=1
  if frames<13:obs=engine.step(0)
nv.nvmlInit();handle=nv.nvmlDeviceGetHandleByIndex(0);clients=nv.nvmlDeviceGetComputeRunningProcesses(handle)
assert any(c.pid==os.getpid() and c.usedGpuMemory>0 for c in clients)
p=w/"preflight.json";tmp=p.with_suffix(".incoming");tmp.write_text(json.dumps(dict(boot=boot,device="cuda",gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
 native_v30=frames,real_batches=len(meters),actual_tensor_device=str(gpu.id_emb.weight.device),reference_version=actor["version"],max_probability_error=max(e[0] for e in errors),
 max_value_error=max(e[1] for e in errors),max_phi_error=max(e[2] for e in errors),times=meters,time=time.time()),indent=2));os.replace(tmp,p)
