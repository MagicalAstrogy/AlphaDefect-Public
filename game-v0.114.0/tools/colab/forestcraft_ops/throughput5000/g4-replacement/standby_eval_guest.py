"""Evaluate the recovered EMA on the already assigned TPU while the learner is unavailable."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import threading
import time

work=Path(__file__).resolve().parent
cfg=json.loads((work/"standby-eval-design.json").read_text())
runtime=work/cfg["runtime_stage"]
game=runtime/"game-v0.114.0"
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==cfg["tpu_boot"]
sys.path.insert(0,str(game/"python"))
import torch
import torch_xla
from sts2rl.config import TrainConfig
from sts2rl.evaluator import MODE_RUN,play
from sts2rl.model import PolicyValueNet,load_state
from sts2rl.tpu_actor import TpuActorInference
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(name,obj):
    dest=work/name;tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(obj));os.replace(tmp,dest)
def main():
    weights=work/"standby-eval-ema.pt"
    if not weights.is_file():
        archive=work/"standby-eval-ema.gz";assert sha(archive)==cfg["compressed_sha"]
        temp=weights.with_suffix(".pending")
        with gzip.open(archive,"rb") as src,temp.open("wb") as dst:shutil.copyfileobj(src,dst,4<<20)
        assert sha(temp)==cfg["weights"];temp.replace(weights)
    assert sha(weights)==cfg["weights"] and sha(Path(os.environ["STS2_DLL"]))==cfg["native"]
    plan=TrainConfig.from_args(["--config",str(runtime/cfg["config_member"])])
    model=PolicyValueNet(plan.model).eval()
    blob=torch.load(weights,map_location="cpu",weights_only=False,mmap=True);assert blob["checkpoint"]==cfg["checkpoint"]
    load_state(model,blob["state"]);del blob
    device=torch_xla.device();assert device.type=="xla"
    torch.set_num_threads(2);model.to(device)
    runner=TpuActorInference(model,device);runner.weights_loaded()
    stop=threading.Event();signal.signal(signal.SIGTERM,lambda *_:stop.set())
    class Policy:
        calls=0;steps=0;report_at=0
        def from_ragged(self,ragged,_):
            result=runner.forward(ragged);self.calls+=1;self.steps+=len(ragged)
            if time.monotonic()>=self.report_at:
                save("standby-eval-live.json",dict(pid=os.getpid(),device=str(device),version=cfg["version"],native=cfg["native"],
                     rows=self.steps,batches=self.calls,latest_width=len(ragged),at=time.time()))
                self.report_at=time.monotonic()+10
            return result[:2]
    path=work/"standby-eval-results.jsonl"
    seen={r["seed"] for line in path.open() if (r:=json.loads(line))} if path.exists() else set()
    remaining=[s for s in cfg["seeds"] if s not in seen]
    if not remaining:return
    seeds=iter(remaining)
    def task():
        seed=next(seeds,None)
        if seed is None:return None
        req=dict(mode="run",character=plan.character,ascension=10,seed=seed,archetypes=plan.active_archetypes,
                 route_summary=plan.route_summary,snapshots=True,privileged=False,obs_format=30,**plan.cut_flags(evaluating=True))
        return req,MODE_RUN,"run"
    def result(raw):
        assert raw["seed"] not in seen and raw["seed"] in cfg["seeds"] and raw["archetypes"]==plan.active_archetypes
        seen.add(raw["seed"])
        row={k:raw[k] for k in ("seed","act","floor","win","finished","stuck","archetypes")}
        with path.open("a") as f:f.write(json.dumps(row,separators=(",",":"))+"\n")
    policy=Policy()
    with torch.no_grad():
        play(policy,"cpu",task,min(240,len(remaining)),stop,on_result=result,version=cfg["version"],
             policy=dict(merge=True),caps=dict(run=plan.max_steps_run,combat=plan.max_steps_combat,fight=plan.max_steps_fight),
             time_cap=plan.eval_time_cap)
    save("standby-eval-end.json",dict(pid=os.getpid(),completed=len(seen),expected=len(cfg["seeds"]),
            decisions=policy.steps,batches=policy.calls,interrupted=stop.is_set(),at=time.time()))
if __name__=="__main__":main()
