"""Re-evaluate a disjoint slice of the TPU exam with the same native engine on CPU."""
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
w=Path(__file__).resolve().parent
d=json.loads((w/"design.json").read_text());work=json.loads((w/"workers.json").read_text())
i=int(sys.argv[1]);sys.path.insert(0,str(Path(work["project"])/"python"))
import torch
from sts2rl.config import TrainConfig
from sts2rl.evaluator import MODE_RUN,play
from sts2rl.model import PolicyValueNet,load_state

def main():
    with Path(os.environ["STS2_DLL"]).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==d["native"]
    cfg=TrainConfig.from_args(["--config",work["config"]]);torch.set_num_threads(2);torch.set_num_interop_threads(1)
    net=PolicyValueNet(cfg.model).eval()
    ck=torch.load(w/"ema.pt",map_location="cpu",mmap=True,weights_only=False);assert ck["checkpoint"]==d["checkpoint"]
    load_state(net,ck["state"]);del ck
    path=w/f"results-{i}.jsonl"
    seen={r["seed"] for line in path.open() if (r:=json.loads(line))} if path.exists() else set()
    role_seeds=d["seeds"][int(work["role"]=="aws")::2];prescribed=role_seeds[i::work["workers"]]
    seeds=iter(x for x in prescribed if x not in seen)
    stop=threading.Event();signal.signal(signal.SIGTERM,lambda *_:stop.set())
    def task():
        seed=next(seeds,None)
        if seed is None:return None
        return dict(mode="run",character=cfg.character,ascension=10,seed=seed,archetypes=cfg.active_archetypes,
                    route_summary=cfg.route_summary,snapshots=True,privileged=False,obs_format=30,**cfg.cut_flags(evaluating=True)),MODE_RUN,"run"
    def on_result(raw):
        assert raw["seed"] not in seen and raw["seed"] in prescribed and raw["archetypes"]==cfg.active_archetypes
        seen.add(raw["seed"])
        doc={k:raw[k] for k in ("seed","act","floor","win","finished","stuck","archetypes")}
        with path.open("a") as f:f.write(json.dumps(doc,separators=(",",":"))+"\n")
    with torch.inference_mode():
        play(net,"cpu",task,3,stop,on_result=on_result,version=d["version"],policy=dict(merge=True),
             caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight),time_cap=cfg.eval_time_cap)
    (w/f"done-{i}.json").write_text(json.dumps(dict(completed=len(seen),n=len(prescribed),stopped=stop.is_set(),time=time.time())))
if __name__=="__main__":main()
