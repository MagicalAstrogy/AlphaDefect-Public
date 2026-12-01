"""Assign two local collectors to CPU inference and record the first actual policy embedding device."""
import dataclasses
import json
import os
from pathlib import Path

def run_actor(rank, cfg, weights_path, out_queue, stop_event):
    import torch
    from sts2rl.actor import run_actor as normal_actor
    cpu = json.loads(os.environ["FORESTCRAFT_PILOT_CPU_RANKS"])
    if rank in cpu:
        cfg = dataclasses.replace(cfg, actor_device="cpu", actor_threads=2)
    directory = Path(cfg.run_dir).parent/"actor-devices"
    directory.mkdir(exist_ok=True)
    def record(module, args):
        if isinstance(module, torch.nn.Embedding):
            info = dict(rank=rank,pid=os.getpid(),requested=cfg.actor_device,weight=module.weight.device.type,
                        tensor=args[0].device.type,threads=torch.get_num_threads())
            path=directory/f"rank-{rank}.json"
            temp=path.with_suffix(".tmp")
            temp.write_text(json.dumps(info))
            os.replace(temp,path)
            hook.remove()
    hook=torch.nn.modules.module.register_module_forward_pre_hook(record)
    try:
        return normal_actor(rank,cfg,weights_path,out_queue,stop_event)
    finally:
        hook.remove()
