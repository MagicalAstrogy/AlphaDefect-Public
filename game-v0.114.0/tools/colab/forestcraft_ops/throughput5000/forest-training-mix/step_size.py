"""Check the actual PPO update size on matched, freshly collected Forestcraft trajectories."""
import collections
import hashlib
import json
import os
import queue
import shutil
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

work=Path(__file__).resolve().parent
sys.path.insert(0,str(work.parent/"glade-lesson"))
from quality_probe import (TrainConfig, PolicyValueNet, load_state, read, release, run, sha, torch, w)
from build_roles import save
import numpy as np
from sts2rl import actor,bridge,train
from sts2rl.features import Ragged,collate_ragged

study=work/"step-size";study.mkdir(exist_ok=True)
out=run/"performance_5000/learning-diagnostics"
initial=w/"before-checkpoint.pt"


def setup():
    recipe=out/"step-size-design.json"
    if recipe.exists():
        return read(recipe)
    ck=torch.load(initial,weights_only=False,map_location="cpu",mmap=True)
    before=read(w/"before-exam-design.json")
    assert ck["version"]==before["version"] and sha(initial)==before["checkpoint_sha256"]
    file=study/"actor.pt"
    if not file.is_file():
        pending=file.with_suffix(".writing")
        torch.save(dict(state=ck["state"],version=ck["version"],progress=ck["progress"],shaping=0.0),pending)
        pending.replace(file)
    cfg=ck["config"]
    assert cfg["batch_steps"]==16384 and cfg["minibatch"]*cfg["grad_accum"]==2048 and cfg["epochs"]==3
    design=dict(version=ck["version"],steps=ck["total_steps"],sha=before["checkpoint_sha256"],actor_sha=sha(file),
                source_native=release["native"],raw_actor=True,train_seed=724193,holdout_seed=724618,
                learning_rates=[.0003,.00015],effective_minibatch=2048,cpu_microbatch=32,accumulation=64,
                comparison="One full native PPO update with identical stored on-policy trajectories and optimizer state. CPU FP32 accumulation. Independent native game trajectories for policy-change measurements.")
    save(recipe,design);return design


class Capture:
    def __init__(self,directory,stop,budget):
        self.directory=directory;self.stop=stop;self.budget=budget;self.events=[];self.count=0;self.error=None

    def put(self,msg,timeout=None):
        kind,rank,obj=msg
        if kind=="error":
            self.error=str(obj);self.stop.set();return
        if kind!="traj" or self.count>=self.budget:return
        assert obj["len"]>0 and all(v==self.version for v in obj["vers"])
        path=self.directory/("trajectory-"+str(len(self.events)).zfill(4)+".bin")
        body=bridge.encode(msg);path.write_bytes(body)
        self.events.append(dict(file=path.name,rows=obj["len"],sha=hashlib.sha256(body).hexdigest(),mode=obj["mode"]))
        self.count+=obj["len"]
        if self.count>=self.budget:self.stop.set()

    def cancel_join_thread(self):
        pass


def capture(label,budget):
    design=setup();folder=study/label;folder.mkdir(exist_ok=True)
    if (folder/"cohort.json").is_file():return
    cfg=TrainConfig.from_args(["--config",str(run/"config.json")])
    cfg.run_dir=str(folder);cfg.seed=design[label+"_seed"];cfg.actors=1;cfg.local_cpu_actors=0
    cfg.actor_nice=0;cfg.actor_device="cpu";cfg.learner_device="cpu";cfg.actor_threads=2;cfg.envs_per_actor=2;cfg.bridge_port=0
    assert cfg.rolling_archetypes and cfg.run_fraction==.5 and cfg.nostalgic_cards and cfg.full_card_pool
    save(folder/"archetypes_state.json",read(run/"archetypes_state.json"))
    stop=threading.Event();sink=Capture(folder,stop,budget);sink.version=design["version"]
    torch.manual_seed(cfg.seed)
    actor.run_actor(0,cfg,str(study/"actor.pt"),sink,stop)
    assert not sink.error,sink.error
    assert sink.count>=budget and len({v["mode"] for v in sink.events})==2
    doc=dict(version=design["version"],seed=cfg.seed,rows=sink.count,files=sink.events)
    save(folder/"cohort.json",doc);print(label,sink.count,len(sink.events),flush=True)


def decode_frame(body):
    assert body[:4]==bridge.MAGIC
    head,payload=struct.unpack_from("<QQ",body,4)
    assert 20+head+payload==len(body)
    return bridge.decode(body[20:20+head],body[20+head:])


def feed(rank,cfg,weights_path,output,stop):
    """The normal learner consumes the original ordered wire messages from one source."""
    directory=study/"train";cohort=read(directory/"cohort.json")
    for v in cohort["files"]:
        body=(directory/v["file"]).read_bytes()
        assert hashlib.sha256(body).hexdigest()==v["sha"]
        msg=decode_frame(body)
        while not stop.is_set():
            try:output.put(msg,timeout=1);break
            except queue.Full:continue
        if stop.is_set():break
    stop.wait(3600);output.cancel_join_thread()


def update(name):
    design=setup();folder=study/(name+"-replay");folder.mkdir(exist_ok=True)
    result=out/("step-size-"+name+".json")
    if result.is_file():return
    cfg=read(run/"config.json")
    rate=design["learning_rates"][0 if name=="original" else 1]
    assert cfg["lr"]==design["learning_rates"][0] and cfg["muon_lr"] is None
    cfg.update(run_dir=str(folder),lr=rate,actors=1,local_cpu_actors=0,bridge_port=0,eval_runs=0,eval_envs=0,eval_workers=0,
               learner_device="cpu",actor_device="cpu",learner_threads=4,learner_compile=False,save_every=1,
               minibatch=design["cpu_microbatch"],grad_accum=design["accumulation"],total_steps=design["steps"]+1)
    settings=folder/"config-study.json";save(settings,cfg)
    save(folder/"archetypes_state.json",read(study/"train/archetypes_state.json"))
    ck=folder/"latest.pt"
    if not ck.is_file():os.link(initial,ck)
    if not (folder/"log.jsonl").is_file():
        assert sha(ck)==design["sha"]
        # Capture the real learner's ordered indices once to verify identical intake across the two rates.
        train.run_actor=feed
        train.main(["--config",str(settings)])
    lines=[json.loads(z) for z in (folder/"log.jsonl").read_bytes().splitlines()]
    assert len(lines)==1
    v=lines[0]
    result_ck=torch.load(ck,mmap=True,weights_only=False,map_location="cpu")
    assert result_ck["version"]==v["version"]==design["version"]+1 and v["remote_used"]==0 and not v["nan_skipped"]
    assert result_ck["config"]["lr"]==result_ck["muon"]["lr"]==rate
    assert all(group["lr"]==rate for group in result_ck["opt"]["param_groups"])
    assert v["total_steps"]-design["steps"]>=16384 and v["lr_now"]==v["muon_lr"]==round(rate,4)
    data={k:v[k] for k in ("version","total_steps","epochs","lr_now","muon_lr","entropy","approx_kl","clip_frac","loss_pi","loss_v","t_ppo","health")}
    data.update(lr_now=rate,muon_lr=result_ck["muon"]["lr"],rounded_log_lr=v["lr_now"],
                used=v["total_steps"]-design["steps"],before=design["sha"],after=sha(ck),cohort=sha(study/"train/cohort.json"))
    save(result,data);print(name,data["used"],data["approx_kl"],data["t_ppo"],flush=True)


if __name__=="__main__":
    name=sys.argv[1]
    if name in ("train","holdout"):capture(name,22528 if name=="train" else 3000)
    elif name in ("original","reduced"):update(name)
    else:raise ValueError(name)
