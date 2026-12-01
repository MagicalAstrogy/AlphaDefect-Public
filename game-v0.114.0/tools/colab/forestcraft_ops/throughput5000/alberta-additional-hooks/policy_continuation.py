"""Use the frozen pre-handoff EMA to continue the affected states on both real execution paths."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from compare_actions import here, t, candidate, reference, Sts2Env, parse, same, save, sha
import numpy as np
import torch
from sts2rl.actor import MODE_RUN, MODE_COMBAT
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged, collate_ragged
from sts2rl.greedy import merged_argmax
from sts2rl.model import PolicyValueNet, load_state


def frozen():
    source=t/"finite-continuation/from-45dd7d1f80aa-to-800000000/source-generation"
    index=json.loads((source/"index.json").read_bytes())
    path=here/"policy-36550.pt"
    if not path.is_file():
        with tarfile.open(source/"state.tar") as archive, tempfile.NamedTemporaryFile(dir=here,delete=False) as dest:
            with archive.extractfile("runs/forestcraft/latest.pt") as old:shutil.copyfileobj(old,dest,1<<20)
            temp=Path(dest.name)
        assert sha(temp)==index["checkpoint_sha256"]
        os.replace(temp,path)
    assert sha(path)==index["checkpoint_sha256"]
    blob=torch.load(path,mmap=True,map_location="cpu",weights_only=False)
    cfg=TrainConfig.from_args(["--config",str(reference.image/"forestcraft-training.json")])
    assert cfg.eval_use_ema and cfg.eval_merge_equiv and blob["version"]==36550
    net=PolicyValueNet(cfg.model)
    weights={k:blob["ema"].get(k,v).to(v.dtype) for k,v in blob["state"].items()}
    load_state(net,weights);net.eval()
    return net,index["checkpoint_sha256"]


def play(net,row):
    number=row["version"]
    options=row["req"];mode=MODE_RUN if options["mode"]=="run" else MODE_COMBAT
    digest=hashlib.sha256();choices=[];recovered=0
    log=here/f"policy-{number}-candidate.log"
    with contextlib.ExitStack() as stack:
        paths=(reference.dll,candidate)
        logs=(here/f"policy-{number}-retail.log",log)
        streams=[stack.enter_context(Sts2Env(path,log=stack.enter_context(lp.open("wb"))))._proc for path,lp in zip(paths,logs)]
        ref,actual=streams
        for proc in streams:proc.send(options)
        left,right=[parse(p.recv()) for p in streams]
        with log.open("rb") as events:
            for i in range(6000):
                same(left,right,digest)
                if i < len(row["actions"]):
                    assert not right.done and not right.stuck
                    action=row["actions"][i]
                elif right.done or right.stuck:break
                else:
                    rg=Ragged.from_obs([right],np.array([mode],np.int64))
                    logits,_=net(collate_ragged(rg).to("cpu"))
                    action=int(merged_argmax(right,torch.softmax(logits.float(),-1)[0].numpy()))
                    choices.append(action)
                req=dict(op="step",action=action)
                actual.send(req);right=parse(actual.recv())
                marker=b"[finished-card-error]" in events.read()
                if marker:recovered+=1
                # On a matching native error, execute this very action through the stock
                # interactive branch. The policy only consumes the prior game observation.
                ref.send(dict(req,fault_reference="retail") if marker else req)
                left=parse(ref.recv())
            else:raise RuntimeError("The comparison exceeded the configured full-run step limit")
    assert recovered>=1
    return dict(origin_version=number,mode=options["mode"],seed=options.get("seed") or options.get("spec",{}).get("seed"),
                recorded_prefix=len(row["actions"]),policy_decisions=len(choices),matching_faults=recovered,
                trajectory_sha256=digest.hexdigest(),finished=right.done,stuck=right.stuck,win=right.victory,
                floor=int(right.floor),hp=int(right.hp))


if __name__=="__main__":
    torch.set_num_threads(1)
    net,checkpoint=frozen()
    rows=[json.loads(l) for l in (reference.run/"stuck.jsonl").open() if l.strip()]
    cases=[]
    with torch.inference_mode():
        for number in (38615,38621,36550,37032,36576,36631,36689):
            path=here/f"policy-case-{number}.json"
            if path.is_file():case=json.loads(path.read_bytes())
            else:
                row=next(r for r in rows if r["version"]==number and r["reason"]=="引擎判卡住")
                case=play(net,row)
                save(f"policy-case-{number}",case)
            print(number,case["policy_decisions"],case["floor"],case["win"],case["stuck"],flush=True)
            cases.append(case)
    save("policy-continuation",dict(native=sha(candidate),frozen_version=36550,weights="EMA",checkpoint=checkpoint,
        probe="Native incidents selected by exception; isolated comparison on CPU",cases=cases))
