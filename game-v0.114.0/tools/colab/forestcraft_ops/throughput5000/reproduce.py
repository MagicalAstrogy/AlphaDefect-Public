"""Exercise the production forward and detached categorical head on real PPO rows with Dynamo guards enabled."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("python_dir",type=Path)
    ap.add_argument("checkpoint",type=Path)
    ap.add_argument("corpus",type=Path)
    ap.add_argument("report",type=Path)
    a=ap.parse_args()
    sys.path.insert(0,str(a.python_dir))
    from sts2rl.features import macro_rows
    from sts2rl import model
    from sts2rl.train import minibatches
    from torch._dynamo import on_compile_start
    torch.set_num_threads(1)
    torch.manual_seed(7281)
    torch._logging.set_logs(recompiles=True)
    ck=torch.load(a.checkpoint,mmap=True,map_location="cpu",weights_only=False)
    net=model.PolicyValueNet(model.ModelConfig(**ck["config"]["model"]))
    net.load_state_dict(ck["state"],strict=True)
    net.train()
    with a.corpus.open("rb") as f:batch=pickle.load(f)
    data=batch["data"]
    assert ck["obs_format"]==30 and np.all(data.header[:,0]==30)
    mac=macro_rows(data.header,data.modes())
    counts=np.diff(np.r_[0,np.cumsum(data.tok_ints[:,0]==20)][data.tok_off])
    selected={"mixed":np.random.default_rng(349).permutation(len(data))[:64]}
    for k,mask in (("oracle",counts>0),("no_oracle",counts==0),("macro",mac),("combat",~mac)):
        ix=np.flatnonzero(mask)[:64]
        if len(ix):selected[k]=ix
    selected["short"]=selected["mixed"][-3:]
    signatures=[]
    events=[]
    heads={id(net.cand_mlp):"candidate",id(net.value_mlp):"scalar",id(net.value_hl):"categorical"}
    split=model._split
    which=["inputs"]
    @on_compile_start
    def notice(args):
        events.append(dict(stage=which[0],trigger=args.callback_trigger.name,compile_id=str(args.compile_id)))
    def observe(fc,fm,x,macro,k=0,**kwargs):
        signatures.append(dict(role=heads.get(id(fc),"other"),input_width=x.shape[1],requires_grad=x.requires_grad,
                               rows=len(macro),macro=int(macro.sum()),output_width=k or 1))
        return split(fc,fm,x,macro,k,**kwargs)
    def make(ix):
        return next(minibatches(data,ix,len(ix),torch.device("cpu"),per_step=batch["targets"],packed=True))[1]
    first=make(selected["mixed"])
    model._split=observe
    net.forward_all(first)
    model._split=split
    guards={}
    def run(fwd,ix):
        b=make(ix)
        out=fwd(b)
        loss=out[0].gather(1,b["ppo_a"][:,None]).mean()+out[1].mean()+out[3]["hl_logits"].square().mean()
        net.zero_grad(set_to_none=True)
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        return {k:dict(n=b[k].numel(),stride=b[k].stride(0)) for k in ("orc_step","orc_tok","fut_w")}
    which[0]="full_forward"
    fwd=torch.compile(net.forward_all,backend="eager",dynamic=True)
    for tag,ix in selected.items():
        print(f"real Forestcraft rows {tag} {len(ix)}",flush=True)
        guards[tag]=run(fwd,ix)
    assert {s["role"]:s["requires_grad"] for s in signatures}=={"scalar":True,"candidate":True,"categorical":False}
    assert "oracle" in guards and "no_oracle" in guards and guards["no_oracle"]["orc_step"]["n"]==0
    a.report.write_text(json.dumps(dict(checkpoint=ck["version"],source_update=batch["version"],split_inputs=signatures,
                                         batches=guards,events=events,backend="Dynamo eager CPU"),indent=2)+"\n")


if __name__=="__main__":
    main()
