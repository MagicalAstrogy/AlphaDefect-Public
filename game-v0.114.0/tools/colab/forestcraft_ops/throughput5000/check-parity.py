"""Compare the two real model/mini-batch implementations on committed Forestcraft trajectories."""
import argparse
import gc
import hashlib
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def module(directory, name, tag):
    alias = "sts2rl._" + tag + "_" + name
    spec = importlib.util.spec_from_file_location(alias, directory / "sts2rl" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def objective(out, b, net, cfg):
    policy, value, _, extra = out
    value = value.float()
    dist = torch.distributions.Categorical(logits=policy.float(), validate_args=False)
    ratio = (dist.log_prob(b["ppo_a"]) - b["ppo_olp"]).exp()
    adv = b["ppo_adv"]
    w = b["ppo_w"]
    pi = -((torch.minimum(ratio*adv, ratio.clamp(1-cfg["clip"], 1+cfg["clip"])*adv))*w).sum() / w.sum().clamp_min(1)
    from sts2rl.train import hl_target
    ret = b["ppo_ret"]
    v = F.mse_loss(extra["v_scalar"].float(), ret)
    z = extra["hl_logits"].float()
    hl = -(hl_target(ret, net.hl_edges, cfg["hl_sigma"]) * F.log_softmax(z,-1)).sum(-1).mean()
    aux = extra["aux"].float()
    mask = b["aux_m"]
    al = F.binary_cross_entropy_with_logits(aux[:,0], b["aux_win"], reduction="none") + cfg["aux_hp_w"]*(aux[:,1]-b["aux_hp"]).square()
    from sts2env.protocol import DecisionKind
    ent_map = cfg["ent_coef_macro"] if cfg["ent_coef_map"] is None else cfg["ent_coef_map"]
    ent_w = torch.where(b["decision"] == int(DecisionKind.MAP), ent_map,
                        torch.where(b["macro"], cfg["ent_coef_macro"], cfg["ent_coef"]))
    return pi + cfg["vf_coef"]*(v+cfg["hl_coef"]*hl) - (ent_w*dist.entropy()).mean() + cfg["aux_coef"]*(al*mask).sum()/mask.sum().clamp_min(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before",type=Path,required=True)
    ap.add_argument("--after",type=Path,required=True)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    ap.add_argument("--compile",action="store_true")
    ap.add_argument("--rows",type=int,default=48)
    ap.add_argument("--exclusive",action="store_true",help="Compare one real full minibatch and its short tail on an idle GPU")
    args=ap.parse_args()
    sys.path.insert(0,str(args.after))
    from sts2rl.features import macro_rows
    from sts2rl.model import use_tf32
    import sts2rl
    dev=torch.device(args.device)
    torch.manual_seed(4571)
    torch.set_num_threads(1)
    if dev.type=="cuda":
        device_used=torch.cuda.mem_get_info()
        already_used=device_used[1]-device_used[0]
        if args.exclusive:
            assert already_used < 1_500_000_000, f"GPU has {already_used} bytes in use"
            budget=18_000_000_000-already_used
        else:
            assert already_used < 16_000_000_000
            budget=2_000_000_000
        torch.cuda.set_per_process_memory_fraction(budget/device_used[1])
        use_tf32()
    ck=torch.load(args.ckpt,weights_only=False,mmap=True,map_location="cpu")
    cfg=ck["config"]
    assert cfg["model"]["value_hl"] and cfg["model"]["hl_detach"] and cfg["model"]["combat_aux"] and ck["obs_format"]==30
    with args.data.open("rb") as f:sample=pickle.load(f)
    data,targ=sample["data"],sample["targets"]
    assert np.all(data.header[:,0]==30)
    def branch(path,tag):
        model=module(path,"model",tag)
        training=module(path,"train",tag)
        net=model.PolicyValueNet(model.ModelConfig(**cfg["model"])).to(dev)
        net.load_state_dict(ck["state"],strict=True)
        net.fast=dev.type=="cuda"
        net.train()
        if hasattr(training,"ppo_forwards"):
            normal,tail=training.ppo_forwards(net,args.compile)
        else:
            normal=torch.compile(net.forward_all,dynamic=True) if args.compile else net.forward_all
            tail=normal
        def fwd(batch,short=False):
            return (tail if short else normal)(batch)
        return net,fwd,training
    branches=[branch(args.before,"before"),branch(args.after,"after")]
    modes=macro_rows(data.header,data.modes())
    prefix=np.r_[0,np.cumsum(data.tok_ints[:,0]==20)]
    n_oracle=np.diff(prefix[data.tok_off])
    rg=np.random.default_rng(1879)
    order=rg.permutation(len(data))
    cases={"mixed":order[:args.rows]}
    if args.exclusive:
        assert args.compile and dev.type=="cuda" and args.rows==cfg["minibatch"] and len(data)>args.rows
        remainder=len(data)%args.rows
        if remainder:cases["tail"]=order[-remainder:]
    else:
        for name,mask in [("combat",~modes),("macro",modes),("without_oracle",n_oracle==0),("with_oracle",n_oracle>0),("single_oracle",n_oracle==1)]:
            ix=rg.permutation(np.flatnonzero(mask))[:args.rows]
            if len(ix):cases[name]=ix
    results={}
    for name,ix in cases.items():
        representations=[]
        for net,fwd,training in branches:
            _,b=next(training.minibatches(data,ix,len(ix),dev,per_step=targ,packed=True))
            with torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=="cuda"):
                out=fwd(b,short=args.exclusive and name=="tail")
            loss=objective(out,b,net,cfg)
            net.zero_grad(set_to_none=True)
            loss.backward()
            representations.append(dict(policy=out[0].detach().float().cpu(),value=out[1].detach().float().cpu(),
                                        hl=out[3]["hl_logits"].detach().float().cpu(),loss=float(loss.detach()),
                                        stride=b["orc_step"].stride(0),oracle=b["orc_step"].numel(),rows=len(ix)))
            del b,out,loss
        a,b=representations
        assert torch.equal(torch.isneginf(a["policy"]),torch.isneginf(b["policy"]))
        valid=torch.isfinite(a["policy"])
        assert valid.any() and torch.isfinite(b["policy"][valid]).all()
        result=dict(rows=len(ix),oracle=a["oracle"],old_stride=a["stride"],new_stride=b["stride"],
                    policy_max=float((a["policy"][valid]-b["policy"][valid]).abs().max()),
                    probability_max=float((a["policy"].softmax(-1)-b["policy"].softmax(-1)).abs().max()),
                    value_max=float((a["value"]-b["value"]).abs().max()),hl_max=float((a["hl"]-b["hl"]).abs().max()),
                    loss_before=a["loss"],loss_after=b["loss"])
        grad_sq=delta_sq=max_delta=0.0;n=0
        for (k,p),(kk,q) in zip(branches[0][0].named_parameters(),branches[1][0].named_parameters(),strict=True):
            assert k==kk and (p.grad is None)==(q.grad is None), (k,"before absent",p.grad is None,"after absent",q.grad is None)
            if p.grad is None:continue
            g=p.grad.float();h=q.grad.float()
            assert torch.isfinite(g).all() and torch.isfinite(h).all(),k
            diff=(g-h)
            grad_sq+=g.square().sum(dtype=torch.float64).item()
            delta_sq+=diff.square().sum(dtype=torch.float64).item()
            max_delta=max(max_delta,diff.abs().max().item());n+=1
        assert grad_sq>0
        result.update(gradient_tensors=n,gradient_relative_l2=(delta_sq/grad_sq)**.5,gradient_absolute_max=max_delta)
        if args.exclusive:
            net,fwd,training=branches[0]
            reference=[p.grad.detach().cpu() if p.grad is not None else None for p in net.parameters()]
            _,again=next(training.minibatches(data,ix,len(ix),dev,per_step=targ,packed=True))
            with torch.autocast(dev.type,dtype=torch.bfloat16):
                repeat=fwd(again,short=name=="tail")
            net.zero_grad(set_to_none=True)
            objective(repeat,again,net,cfg).backward()
            residual=0.0
            for param,saved in zip(net.parameters(),reference,strict=True):
                if saved is None:assert param.grad is None
                else:residual+=(param.grad.detach().cpu()-saved).square().sum(dtype=torch.float64).item()
            result.update(baseline_repeat_gradient_relative_l2=(residual/grad_sq)**.5,
                          baseline_repeat_probability_max=float((a["policy"].softmax(-1)-repeat[0].detach().float().cpu().softmax(-1)).abs().max()),
                          baseline_repeat_value_max=float((a["value"]-repeat[1].detach().float().cpu()).abs().max()))
            del reference,again,repeat
            if name=="tail":
                net,_,training=branches[1]
                compiled={k:(None if param.grad is None else param.grad.detach().norm().item()) for k,param in net.named_parameters()}
                _,tail=next(training.minibatches(data,ix,len(ix),dev,per_step=targ,packed=True))
                with torch.autocast(dev.type,dtype=torch.bfloat16):eager=net.forward_all(tail)
                net.zero_grad(set_to_none=True);objective(eager,tail,net,cfg).backward()
                result["eager_tail_gradient_presence_differences"]={
                    k:{"compiled_norm":compiled[k],"eager_norm":None if param.grad is None else param.grad.detach().norm().item()}
                    for k,param in net.named_parameters() if (compiled[k] is None)!=(param.grad is None)}
        results[name]=result
        print(name,result,flush=True)
    if dev.type=="cpu":
        # Isolate just the categorical value head; its trunk connection is independently testable.
        checks={}
        for detach in (True,False):
            states=[]
            for net,_,training in branches:
                net.cfg.hl_detach=detach
                ix=cases["mixed"]
                _,b=next(training.minibatches(data,ix,len(ix),dev,per_step=targ,packed=True))
                net.zero_grad(set_to_none=True)
                net.forward_all(b)[3]["hl_logits"].float().square().mean().backward()
                states.append(dict(trunk=net.id_emb.weight.grad is not None and bool(net.id_emb.weight.grad.abs().sum()),
                                   head=any(p.grad is not None and bool(p.grad.abs().sum()) for p in net.value_hl.parameters())))
            assert states[0]==states[1]==dict(trunk=not detach,head=True)
            checks[str(detach)]=states
    else:checks=None
    report=dict(data_sha=sha(args.data),checkpoint_sha=sha(args.ckpt),version=ck["version"],data_version=sample["version"],
                before_train_sha=sha(args.before/"sts2rl/train.py"),after_train_sha=sha(args.after/"sts2rl/train.py"),
                before_model_sha=sha(args.before/"sts2rl/model.py"),after_model_sha=sha(args.after/"sts2rl/model.py"),
                compile=args.compile,device=args.device,torch=torch.__version__,cases=results,detached_head_gradients=checks,
                gpu_allocated_peak=torch.cuda.max_memory_allocated() if dev.type=="cuda" else None,
                gpu_reserved_peak=torch.cuda.max_memory_reserved() if dev.type=="cuda" else None)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    for row in results.values():
        if dev.type=="cpu":
            assert row["policy_max"]==row["value_max"]==row["gradient_absolute_max"]==0
        else:
            assert row["probability_max"] <= .025 and row["value_max"] <= .06 and row["gradient_relative_l2"]<=.06, row


if __name__=="__main__":
    main()
