"""Time the checked-out learner's actual PPO loop with a fixed, proven set of eligible observations."""
import argparse
import ast
import hashlib
import inspect
import json
import os
import pickle
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def native_loop(train):
    filename=inspect.getsourcefile(train)
    nodes=ast.parse(Path(filename).read_text())
    main=next(n for n in nodes.body if isinstance(n,ast.FunctionDef) and n.name=="main")
    outer=next(n for n in ast.walk(main) if isinstance(n,ast.While) and "total_steps < cfg.total_steps" in ast.unparse(n.test))
    body=outer.body
    def assignment(name):
        return next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id==name)
    # The checkpoint and the supplied targets already contain the normal pre-update state.
    # Keep the native minibatch loop, KL stop, clipping, statistics, and post-update parameter diagnostics.
    selection=(body[assignment("stats"):assignment("anc")]
               +body[assignment("co_acc"):assignment("vals_all")]
               +body[assignment("hgroups"):assignment("t_ppo")])
    loops=[n for n in selection if isinstance(n,ast.For) and ast.unparse(n.iter)=="range(cfg.epochs)"]
    assert len(loops)==1 and sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="guarded_step" for n in ast.walk(loops[0]))==1
    # A non-finite batch invalidates this trial. No diagnostic copy of off-policy rows is needed.
    nan_branch=next(n for n in selection if isinstance(n,ast.If) and ast.unparse(n.test)=="n_skip")
    failure=ast.parse("raise FloatingPointError('Native PPO skipped a non-finite update')").body[0]
    nan_branch.body=[ast.copy_location(failure,nan_branch)]
    return compile(ast.fix_missing_locations(ast.Module(body=selection,type_ignores=[])),filename,"exec")


def initialize(train, config):
    state={}
    # The first native publication follows full model, named optimizer groups, and EMA restore,
    # and precedes actor startup. Exit here to create an isolated, offline learner.
    class Initialized(Exception):
        pass
    def capture(*args,**kwargs):
        state.update(sys._getframe(1).f_locals)
        raise Initialized()
    original=train.publish
    train.publish=capture
    try:
        train.main(["--config",str(config)])
    except Initialized:
        pass
    finally:
        train.publish=original
    assert "opt" in state and state["warmup_left"]==0
    return {**vars(train),**state}


def load_data(files,count,ragged):
    parts=[];labels={};coords=[];metadata=[];remaining=count
    for path in files:
        if not remaining:break
        with path.open("rb") as f:batch=pickle.load(f)
        rows=batch["data"];n=min(remaining,len(rows));sel=np.arange(n)
        assert np.all(rows.header[:,0]==30)
        parts.append(rows if n==len(rows) else rows.select(sel))
        targets=batch["targets"]
        if labels:assert set(targets)==set(labels)
        for key,array in targets.items():labels.setdefault(key,[]).append(array[:n])
        coords.append(np.column_stack([np.full(n,batch["version"]),batch["use"][:n]]).astype("<i8"))
        metadata.append(dict(source=path.name,sha256=sha(path),used=n))
        remaining-=n
    if remaining:raise ValueError(f"Input lacks {remaining} distinct decisions")
    origin=np.concatenate(coords)
    assert len(np.unique(origin,axis=0))==count
    return ragged.concat(parts),{k:np.concatenate(v) for k,v in labels.items()},metadata,hashlib.sha256(origin.tobytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--python-dir",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--batches",type=Path,nargs="+",required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--batch-steps",type=int,required=True)
    ap.add_argument("--epochs",type=int,required=True)
    ap.add_argument("--decisions",type=int,default=65536)
    ap.add_argument("--trials",type=int,default=3)
    ap.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    ap.add_argument("--fixed-passes",action="store_true",help="Disable only early KL stopping for an exact epoch-cost comparison")
    a=ap.parse_args()
    sys.path.insert(0,str(a.python_dir))
    from sts2rl import train
    from sts2rl.features import Ragged
    assert a.decisions%a.batch_steps==0
    ck=torch.load(a.checkpoint,map_location="cpu",mmap=True,weights_only=False)
    config=dict(ck["config"])
    assert ck["obs_format"]==30 and ck["opt"] and ck["ema"]
    for key in ("combat_anchor_coef","weight_decay","ppg_every","grad_decomp","lr_decay_until","value_warmup_until"):
        assert not config.get(key),key
    data,targets,sources,cohort=load_data(a.batches,a.decisions,Ragged)
    cuda=a.device=="cuda"
    if cuda:
        free,total=torch.cuda.mem_get_info();external=total-free
        assert external<1_500_000_000,"Replay needs an idle GPU"
        torch.cuda.set_per_process_memory_fraction((18_000_000_000-external)/total)
        import pynvml
        pynvml.nvmlInit()
        gpu=pynvml.nvmlDeviceGetHandleByIndex(0)
    source_loop=native_loop(train)
    results=[]
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent,prefix="paired-ppo-") as temp:
        root=Path(temp);run=root/"run";run.mkdir()
        (run/"latest.pt").symlink_to(a.checkpoint.resolve())
        config.update(run_dir=str(run),learner_device=a.device,bridge_port=0,eval_runs=0,eval_envs=0,actors=0,
                      batch_steps=a.batch_steps,epochs=a.epochs)
        if a.fixed_passes:
            config["target_kl"]=1e30
        cfg_path=root/"config.json";cfg_path.write_text(json.dumps(config))
        ns=initialize(train,cfg_path)
        net,opt,cfg=ns["net"],ns["opt"],ns["cfg"]
        assert ns["version"]==ck["version"] and len(opt.state_dict()["state"])==len(ck["opt"]["state"])
        assert ns["skl"] is None and ns["co"] is None and ns["fh_opt"] is None and cfg.learner_compile
        ns.update(data=data,per_step=targets,teacher_on=False,value_only=False,lr_now=cfg.lr,anc_coef=0.0,det_used=0)
        for trial in range(a.trials+1):
            # A fresh private mapping also restores optimizer step tensors retained on the CPU.
            initial=torch.load(a.checkpoint,map_location="cpu",mmap=True,weights_only=False)
            net.load_state_dict(initial["state"],strict=True)
            opt.load_state_dict(initial["opt"])
            if ns["muon"] is not None:
                restored=ns["muon"].load_state_dict(initial["muon"])
                assert restored==len(initial["muon"]["buf"])==len(ns["muon"].buf)
            del initial
            np.random.seed(30981)
            torch.manual_seed(30981)
            times=[];epochs=[];losses=[];max_board=[0];stop=threading.Event()
            if cuda:
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                def monitor():
                    while not stop.is_set():
                        max_board[0]=max(max_board[0],int(pynvml.nvmlDeviceGetMemoryInfo(gpu).used))
                        stop.wait(.05)
                observer=threading.Thread(target=monitor,daemon=True);observer.start()
            try:
                for start in range(0,a.decisions,a.batch_steps):
                    use=np.arange(start,start+a.batch_steps)
                    ns.update(use=use,version=ck["version"]+start//a.batch_steps,health={})
                    if cuda:torch.cuda.synchronize()
                    t=time.perf_counter()
                    exec(source_loop,ns)
                    if cuda:torch.cuda.synchronize()
                    times.append(time.perf_counter()-t);epochs.append(ns["epochs_done"]);losses.append(ns["stats"]["loss_pi"])
                    assert ns["stats"]["nan_skipped"]==0
                    if a.fixed_passes:assert ns["epochs_done"]==a.epochs
            finally:
                if cuda:stop.set();observer.join()
            reserved=torch.cuda.max_memory_reserved() if cuda else 0
            bound=max(max_board[0],external+reserved) if cuda else 0
            result=dict(warmup=trial==0,ppo_seconds=times,epochs=epochs,policy_losses=losses,
                        seconds_per_10000=sum(times)*10000/a.decisions,gpu_peak_nvml_bytes=max_board[0],
                        gpu_reserved_peak_bytes=reserved,gpu_allocated_peak_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
                        board_bound_bytes=bound)
            assert not cuda or bound<19_000_000_000,result
            results.append(result)
            print(result,flush=True)
    out=dict(checkpoint_sha256=sha(a.checkpoint),version=ck["version"],sources=sources,cohort_sha256=cohort,
             native_train_sha256=sha(Path(train.__file__)),effective_decisions=a.decisions,config=[a.batch_steps,a.epochs],
             minibatch=config["minibatch"],grad_accum=config["grad_accum"],trials=results,device=a.device,
             controlled_passes=a.fixed_passes,original_target_kl=ck["config"]["target_kl"],
             adam_entries=len(ck["opt"]["state"]),muon_buffers=len((ck.get("muon") or {}).get("buf",{})))
    a.output.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
