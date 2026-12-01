"""Measure CPU placement on the native PPO forward and backward using identical real minibatches."""
import ast
import hashlib
import json
import os
from pathlib import Path
import pickle
import statistics
import sys
import tarfile
import time

import numpy as np
import torch

from ppo import configure, ck, t, out, here, read, sha
configure()
from sts2rl import train
from sts2rl.affinity import _run_on_cpus
from sts2rl.config import TrainConfig
from sts2rl.features import collate_ragged
from sts2rl.model import PolicyValueNet, load_state


def native_loss():
    tree = ast.parse(Path(train.__file__).read_text())
    loop, = [n for n in ast.walk(tree) if isinstance(n, ast.For) and
             isinstance(n.iter,ast.Call) and ast.unparse(n.iter.func) == "minibatches" and
             any(isinstance(a,ast.If) and ast.unparse(a.test) == "fh_opt is not None" for a in n.body)]
    end = next(i for i,n in enumerate(loop.body) if isinstance(n,ast.If) and ast.unparse(n.test)=="fh_opt is not None")
    assert "cfg.model.combat_aux" in ast.unparse(loop.body[end-1])
    fn = ast.parse("def backward(b):\n    pass").body[0]
    fn.body = loop.body[:end] + ast.parse("loss.backward()\nreturn loss.detach()").body
    return compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),train.__file__,"exec")


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    allowed = sorted(os.sched_getaffinity(0))
    assert allowed == list(range(14)) and Path("/sys/devices/cpu_core/cpus").read_text().strip() == "0-3"
    checkpoint = torch.load(ck, map_location="cpu", mmap=True, weights_only=False)
    assert checkpoint["version"] == read(out/"design.json")["version"]
    cfg = TrainConfig(**{k:v for k,v in checkpoint["config"].items() if k!="model"})
    from sts2rl.model import ModelConfig
    cfg.model = ModelConfig(**checkpoint["config"]["model"])
    net = PolicyValueNet(cfg.model).train()
    load_state(net,checkpoint["state"])
    del checkpoint
    assert cfg.model.combat_aux and cfg.model.value_hl and not cfg.model.future_head
    ns = dict(vars(train),net=net,fwd=net.forward_all,device=torch.device("cpu"),cfg=cfg,
              hl_coef_cur=cfg.hl_coef,w_scalar=float(1-net.hl_beta.item()),map_coef=cfg.ent_coef_macro)
    exec(native_loss(),ns)
    datafile=t/"corpus/native-batches.tar.gz"
    with tarfile.open(datafile) as data:
        captured=pickle.load(data.extractfile("batch-1306.pkl"))
    ids=np.random.default_rng(404261).permutation(len(captured["data"]))[:512]
    assert len(np.unique(captured["use"][ids]))==512 and np.all(captured["data"].header[ids,0]==30)
    batches=[]
    for indices in ids.reshape(-1,32):
        b=collate_ragged(captured["data"].select(indices)).to("cpu")
        b.update({key:torch.from_numpy(array[indices]) for key,array in captured["targets"].items()})
        batches.append(b)
    del captured
    def execute():
        net.zero_grad(set_to_none=True)
        ns["backward"](batches[0])
        net.zero_grad(set_to_none=True)
        started=time.perf_counter()
        losses=torch.stack([ns["backward"](b) for b in batches])
        elapsed=time.perf_counter()-started
        assert torch.isfinite(losses).all()
        gradients=hashlib.sha256()
        for p in net.parameters():
            if p.grad is not None:
                gradients.update(p.grad.detach().contiguous().numpy().data)
        return dict(seconds=elapsed,losses=sha_array(losses.numpy()),gradients=gradients.hexdigest())
    samples=[]
    for label,cpus in (("all",allowed),("performance",[0,1,2,3]),("performance",[0,1,2,3]),("all",allowed)):
        values=_run_on_cpus(execute,(),cpus)
        samples.append(dict(label=label,cpus=cpus,**values))
    medians={label:statistics.mean(z["seconds"] for z in samples if z["label"]==label) for label in ("all","performance")}
    identical=len({(z["losses"],z["gradients"]) for z in samples})==1
    result=dict(version=read(out/"design.json")["version"],source_train=sha(Path(train.__file__)),source_capture=sha(datafile),
                decisions=512,microbatch=32,threads=4,epochs_measured="One pass of the actual policy, value, entropy and auxiliary losses and backward; no optimizer step.",
                samples=samples,paired_mean=medians,identical_losses_and_gradients=identical,
                take_performance_cores=identical and max(z["seconds"] for z in samples if z["label"]=="performance") < min(z["seconds"] for z in samples if z["label"]=="all")*.95)
    for dest in (out,here/"ppo"):
        tmp=dest/"cpu-placement.pending";tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(dest/"cpu-placement.json")
    print(identical,medians,result["take_performance_cores"],flush=True)


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


if __name__=="__main__":
    main()
