"""Fit a single Forestcraft network using the project's probability-pool distillation objective."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import tarfile
import time

root = Path(__file__).resolve().parent
plan = json.loads((root / "student-plan.json").read_text())
work = root / "single-student"
work.mkdir(exist_ok=True)
project = root / plan["runtime_stage"] / "game-v0.114.0"
sys.path.insert(0, str(project / "python"))
import numpy as np
import torch
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import ModelConfig, PolicyValueNet, load_state


def save(path, value):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value))
    os.replace(temp, path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == plan["boot"]
    assert sha(project / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll") == plan["native"]
    assert sha(root / "student-corpus.tar") == plan["bundle"]
    torch.set_num_threads(plan["threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(plan["seed"])
    rng = np.random.default_rng(plan["seed"])
    split = {"train":[], "held":[]}
    with tarfile.open(root / "student-corpus.tar") as tf:
        assert set(tf.getnames()) == {r["file"] for r in plan["games"]}
        for item in plan["games"]:
            with tf.extractfile(item["file"]) as member:
                data = member.read()
            assert hashlib.sha256(data).hexdigest() == item["sha"]
            rg = pickle.loads(gzip.decompress(data))
            assert len(rg) == item["n"] and np.all(np.diff(rg.cand_off) >= 2)
            split[item["split"]].append(rg)
    dataset = {k:Ragged.concat(v) for k,v in split.items()}
    del split
    networks = []
    for i, member in enumerate(plan["teachers"]):
        path = work / ("ema-" + str(member["version"]) + ".pt")
        if not path.exists():
            archive = root / member["archive"]
            assert sha(archive) == member["compressed_sha"]
            temp = path.with_suffix(".incoming")
            with gzip.open(archive, "rb") as src, temp.open("wb") as dst:
                shutil.copyfileobj(src,dst,4<<20)
            assert sha(temp) == member["weights"]
            os.replace(temp,path)
        assert sha(path) == member["weights"]
        pack = torch.load(path,map_location="cpu",mmap=True,weights_only=False)
        assert pack["version"] == member["version"] and pack["checkpoint"] == member["checkpoint"]
        net = PolicyValueNet(ModelConfig(**plan["model"])).eval()
        load_state(net, pack["state"])
        networks.append(net)
        if i+1 == len(plan["teachers"]):
            student = PolicyValueNet(ModelConfig(**plan["model"])).eval()
            load_state(student, pack["state"])
        del pack
    # The teacher uses only observed legal actions. Cache the targets to avoid four forwards per training batch.
    targets, values = {}, {}
    for split_name, d in dataset.items():
        p = np.empty(int(d.cand_off[-1]), dtype=np.float32)
        v = np.empty(len(d), dtype=np.float32)
        with torch.inference_mode():
            for offset in range(0,len(d),plan["label_batch"]):
                ids = np.arange(offset,min(offset+plan["label_batch"],len(d)))
                batch = collate_ragged(d.select(ids)).to("cpu")
                prob = []
                for net in networks:
                    logits, val = net(batch)
                    prob.append(torch.softmax(logits.float(),-1))
                y = torch.stack(prob).mean(0).numpy()
                ns = np.diff(d.cand_off)[ids]
                p[d.cand_off[ids[0]]:d.cand_off[ids[-1]+1]] = y[np.arange(y.shape[1])[None,:] < ns[:,None]]
                v[ids] = val.float().numpy().reshape(-1)
                if offset % (plan["label_batch"]*16)==0:
                    save(work/"status.json",dict(phase="labelling",split=split_name,rows=int(ids[-1])+1,total=len(d),at=time.time()))
        assert np.isfinite(p).all() and np.isfinite(v).all()
        targets[split_name], values[split_name] = p,v
    del networks, net
    def objective(name, ids):
        d = dataset[name]
        selected = d.select(ids)
        batch = collate_ragged(selected).to("cpu")
        logits, v = student(batch)
        width = logits.shape[-1]
        count = np.diff(d.cand_off)[ids]
        mask = np.arange(width)[None,:] < count[:,None]
        idx = np.minimum(d.cand_off[ids,None] + np.arange(width)[None,:], len(targets[name])-1)
        target = torch.from_numpy(np.where(mask,targets[name][idx],0))
        valid = torch.from_numpy(mask)
        assert torch.isfinite(logits[valid]).all() and torch.allclose(target.sum(-1),torch.ones(len(ids)),atol=1e-5)
        lp = torch.log_softmax(logits.float(),-1).masked_fill(~valid,0)
        kl = (torch.xlogy(target,target)-target*lp).sum(-1)
        val_loss = (v.float().reshape(-1)-torch.from_numpy(values[name][ids])).square()
        return kl, val_loss, target.argmax(-1)==lp.masked_fill(~valid,-torch.inf).argmax(-1)
    held_ids = np.sort(np.random.default_rng(plan["seed"]+1).choice(len(dataset["held"]),min(plan["held_n"],len(dataset["held"])),replace=False))
    def measure():
        student.eval();kl=[];va=[];match=[]
        with torch.inference_mode():
            for i in range(0,len(held_ids),plan["batch"]):
                a,b,c=objective("held",held_ids[i:i+plan["batch"]])
                kl.extend(a.tolist());va.extend(b.tolist());match.extend(c.tolist())
        return dict(kl=float(np.mean(kl)),value_mse=float(np.mean(va)),first_choice=float(np.mean(match)),rows=len(kl))
    history = [dict(step=0,**measure())]
    opt = torch.optim.Adam(student.parameters(), lr=plan["lr"], eps=1e-5)
    progress = work/"fit-progress.pt"
    design_sha = sha(root/"student-plan.json")
    first = 1
    if progress.is_file():
        saved = torch.load(progress, map_location="cpu", mmap=True, weights_only=False)
        assert saved["design"] == design_sha
        student.load_state_dict(saved["student"])
        opt.load_state_dict(saved["optimizer"])
        history = saved["history"]
        rng.bit_generator.state = saved["sampling"]
        first = saved["step"] + 1
        del saved
    for i in range(first,plan["steps"]+1):
        student.train()
        ids=np.sort(rng.choice(len(dataset["train"]),plan["batch"],replace=False))
        kl, lv, _ = objective("train",ids)
        loss=kl.mean()+.5*lv.mean()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(student.parameters(),1.)
        assert torch.isfinite(norm)
        opt.step()
        if i%32==0:
            save(work/"status.json",dict(phase="training",step=i,total=plan["steps"],kl=float(kl.mean().detach()),at=time.time()))
        if i in (128,plan["steps"]):
            history.append(dict(step=i,**measure()))
        if i % 64 == 0:
            tmp = progress.with_suffix(".next")
            torch.save(dict(design=design_sha, step=i, student=student.state_dict(), optimizer=opt.state_dict(),
                            sampling=rng.bit_generator.state, history=history), tmp)
            os.replace(tmp, progress)
    dest=work/"student.pt"
    tmp=dest.with_suffix(".next")
    torch.save(dict(state=student.state_dict(),config={"model":plan["model"]},version=plan["teachers"][-1]["version"],
                    obs_format=30,distillation=dict(design=sha(root/"student-plan.json"),history=history)),tmp)
    os.replace(tmp,dest)
    save(work/"result.json",dict(history=history,weights=sha(dest),bytes=dest.stat().st_size,
        data={k:len(v) for k,v in dataset.items()},plan=sha(root/"student-plan.json"),at=time.time()))


if __name__ == "__main__":
    main()
